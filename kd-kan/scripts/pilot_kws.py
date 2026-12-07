"""Paper one pilot: KWS, four arms (MLP or KAN student, CE only or KD), 3 seeds.

Spec fixed on 30 Nov 2026: KWS (MLPerf Tiny DS-CNN teacher), parameter matched
students at about 36k, efficient-kan, T = 4, alpha = 0.5, same optimizer,
epochs and seeds across arms. Go or no go rule decided before results:
  GO     if KD minus CE test accuracy exceeds the seed std for at least one family;
         the sign of (KAN gain minus MLP gain) then sets the RQ1 wording.
  NO GO  if neither family gains: rerun once with --T 2; if still flat, reframe
         paper one around RQ2 before the January runs.

Preprocessing and selection decided on 7 Dec 2026, before any results:
  * inputs standardized with train mean and std, then clipped to +/- --clip (2.0)
    for every arm. Train clips carry background noise augmentation and val/test
    clips do not, so about 9% of standardized val/test values fall outside the
    efficient-kan spline support (+/- 2.2, half open) against 3.8% for train.
  * best epoch chosen on balanced val accuracy (mean per class recall), because
    val is 62% "Unknown" while test is balanced.

Inputs: val.npz and test.npz from export_kws_teacher.py, plus train_aug_*.npz from
export_kws_aug.py (one augmented draw per epoch, cycled); falls back to train.npz or
train_0.npz (the single fixed noise reference draw) if no augmented draws exist. Each file:
  x: N x 49 x 10 MFCC, y: int labels, teacher: untempered log softmax of the DS-CNN.

Usage (from the kd-kan folder):
  pip install -r requirements.txt
  python scripts/pilot_kws.py --smoke                         # synthetic data, writes runs/smoke
  python scripts/pilot_kws.py                                 # real pilot, writes runs/pilot
  python scripts/pilot_kws.py --T 2 --kd_only --ce_from runs/pilot --out runs/pilot_T2
  python scripts/pilot_kws.py --summarize --out runs/pilot    # rerun the verdict only
"""
import argparse, hashlib, json, pathlib, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 12
N_IN = 49 * 10
REPO = pathlib.Path(__file__).resolve().parents[1]


# ---------- provenance ----------
def git_hash():
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO,
                                        stderr=subprocess.DEVNULL).decode().strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def cfg_hash(args):
    keep = {k: v for k, v in vars(args).items() if k not in ("out", "data", "verbose", "summarize", "ce_from")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:8]


# ---------- data ----------
def load_npz(f):
    z = np.load(f)
    x = z["x"].astype(np.float32).reshape(len(z["y"]), -1)
    t = z["teacher"].astype(np.float32)
    if not (np.isfinite(x).all() and np.isfinite(t).all()):
        raise SystemExit(f"{f} contains NaN or inf values")
    return x, z["y"].astype(np.int64), t


def load_split(d, name):
    return load_npz(pathlib.Path(d).expanduser() / f"{name}.npz")


def train_files(d):
    """Augmented draws from export_kws_aug.py if present, else the single reference draw."""
    d = pathlib.Path(d).expanduser()
    files = sorted(d.glob("train_aug_*.npz"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    if not files:
        files = [f for f in (d / "train.npz", d / "train_0.npz") if f.exists()][:1]
    if not files:
        raise SystemExit(f"no train file in {d}")
    return files


def synthetic(n, seed):
    """Separable fake data with a fake teacher, only for --smoke."""
    g = np.random.default_rng(seed)
    centers = np.random.default_rng(123).normal(0, 1, (N_CLASSES, N_IN)).astype(np.float32)
    y = g.integers(0, N_CLASSES, n)
    x = centers[y] + g.normal(0, 3.0, (n, N_IN)).astype(np.float32)
    logits = x @ centers.T / N_IN * 4
    t = logits - logits.max(1, keepdims=True)
    t = t - np.log(np.exp(t).sum(1, keepdims=True))
    return x, y.astype(np.int64), t.astype(np.float32)


# ---------- students ----------
def time_pool(x, blocks):
    """Average the 49 MFCC frames into `blocks` contiguous time blocks (np.array_split sizes): N x 490 -> N x blocks*10."""
    if not blocks:
        return x
    f = x.reshape(len(x), 49, 10)
    return np.stack([b.mean(1) for b in np.array_split(f, blocks, axis=1)], 1).reshape(len(x), -1)


def make_student(family, args, n_in=N_IN):
    if family == "mlp":
        h = args.mlp_hidden
        return nn.Sequential(nn.Linear(n_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, N_CLASSES))
    from efficient_kan import KAN
    return KAN([n_in, args.kan_width, N_CLASSES], grid_size=args.grid, spline_order=args.order)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------- training ----------
def kd_loss(s_logits, t_logp, y, T, alpha):
    # t_logp is log softmax; softmax(t_logp / T) equals softmax(logits / T) because the shift cancels
    soft = F.kl_div(F.log_softmax(s_logits / T, 1), F.log_softmax(t_logp / T, 1), reduction="batchmean", log_target=True)
    return alpha * T * T * soft + (1 - alpha) * F.cross_entropy(s_logits, y)


@torch.no_grad()
def predict(model, x, dev, bs=2048):
    model.eval()
    return torch.cat([model(x[i:i + bs].to(dev)).argmax(1).cpu() for i in range(0, len(x), bs)])


def balanced_acc(pred, y):
    recalls = [float((pred[y == c] == c).float().mean()) for c in range(N_CLASSES) if (y == c).any()]
    return float(np.mean(recalls))


@torch.no_grad()
def kan_hidden_out_of_range(model, x, dev, bs=2048):
    """Fraction of layer 2 inputs outside that layer's spline support, where only the SiLU path is active."""
    model.eval()
    l1, l2 = model.layers[0], model.layers[1]
    lo, hi = float(l2.grid[0, 0]), float(l2.grid[0, -1])
    out = 0
    for i in range(0, len(x), bs):
        h = l1(x[i:i + bs].to(dev))
        out += int(((h < lo) | (h >= hi)).sum())
    return out / (len(x) * l1.out_features)


def train_arm(family, use_kd, seed, data, args, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    draws, (xva, yva, tva), (xte, yte, tte) = data
    model = make_student(family, args, draws[0][0].shape[1]).to(dev)
    xtr = draws[0][0]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * ((len(xtr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, t0 = -1.0, -1, None, time.time()
    for ep in range(args.epochs):
        model.train()
        xtr, ytr, ttr = draws[ep % len(draws)]   # a different augmented draw each epoch
        perm = torch.randperm(len(xtr), generator=gen)
        for i in range(0, len(xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb, tb = xtr[idx].to(dev), ytr[idx].to(dev), ttr[idx].to(dev)
            out = model(xb)
            loss = kd_loss(out, tb, yb, args.T, args.alpha) if use_kd else F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        va = balanced_acc(predict(model, xva, dev), yva)
        if va > best:
            best, best_ep = va, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if args.verbose:
            print(f"  {family} kd={use_kd} seed={seed} epoch {ep + 1}: val balanced {va:.4f}", flush=True)
    model.load_state_dict(best_state)
    pred = predict(model, xte, dev)
    r = {"family": family, "kd": use_kd, "seed": seed, "params": n_params(model),
         "best_epoch": best_ep, "val_bal_acc": round(best, 4),
         "test_acc": round(float((pred == yte).float().mean()), 4),
         "test_bal_acc": round(balanced_acc(pred, yte), 4),
         "teacher_agree": round(float((pred == tte.argmax(1)).float().mean()), 4),
         "train_s": round(time.time() - t0, 1)}
    if family == "kan":
        r["kan_hidden_oor_test"] = round(kan_hidden_out_of_range(model, xte, dev), 4)
    return model, r


# ---------- verdict ----------
def summarize(rows, T):
    rows = [r for r in rows if not r.get("smoke")] or rows
    lines, gains, go = [], {}, False
    for fam in ("mlp", "kan"):
        ce = {r["seed"]: r["test_acc"] for r in rows if r["family"] == fam and not r["kd"]}
        kd = {r["seed"]: r["test_acc"] for r in rows if r["family"] == fam and r["kd"]}
        if not ce or not kd:
            continue
        cev, kdv = np.array(list(ce.values())), np.array(list(kd.values()))
        cs = cev.std(ddof=1) if len(cev) > 1 else 0.0
        ks = kdv.std(ddof=1) if len(kdv) > 1 else 0.0
        gain, sd = kdv.mean() - cev.mean(), max(cs, ks)
        gains[fam] = gain
        enough = len(cev) > 1 and len(kdv) > 1
        passed = enough and gain > sd
        go |= passed
        per_seed = {s: kd[s] - ce[s] for s in sorted(ce) if s in kd}
        gains[fam + "_seeds"] = per_seed
        lines.append(f"{fam.upper():3s}  CE {cev.mean()*100:6.2f} +/- {cs*100:.2f}   KD {kdv.mean()*100:6.2f} +/- {ks*100:.2f}   "
                     f"gain {gain*100:+.2f} pts vs seed sd {sd*100:.2f}  -> " +
                     ("passes" if passed else "flat" if enough else "n/a (rule needs 2+ seeds)"))
        lines.append("     per seed gain (KD minus CE, same seed): " +
                     ", ".join(f"s{s} {g*100:+.2f}" for s, g in per_seed.items()))
    if "mlp" in gains and "kan" in gains:
        d = gains["kan"] - gains["mlp"]
        common = sorted(set(gains["kan_seeds"]) & set(gains["mlp_seeds"]))
        ds = [gains["kan_seeds"][s] - gains["mlp_seeds"][s] for s in common]
        consistent = len(ds) > 0 and (all(v > 0 for v in ds) or all(v < 0 for v in ds))
        lines.append(f"KAN gain minus MLP gain: {d*100:+.2f} pts ({'KAN gains more' if d > 0 else 'MLP gains more'})")
        lines.append("     per seed: " + ", ".join(f"s{s} {v*100:+.2f}" for s, v in zip(common, ds)) +
                     ("   (same sign on every seed)" if consistent else "   (sign flips across seeds: word RQ1 as no clear difference)"))
    n_seeds = len({r["seed"] for r in rows})
    if n_seeds < 2:
        lines.append(f"VERDICT: none. Only {n_seeds} seed; the go or no go rule needs the full seed set.")
    elif go:
        lines.append(f"VERDICT (T={T:g}): GO. Use the sign above for the RQ1 wording.")
    elif T != 2:
        lines.append(f"VERDICT (T={T:g}): NO GO. Rerun once with --T 2 --kd_only --ce_from <this dir> --out <new dir>.")
    else:
        lines.append("VERDICT (T=2): NO GO again. Reframe paper one around RQ2 before the January runs.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/kd-kan/data/kws")
    p.add_argument("--out", default=None, help="default runs/pilot, or runs/smoke with --smoke")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--families", nargs="+", default=["mlp", "kan"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--clip", type=float, default=2.0, help="clip standardized inputs to +/- this; 0 disables")
    p.add_argument("--time_blocks", type=int, default=0, help="average the 49 frames into this many blocks; 0 keeps all 49")
    p.add_argument("--mlp_hidden", type=int, default=64)   # 490 > 64 > 64 > 12 = 36,364 params
    p.add_argument("--kan_width", type=int, default=7)     # 490 > 7 > 12 at grid 5 order 3 = 35,140 params
    p.add_argument("--grid", type=int, default=5)
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--kd_only", action="store_true", help="train only the KD arms (CE arms do not depend on T)")
    p.add_argument("--ce_from", default=None, help="run folder whose CE rows are reused with --kd_only")
    p.add_argument("--overwrite", action="store_true", help="replace an existing results.jsonl in --out")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    out = pathlib.Path(a.out or (REPO / ("runs/smoke" if a.smoke else "runs/pilot"))).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "results.jsonl"

    if a.summarize:
        rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        kd_rows = [r for r in rows if r["kd"]]
        print(summarize(rows, (kd_rows or rows)[0]["T"] if rows else a.T)); return

    if log.exists() and log.stat().st_size > 0 and not a.overwrite:
        raise SystemExit(f"{log} already has results. Use a new --out, or --overwrite to replace them.")
    if a.kd_only and not a.ce_from:
        raise SystemExit("--kd_only needs --ce_from <run folder with the CE rows>.")
    log.write_text("")

    if a.smoke:
        a.epochs, a.seeds = 2, [0, 1]
        train = [synthetic(3000, 1), synthetic(3000, 4)]
        evals = [synthetic(n, s) for n, s in [(600, 2), (600, 3)]]
        tnames = ["synthetic_a", "synthetic_b"]
    else:
        tf = train_files(a.data)
        tnames = [f.name for f in tf]
        train = [load_npz(f) for f in tf]
        evals = [load_split(a.data, s) for s in ("val", "test")]
    train = [(time_pool(x, a.time_blocks), y, t) for x, y, t in train]
    evals = [(time_pool(x, a.time_blocks), y, t) for x, y, t in evals]
    print(f"train draws: {', '.join(tnames)}", flush=True)

    # standardize with statistics over all train draws, then clip (decided 7 Dec, same for every arm)
    allx = np.concatenate([x for x, _, _ in train])
    mu, sd = allx.mean(0), allx.std(0) + 1e-6
    del allx
    np.savez(out / "input_norm.npz", mu=mu, sd=sd, clip=np.float32(a.clip))  # saved first: checkpoints are useless without it
    def prep(x):
        z = (x - mu) / sd
        return np.clip(z, -a.clip, a.clip) if a.clip > 0 else z
    tens = lambda x, y, t: tuple(torch.from_numpy(v) for v in (prep(x), y, t))
    data = [[tens(*d) for d in train]] + [tens(*d) for d in evals]
    del train
    tacc = float((data[2][2].argmax(1) == data[2][1]).float().mean())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    common = {"T": a.T, "alpha": a.alpha, "epochs": a.epochs, "lr": a.lr, "clip": a.clip,
              "teacher_test_acc": round(tacc, 4), "smoke": a.smoke, "train_draws": tnames, "git": git_hash(), "cfg": cfg_hash(a)}
    print(f"device {dev}; train {len(data[0][0][0])} x {len(data[0])} draws, val {len(data[1][0])}, test {len(data[2][0])}; "
          f"teacher test acc {tacc:.4f}; git {common['git']}; cfg {common['cfg']}", flush=True)

    rows = []
    if a.kd_only:
        src = pathlib.Path(a.ce_from).expanduser() / "results.jsonl"
        rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
        rows = [dict(r, reused_from=str(src)) for r in rows if not r["kd"] and r["seed"] in a.seeds and r["family"] in a.families]
        with log.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"reused {len(rows)} CE rows from {src}")

    for seed in a.seeds:
        for fam in a.families:
            for use_kd in ((True,) if a.kd_only else (False, True)):
                model, r = train_arm(fam, use_kd, seed, data, a, dev)
                r.update(common)
                rows.append(r)
                with log.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                torch.save(model.state_dict(), out / f"{fam}_{'kd' if use_kd else 'ce'}_s{seed}.pt")
                print(json.dumps(r), flush=True)
    text = summarize(rows, a.T)
    (out / "verdict.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
