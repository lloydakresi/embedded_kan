# python bootstrap_kdkan.py kd-kan
import sys, pathlib

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "kd-kan")
F = {}

F["README.md"] = """# kd-kan
RQ1: do KAN students gain more from knowledge distillation than MLP students?
RQ2: are distilled students more robust to post training quantization (8, 6, 4, 3 bits), and does spline smoothness explain it?

Arms: {kan, mlp} x {ce, kd}. Same teacher per task. Same Optuna budget per student family.
Tasks: kws (Speech Commands v2, MLPerf Tiny DS-CNN teacher), soc (LG 18650HG2, LSTM teacher).
Target: STM32F411 (MLP via CMSIS-NN, KAN via LUT kernel).

    python scripts/run_grid.py configs/pilot_kws.yaml
    python scripts/summarize.py runs/runs.jsonl
"""

F[".gitignore"] = "data/\nruns/\n*.pt\n*.npz\n__pycache__/\n"
F["requirements.txt"] = "torch\ntorchaudio\npyyaml\noptuna\nnumpy\n"

F["configs/pilot_kws.yaml"] = """# Pilot for the 31 Dec milestone: one task, one size, four arms, 3 seeds
task: kws
teacher: {name: dscnn_s, ckpt: data/teachers/dscnn_s.pt, soft_targets: data/soft/kws_T4.npz}
students:
  kan: {width: [64, 32], grid: 5, spline_order: 3}
  mlp: {width: [128, 64]}        # tune width so params match the KAN within 5 percent
kd: {T: 4.0, alpha: 0.9}
train: {epochs: 30, lr: 0.001, batch: 256}
seeds: [0, 1, 2]
quant_bits: [8, 6, 4, 3]
"""

F["src/__init__.py"] = ""

F["src/track.py"] = '''import json, time, hashlib, subprocess, pathlib

def _git():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"

def log_run(path, cfg, arm, seed, metrics):
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": _git(),
           "cfg_hash": hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8],
           "task": cfg["task"], "arm": arm, "seed": seed, **metrics}
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\\n")
    return rec
'''

F["src/arms.py"] = '''ARMS = [("kan", "ce"), ("kan", "kd"), ("mlp", "ce"), ("mlp", "kd")]

def expand(cfg):
    for student, loss in ARMS:
        for seed in cfg["seeds"]:
            yield f"{student}_{loss}", student, loss, seed
'''

F["src/train.py"] = '''def train_and_eval(cfg, student, loss, seed):
    """Return a flat dict, e.g. {"acc": 91.2, "params": 20480, "acc_w8": 91.0, "acc_w6": 90.1, "acc_w4": 85.3, "acc_w3": 70.2}.
    KD reads cfg["teacher"]["soft_targets"] so the teacher never runs during student training."""
    raise NotImplementedError
'''

F["scripts/run_grid.py"] = '''import sys, yaml, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.arms import expand
from src.track import log_run
from src.train import train_and_eval

cfg = yaml.safe_load(open(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "runs/runs.jsonl"
for arm, student, loss, seed in expand(cfg):
    print(log_run(out, cfg, arm, seed, train_and_eval(cfg, student, loss, seed)))
'''

F["scripts/summarize.py"] = '''import sys, json, statistics as st
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
g = defaultdict(list)
for r in rows: g[(r["task"], r["arm"])].append(r)
keys = [k for k in rows[0] if k.startswith("acc")] if rows else []

def ms(v): return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"

print("| task | arm | n | " + " | ".join(keys) + " |")
print("|" + "---|" * (3 + len(keys)))
for (task, arm), rs in sorted(g.items()):
    print(f"| {task} | {arm} | {len(rs)} | " + " | ".join(ms([r[k] for r in rs]) for k in keys) + " |")
for task in sorted({t for t, _ in g}):
    for fam in ("kan", "mlp"):
        ce, kd = g.get((task, f"{fam}_ce")), g.get((task, f"{fam}_kd"))
        if ce and kd:
            print(f"{task} {fam} KD gain: {st.mean(r['acc'] for r in kd) - st.mean(r['acc'] for r in ce):+.2f} points")
'''

for rel, body in F.items():
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)
for d in ["data/teachers", "data/soft", "runs", "firmware", "notebooks"]:
    (root / d).mkdir(parents=True, exist_ok=True)
print(f"created {root} with {len(F)} files")
