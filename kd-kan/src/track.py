import json, time, hashlib, subprocess, pathlib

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
        f.write(json.dumps(rec) + "\n")
    return rec
