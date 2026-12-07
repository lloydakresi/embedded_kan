import sys, yaml, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.arms import expand
from src.track import log_run
from src.train import train_and_eval

cfg = yaml.safe_load(open(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "runs/runs.jsonl"
for arm, student, loss, seed in expand(cfg):
    print(log_run(out, cfg, arm, seed, train_and_eval(cfg, student, loss, seed)))
