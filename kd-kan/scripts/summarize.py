import sys, json, statistics as st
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
