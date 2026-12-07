# kd-kan
RQ1: do KAN students gain more from knowledge distillation than MLP students?
RQ2: are distilled students more robust to post training quantization (8, 6, 4, 3 bits), and does spline smoothness explain it?

Arms: {kan, mlp} x {ce, kd}. Same teacher per task.
Tasks: kws (Speech Commands v2, MLPerf Tiny DS-CNN teacher), soc (LG 18650HG2, LSTM teacher).
Target: STM32F411 (MLP via CMSIS-NN, KAN via LUT kernel).

## Pilot (KWS, spec of 30 Nov 2026)

Data: the KWS export in `~/kd-kan/data/kws` (train_0.npz, val.npz, test.npz, meta.json).

    pip install -r requirements.txt
    python scripts/pilot_kws.py --smoke          # synthetic data, about 10 s, writes runs/smoke
    python scripts/pilot_kws.py                  # 12 runs, writes runs/pilot
    python scripts/pilot_kws.py --summarize --out runs/pilot

If the verdict is NO GO:

    python scripts/pilot_kws.py --T 2 --kd_only --ce_from runs/pilot --out runs/pilot_T2

Decided 7 Dec 2026, before results: standardized inputs clipped to +/- 2.0 for every arm;
best epoch chosen on balanced val accuracy. See the docstring of scripts/pilot_kws.py.

The earlier scaffolding (run_grid, arms, train stub, pilot_kws.yaml) is in old/ and is not used.
