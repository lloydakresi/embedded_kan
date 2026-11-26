# kd-kan
RQ1: do KAN students gain more from knowledge distillation than MLP students?
RQ2: are distilled students more robust to post training quantization (8, 6, 4, 3 bits), and does spline smoothness explain it?

Arms: {kan, mlp} x {ce, kd}. Same teacher per task. Same Optuna budget per student family.
Tasks: kws (Speech Commands v2, MLPerf Tiny DS-CNN teacher), soc (LG 18650HG2, LSTM teacher).
Target: STM32F411 (MLP via CMSIS-NN, KAN via LUT kernel).

    python scripts/run_grid.py configs/pilot_kws.yaml
    python scripts/summarize.py runs/runs.jsonl
