def train_and_eval(cfg, student, loss, seed):
    """Return a flat dict, e.g. {"acc": 91.2, "params": 20480, "acc_w8": 91.0, "acc_w6": 90.1, "acc_w4": 85.3, "acc_w3": 70.2}.
    KD reads cfg["teacher"]["soft_targets"] so the teacher never runs during student training."""
    raise NotImplementedError
