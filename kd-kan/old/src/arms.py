ARMS = [("kan", "ce"), ("kan", "kd"), ("mlp", "ce"), ("mlp", "kd")]

def expand(cfg):
    for student, loss in ARMS:
        for seed in cfg["seeds"]:
            yield f"{student}_{loss}", student, loss, seed
