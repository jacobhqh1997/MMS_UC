import torch


def device_config(config):
    ids = config.exp.gpu_ids
    if not ids or not torch.cuda.is_available():
        config.exp.device = torch.device("cpu")
        config.exp.multi_gpu = False
        return
    if len(set(ids)) != len(ids) or any(i < 0 or i >= torch.cuda.device_count() for i in ids):
        raise ValueError("Invalid GPU selection.")
    config.exp.device = torch.device(f"cuda:{ids[0]}")
    config.exp.multi_gpu = len(ids) > 1
