import json
from pathlib import Path

from dotmap import DotMap


def process_config(json_file):
    with open(json_file, encoding="utf-8") as source:
        config = DotMap(json.load(source), _dynamic=False)
    root = Path(config.exp.exp_dir)
    config.exp.tensorboard_dir = str(root / "logs" / config.exp.name)
    config.exp.last_ckpt_dir = str(root / "last_ckpts" / config.exp.name)
    config.exp.best_ckpt_dir = str(root / "best_ckpts" / config.exp.name)
    return config
