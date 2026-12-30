from monai.utils import set_determinism

from data_loaders.BLA_3d import get_dataloaders
from Networks.Interactive_swinunetr import build_model
from utils.config import process_config
from utils.device import device_config
from utils.dirs import create_dirs
from utils.logger import MetricsLogger
from utils.utils import get_args


def main():
    config = process_config(get_args().config)
    if config.model.c_in != 3 or config.model.n_classes != 2:
        raise ValueError("Expected CT and two interaction maps with binary labels.")
    set_determinism(seed=1111)
    device_config(config)
    create_dirs((config.exp.tensorboard_dir, config.exp.last_ckpt_dir, config.exp.best_ckpt_dir))
    from .BLA_3d_trainer import BLATrainer
    loaders = get_dataloaders(config)
    logger = MetricsLogger(config)
    try:
        BLATrainer(build_model(config), loaders, config, logger).train()
    finally:
        logger.summary_writer.close()


if __name__ == "__main__":
    main()
