from monai.networks.nets import SwinUNETR
from torch import nn


def build_model(config):
    model = SwinUNETR(
        img_size=(96, 96, 96),
        in_channels=config.model.c_in,
        out_channels=config.model.n_classes,
        feature_size=48,
    ).to(config.exp.device)
    if config.exp.multi_gpu:
        model = nn.DataParallel(model, device_ids=config.exp.gpu_ids)
    return model
