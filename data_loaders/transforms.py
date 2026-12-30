from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    ResizeWithPadOrCropd,
    ScaleIntensityRanged,
)


def custom_select_fn(x):
    return x > 0


def get_transform(split):
    if split not in ("train", "valid", "post"):
        raise ValueError("Unsupported split.")
    keys = ["image", "label"]
    steps = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0, b_max=1, clip=True),
        CropForegroundd(keys=keys, source_key="label", select_fn=custom_select_fn, margin=10, allow_smaller=True),
        Orientationd(keys=keys, axcodes="RAS"),
    ]
    if split == "train":
        steps.extend([
            RandCropByPosNegLabeld(
                keys=keys, label_key="label", spatial_size=(96, 96, 96), pos=3, neg=1,
                num_samples=4, image_key="image", image_threshold=0, allow_smaller=True,
            ),
            ResizeWithPadOrCropd(keys=keys, spatial_size=(96, 96, 96), mode="constant"),
        ])
    return Compose(steps)
