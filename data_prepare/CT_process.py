import argparse

import numpy as np
import SimpleITK as sitk

from utils.inputs import index_files, output_dir, require_matches


def crop_ct(image, mask):
    if not image.IsSameImageGeometryAs(mask):
        raise ValueError("CT and mask geometry differ.")
    labels = sitk.GetArrayFromImage(mask)
    if labels.ndim != 3 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected a binary 3D mask.")
    points = np.argwhere(labels)
    if not len(points):
        raise ValueError("Cannot crop an empty mask.")
    start, stop = points.min(axis=0), points.max(axis=0) + 1
    start[0] = max(0, start[0] - 1)
    stop[0] = min(labels.shape[0], stop[0] + 1)
    region = tuple(slice(a, b) for a, b in zip(start, stop))
    values = sitk.GetArrayFromImage(image)[region]
    cropped = sitk.GetImageFromArray(np.where(labels[region], values, 0))
    cropped.SetSpacing(image.GetSpacing())
    cropped.SetDirection(image.GetDirection())
    cropped.SetOrigin(image.TransformIndexToPhysicalPoint(start[::-1].tolist()))
    return cropped


def main():
    parser = argparse.ArgumentParser(description="Crop CT volumes using binary masks.")
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    images = index_files(args.images, "org.nii.gz")
    masks = index_files(args.masks, "seg.nii.gz")
    require_matches(images, masks)
    require_matches(masks, images)
    destination = output_dir(args.output)
    for key, path in images.items():
        cropped = crop_ct(sitk.ReadImage(str(path)), sitk.ReadImage(str(masks[key])))
        sitk.WriteImage(cropped, str(destination / f"{key}rorg.nii.gz"))
    print(f"Cropped {len(images)} volumes.")


if __name__ == "__main__":
    main()
