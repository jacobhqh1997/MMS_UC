"""Simulated interactions from binary masks for segmentation experiments."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def randompoint(mask, rng):
    import cv2
    result = np.zeros_like(mask, dtype=np.uint8)
    for axis in range(3):
        counts = mask.sum(axis=tuple(i for i in range(3) if i != axis))
        if not counts.any():
            continue
        plane = int(counts.argmax())
        section = np.take(mask, plane, axis=axis).astype(np.uint8)
        count, regions, stats, _ = cv2.connectedComponentsWithStats(section)
        for label in range(1, count):
            size = stats[label, cv2.CC_STAT_AREA]
            if size < 30:
                continue
            points = np.argwhere(regions == label)
            chosen = rng.choice(size, size=int(np.ceil(size / 100)), replace=False)
            coordinates = list(points[chosen].T)
            coordinates.insert(axis, plane)
            result[tuple(coordinates)] = 1
    return result


def geodismap(seeds, image, spacing):
    if not seeds.any():
        return np.zeros_like(image, dtype=np.float32)
    import GeodisTK
    distance = GeodisTK.geodesic3d_raster_scan(
        np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32),
        np.ascontiguousarray(seeds.transpose(2, 0, 1), dtype=np.uint8),
        [float(spacing[i]) for i in (2, 0, 1)], 1, 2
    )
    scores = np.exp(-np.square(distance)).transpose(1, 2, 0)
    positive = scores[scores > 0]
    if positive.size > 1 and positive.std() > 0:
        scores = (scores - positive.mean()) / positive.std()
    return scores


def get_geodismaps(inputs, labels, spacings, rng):
    if inputs.shape != labels.shape or inputs.ndim != 5 or inputs.shape[1] != 1:
        raise ValueError("Expected paired images and masks with shape B × 1 × W × H × D.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected binary masks.")
    maps = np.empty((len(inputs), 2, *inputs.shape[2:]), dtype=np.float32)
    kernel = np.ones((5, 5, 5), dtype=bool)
    for i, (image, label) in enumerate(zip(inputs, labels)):
        mask = label[0].astype(bool)
        foreground = mask & ~binary_erosion(mask, structure=kernel)
        background = binary_dilation(mask, structure=kernel) & ~mask
        for channel, region in enumerate((foreground, background)):
            seeds = randompoint(region, rng)
            maps[i, channel] = geodismap(seeds, image[0], spacings[i])
    return maps
