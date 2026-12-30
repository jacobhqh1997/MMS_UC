import argparse

import numpy as np
import torch

from utils.inputs import index_files, output_dir


def slide_grid(slide, overlap):
    from openslide.deepzoom import DeepZoomGenerator
    tiles = DeepZoomGenerator(slide, tile_size=128, overlap=overlap, limit_bounds=False)
    level = tiles.level_count - 2
    if level < 0:
        raise ValueError("Slide is too small for the requested grid.")
    width, height = tiles.level_tiles[level]
    return tiles, level, (height, width)


def tissue_mask(slide, shape):
    import cv2
    height, width = shape
    thumbnail = slide.get_thumbnail((width, height)).resize((width, height))
    hue = cv2.cvtColor(np.asarray(thumbnail), cv2.COLOR_RGB2HSV)[:, :, 0]
    _, mask = cv2.threshold(hue, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask > 0


def process_slide(slide, model, transform, device, batch_size):
    tiles, level, shape = slide_grid(slide, overlap=128)
    coords = np.argwhere(tissue_mask(slide, shape))
    if not len(coords):
        raise ValueError("No tissue patches detected.")
    result = np.zeros((*shape, 8), dtype=np.float32)
    result[:, :, 1] = 1
    for start in range(0, len(coords), batch_size):
        batch = coords[start:start + batch_size]
        patches = [transform(tiles.get_tile(level, (int(x), int(y)))) for y, x in batch]
        probs = model(torch.stack(patches).to(device)).softmax(dim=1).cpu().numpy()
        result[batch[:, 0], batch[:, 1]] = probs
    return result


def main():
    parser = argparse.ArgumentParser(description="Generate local tissue probability maps.")
    parser.add_argument("--slides", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    import openslide
    from torchvision import models, transforms
    slides = index_files(args.slides, ".svs")
    model = models.resnext50_32x4d(weights=None)
    model.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(model.fc.in_features, 8))
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = weights.get("model_state_dict", weights)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((192, 192)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    destination = output_dir(args.output)
    with torch.inference_mode():
        for key, path in slides.items():
            with openslide.OpenSlide(str(path)) as slide:
                result = process_slide(slide, model, transform, device, args.batch_size)
            np.save(destination / f"{key}.npy", result)
    print(f"Processed {len(slides)} slides.")


if __name__ == "__main__":
    main()
