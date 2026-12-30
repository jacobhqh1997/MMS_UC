import argparse
import re
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from utils.inputs import output_dir


def extract_slide(model, transform, paths, device, batch_size):
    features, coords = [], []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start:start + batch_size]:
            match = re.fullmatch(r"patch_x(\d+)_y(\d+).*\.png", path.name)
            if not match:
                raise ValueError("Expected patch_x<X>_y<Y>.png.")
            coords.append(tuple(map(int, match.groups())))
            with Image.open(path) as image:
                batch.append(transform(image.convert("RGB")))
        features.append(model(torch.stack(batch).to(device)).cpu())
    if not features or len(set(coords)) != len(coords):
        raise ValueError("Missing patches or repeated patch coordinates.")
    return {"features": torch.cat(features), "coords": coords}


def main():
    parser = argparse.ArgumentParser(description="Extract UNI features from prepared patches.")
    parser.add_argument("--patches", required=True, type=Path)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    slides = sorted(p for p in args.patches.iterdir() if p.is_dir())
    if not slides:
        raise ValueError("Expected one patch directory per slide.")
    import timm
    model = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16,
                              init_values=1e-5, num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    destination = output_dir(args.output)
    with torch.inference_mode():
        for slide in slides:
            result = extract_slide(model, transform, sorted(slide.glob("*.png")), device, args.batch_size)
            torch.save(result, destination / f"{slide.name}_features.pt")
    print(f"Encoded {len(slides)} slides.")


if __name__ == "__main__":
    main()
