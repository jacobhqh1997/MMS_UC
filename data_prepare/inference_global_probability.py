import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_prepare.UCSparseNet_inference import slide_grid
from utils.inputs import index_files, output_dir, require_matches


def score_slide(slide, local, model, preprocess, text, device):
    tiles, level, shape = slide_grid(slide, overlap=160)
    if local.shape != (*shape, 8) or not np.isfinite(local).all():
        raise ValueError("Local probability map does not match the slide grid.")
    scores = np.zeros_like(local, dtype=np.float32)
    for y, x in np.argwhere(local.argmax(axis=-1) == 0):
        image = tiles.get_tile(level, (int(x), int(y)))
        features = model.encode_image(preprocess(image).unsqueeze(0).to(device))
        logits = features @ text.T * model.logit_scale.exp()
        scores[y, x] = logits.softmax(dim=-1).cpu().numpy()[0]
    return scores


def main():
    parser = argparse.ArgumentParser(description="Generate global probability maps with CONCH.")
    parser.add_argument("--slides", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--prompts", required=True, type=Path, help="Local JSON array of eight prompts")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or len(prompts) != 8 or not all(
        isinstance(p, str) and p.strip() for p in prompts
    ):
        raise ValueError("Expected eight nonempty prompts in channel order.")
    slides = index_files(args.slides, ".svs")
    maps = index_files(args.local, ".npy")
    require_matches(maps, slides)
    import openslide
    from conch.open_clip_custom import (
        create_model_from_pretrained,
        get_tokenizer,
        tokenize,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=args.weights)
    model.to(device).eval()
    destination = output_dir(args.output)
    with torch.inference_mode():
        text = model.encode_text(tokenize(texts=prompts, tokenizer=get_tokenizer()).to(device))
        for key, path in maps.items():
            with openslide.OpenSlide(str(slides[key])) as slide:
                scores = score_slide(slide, np.load(path, allow_pickle=False),
                                     model, preprocess, text, device)
            np.save(destination / f"{key}.npy", scores)
    print(f"Processed {len(maps)} slides.")


if __name__ == "__main__":
    main()
