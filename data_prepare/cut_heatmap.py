import argparse

import numpy as np

from utils.inputs import index_files, output_dir, require_matches


def combine_maps(local, global_map):
    if local.ndim != 3 or local.shape[-1] != 8 or local.shape != global_map.shape:
        raise ValueError("Expected two aligned H × W × 8 maps.")
    if not all(np.isfinite(m).all() for m in (local, global_map)):
        raise ValueError("Nonfinite heatmap values.")
    height, width, _ = local.shape
    size = max(height, width) + 8
    top = (size - height) // 2
    left = (size - width) // 2
    result = np.zeros((size, size, 16), dtype=np.float32)
    result[top:top + height, left:left + width] = np.concatenate((local, global_map), axis=2)
    return result


def main():
    parser = argparse.ArgumentParser(description="Combine and pad local and global heatmaps.")
    parser.add_argument("--local", required=True)
    parser.add_argument("--global-map", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    local = index_files(args.local, ".npy")
    global_maps = index_files(args.global_map, ".npy")
    require_matches(local, global_maps)
    require_matches(global_maps, local)
    destination = output_dir(args.output)
    for key, path in local.items():
        result = combine_maps(np.load(path, allow_pickle=False),
                              np.load(global_maps[key], allow_pickle=False))
        np.save(destination / f"{key}.npy", result)
    print(f"Combined {len(local)} slide maps.")


if __name__ == "__main__":
    main()
