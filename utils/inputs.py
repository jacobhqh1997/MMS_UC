"""Shared file conventions for de-identified study inputs."""
import re
from pathlib import Path

import pandas as pd


def read_cases(path, required=("id",)):
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError(f"Expected a nonempty CSV with columns {', '.join(required)}.")
    for key in ("id", "P"):
        if key not in required:
            continue
        if not frame[key].str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*").all():
            raise ValueError(f"Invalid or missing {key} identifier.")
        if frame[key].str.lower().duplicated().any():
            raise ValueError(f"Duplicate {key} identifiers.")
    return frame


def index_files(directory, suffix):
    files = {}
    for path in sorted(Path(directory).glob(f"*{suffix}")):
        name = path.name.removesuffix(suffix)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Invalid input filename.")
        if name in files:
            raise ValueError("Duplicate input identifier.")
        files[name] = path
    if not files:
        raise ValueError(f"No inputs ending in {suffix}.")
    return files


def require_matches(ids, files):
    missing = set(ids) - files.keys()
    if missing:
        raise ValueError(f"{len(missing)} required inputs are missing.")


def output_dir(path):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
