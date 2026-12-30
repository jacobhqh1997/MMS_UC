from pathlib import Path

from monai.data import CacheDataset, DataLoader

from data_loaders.transforms import get_transform
from utils.inputs import index_files, read_cases, require_matches


def get_dataloaders(config):
    root = Path(config.data.data_dir)
    images = index_files(root / "All" / "imagesTr", "org.nii.gz")
    labels = index_files(root / "All" / "labelsTr", "seg.nii.gz")
    splits = {name: read_cases(root / f"{name}.csv").id.tolist() for name in ("train", "valid")}
    if {key.lower() for key in splits["train"]} & {key.lower() for key in splits["valid"]}:
        raise ValueError("Training and validation identifiers overlap.")
    loaders = {}
    for split, ids in splits.items():
        require_matches(ids, images)
        require_matches(ids, labels)
        records = [{"image": str(images[key]), "label": str(labels[key])} for key in ids]
        dataset = CacheDataset(data=records, transform=get_transform(split), cache_num=10)
        loaders[split] = DataLoader(dataset, batch_size=config.data.batch_size if split == "train" else 1,
                                    shuffle=split == "train", num_workers=config.data.num_workers)
    return loaders
