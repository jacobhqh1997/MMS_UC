"""Training and feature extraction for the three survival models."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from Networks.loss import NegativeLogLikelihoodSurvivalLoss
from utils.inputs import index_files, output_dir, read_cases, require_matches
from utils.survival import assign_intervals, outcomes, training_cutpoints


def build_encoder(kind):
    if kind == "radio":
        from Networks.CTContextNet import SEResNext50FeatureExtractor
        return SEResNext50FeatureExtractor(spatial_dims=3, in_channels=1, num_classes=1)
    if kind == "macro":
        from Networks.Macro_networks import resnext50_32x4d
        return resnext50_32x4d()
    from Networks.IM_NCTNet import IM_NCTNet
    return IM_NCTNet([2048, 2048, 768], model_size="big", fusion="gated_concat")


def image_input(path, kind):
    if kind == "macro":
        import cv2
        array = np.load(path, allow_pickle=False)
        if array.ndim != 3 or array.shape[-1] != 16 or not np.isfinite(array).all():
            raise ValueError("Expected a finite H × W × 16 heatmap.")
        resized = cv2.resize(array.astype(np.float32), (336, 336))
        return torch.from_numpy(resized).permute(2, 0, 1).contiguous()
    from monai.transforms import LoadImage, ResizeWithPadOrCrop
    image = LoadImage(image_only=True, ensure_channel_first=True)(str(path))
    if image.ndim != 4 or image.shape[0] != 1 or not torch.isfinite(image).all():
        raise ValueError("Expected a finite, single-channel 3D CT volume.")
    return ResizeWithPadOrCrop((96, 96, 12))(image.float().clamp(0, 250)).as_tensor()


def feature(path, width):
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(tensor, dict):
        tensor = tensor["features"]
    if not isinstance(tensor, torch.Tensor) or tensor.ndim not in (1, 2):
        raise ValueError("Expected a feature vector or a matrix of feature vectors.")
    if tensor.shape[-1] != width or not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError(f"Expected finite features of width {width}.")
    return tensor.float().reshape(-1, width)


def case_files(frame, root, kind):
    if kind == "fusion":
        sources = [("micro", "id", "_features.pt"), ("macro", "id", ".pt"),
                   ("radio", "P", ".pt"), ("text", "id", ".pt")]
    elif kind == "radio":
        sources = [("radio", "P", "rorg.nii.gz")]
    else:
        sources = [("macro", "id", ".npy")]
    paths = []
    for directory, key, suffix in sources:
        indexed = index_files(root / directory, suffix)
        require_matches(frame[key], indexed)
        paths.append([indexed[item] for item in frame[key]])
    return list(zip(*paths))


class SurvivalDataset(Dataset):
    def __init__(self, frame, root, kind, cuts):
        self.kind = kind
        self.files = case_files(frame, root, kind)
        times, events = outcomes(frame)
        self.labels = assign_intervals(times, cuts)
        self.censored = 1 - events

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        files = self.files[index]
        if self.kind == "fusion":
            inputs = tuple(feature(p, w) for p, w in zip(files, (1024, 2048, 2048, 768)))
        else:
            inputs = (image_input(files[0], self.kind),)
        return inputs, self.labels[index], self.censored[index]


def run_epoch(model, loader, device, kind, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = NegativeLogLikelihoodSurvivalLoss()
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, labels, censored in loader:
            inputs = [x.to(device) for x in inputs]
            if training:
                optimizer.zero_grad(set_to_none=True)
            result = model(*inputs)
            hazards, survival = result[:2] if kind == "fusion" else result[1:3]
            loss = criterion(hazards, survival, labels.to(device), censored.to(device))
            if kind == "fusion":
                loss = loss + 3e-4 * sum(p.abs().sum() for p in model.classifier.parameters())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite survival loss.")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
    return total / len(loader.dataset)


class TrainingBatches(BatchSampler):
    """Keep the final case in the preceding batch when batch normalization is active."""
    def __iter__(self):
        previous = None
        for batch in super().__iter__():
            if len(batch) == 1 and previous is not None:
                previous.extend(batch)
            else:
                if previous is not None:
                    yield previous
                previous = batch
        if previous is not None:
            yield previous

    def __len__(self):
        return super().__len__() - int(len(self.sampler) % self.batch_size == 1)


def train(kind):
    parser = argparse.ArgumentParser(description=f"Train the {kind} survival model.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--valid", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=50 if kind == "fusion" else 100)
    parser.add_argument("--batch-size", type=int, default=1 if kind == "fusion" else 4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    required = ["id", "OS_time", "OS_status"]
    if kind in ("radio", "fusion"):
        required.append("P")
    train_frame = read_cases(args.train, required)
    valid_frame = read_cases(args.valid, required)
    for key in ("id", "P"):
        if key in required and set(train_frame[key].str.lower()) & set(valid_frame[key].str.lower()):
            raise ValueError("Training and validation identifiers overlap.")
    cuts = training_cutpoints(*outcomes(train_frame))
    train_data = SurvivalDataset(train_frame, args.inputs, kind, cuts)
    valid_data = SurvivalDataset(valid_frame, args.inputs, kind, cuts)
    batch_size = args.batch_size
    if kind == "fusion" and batch_size != 1:
        parser.error("Use batch size 1 for variable-length slide features.")
    if kind != "fusion" and (batch_size < 2 or len(train_data) < 2):
        parser.error("Batch normalization requires at least two training examples.")
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_encoder(kind).to(device)
    lr = 5e-6 if kind == "fusion" else 5e-3
    decay = 4e-6 if kind == "radio" else 4e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, threshold=0.01, patience=5
    )
    if kind == "fusion":
        train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
    else:
        batches = TrainingBatches(RandomSampler(train_data), batch_size, drop_last=False)
        train_loader = DataLoader(train_data, batch_sampler=batches)
    valid_loader = DataLoader(valid_data, batch_size=batch_size)
    destination = output_dir(args.output)
    if (destination / "last.pt").exists():
        raise FileExistsError("Use a new checkpoint directory.")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, kind, optimizer)
        valid_loss = run_epoch(model, valid_loader, device, kind)
        scheduler.step(train_loss)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, validation loss {valid_loss:.4f}")
        checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(),
                      "cutpoints": cuts.tolist(), "model": kind}
        temporary = destination / "last.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(destination / "last.pt")


def extract(kind):
    parser = argparse.ArgumentParser(description=f"Extract {kind} features.")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = index_files(args.inputs, "rorg.nii.gz" if kind == "radio" else ".npy")
    model = build_encoder(kind)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    destination = output_dir(args.output)
    with torch.inference_mode():
        for key, path in files.items():
            tensor = image_input(path, kind).unsqueeze(0).to(device)
            features, _, _, _ = model(tensor)
            torch.save(features.cpu(), destination / f"{key}.pt")
    print(f"Extracted {len(files)} feature vectors.")
