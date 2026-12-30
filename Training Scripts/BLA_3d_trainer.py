from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss, DiceLoss

from Networks.metrics import dsc, iou
from utils.geodis_toolkits import get_geodismaps


class BLATrainer:
    def __init__(self, model, dataloaders, config, logger):
        self.model = model
        self.dataloaders = dataloaders
        self.config = config
        self.logger = logger
        self.rng = np.random.default_rng(1111)
        options = config.trainer
        losses = {"DiceLoss": DiceLoss, "DiceCELoss": DiceCELoss}
        self.loss_fn = losses[options.loss](to_onehot_y=True, softmax=True)
        optimizers = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
        kwargs = {"lr": options.learning_rate, "weight_decay": options.weight_decay}
        if options.optimizer == "sgd":
            kwargs["momentum"] = options.momentum
        self.optimizer = optimizers[options.optimizer](model.parameters(), **kwargs)
        if options.lr_scheduler != "steplr":
            raise ValueError("Expected steplr.")
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, options.step_size, options.gamma
        )
        self.last = Path(config.exp.last_ckpt_dir) / "last.pt"
        self.best = Path(config.exp.best_ckpt_dir) / "best.pt"
        self.start_epoch = 0
        self.best_loss = float("inf")
        if self.last.exists():
            state = torch.load(self.last, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model_state_dict"])
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
            self.scheduler.load_state_dict(state["lr_scheduler_state_dict"])
            self.start_epoch = state["epoch"]
            self.best_loss = state["best_loss"]

    def save_checkpoint(self, epoch, valid_loss):
        weights = self.model.state_dict()
        if valid_loss < self.best_loss:
            self.best_loss = valid_loss
            torch.save(weights, self.best)
        state = {"epoch": epoch, "model_state_dict": weights, "best_loss": self.best_loss,
                 "optimizer_state_dict": self.optimizer.state_dict(),
                 "lr_scheduler_state_dict": self.scheduler.state_dict()}
        temporary = self.last.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(self.last)

    def run_epoch(self, split):
        training = split == "train"
        self.model.train(training)
        rng = self.rng if training else np.random.default_rng(1111)
        totals = {"loss": 0.0, "iou": 0.0, "dsc": 0.0}
        count = 0
        device = self.config.exp.device
        with torch.set_grad_enabled(training):
            for batch in self.dataloaders[split]:
                image, labels = batch["image"], batch["label"]
                if not torch.allclose(image.affine, labels.affine):
                    raise ValueError("CT and mask geometry differ.")
                spacing = torch.linalg.vector_norm(image.affine[:, :3, :3], dim=1).numpy()
                maps = get_geodismaps(image.numpy(), labels.numpy(), spacing, rng)
                inputs = torch.cat((image.as_tensor(), torch.from_numpy(maps)), dim=1).to(device)
                target = labels.as_tensor().long().to(device)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    logits = self.model(inputs)
                else:
                    logits = sliding_window_inference(inputs, (96, 96, 96), 2, self.model, overlap=0.6)
                loss = self.loss_fn(logits, target)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite segmentation loss.")
                if training:
                    loss.backward()
                    self.optimizer.step()
                pred = logits.argmax(dim=1, keepdim=True)
                pred_hot = torch.cat((1 - pred, pred), dim=1)
                true_hot = torch.cat((1 - target, target), dim=1)
                count += len(target)
                totals["loss"] += loss.item() * len(target)
                for name, metric in (("iou", iou), ("dsc", dsc)):
                    values = metric(pred_hot, true_hot).reshape(-1)
                    empty = (pred_hot[:, 1] + true_hot[:, 1]).flatten(1).sum(1).cpu().numpy() == 0
                    totals[name] += np.where(empty, 1.0, np.nan_to_num(values, nan=0.0)).sum()
        return {key: value / count for key, value in totals.items()}

    def train(self):
        for epoch in range(self.start_epoch + 1, self.config.trainer.num_epochs + 1):
            for split in ("train", "valid"):
                self.logger.update(split, self.run_epoch(split))
            self.scheduler.step()
            self.save_checkpoint(epoch, self.logger.get_value("valid", "loss"))
            self.logger.write_tensorboard(step=epoch)
            for split in ("train", "valid"):
                self.logger.summarize(split, Path(self.config.exp.tensorboard_dir) / f"{split}.log")
            self.logger.reset()
