"""Gate 1 model: EfficientNet-B0, NetraSetu's ordinal-weighted CE, balanced source sampling.

Loss and weights follow NetraSetu's train_classifier_kaggle_v2.ipynb
(OrdinalWeightedCEv2: inverse-frequency class weights with grade 4 boosted above
grade 3, per-sample factor 1 + d^2 when under-graded, 1 + 0.5 d^2 when over-graded).
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FundusSet(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: Path, size: int, train: bool):
        self.paths = [image_root / p for p in df[f"path_{size}"]]
        self.y = df["grade"].astype(int).to_numpy()
        aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180),
               T.ColorJitter(0.2, 0.2, 0.1, 0.0)] if train else []
        self.tf = T.Compose(aug + [T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.y[i]


def class_weights(y: np.ndarray, grade4_boost: float) -> torch.Tensor:
    counts = np.bincount(y, minlength=5).astype(float)
    w = counts.sum() / (5 * np.maximum(counts, 1))
    w[4] = max(w[4], w[3] * grade4_boost)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class OrdinalWeightedCE(nn.Module):
    def __init__(self, cw: torch.Tensor):
        super().__init__()
        self.register_buffer("cw", cw)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.cw, reduction="none")
        diff = (target - logits.detach().argmax(1)).float()
        factor = 1.0 + torch.where(diff > 0, diff.pow(2), 0.5 * diff.pow(2))
        return (ce * factor).mean()


def build_model(name: str, drop_rate: float, pretrained: bool = True) -> nn.Module:
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=5, drop_rate=drop_rate)


def balanced_sampler(df: pd.DataFrame, n_samples: int, seed: int) -> WeightedRandomSampler:
    """Each source dataset gets equal total probability mass."""
    w = 1.0 / df.groupby("domain")["domain"].transform("size").to_numpy()
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), n_samples, replacement=True, generator=g)


@torch.no_grad()
def predict_logits(model: nn.Module, df: pd.DataFrame, image_root: Path, size: int, batch: int,
                   workers: int, device: str) -> np.ndarray:
    model.eval()
    dl = DataLoader(FundusSet(df, image_root, size, train=False), batch_size=batch, shuffle=False,
                    num_workers=workers, pin_memory=device == "cuda")
    out = []
    for x, _ in dl:
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 5), dtype=np.float32)


def train_fold(train_df: pd.DataFrame, image_root: Path, ckpt_path: Path, tc: dict, seed: int,
               device: str, log=print) -> nn.Module:
    """Fixed-length training (no early stopping, so no data beyond `train` is touched).
    Resumes from ckpt_path's `.partial` file after a disconnect."""
    seed_all(seed)
    size = int(tc["img_size"])
    model = build_model(tc["model"], float(tc["drop_rate"]), bool(tc.get("pretrained", True))).to(device)
    crit = OrdinalWeightedCE(class_weights(train_df["grade"].to_numpy(), float(tc["grade4_boost"]))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    epochs = int(tc["epochs"])
    n_per_epoch = int(tc["samples_per_epoch"])
    steps = epochs * math.ceil(n_per_epoch / int(tc["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(tc["lr"]), total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    start = 0
    partial = ckpt_path.with_suffix(".partial.pt")
    if partial.exists():
        st = torch.load(partial, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start = st["epoch"] + 1
        log(f"resumed at epoch {start}")
    ds = FundusSet(train_df, image_root, size, train=True)
    for ep in range(start, epochs):
        dl = DataLoader(ds, batch_size=int(tc["batch_size"]), sampler=balanced_sampler(train_df, n_per_epoch, seed + ep),
                        num_workers=int(tc["workers"]), pin_memory=device == "cuda", drop_last=False,
                        persistent_workers=False)
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        log(f"epoch {ep + 1}/{epochs} loss {tot / max(n, 1):.4f}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep}, partial)
    torch.save(model.state_dict(), ckpt_path)
    partial.unlink(missing_ok=True)
    return model
