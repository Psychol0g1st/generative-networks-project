"""Tile dataset for CFG training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .biomes import BIOME_COLORS, BIOME_NAMES, N_CLASSES, id_to_name, one_hot
from .tile_synth import make_tile


def class_mean_tensor(class_id: int) -> torch.Tensor:
    """Biome mean color as (3,1,1) in [-1, 1]."""
    rgb = np.asarray(BIOME_COLORS[id_to_name(class_id)], dtype=np.float32)
    x = torch.from_numpy(rgb / 255.0 * 2.0 - 1.0)
    return x.view(3, 1, 1)


class ProceduralTileDataset(Dataset):
    """
    On-the-fly procedural tiles.

    Returns residual = tile - class_mean so the U-Net learns texture, not hue.
    At sample time we add the class mean back (see world.sample_tiles_cfg).
    """

    def __init__(self, n_per_class: int = 2000, size: int = 32, seed: int = 42):
        self.n_per_class = n_per_class
        self.size = size
        self.seed = seed
        self.length = n_per_class * N_CLASSES

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        class_id = idx % N_CLASSES
        sample_i = idx // N_CLASSES
        rng = np.random.default_rng(self.seed + sample_i * 10007 + class_id * 17)
        tile = make_tile(class_id, rng, size=self.size)  # HWC uint8
        x = torch.from_numpy(tile).permute(2, 0, 1).float() / 255.0
        x = x * 2.0 - 1.0  # [-1, 1]
        mean = class_mean_tensor(class_id)
        resid = (x - mean).clamp(-1, 1)
        c = torch.from_numpy(one_hot(class_id))
        return resid, c, class_id


class FolderTileDataset(Dataset):
    """Load tiles from data/tiles/{class}/*.png (also residualized)."""

    def __init__(self, root: str | Path, size: int = 32):
        self.root = Path(root)
        self.size = size
        self.items: list[tuple[Path, int]] = []
        for class_id, name in enumerate(BIOME_NAMES):
            class_dir = self.root / name
            if not class_dir.exists():
                continue
            for p in sorted(class_dir.glob("*.png")):
                self.items.append((p, class_id))
        if not self.items:
            raise FileNotFoundError(f"No tiles found under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, class_id = self.items[idx]
        img = Image.open(path).convert("RGB").resize((self.size, self.size), Image.NEAREST)
        arr = np.asarray(img, dtype=np.float32)
        x = torch.from_numpy(arr).permute(2, 0, 1) / 255.0
        x = x * 2.0 - 1.0
        mean = class_mean_tensor(class_id)
        resid = (x - mean).clamp(-1, 1)
        c = torch.from_numpy(one_hot(class_id))
        return resid, c, class_id


def make_dataloader(
    n_per_class: int = 512,
    batch_size: int = 64,
    size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    ds = ProceduralTileDataset(n_per_class=n_per_class, size=size, seed=seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
