"""Procedural 32x32 biome tile synthesis — simple, high-contrast classes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .biomes import BIOME_COLORS, BIOME_NAMES, N_CLASSES, id_to_name


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def value_noise_fast(h: int, w: int, rng: np.random.Generator, scale: float = 8.0) -> np.ndarray:
    """Vectorized smooth noise in [0, 1]."""
    gh = max(2, int(np.ceil(h / scale)) + 1)
    gw = max(2, int(np.ceil(w / scale)) + 1)
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.linspace(0, gh - 1, h, dtype=np.float32)[:, None]
    xs = np.linspace(0, gw - 1, w, dtype=np.float32)[None, :]
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = _fade(ys - y0)
    wx = _fade(xs - x0)
    n00 = grid[y0, x0]
    n10 = grid[y0, x1]
    n01 = grid[y1, x0]
    n11 = grid[y1, x1]
    nx0 = n00 * (1 - wx) + n10 * wx
    nx1 = n01 * (1 - wx) + n11 * wx
    return (nx0 * (1 - wy) + nx1 * wy).astype(np.float32)


def make_tile(class_id: int, rng: np.random.Generator, size: int = 32) -> np.ndarray:
    """
    Return uint8 RGB (H, W, 3).

    Keep tiles *simple*: flat biome color + mild luminance noise.
    Hard texture made the DDPM collapse into neon/magenta artifacts.
    """
    name = id_to_name(class_id)
    base = np.asarray(BIOME_COLORS[name], dtype=np.float32)
    n = value_noise_fast(size, size, rng, scale=5.0)
    # luminance wobble only (±12%), no per-channel chaos
    lum = 0.88 + 0.24 * n  # ~0.88–1.12
    img = base[None, None, :] * lum[..., None]

    # Tiny class-specific accents (still low amplitude)
    if name == "water":
        foam = (n > 0.85).astype(np.float32) * 0.2
        img = img * (1 - foam[..., None]) + np.array([210, 230, 245], dtype=np.float32) * foam[..., None]
    elif name == "grass":
        speck = (rng.random((size, size)) > 0.94).astype(np.float32)
        img = img + speck[..., None] * np.array([25, 35, 10], dtype=np.float32)
    elif name == "forest":
        # darker blobs — still green, never purple
        blob = (n < 0.35).astype(np.float32) * 0.25
        img = img * (1 - blob[..., None]) + np.array([12, 55, 22], dtype=np.float32) * blob[..., None]
    elif name == "mountain":
        ridge = (np.abs(n - 0.5) < 0.06).astype(np.float32) * 30
        img = img + ridge[..., None]
    elif name == "sand":
        img = img + (n[..., None] - 0.5) * 12
    elif name == "snow":
        fleck = (n < 0.1).astype(np.float32) * 0.15
        img = img * (1 - fleck[..., None]) + np.array([200, 205, 210], dtype=np.float32) * fleck[..., None]

    return np.clip(img, 0, 255).astype(np.uint8)


def build_dataset(
    out_dir: str | Path,
    n_per_class: int = 2000,
    size: int = 32,
    seed: int = 42,
) -> Path:
    """Write PNG tiles under out_dir/{class_name}/#####.png."""
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    for class_id, name in enumerate(BIOME_NAMES):
        class_dir = out / name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            tile = make_tile(class_id, rng, size=size)
            Image.fromarray(tile).save(class_dir / f"{i:05d}.png")
    return out


def preview_grid(n_per_class: int = 8, size: int = 32, seed: int = 0) -> np.ndarray:
    """Return a big RGB grid: rows=classes, cols=samples."""
    rng = np.random.default_rng(seed)
    rows = []
    for class_id in range(N_CLASSES):
        tiles = [make_tile(class_id, rng, size=size) for _ in range(n_per_class)]
        rows.append(np.concatenate(tiles, axis=1))
    return np.concatenate(rows, axis=0)
