"""Biome map generation via layered value-noise (Perlin-like)."""

from __future__ import annotations

import numpy as np

from .biomes import BIOME_COLORS, BIOME_NAMES, N_CLASSES
from .tile_synth import value_noise_fast


def generate_biome_grid(
    height: int = 16,
    width: int = 16,
    seed: int = 0,
    scale: float = 4.0,
) -> np.ndarray:
    """
    Return int grid (H, W) with biome class ids.

    Uses height + moisture style thresholds (Whittaker-ish, simplified).
    """
    rng = np.random.default_rng(seed)
    # Generate at higher res then downsample for smoother biomes
    hh, ww = height * 4, width * 4
    elev = value_noise_fast(hh, ww, rng, scale=scale)
    moist = value_noise_fast(hh, ww, rng, scale=scale * 1.3)
    # Mild second octave
    elev = 0.7 * elev + 0.3 * value_noise_fast(hh, ww, rng, scale=scale * 0.5)
    moist = 0.7 * moist + 0.3 * value_noise_fast(hh, ww, rng, scale=scale * 0.6)

    biomes = np.zeros((hh, ww), dtype=np.int64)
    # water: low elevation
    water = elev < 0.35
    snow = elev > 0.78
    mountain = (elev > 0.65) & ~snow
    sand = (elev < 0.45) & (moist < 0.35) & ~water
    forest = (moist > 0.55) & (elev >= 0.35) & (elev <= 0.65)
    grass = ~(water | snow | mountain | sand | forest)

    biomes[water] = BIOME_NAMES.index("water")
    biomes[grass] = BIOME_NAMES.index("grass")
    biomes[forest] = BIOME_NAMES.index("forest")
    biomes[mountain] = BIOME_NAMES.index("mountain")
    biomes[sand] = BIOME_NAMES.index("sand")
    biomes[snow] = BIOME_NAMES.index("snow")

    # Block-average / mode downsample to grid
    out = np.zeros((height, width), dtype=np.int64)
    bh, bw = hh // height, ww // width
    for i in range(height):
        for j in range(width):
            block = biomes[i * bh : (i + 1) * bh, j * bw : (j + 1) * bw]
            counts = np.bincount(block.ravel(), minlength=N_CLASSES)
            out[i, j] = int(np.argmax(counts))
    return out


def biome_grid_to_rgb(grid: np.ndarray, cell_px: int = 16) -> np.ndarray:
    """Colorize a biome id grid for preview (no diffusion)."""
    h, w = grid.shape
    rgb = np.zeros((h * cell_px, w * cell_px, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            color = BIOME_COLORS[BIOME_NAMES[int(grid[i, j])]]
            rgb[i * cell_px : (i + 1) * cell_px, j * cell_px : (j + 1) * cell_px] = color
    return rgb
