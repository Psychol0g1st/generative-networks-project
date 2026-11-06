"""Biome class definitions for fantasy overworld tiles."""

from __future__ import annotations

import numpy as np

BIOME_NAMES: tuple[str, ...] = (
    "water",
    "grass",
    "forest",
    "mountain",
    "sand",
    "snow",
)

N_CLASSES: int = len(BIOME_NAMES)

# Preview / placeholder RGB (0–255)
# Strongly separable hues (important for CFG toy demos)
BIOME_COLORS: dict[str, tuple[int, int, int]] = {
    "water": (30, 90, 200),
    "grass": (60, 170, 50),
    "forest": (15, 80, 30),
    "mountain": (130, 125, 120),
    "sand": (230, 195, 100),
    "snow": (245, 248, 252),
}


def name_to_id(name: str) -> int:
    return BIOME_NAMES.index(name)


def id_to_name(class_id: int) -> str:
    return BIOME_NAMES[class_id]


def one_hot(class_id: int, n_classes: int = N_CLASSES) -> np.ndarray:
    v = np.zeros(n_classes, dtype=np.float32)
    v[class_id] = 1.0
    return v


def color_array(class_id: int) -> np.ndarray:
    """Return (3,) uint8 RGB for a biome id."""
    return np.asarray(BIOME_COLORS[id_to_name(class_id)], dtype=np.uint8)
