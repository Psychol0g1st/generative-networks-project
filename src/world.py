"""Biome grid → CFG tile sampling → stitch (+ feather blend)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .biomes import BIOME_COLORS, BIOME_NAMES, N_CLASSES, one_hot
from .dataset import class_mean_tensor
from .ddpm import DDPM, make_beta_schedule
from .device import get_device
from .perlin import biome_grid_to_rgb, generate_biome_grid
from .tile_synth import make_tile
from .unet_cfg import UNet


@torch.no_grad()
def sample_tiles_cfg(
    model: UNet,
    ddpm: DDPM,
    class_ids: list[int],
    guidance_w: float = 2.5,
    img_size: int = 32,
    device: torch.device | None = None,
    ddim_steps: int | None = None,
) -> torch.Tensor:
    """
    Sample one tile per class_id with classifier-free guidance.
    Returns (N, 3, H, W) in [-1, 1].

    Default: full DDPM reverse with clipped-x0 (see DDPM.reverse_q).
    Keep guidance moderate (≈1.5–3); high w causes neon artifacts.
    """
    device = device or next(model.parameters()).device
    model.eval()
    n = len(class_ids)
    c = torch.stack([torch.from_numpy(one_hot(i)) for i in class_ids]).to(device)
    c_keep = c.clone()
    c_drop = torch.zeros_like(c)
    c_all = torch.cat([c_keep, c_drop], dim=0)
    c_mask = torch.cat([torch.ones_like(c_keep), torch.zeros_like(c_drop)], dim=0)

    # Course VI: start from pure N(0, I)
    x_t = torch.randn(n, 3, img_size, img_size, device=device)
    w = guidance_w

    if ddim_steps is None:
        timesteps = list(range(ddpm.T - 1, -1, -1))
    else:
        # Inclusive linspace of timesteps ending at 0
        timesteps = torch.linspace(ddpm.T - 1, 0, ddim_steps, device=device).long().tolist()

    for i, t_val in enumerate(timesteps):
        t = torch.full((n,), float(t_val), device=device, dtype=torch.float32)
        e = model(torch.cat([x_t, x_t], dim=0), torch.cat([t, t], dim=0), c_all, c_mask)
        e_t = (1 + w) * e[:n] - w * e[n:]

        if ddim_steps is None:
            x_t = ddpm.reverse_q(x_t, t, e_t)
            continue

        ab = ddpm.a_bar[t_val]
        x0 = ((x_t - torch.sqrt(1.0 - ab) * e_t) / torch.sqrt(ab)).clamp(-1, 1)
        if t_val == 0 or i == len(timesteps) - 1:
            x_t = x0
        else:
            ab_next = ddpm.a_bar[timesteps[i + 1]]
            x_t = torch.sqrt(ab_next) * x0 + torch.sqrt(1.0 - ab_next) * e_t

    # Model is trained on residual (= tile - class_mean). Add mean back.
    means = torch.stack([class_mean_tensor(i) for i in class_ids]).to(device)
    return (x_t + means).clamp(-1, 1)


def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    """(3,H,W) [-1,1] → (H,W,3) uint8."""
    x = ((x.detach().cpu().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()
    return (x * 255).astype(np.uint8)


def stitch_tiles(
    tiles: list[np.ndarray],
    grid_h: int,
    grid_w: int,
    blend: int = 4,
) -> np.ndarray:
    """
    Stitch HxW list of (tile,tile,3) uint8 images row-major.
    Optional feather blend on overlaps (blend px).
    """
    assert len(tiles) == grid_h * grid_w
    th, tw, _ = tiles[0].shape
    if blend <= 0:
        canvas = np.zeros((grid_h * th, grid_w * tw, 3), dtype=np.uint8)
        for i in range(grid_h):
            for j in range(grid_w):
                canvas[i * th : (i + 1) * th, j * tw : (j + 1) * tw] = tiles[i * grid_w + j]
        return canvas

    stride_y = th - blend
    stride_x = tw - blend
    out_h = (grid_h - 1) * stride_y + th
    out_w = (grid_w - 1) * stride_x + tw
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight = np.zeros((out_h, out_w, 1), dtype=np.float32)

    yy = np.linspace(0, 1, th, dtype=np.float32)
    xx = np.linspace(0, 1, tw, dtype=np.float32)
    # Tent weight peaking at center
    wy = 1.0 - np.abs(yy - 0.5) * 2.0
    wx = 1.0 - np.abs(xx - 0.5) * 2.0
    w2d = (wy[:, None] * wx[None, :])[..., None]
    w2d = np.maximum(w2d, 1e-3)

    for i in range(grid_h):
        for j in range(grid_w):
            y0, x0 = i * stride_y, j * stride_x
            tile = tiles[i * grid_w + j].astype(np.float32)
            acc[y0 : y0 + th, x0 : x0 + tw] += tile * w2d
            weight[y0 : y0 + th, x0 : x0 + tw] += w2d
    return np.clip(acc / weight, 0, 255).astype(np.uint8)


def placeholder_world(
    grid_h: int = 16,
    grid_w: int = 16,
    tile_size: int = 32,
    seed: int = 0,
    blend: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast world using solid/synth colors (no neural net)."""
    grid = generate_biome_grid(grid_h, grid_w, seed=seed)
    rng = np.random.default_rng(seed + 99)
    tiles = []
    for i in range(grid_h):
        for j in range(grid_w):
            tiles.append(make_tile(int(grid[i, j]), rng, size=tile_size))
    world = stitch_tiles(tiles, grid_h, grid_w, blend=blend)
    preview = biome_grid_to_rgb(grid, cell_px=max(8, tile_size // 2))
    return world, preview


@torch.no_grad()
def generate_world(
    model: UNet,
    ddpm: DDPM,
    grid_h: int = 8,
    grid_w: int = 8,
    tile_size: int = 32,
    seed: int = 0,
    guidance_w: float = 2.5,
    blend: int = 4,
    batch_cells: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Perlin biome grid → CFG samples → stitch."""
    device = next(model.parameters()).device
    grid = generate_biome_grid(grid_h, grid_w, seed=seed)
    flat_ids = grid.reshape(-1).tolist()
    tiles_u8: list[np.ndarray | None] = [None] * len(flat_ids)

    for start in range(0, len(flat_ids), batch_cells):
        batch_ids = flat_ids[start : start + batch_cells]
        samples = sample_tiles_cfg(
            model, ddpm, batch_ids, guidance_w=guidance_w, img_size=tile_size, device=device
        )
        for k in range(samples.shape[0]):
            tiles_u8[start + k] = tensor_to_uint8(samples[k])

    world = stitch_tiles(tiles_u8, grid_h, grid_w, blend=blend)  # type: ignore[arg-type]
    preview = biome_grid_to_rgb(grid, cell_px=max(8, tile_size // 2))
    return world, preview


def load_model_from_checkpoint(
    path: str | Path,
    prefer_cuda: bool = True,
    use_ema: bool = True,
) -> tuple[UNet, DDPM, torch.device]:
    device = get_device(prefer_cuda=prefer_cuda)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    T = int(ckpt.get("T", 200))
    img_size = int(ckpt.get("img_size", 32))
    down_chs = tuple(ckpt.get("down_chs", (64, 64, 128)))
    model = UNet(T=T, img_ch=3, img_size=img_size, down_chs=down_chs, c_embed_dim=6)
    key = "ema" if use_ema and "ema" in ckpt else "model"
    model.load_state_dict(ckpt[key])
    model.to(device).eval()
    ddpm = DDPM(make_beta_schedule(T), device)
    return model, ddpm, device


def save_rgb(path: str | Path, arr: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
