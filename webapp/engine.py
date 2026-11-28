"""
Önálló inferencia-, blueprint- és hidrológia-motor a világgenerátor webes felületéhez.
Képes a mentett U-Net checkpointok (1 vagy 7 csatornás, 12 vagy 36 osztályos,
32×32 vagy 64×64 ablakos) automatikus felismerésére és betöltésére, procedurális
vagy kézzel rajzolt blueprintből való világ-szintézisre, valamint teljes exportálásra.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import threading
import time
from collections import deque
import heapq
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


# Alapértelmezett globális skála (egyezik a tanítással)
T = 400
N_REL, N_LAT, N_ELV = 4, 3, 3
ELV_EDGES = [500.0, 1500.0]
S0, DMAX = 100.0, 2000.0
A_NORM = math.asinh(DMAX / S0)

BIO_NAMES = ["erdő", "cserje/gyep", "szántó/épített", "kopár", "hó/jég", "víz/vizes élőhely"]
K = len(BIO_NAMES)
BIO_COLORS = np.array(
    [(45, 106, 47), (169, 184, 106), (217, 196, 106),
     (181, 154, 120), (242, 246, 250), (59, 120, 196)],
    dtype=np.float32,
) / 255.0

# A full tanítás 36 osztályának alapértelmezett mintaszáma (run_summary.json alapján),
# hogy az adathalmaz letöltése nélkül is működjön a ritka-osztály helyettesítés.
DEFAULT_CNT_36 = np.array([
    1349, 155, 9, 2457, 354, 4, 3622, 205, 12,
    1512, 755, 27, 1747, 633, 100, 3524, 551, 26,
    1151, 1190, 46, 1467, 921, 512, 3609, 1409, 32,
    510, 746, 421, 645, 1462, 1421, 1181, 2795, 499,
], dtype=np.int64)

WORLD_PRESETS: dict[str, dict[str, Any]] = {
    "got_continent": dict(
        title="Trónok harca stílusú főkontinens",
        description="Fagyos északi hegység, középső folyóvidék és szárazabb déli félsziget.",
        grid=(48, 64),
        seed=42,
        w_rel=0.75,
        w_bio=1.0,
        river_thresh_km2=85.0,
        lake_min_depth_m=24.0,
        north_ridge_m=1200.0,
        south_ridge_m=550.0,
        north_snow_boost_m=1050.0,
        south_arid=0.55,
        lat_bands=(-0.22, 0.32),
    ),
    "twin_continents": dict(
        title="Ikrek kontinens",
        description="Nyugati és keleti földrész, közöttük tengerrel és szigetlánccal.",
        grid=(40, 64),
        seed=108,
        w_rel=0.75,
        w_bio=1.0,
        river_thresh_km2=75.0,
        lake_min_depth_m=24.0,
        north_ridge_m=600.0,
        south_ridge_m=0.0,
        north_snow_boost_m=800.0,
        south_arid=0.25,
        lat_bands=(-0.28, 0.34),
    ),
    "archipelago": dict(
        title="Szigetvilág és vulkáni ívek",
        description="Több kisebb-nagyobb sziget és sekély tengeri hátságok.",
        grid=(36, 48),
        seed=217,
        w_rel=0.80,
        w_bio=1.0,
        river_thresh_km2=45.0,
        lake_min_depth_m=22.0,
        north_ridge_m=0.0,
        south_ridge_m=0.0,
        north_snow_boost_m=700.0,
        south_arid=0.0,
        lat_bands=(-0.30, 0.34),
    ),
    "highland_inland_sea": dict(
        title="Gyűrűs felföld belső tengerrel",
        description="Belső beltenger köré rendeződő hegyvidék és tengerszoros.",
        grid=(36, 48),
        seed=314,
        w_rel=0.80,
        w_bio=1.0,
        river_thresh_km2=60.0,
        lake_min_depth_m=24.0,
        north_ridge_m=500.0,
        south_ridge_m=0.0,
        north_snow_boost_m=750.0,
        south_arid=0.15,
        lat_bands=(-0.30, 0.34),
    ),
}


# ---------------------------------------------------------------------------
# U-Net architektúra (egyezik a tanító notebookkal)
# ---------------------------------------------------------------------------

class SinEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.gelu(self.n1(x)))
        h = h + self.e(e)[:, :, None, None]
        h = self.c2(F.gelu(self.n2(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.o = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).transpose(2, 3).unbind(1)
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.o(h.transpose(1, 2).reshape(B, C, H, W))


class Down(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        return self.c(x)


class Up(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, n_cls: int, ch: tuple[int, ...] = (64, 128, 256, 256), emb: int = 256, in_ch: int = 7):
        super().__init__()
        self.n_cls = n_cls
        self.t_emb = nn.Sequential(SinEmb(emb), nn.Linear(emb, emb), nn.GELU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(n_cls + 1, emb)
        self.inc = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.downs, skips, c = nn.ModuleList(), [ch[0]], ch[0]
        for i, co in enumerate(ch):
            for _ in range(2):
                self.downs.append(ResBlock(c, co, emb))
                c = co
                skips.append(c)
            if i < len(ch) - 1:
                self.downs.append(Down(c))
                skips.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb), Attn(c), ResBlock(c, c, emb)])
        self.ups = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(3):
                self.ups.append(ResBlock(c + skips.pop(), co, emb))
                c = co
            if i > 0:
                self.ups.append(Up(c))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, in_ch, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        e = self.t_emb(t) + self.c_emb(y)
        h = self.inc(x)
        hs = [h]
        for m in self.downs:
            h = m(h, e)
            hs.append(h)
        for m in self.mid:
            h = m(h, e)
        for m in self.ups:
            if isinstance(m, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = m(h, e)
        return self.out(h)


# ---------------------------------------------------------------------------
# Checkpoint felderítés és modell-kezelő
# ---------------------------------------------------------------------------

def _infer_arch_from_state_dict(sd: dict[str, torch.Tensor], filename: str) -> dict[str, Any]:
    inc_w = sd["inc.weight"]
    c_emb_w = sd["c_emb.weight"]
    in_ch = int(inc_w.shape[1])
    n_cls = int(c_emb_w.shape[0] - 1)
    emb_dim = int(c_emb_w.shape[1])

    # A downs modulban minden szinten 2 ResBlock + opcionálisan 1 Down van (indexek: 0,1,[2], 3,4,[5], ...)
    res_indices = sorted(
        {int(k.split(".")[1]) for k in sd.keys() if k.startswith("downs.") and k.endswith(".c1.weight")}
    )
    ch_list = [int(sd[f"downs.{res_indices[i]}.c1.weight"].shape[0]) for i in range(1, len(res_indices), 2)]
    ch = tuple(ch_list) if ch_list else (64, 128, 256, 256)

    name_low = filename.lower()
    is_hd = ("full-hd" in name_low) or ("full_hd" in name_low) or (ch[-1] >= 384)
    win = 64 if is_hd else 32
    stride = win // 2
    px_size_m = 153.0 if is_hd else 306.0
    n_params_m = round(sum(int(v.numel()) for v in sd.values()) / 1e6, 2)

    return dict(
        in_ch=in_ch,
        n_cls=n_cls,
        emb_dim=emb_dim,
        ch=ch,
        win=win,
        stride=stride,
        px_size_m=px_size_m,
        n_params_m=n_params_m,
    )


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    """Gyorsan kiolvassa a checkpoint metaadatait GPU foglalás nélkül."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and ("ema" in ck or "model" in ck):
        has_ema = "ema" in ck
        sd = ck.get("ema") or ck.get("model")
        step = ck.get("step")
    else:
        has_ema = False
        sd = ck
        step = None

    arch = _infer_arch_from_state_dict(sd, path.name)
    cfg_ck = ck.get("config", {}) if isinstance(ck, dict) else {}
    if isinstance(cfg_ck, dict):
        if "win" in cfg_ck:
            arch["win"] = int(cfg_ck["win"])
            arch["stride"] = int(cfg_ck.get("stride", arch["win"] // 2))
        if "px_size_m" in cfg_ck:
            arch["px_size_m"] = float(cfg_ck["px_size_m"])

    size_mb = round(path.stat().st_size / (1024 ** 2), 1)
    mode_label = "Relief + 6 bióm" if arch["in_ch"] >= 7 else "Csak domborzat (relief)"
    cls_label = "36 osztály (domb.×klíma×mag.)" if arch["n_cls"] == 36 else f"{arch['n_cls']} osztály"

    return {
        "name": path.name,
        "path": str(path),
        "size_mb": size_mb,
        "step": int(step) if step is not None else None,
        "has_ema": bool(has_ema),
        "mode_label": mode_label,
        "cls_label": cls_label,
        **arch,
    }


def _model_sort_key(info: dict[str, Any]) -> tuple:
    n = info["name"].lower()
    return (
        0 if "smoke" not in n else 1,
        0 if info["in_ch"] >= 7 else 1,
        0 if info["n_cls"] == 36 else 1,
        -(info["step"] or 0),
        n,
    )


def list_available_models(models_dir: Path) -> list[dict[str, Any]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in sorted(models_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".pt", ".pth"):
            try:
                items.append(inspect_checkpoint(p))
            except Exception as exc:
                items.append({
                    "name": p.name,
                    "path": str(p),
                    "error": str(exc),
                    "size_mb": round(p.stat().st_size / (1024 ** 2), 1),
                })
    valid = sorted([x for x in items if "error" not in x], key=_model_sort_key)
    broken = [x for x in items if "error" in x]
    return valid + broken


def _resolve_model_path(models_dir: Path, model_name: str) -> Path:
    if not model_name or Path(model_name).name != model_name or "/" in model_name or "\\" in model_name:
        raise FileNotFoundError(f"Érvénytelen modellnév: {model_name}")
    candidate = models_dir / model_name
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"A modell nem található a models mappában: {model_name}")
    return candidate


class ModelManager:
    """Egyszerre egy modellt tart GPU/CPU memóriában, váltáskor felszabadítja az előzőt."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            self.gpu_name = torch.cuda.get_device_name(0)
        else:
            self.amp_dtype = torch.float32
            self.vram_gb = 0.0
            self.gpu_name = "CPU"

        self._loaded_name: str | None = None
        self._net: UNet | None = None
        self._meta: dict[str, Any] | None = None
        self._cnt: np.ndarray | None = None
        self._abar: torch.Tensor | None = None
        self._wmask_cache: dict[int, torch.Tensor] = {}

    def hardware_info(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "vram_gb": round(self.vram_gb, 2),
            "amp_dtype": str(self.amp_dtype),
        }

    def get_abar(self) -> torch.Tensor:
        if self._abar is None:
            t = torch.arange(T + 1, dtype=torch.float64) / T
            s = 0.008
            f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
            ab = f / f[0]
            betas = (1 - ab[1:] / ab[:-1]).clamp(1e-5, 0.999).float()
            alphas = 1 - betas
            self._abar = torch.cumprod(alphas, 0).to(self.device)
        return self._abar

    def get_wmask(self, win: int) -> torch.Tensor:
        if win not in self._wmask_cache:
            h = np.hanning(win + 2)[1:-1]
            self._wmask_cache[win] = torch.from_numpy(np.maximum(np.outer(h, h), 1e-3)).float().to(self.device)
        return self._wmask_cache[win]

    def load(self, model_name: str) -> tuple[UNet, dict[str, Any], np.ndarray]:
        if self._loaded_name == model_name and self._net is not None and self._meta is not None:
            return self._net, self._meta, self._cnt

        target = _resolve_model_path(self.models_dir, model_name)

        # Előző modell felszabadítása
        if self._net is not None:
            del self._net
            self._net = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        meta = inspect_checkpoint(target)
        ck = torch.load(target, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck

        net = UNet(
            n_cls=meta["n_cls"],
            ch=tuple(meta["ch"]),
            emb=meta["emb_dim"],
            in_ch=meta["in_ch"],
        )
        net.load_state_dict(sd, strict=True)
        net.to(self.device).eval().requires_grad_(False)

        if isinstance(ck, dict) and "cnt" in ck:
            cnt = np.asarray(ck["cnt"], dtype=np.int64)
        elif meta["n_cls"] == 36:
            cnt = DEFAULT_CNT_36.copy()
        else:
            cnt = np.full((meta["n_cls"],), 1000, dtype=np.int64)

        self._loaded_name = model_name
        self._net = net
        self._meta = meta
        self._cnt = cnt
        return net, meta, cnt


# ---------------------------------------------------------------------------
# Matematikai segédek, blueprint-tervezők (procedurális + rajzolt)
# ---------------------------------------------------------------------------

def denormalize(x: np.ndarray) -> np.ndarray:
    return S0 * np.sinh(np.asarray(x, dtype=np.float32) * A_NORM)


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fbm2d(
    h: int,
    w: int,
    octaves: tuple[int, ...] = (4, 8, 16, 32, 64),
    weights: tuple[float, ...] = (0.45, 0.25, 0.15, 0.10, 0.05),
    seed: int = 0,
    ridged: bool = False,
) -> np.ndarray:
    g = torch.Generator().manual_seed(int(seed))
    acc = torch.zeros((1, 1, h, w), dtype=torch.float32)
    wsum = 0.0
    for res, wt in zip(octaves, weights):
        gh = max(2, int(round(res * h / max(h, w))))
        gw = max(2, int(round(res * w / max(h, w))))
        grid = torch.randn((1, 1, gh, gw), generator=g, dtype=torch.float32)
        up = F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=True)
        up = (up - up.mean()) / (up.std() + 1e-6)
        if ridged:
            up = 1.0 - up.abs()
            up = up * up
        acc += wt * up
        wsum += wt
    out = (acc[0, 0] / max(wsum, 1e-6)).numpy()
    return (out - out.mean()) / (out.std() + 1e-6)


def hillshade(h: np.ndarray, cell: float = 306.0, azimuth: float = 315.0, altitude: float = 40.0, exag: float = 3.0) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float32) * exag, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)
    zen, az = math.radians(90 - altitude), math.radians(azimuth)
    hs = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def _jfa_edt(mask: np.ndarray) -> np.ndarray:
    """Tiszta PyTorch Jump Flooding Algorithm: gyors közel-egzakt euklideszi távolság (scipy nélkül)."""
    H, W = mask.shape
    if not mask.any():
        return np.full((H, W), float(max(H, W)), dtype=np.float32)
    if mask.all():
        return np.zeros((H, W), dtype=np.float32)

    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.int32),
        torch.arange(W, dtype=torch.int32),
        indexing="ij",
    )
    inf = 10_000_000
    m_t = torch.from_numpy(mask)
    seed_y = torch.where(m_t, yy, inf)
    seed_x = torch.where(m_t, xx, inf)

    max_dim = max(H, W)
    step = 1
    while step < max_dim:
        step *= 2
    step //= 2

    while step >= 1:
        best_y = seed_y.clone()
        best_x = seed_x.clone()
        best_d = (yy - best_y).float().pow(2) + (xx - best_x).float().pow(2)
        best_d = torch.where(best_y < inf // 2, best_d, 1e18)

        for dy in (-step, 0, step):
            if abs(dy) >= H:
                continue
            for dx in (-step, 0, step):
                if (dy == 0 and dx == 0) or abs(dx) >= W:
                    continue
                y0, y1 = max(0, -dy), min(H, H - dy)
                x0, x1 = max(0, -dx), min(W, W - dx)
                ny0, ny1 = y0 + dy, y1 + dy
                nx0, nx1 = x0 + dx, x1 + dx
                cy = seed_y[ny0:ny1, nx0:nx1]
                cx = seed_x[ny0:ny1, nx0:nx1]
                valid = cy < (inf // 2)
                d = torch.where(
                    valid,
                    (yy[y0:y1, x0:x1] - cy).float().pow(2) + (xx[y0:y1, x0:x1] - cx).float().pow(2),
                    1e18,
                )
                better = d < best_d[y0:y1, x0:x1]
                best_d[y0:y1, x0:x1] = torch.where(better, d, best_d[y0:y1, x0:x1])
                best_y[y0:y1, x0:x1] = torch.where(better, cy, best_y[y0:y1, x0:x1])
                best_x[y0:y1, x0:x1] = torch.where(better, cx, best_x[y0:y1, x0:x1])
        seed_y, seed_x = best_y, best_x
        step //= 2

    dist2 = (yy - seed_y).float().pow(2) + (xx - seed_x).float().pow(2)
    return torch.sqrt(dist2).numpy()


def _signed_coast_sdf(land_mask: np.ndarray) -> np.ndarray:
    """Pozitív a szárazföldön belül, negatív az óceánban (normalizálva a fél-térképmérethez)."""
    d_out = _jfa_edt(land_mask)
    d_in = _jfa_edt(~land_mask)
    scale = max(min(land_mask.shape) * 0.28, 12.0)
    return np.clip((d_in - d_out) / scale, -1.2, 1.2).astype(np.float32)


def _cls_of(r: int, l: int, e: int, n_cls: int) -> int:
    if n_cls == 12:
        return r * N_LAT + l
    return (r * N_LAT + l) * N_ELV + e


def _build_cls_grid(
    macro_m: np.ndarray,
    land_base: np.ndarray,
    lat_full: np.ndarray,
    gh: int,
    gw: int,
    n_cls: int,
    cnt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gy, gx = np.gradient(land_base, 1.0, 1.0)
    slope = np.hypot(gx, gy)
    macro_g = F.adaptive_avg_pool2d(torch.from_numpy(macro_m)[None, None], (gh, gw))[0, 0].numpy()
    slope_g = F.adaptive_avg_pool2d(torch.from_numpy(slope)[None, None], (gh, gw))[0, 0].numpy()
    lat_g = np.round(
        F.adaptive_avg_pool2d(torch.from_numpy(lat_full.astype(np.float32))[None, None], (gh, gw))[0, 0].numpy()
    ).astype(int)

    land_cells = macro_g > 0
    qs = np.quantile(slope_g[land_cells] if land_cells.sum() >= 8 else slope_g, [0.28, 0.58, 0.82])
    rel_g = np.digitize(slope_g, qs)
    elv_g = np.digitize(np.clip(macro_g, 0, None), ELV_EDGES)

    if n_cls == 36:
        main = np.array(
            [[_cls_of(r, l, int(np.argmax([cnt[_cls_of(r, l, e, 36)] for e in range(N_ELV)])), 36)
              for l in range(N_LAT)]
             for r in range(N_REL)]
        )
    else:
        main = np.array([[_cls_of(r, l, 0, 12) for l in range(N_LAT)] for r in range(N_REL)])

    cls_g = np.zeros((gh, gw), dtype=np.int64)
    for i in range(gh):
        for j in range(gw):
            r, l, e = int(rel_g[i, j]), int(lat_g[i, j]), int(elv_g[i, j])
            c = _cls_of(r, l, e, n_cls)
            if n_cls == 36 and cnt[c] < 20:
                ok = [x for x in sorted(range(N_ELV), key=lambda x: abs(x - e)) if cnt[_cls_of(r, l, x, 36)] >= 20]
                c = _cls_of(r, l, ok[0], 36) if ok else int(main[r, l])
            cls_g[i, j] = c
    return rel_g, lat_g, elv_g, cls_g


def build_continent_blueprint(
    preset_name: str,
    gh: int,
    gw: int,
    H_W: int,
    W_W: int,
    seed: int = 42,
    pcfg: dict[str, Any] | None = None,
    n_cls: int = 36,
    cnt: np.ndarray | None = None,
) -> dict[str, Any]:
    pcfg = pcfg or WORLD_PRESETS.get(preset_name, WORLD_PRESETS["got_continent"])
    cnt = DEFAULT_CNT_36 if cnt is None else cnt

    yy, xx = np.mgrid[0:H_W, 0:W_W].astype(np.float32)
    ny = (yy / max(H_W - 1, 1)) * 2.0 - 1.0
    nx = (xx / max(W_W - 1, 1)) * 2.0 - 1.0

    wx = fbm2d(H_W, W_W, octaves=(4, 8, 16, 32), weights=(0.5, 0.28, 0.14, 0.08), seed=seed + 10)
    wy = fbm2d(H_W, W_W, octaves=(4, 8, 16, 32), weights=(0.5, 0.28, 0.14, 0.08), seed=seed + 20)
    px = nx + 0.14 * wx
    py = ny + 0.14 * wy

    edge_mask = smoothstep(0.96, 0.68, np.abs(nx)) * smoothstep(0.96, 0.70, np.abs(ny))

    if preset_name == "got_continent":
        cx = -0.05 + 0.08 * np.sin(py * 2.6)
        half_w = np.where(py < -0.25, 0.44, 0.47) - 0.18 * np.exp(-((py + 0.22) / 0.14) ** 2)
        bite = 0.22 * np.exp(-((py + 0.08) / 0.18) ** 2 - ((px - 0.28) / 0.22) ** 2)
        main_shape = 1.0 - np.hypot((px - cx) / half_w, py / 0.84) - bite
        isl_west = 0.48 * np.exp(-((px + 0.58) / 0.13) ** 2 - ((py + 0.05) / 0.16) ** 2)
        isl_east = 0.45 * np.exp(-((px - 0.48) / 0.14) ** 2 - ((py - 0.18) / 0.15) ** 2)
        base_shape = np.maximum(main_shape, np.maximum(isl_west, isl_east) - 0.27)
    elif preset_name == "twin_continents":
        west = 1.0 - np.hypot((px + 0.43) / 0.30, py / 0.74)
        east = 1.0 - np.hypot((px - 0.37) / 0.33, (py - 0.04) / 0.70)
        steps = 0.40 * np.exp(-((px - 0.0) / 0.13) ** 2 - ((py - 0.36) / 0.16) ** 2)
        base_shape = np.maximum(np.maximum(west, east), steps - 0.25)
    elif preset_name == "archipelago":
        centers = [
            (-0.42, -0.34, 0.24), (0.34, -0.32, 0.23), (-0.28, 0.28, 0.25),
            (0.38, 0.28, 0.22), (0.02, -0.02, 0.20), (-0.04, 0.45, 0.16), (0.05, -0.46, 0.16),
        ]
        base_shape = np.full_like(px, -1.0)
        for cx, cy, rad in centers:
            d = 0.92 - np.hypot((px - cx) / rad, (py - cy) / (rad * 1.1))
            base_shape = np.maximum(base_shape, d)
        base_shape = base_shape - 0.12
    else:  # highland_inland_sea
        ring = 1.0 - np.hypot(px / 0.74, py / 0.76)
        inland = 0.75 * np.exp(-((px - 0.02) / 0.28) ** 2 - ((py - 0.02) / 0.26) ** 2)
        strait = 0.45 * np.exp(-((py - 0.42) / 0.10) ** 2) * (px < 0.0)
        base_shape = ring - inland - strait

    coast_noise = fbm2d(H_W, W_W, octaves=(5, 10, 20, 40, 80), weights=(0.42, 0.26, 0.16, 0.10, 0.06), seed=seed + 30)
    coast_sdf = (base_shape + 0.24 * coast_noise) * edge_mask - (1.0 - edge_mask) * 0.85

    ridge_hi = fbm2d(H_W, W_W, octaves=(6, 12, 24, 48), weights=(0.45, 0.28, 0.17, 0.10), seed=seed + 40, ridged=True)
    ridge_belt = fbm2d(H_W, W_W, octaves=(4, 8, 16), weights=(0.5, 0.3, 0.2), seed=seed + 50, ridged=True)
    ridge_hi = np.clip((ridge_hi + 0.5) / 2.2, 0.0, 1.5)
    ridge_belt = smoothstep(-0.2, 1.2, ridge_belt)

    land_strength = np.clip(coast_sdf / 0.65, 0.0, 1.3)
    ocean_depth = -1500.0 * smoothstep(0.0, -0.75, coast_sdf) - 120.0 * smoothstep(0.0, -0.15, coast_sdf)
    interior = smoothstep(0.0, 0.32, coast_sdf)
    north_ridge_m = float(pcfg.get("north_ridge_m", 0.0))
    south_ridge_m = float(pcfg.get("south_ridge_m", 0.0))
    n_mask = smoothstep(-0.20, -0.58, ny + 0.08 * wx)
    s_band = np.exp(-((ny + 0.06 * wx - 0.36) / 0.14) ** 2)
    regional_ridges = (north_ridge_m * n_mask + south_ridge_m * s_band) * interior * (0.35 + 0.65 * ridge_hi)
    land_base = 40.0 + 380.0 * land_strength + 1850.0 * interior * (ridge_belt ** 1.4) * ridge_hi + regional_ridges
    macro_m = np.where(coast_sdf > 0.0, land_base, ocean_depth).astype(np.float32)

    lat_n, lat_s = pcfg.get("lat_bands", (-0.30, 0.34))
    lat_wave = ny + 0.09 * wx
    lat_full = np.where(lat_wave < lat_n, 2, np.where(lat_wave > lat_s, 0, 1))
    lat_cont = np.clip((0.55 - lat_wave) / 1.10, 0.0, 1.0)
    south_mask = smoothstep(lat_s - 0.10, lat_s + 0.28, lat_wave)

    rel_g, lat_g, elv_g, cls_g = _build_cls_grid(macro_m, land_base, lat_full, gh, gw, n_cls, cnt)
    return dict(
        macro_m=macro_m, coast_sdf=coast_sdf, lat_full=lat_full, lat_cont=lat_cont, south_mask=south_mask,
        rel_grid=rel_g, lat_grid=lat_g, elv_grid=elv_g, cls_grid=cls_g,
    )


def build_blueprint_from_canvas(
    canvas_b64: str,
    gh: int,
    gw: int,
    H_W: int,
    W_W: int,
    seed: int = 42,
    pcfg: dict[str, Any] | None = None,
    n_cls: int = 36,
    cnt: np.ndarray | None = None,
    coast_roughness: float = 0.20,
) -> dict[str, Any]:
    """
    A HTML5 vászonról érkező RGB képet (Base64 PNG) alakítja át teljes blueprintté.
    Vászon színkódok:
      - Óceán (alap): kék (#123552) — B > R + 15
      - Síkság / szárazföld: zöld (#4c8c4a) — G > R + 12 és G > B + 12
      - Dombság: okker/homok (#c49b52) — R > B + 25 és nem vörösesbarna
      - Hegylánc: rozsdabarna (#8e4b2b) — R > G + 20 és R > B + 20
      - Magashegység / csúcs: fehér/világosszürke (#eef4fa) — min(R,G,B) > 195
    """
    pcfg = pcfg or WORLD_PRESETS["got_continent"]
    cnt = DEFAULT_CNT_36 if cnt is None else cnt

    if "," in canvas_b64:
        canvas_b64 = canvas_b64.split(",", 1)[1]
    img = Image.open(BytesIO(base64.b64decode(canvas_b64))).convert("RGB")
    img = img.resize((W_W, H_W), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # Tenger/szárazföld szétválasztása (minden nem-kék szárazföld)
    is_ocean_drawn = (b > r + 15.0) & (b > g + 5.0)
    land_drawn = ~is_ocean_drawn

    # Magassági zónák az ecsetszínekből
    is_peak = (r > 190.0) & (g > 190.0) & (b > 190.0)
    is_mountain = (~is_peak) & (r > g + 18.0) & (r > b + 20.0)
    is_hill = (~is_peak) & (~is_mountain) & land_drawn & (r > b + 25.0)

    # Biztonsági óceán-keret a szélén, hogy a folyók és óceán-maszk tiszták legyenek
    land_drawn[:2, :] = False
    land_drawn[-2:, :] = False
    land_drawn[:, :2] = False
    land_drawn[:, -2:] = False

    yy, xx = np.mgrid[0:H_W, 0:W_W].astype(np.float32)
    ny = (yy / max(H_W - 1, 1)) * 2.0 - 1.0
    nx = (xx / max(W_W - 1, 1)) * 2.0 - 1.0
    edge_mask = smoothstep(0.98, 0.84, np.abs(nx)) * smoothstep(0.98, 0.84, np.abs(ny))

    wx = fbm2d(H_W, W_W, octaves=(4, 8, 16, 32), weights=(0.5, 0.28, 0.14, 0.08), seed=seed + 10)
    coast_noise = fbm2d(H_W, W_W, octaves=(5, 10, 20, 40, 80), weights=(0.42, 0.26, 0.16, 0.10, 0.06), seed=seed + 30)
    raw_sdf = _signed_coast_sdf(land_drawn)
    coast_sdf = (raw_sdf + coast_roughness * coast_noise) * edge_mask - (1.0 - edge_mask) * 0.85

    # Rajzolt dombság / hegység / csúcs mezők lágyítása, hogy az ecsetvonás természetes átmenetű legyen
    elev_target = (
        0.35 * is_hill.astype(np.float32)
        + 0.75 * is_mountain.astype(np.float32)
        + 1.15 * is_peak.astype(np.float32)
    )
    k_sm = max(7, int(round(min(H_W, W_W) * 0.035)) | 1)
    pad = k_sm // 2
    elev_sm = F.avg_pool2d(
        F.pad(torch.from_numpy(elev_target)[None, None], (pad, pad, pad, pad), mode="replicate"),
        k_sm,
        stride=1,
    )[0, 0].numpy()
    elev_sm = F.avg_pool2d(
        F.pad(torch.from_numpy(elev_sm)[None, None], (pad, pad, pad, pad), mode="replicate"),
        k_sm,
        stride=1,
    )[0, 0].numpy()

    ridge_hi = fbm2d(H_W, W_W, octaves=(6, 12, 24, 48), weights=(0.45, 0.28, 0.17, 0.10), seed=seed + 40, ridged=True)
    ridge_hi = np.clip((ridge_hi + 0.5) / 2.2, 0.0, 1.5)

    land_strength = np.clip(coast_sdf / 0.65, 0.0, 1.2)
    ocean_depth = -1500.0 * smoothstep(0.0, -0.75, coast_sdf) - 120.0 * smoothstep(0.0, -0.15, coast_sdf)
    interior = smoothstep(0.0, 0.18, coast_sdf)

    north_ridge_m = float(pcfg.get("north_ridge_m", 0.0))
    south_ridge_m = float(pcfg.get("south_ridge_m", 0.0))
    n_mask = smoothstep(-0.20, -0.58, ny + 0.08 * wx)
    s_band = np.exp(-((ny + 0.06 * wx - 0.36) / 0.14) ** 2)
    regional_ridges = (north_ridge_m * 0.4 * n_mask + south_ridge_m * 0.4 * s_band) * interior * (0.35 + 0.65 * ridge_hi)

    drawn_mountains = 2100.0 * (elev_sm ** 1.15) * (0.45 + 0.75 * ridge_hi) * interior
    land_base = 35.0 + 280.0 * land_strength + drawn_mountains + regional_ridges
    macro_m = np.where(coast_sdf > 0.0, land_base, ocean_depth).astype(np.float32)

    lat_n, lat_s = pcfg.get("lat_bands", (-0.30, 0.34))
    lat_wave = ny + 0.09 * wx
    lat_full = np.where(lat_wave < lat_n, 2, np.where(lat_wave > lat_s, 0, 1))
    lat_cont = np.clip((0.55 - lat_wave) / 1.10, 0.0, 1.0)
    south_mask = smoothstep(lat_s - 0.10, lat_s + 0.28, lat_wave)

    rel_g, lat_g, elv_g, cls_g = _build_cls_grid(macro_m, land_base, lat_full, gh, gw, n_cls, cnt)
    return dict(
        macro_m=macro_m, coast_sdf=coast_sdf, lat_full=lat_full, lat_cont=lat_cont, south_mask=south_mask,
        rel_grid=rel_g, lat_grid=lat_g, elv_grid=elv_g, cls_grid=cls_g,
    )


def render_preset_canvas_png(preset_name: str, w: int = 384, h: int = 288, seed: int = 42, pcfg: dict[str, Any] | None = None) -> str:
    """Legenerál egy szerkeszthető színkódolt vászonképet bármelyik presetből (Base64 PNG)."""
    pcfg = pcfg or WORLD_PRESETS.get(preset_name, WORLD_PRESETS["got_continent"])
    gh, gw = max(8, h // 16), max(10, w // 16)
    bp = build_continent_blueprint(preset_name, gh, gw, h, w, seed=seed, pcfg=pcfg)
    macro = bp["macro_m"]

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:] = (18, 53, 82)  # Óceán (#123552)
    land = macro > 0
    rgb[land] = (76, 140, 74)        # Síkság (#4c8c4a)
    rgb[macro > 420] = (196, 155, 82)   # Dombság (#c49b52)
    rgb[macro > 950] = (142, 75, 43)    # Hegylánc (#8e4b2b)
    rgb[macro > 1650] = (238, 244, 250) # Magashegység (#eef4fa)

    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# MultiDiffusion mintavétel
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eps_cfg(net: UNet, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, w: float | torch.Tensor, n_cls: int) -> torch.Tensor:
    if isinstance(w, (int, float)) and w == 0:
        return net(x, t, y).float()
    n = len(x)
    e = net(
        torch.cat([x, x]),
        torch.cat([t, t]),
        torch.cat([y, torch.full_like(y, n_cls)]),
    ).float()
    return (1 + w) * e[:n] - w * e[n:]


def _wvec(w_rel: float, w_bio: float | None, in_ch: int, device: torch.device) -> float | torch.Tensor:
    if in_ch == 1 or w_bio is None or w_bio == w_rel:
        return float(w_rel)
    return torch.tensor([w_rel] + [w_bio] * (in_ch - 1), device=device).view(1, -1, 1, 1)


def _ddim_step(x: torch.Tensor, eps: torch.Tensor, t: int, t_prev: int, abar: torch.Tensor, return_x0: bool = False):
    a = abar[t]
    ap = abar[t_prev] if t_prev >= 0 else torch.ones_like(abar[0])
    x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
    eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
    x_next = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
    return (x_next, x0) if return_x0 else x_next


def _render_live_step_b64(
    arr: np.ndarray,
    bp: dict[str, Any],
    px_size_m: float,
    in_ch: int,
) -> str:
    """Gyors JPEG előnézet egy köztes diffúziós állapotból (domborzat + bióm)."""
    macro = bp["macro_m"]
    H, W = macro.shape
    step = 2 if max(H, W) > 1200 else 1

    arr_s = arr[:, ::step, ::step]
    macro_s = macro[::step, ::step]
    lat_s = bp["lat_cont"][::step, ::step]

    rel_m = denormalize(np.clip(arr_s[0], -1.0, 1.0))
    w_amp = smoothstep(-180.0, 110.0, macro_s)
    h_m = macro_s + w_amp * rel_m
    ocean = h_m <= 0.0
    hs = np.where(ocean, 0.72, hillshade(h_m, cell=px_size_m * step, exag=4.2))

    if in_ch >= 7:
        bio_idx = np.clip((arr_s[1:] + 1.0) * 0.5, 0.0, 1.0).argmax(0)
    else:
        bio_idx = _fallback_biomes(h_m, lat_s).argmax(0)

    sea_rgb = np.array([0.13, 0.30, 0.48], dtype=np.float32)
    rgb = np.clip(BIO_COLORS[bio_idx] * (0.38 + 0.85 * hs[..., None]), 0.0, 1.0)
    rgb = np.where(ocean[..., None], sea_rgb * (0.75 + 0.30 * hs[..., None]), rgb)

    buf = BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, format="JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class GenerationCancelled(Exception):
    """Felhasználó által megszakított generálási folyamat."""


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("A generálás felhasználói kérésre leállítva.")


@torch.no_grad()
def sample_world(
    mgr: ModelManager,
    net: UNet,
    meta: dict[str, Any],
    cls_grid: np.ndarray,
    w_rel: float = 0.75,
    w_bio: float = 1.0,
    seed: int = 0,
    s_steps: int = 40,
    patch_bs: int | None = None,
    progress_cb: Any | None = None,
    bp: dict[str, Any] | None = None,
    live_preview: bool = False,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    win = int(meta["win"])
    stride = int(meta["stride"])
    in_ch = int(meta["in_ch"])
    n_cls = int(meta["n_cls"])
    px_size_m = float(meta["px_size_m"])

    if patch_bs is None:
        if mgr.device.type != "cuda":
            patch_bs = 32
        elif mgr.vram_gb <= 7.0:
            patch_bs = 64 if win >= 64 else 128
        else:
            patch_bs = 128 if win >= 64 else 256

    gh_, gw_ = cls_grid.shape
    Hc, Wc = stride * (gh_ - 1) + win, stride * (gw_ - 1) + win
    gen = torch.Generator(mgr.device).manual_seed(int(seed))
    x = torch.randn((1, in_ch, Hc, Wc), device=mgr.device, generator=gen)
    y = torch.as_tensor(cls_grid.ravel(), device=mgr.device).long()
    pos = [(i * stride, j * stride) for i in range(gh_) for j in range(gw_)]
    wg = _wvec(w_rel, w_bio, in_ch, mgr.device)

    ts = np.linspace(T - 1, 0, max(5, int(s_steps))).round().astype(int)
    pairs = list(zip(ts, list(ts[1:]) + [-1]))
    total_steps = len(pairs)
    n_batches = max(1, math.ceil(len(pos) / patch_bs))
    total_work = total_steps * n_batches
    abar = mgr.get_abar()
    wmask = mgr.get_wmask(win)
    t_diff0 = time.time()
    last_preview_t = 0.0

    if progress_cb is not None and live_preview and bp is not None:
        progress_cb({
            "stage": "diffusion",
            "step": 0,
            "total_steps": total_steps,
            "pct": 8.0,
            "message": f"Kezdeti zaj (t={int(ts[0])})...",
            "preview_b64": _render_live_step_b64(x[0].cpu().numpy(), bp, px_size_m, in_ch),
            "preview_label": f"Kezdeti zaj · t={int(ts[0])}",
        })
        last_preview_t = time.time()

    for step_idx, (t, t_prev) in enumerate(pairs):
        _check_cancel(cancel_event)
        acc = torch.zeros_like(x)
        wsum = torch.zeros_like(x)
        for batch_idx, s in enumerate(range(0, len(pos), patch_bs)):
            _check_cancel(cancel_event)
            e = min(s + patch_bs, len(pos))
            sub_pos = pos[s:e]
            patches = torch.cat([x[:, :, a:a + win, b:b + win] for a, b in sub_pos], dim=0)
            tt = torch.full((len(sub_pos),), int(t), device=mgr.device, dtype=torch.long)
            with torch.autocast(mgr.device.type, dtype=mgr.amp_dtype, enabled=(mgr.device.type == "cuda")):
                eps_sub = _eps_cfg(net, patches, tt, y[s:e], wg, n_cls)
            for k_idx, (a, b) in enumerate(sub_pos):
                acc[:, :, a:a + win, b:b + win] += eps_sub[k_idx:k_idx + 1] * wmask
                wsum[:, :, a:a + win, b:b + win] += wmask

            if progress_cb is not None and (n_batches > 2 or batch_idx == n_batches - 1):
                done_work = step_idx * n_batches + batch_idx + 1
                frac = done_work / total_work
                elapsed_diff = time.time() - t_diff0
                eta_diff = (elapsed_diff / max(done_work, 1)) * (total_work - done_work)
                progress_cb({
                    "stage": "diffusion",
                    "step": step_idx + 1,
                    "total_steps": total_steps,
                    "pct": round(8.0 + 78.0 * frac, 1),
                    "eta_s": round(eta_diff + 2.5, 1),
                    "message": f"Diffúziós mintavétel — {step_idx + 1}/{total_steps}. lépés ({len(pos)} ablak)",
                })

        x, x0_pred = _ddim_step(x, (acc / wsum).float(), int(t), int(t_prev), abar, return_x0=True)

        if progress_cb is not None and live_preview and bp is not None:
            now = time.time()
            is_key = (step_idx == 0) or (step_idx == total_steps - 1) or (now - last_preview_t >= 0.35)
            if is_key:
                last_preview_t = now
                progress_cb({
                    "preview_b64": _render_live_step_b64(x0_pred[0].cpu().numpy(), bp, px_size_m, in_ch),
                    "preview_label": f"Élő diffúzió · {step_idx + 1}/{total_steps}. lépés (t={int(t)})",
                })

    return x[0].cpu().numpy()


# ---------------------------------------------------------------------------
# Fizikai hidrológia és renderelés
# ---------------------------------------------------------------------------

def connected_components_bool(mask: np.ndarray, min_area: int = 1) -> tuple[np.ndarray, int, list[int]]:
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    cur = 0
    areas: list[int] = []
    ys, xs = np.nonzero(mask)
    for r0, c0 in zip(ys, xs):
        if labels[r0, c0] != 0:
            continue
        cur += 1
        q = deque([(int(r0), int(c0))])
        labels[r0, c0] = cur
        comp = []
        while q:
            r, c = q.popleft()
            comp.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and labels[rr, cc] == 0:
                    labels[rr, cc] = cur
                    q.append((rr, cc))
        if len(comp) < min_area:
            for r, c in comp:
                labels[r, c] = 0
            cur -= 1
        else:
            areas.append(len(comp))
    return labels, cur, areas


def find_ocean_mask(height_m: np.ndarray) -> np.ndarray:
    H, W = height_m.shape
    water0 = height_m <= 0.0
    ocean = np.zeros((H, W), dtype=bool)
    q = deque()
    for r in range(H):
        for c in (0, W - 1):
            if water0[r, c] and not ocean[r, c]:
                ocean[r, c] = True
                q.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if water0[r, c] and not ocean[r, c]:
                ocean[r, c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and water0[rr, cc] and not ocean[rr, cc]:
                ocean[rr, cc] = True
                q.append((rr, cc))
    return ocean


def priority_flood(dem: np.ndarray, ocean_mask: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    H, W = dem.shape
    filled = dem.astype(np.float32).copy()
    filled[ocean_mask] = np.minimum(filled[ocean_mask], 0.0)
    flat_f = filled.ravel()
    visited = ocean_mask.copy()
    flat_v = visited.ravel()
    pad = np.pad(ocean_mask, 1, constant_values=True)
    land_adj = (~ocean_mask) & (
        pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        | pad[:-2, :-2] | pad[:-2, 2:] | pad[2:, :-2] | pad[2:, 2:]
    )
    pq = []
    for idx in np.flatnonzero(land_adj.ravel()):
        flat_v[idx] = True
        if flat_f[idx] <= eps:
            flat_f[idx] = eps
        pq.append((float(flat_f[idx]), int(idx)))
    heapq.heapify(pq)
    heappop, heappush = heapq.heappop, heapq.heappush
    offs = (-W, W, -1, 1, -W - 1, -W + 1, W - 1, W + 1)

    while pq:
        h, u = heappop(pq)
        r, c = divmod(u, W)
        if 0 < r < H - 1 and 0 < c < W - 1:
            for d in offs:
                v = u + d
                if not flat_v[v]:
                    flat_v[v] = True
                    nh = float(flat_f[v])
                    if nh <= h + eps:
                        nh = h + eps
                        flat_f[v] = nh
                    heappush(pq, (nh, v))
        else:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    v = rr * W + cc
                    if not flat_v[v]:
                        flat_v[v] = True
                        nh = float(flat_f[v])
                        if nh <= h + eps:
                            nh = h + eps
                            flat_f[v] = nh
                        heappush(pq, (nh, v))
    return filled


def d8_receiver_and_acc(filled: np.ndarray, ocean_mask: np.ndarray, runoff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = filled.shape
    N = H * W
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    best_slope = np.zeros((H, W), dtype=np.float32)
    receiver = np.full((H, W), -1, dtype=np.int32)
    idx_grid = np.arange(N, dtype=np.int32).reshape(H, W)

    for dr, dc, dist in dirs:
        r0, r1 = max(0, -dr), min(H, H - dr)
        c0, c1 = max(0, -dc), min(W, W - dc)
        nr0, nr1 = r0 + dr, r1 + dr
        nc0, nc1 = c0 + dc, c1 + dc
        dh = (filled[r0:r1, c0:c1] - filled[nr0:nr1, nc0:nc1]) / dist
        better = (dh > best_slope[r0:r1, c0:c1]) & (~ocean_mask[r0:r1, c0:c1])
        best_slope[r0:r1, c0:c1] = np.where(better, dh, best_slope[r0:r1, c0:c1])
        receiver[r0:r1, c0:c1] = np.where(better, idx_grid[nr0:nr1, nc0:nc1], receiver[r0:r1, c0:c1])

    rec_flat = receiver.ravel()
    acc = runoff.astype(np.float32).ravel().copy()
    acc[ocean_mask.ravel()] = 0.0
    for u in np.argsort(-filled.ravel(), kind="mergesort"):
        p = rec_flat[u]
        if p >= 0:
            acc[p] += acc[u]
    return receiver, acc.reshape(H, W)


def solve_hydrology(
    height_m: np.ndarray,
    bio_frac: np.ndarray,
    px_size_m: float = 306.0,
    river_thresh_km2: float = 85.0,
    lake_min_depth_m: float = 24.0,
) -> dict[str, Any]:
    H, W = height_m.shape
    ocean_mask = find_ocean_mask(height_m)

    snow, forest, shrub, barren, water_b = bio_frac[4], bio_frac[0], bio_frac[1], bio_frac[3], bio_frac[5]
    runoff = np.clip(
        0.30 + 1.15 * np.clip(height_m / 2200.0, 0, 1)
        + 0.9 * snow + 0.7 * forest + 0.35 * shrub + 0.8 * water_b - 0.25 * barren,
        0.08, 3.0,
    ).astype(np.float32)

    filled1 = priority_flood(height_m, ocean_mask, eps=1e-3)
    pit_depth = np.maximum(0.0, filled1 - height_m)

    cell_km2 = (px_size_m / 1000.0) ** 2
    min_lake_px = max(25, int(round(2.5 / cell_km2)))
    lake_cand = (~ocean_mask) & (pit_depth > lake_min_depth_m)
    lake_labels, n_lakes, _ = connected_components_bool(lake_cand, min_area=min_lake_px)
    lake_mask = lake_labels > 0

    _, acc_px1 = d8_receiver_and_acc(filled1, ocean_mask, runoff)
    acc_km2_1 = acc_px1 * cell_km2
    river_core = (~ocean_mask) & (~lake_mask) & (acc_km2_1 >= river_thresh_km2)

    carve = np.where(river_core, np.minimum(38.0, 6.5 * np.log1p(acc_km2_1 / river_thresh_km2)), 0.0).astype(np.float32)
    carve_sm = F.avg_pool2d(F.pad(torch.from_numpy(carve)[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0].numpy()
    carved_dem = height_m.copy()
    dry = (~ocean_mask) & (~lake_mask)
    carved_dem[dry] -= 0.7 * carve_sm[dry] + 0.5 * carve[dry]
    carved_dem[dry] = np.maximum(carved_dem[dry], 0.5)

    final_dem = np.where(lake_mask, filled1, carved_dem)
    final_filled = priority_flood(final_dem, ocean_mask, eps=1e-3)
    final_height = np.where(ocean_mask, np.minimum(height_m, 0.0), final_filled)
    receiver, acc_px = d8_receiver_and_acc(final_filled, ocean_mask, runoff)
    acc_km2 = acc_px * cell_km2
    river_mask = (~ocean_mask) & (~lake_mask) & (acc_km2 >= river_thresh_km2)

    r_scale = max(1.0, 306.0 / px_size_m)
    river_width = np.where(
        river_mask,
        np.clip((0.55 + 0.65 * np.log10(np.maximum(acc_km2 / river_thresh_km2, 1.0))) * r_scale, 0.55, 2.5 * r_scale),
        0.0,
    )
    river_alpha = np.where(river_mask, 1.0, 0.0).astype(np.float32)
    wide = np.where(river_width > 1.0, river_width - 0.8, 0.0).astype(np.float32)
    if (wide > 0).any():
        dil = F.max_pool2d(torch.from_numpy(wide)[None, None], 3, stride=1, padding=1)[0, 0].numpy()
        if r_scale >= 1.8:
            dil = F.max_pool2d(torch.from_numpy(dil)[None, None], 3, stride=1, padding=1)[0, 0].numpy()
        river_alpha = np.clip(np.maximum(river_alpha, dil * 0.72), 0.0, 1.0)
        river_alpha[ocean_mask | lake_mask] = 0.0

    rec_flat = receiver.ravel()
    h_flat = final_height.ravel()
    oc_flat = ocean_mask.ravel()
    riv_idx = np.flatnonzero(river_mask.ravel())
    mono_ok, sea_ok = 0, 0
    mouths, memo = set(), {}
    for u in riv_idx:
        p = int(rec_flat[u])
        if p >= 0 and h_flat[p] <= h_flat[u] + 1e-4:
            mono_ok += 1
        cur, seen, reached = int(u), [], False
        for _ in range(H + W + 400):
            if oc_flat[cur]:
                reached = True
                mouths.add(cur)
                break
            if cur in memo:
                reached, m_id = memo[cur]
                if reached:
                    mouths.add(m_id)
                break
            seen.append(cur)
            nxt = int(rec_flat[cur])
            if nxt < 0:
                break
            cur = nxt
        if reached:
            sea_ok += 1
            m_val = cur if oc_flat[cur] else memo[cur][1]
            for s in seen:
                memo[s] = (True, m_val)

    return dict(
        height_m=final_height,
        ocean_mask=ocean_mask,
        lake_mask=lake_mask,
        n_lakes=int(n_lakes),
        river_mask=river_mask,
        river_alpha=river_alpha,
        acc_km2=acc_km2,
        n_river_px=int(len(riv_idx)),
        river_length_km=round(float(len(riv_idx)) * px_size_m / 1000.0, 1),
        n_river_mouths=int(len(mouths)),
        monotonic_pct=round(100.0 * mono_ok / max(len(riv_idx), 1), 2),
        sea_connected_pct=round(100.0 * sea_ok / max(len(riv_idx), 1), 2),
        max_discharge_km2=round(float(acc_km2[~ocean_mask].max()) if (~ocean_mask).any() else 0.0, 1),
    )


def render_shaded_world(height_m: np.ndarray, ocean_mask: np.ndarray, lake_mask: np.ndarray, river_alpha: np.ndarray, px_size_m: float = 306.0) -> np.ndarray:
    land_cmap = LinearSegmentedColormap.from_list("land", [
        (0.0, "#4e7c3d"), (0.18, "#7b9450"), (0.40, "#a89d60"),
        (0.62, "#876949"), (0.82, "#9a9b9e"), (1.0, "#f5f8fc"),
    ])
    sea_cmap = LinearSegmentedColormap.from_list("sea", [
        (0.0, "#0f2c47"), (0.55, "#1f557a"), (0.85, "#3a84a8"), (1.0, "#6ab3c9"),
    ])
    vmax_l = max(float(height_m[~ocean_mask].max()) if (~ocean_mask).any() else 1000.0, 1.0)
    vmin_s = min(float(height_m[ocean_mask].min()) if ocean_mask.any() else -1500.0, -100.0)
    rgb_land = land_cmap(np.clip(height_m / vmax_l, 0, 1))[..., :3]
    rgb_sea = sea_cmap(np.clip((height_m - vmin_s) / abs(vmin_s), 0, 1))[..., :3]
    hs = hillshade(height_m, cell=px_size_m, exag=5.5)
    land_shaded = np.clip(rgb_land * (0.35 + 0.88 * hs[..., None]), 0, 1)
    sea_shaded = np.clip(rgb_sea * (0.72 + 0.35 * hs[..., None]), 0, 1)
    rgb = np.where(ocean_mask[..., None], sea_shaded, land_shaded)
    fresh_col = np.array([0.19, 0.48, 0.78], dtype=np.float32)
    rgb = np.where(lake_mask[..., None], fresh_col * (0.75 + 0.3 * hs[..., None]), rgb)
    a = river_alpha[..., None]
    rgb = (1.0 - a) * rgb + a * fresh_col
    return np.clip(rgb, 0, 1)


def render_atlas_map(height_m: np.ndarray, ocean_mask: np.ndarray, lake_mask: np.ndarray, river_alpha: np.ndarray, biome_idx: np.ndarray, px_size_m: float = 306.0) -> np.ndarray:
    H, W = height_m.shape
    scale = max(1.0, 306.0 / px_size_m)
    n_ring = int(round(18 * scale))
    d = torch.where(torch.from_numpy(ocean_mask), float(n_ring * 4), 0.0)
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    for _ in range(n_ring):
        dp = F.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        cand = [d] + [dp[1 + dr:1 + dr + H, 1 + dc:1 + dc + W] + step for dr, dc, step in offsets]
        d = torch.stack(cand, 0).min(0).values
    dist_sea = d.numpy()

    sea_rgb = np.full((H, W, 3), [0.58, 0.70, 0.76], dtype=np.float32)
    shallow = np.clip(1.0 - dist_sea / float(n_ring), 0.0, 1.0)
    sea_rgb = sea_rgb + shallow[..., None] * np.array([0.14, 0.12, 0.08], dtype=np.float32)
    d_n = dist_sea / scale
    ripple = ((d_n >= 2.7) & (d_n <= 3.7)) | ((d_n >= 6.8) & (d_n <= 7.8)) | ((d_n >= 11.4) & (d_n <= 12.4))
    sea_rgb = np.where(ripple[..., None], sea_rgb * 0.88, sea_rgb)

    atlas_bio = np.array([
        [0.42, 0.55, 0.34],
        [0.68, 0.71, 0.48],
        [0.79, 0.74, 0.52],
        [0.76, 0.66, 0.52],
        [0.93, 0.95, 0.97],
        [0.46, 0.58, 0.49],
    ], dtype=np.float32)
    hs = hillshade(height_m, cell=px_size_m, exag=4.2)
    land_rgb = atlas_bio[np.clip(biome_idx, 0, K - 1)] * (0.50 + 0.68 * hs[..., None])
    rgb = np.where(ocean_mask[..., None], sea_rgb, land_rgb)

    pad_oc = np.pad(ocean_mask, 1, constant_values=True)
    shore_land = (~ocean_mask) & (pad_oc[:-2, 1:-1] | pad_oc[2:, 1:-1] | pad_oc[1:-1, :-2] | pad_oc[1:-1, 2:])
    rgb = np.where(shore_land[..., None], np.array([0.19, 0.16, 0.13], dtype=np.float32), rgb)
    river_col = np.array([0.16, 0.42, 0.68], dtype=np.float32)
    rgb = np.where(lake_mask[..., None], river_col * 1.08, rgb)
    a = river_alpha[..., None]
    rgb = (1.0 - a) * rgb + a * river_col
    return np.clip(rgb, 0, 1)


def _fallback_biomes(height_m: np.ndarray, lat_cont: np.ndarray) -> np.ndarray:
    """1-csatornás (csak relief) modelleknél szintetizál bióm-eloszlást."""
    H, W = height_m.shape
    bio = np.zeros((K, H, W), dtype=np.float32)
    alt = np.clip(height_m / 2500.0, 0.0, 1.0)
    bio[0] = np.clip(0.8 * (1.0 - alt) * (0.3 + 0.7 * lat_cont), 0, 1)
    bio[1] = np.clip(0.55 * (1.0 - 0.5 * alt), 0, 1)
    bio[2] = np.clip(0.18 * (1.0 - alt), 0, 1)
    bio[3] = np.clip(0.7 * alt + 0.3 * (1.0 - lat_cont), 0, 1)
    bio[4] = smoothstep(0.55, 0.90, alt + 0.35 * lat_cont)
    bio[5] = np.where(height_m <= 2.0, 0.5, 0.02)
    return bio


def render_blueprint_preview(bp: dict[str, Any], px_size_m: float = 306.0) -> bytes:
    """Gyors előnézeti PNG a blueprintről (diffúzió nélkül)."""
    macro = bp["macro_m"]
    ocean = macro <= 0.0
    land_cmap = LinearSegmentedColormap.from_list("bp_land", [
        (0.0, "#4e7c3d"), (0.25, "#7b9450"), (0.50, "#a89d60"),
        (0.75, "#876949"), (1.0, "#f5f8fc"),
    ])
    sea_cmap = LinearSegmentedColormap.from_list("bp_sea", [
        (0.0, "#0f2c47"), (0.6, "#1f557a"), (1.0, "#5fa4be"),
    ])
    vmax_l = max(float(macro[~ocean].max()) if (~ocean).any() else 1000.0, 1.0)
    vmin_s = min(float(macro[ocean].min()) if ocean.any() else -1500.0, -100.0)
    hs = hillshade(macro, cell=px_size_m, exag=4.0)
    rgb_land = np.clip(land_cmap(np.clip(macro / vmax_l, 0, 1))[..., :3] * (0.45 + 0.75 * hs[..., None]), 0, 1)
    rgb_sea = np.clip(sea_cmap(np.clip((macro - vmin_s) / abs(vmin_s), 0, 1))[..., :3], 0, 1)
    rgb = np.where(ocean[..., None], rgb_sea, rgb_land)

    # Kontinens partvonal kiemelése
    pad_oc = np.pad(ocean, 1, constant_values=True)
    shore = (~ocean) & (pad_oc[:-2, 1:-1] | pad_oc[2:, 1:-1] | pad_oc[1:-1, :-2] | pad_oc[1:-1, 2:])
    rgb = np.where(shore[..., None], np.array([0.14, 0.12, 0.10], dtype=np.float32), rgb)

    buf = BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _resolve_grid_and_pcfg(params: dict[str, Any]) -> tuple[str, dict[str, Any], int, int]:
    preset_name = str(params.get("preset", "got_continent"))
    base = dict(WORLD_PRESETS.get(preset_name, WORLD_PRESETS["got_continent"]))
    for key in ("seed", "w_rel", "w_bio", "river_thresh_km2", "lake_min_depth_m",
                "north_ridge_m", "south_ridge_m", "north_snow_boost_m", "south_arid"):
        if key in params and params[key] is not None:
            base[key] = params[key]
    if "lat_n" in params and "lat_s" in params:
        base["lat_bands"] = (float(params["lat_n"]), float(params["lat_s"]))
    world_scale = float(params.get("world_scale", 0.5))
    grid_h = int(params.get("grid_h") or base["grid"][0])
    grid_w = int(params.get("grid_w") or base["grid"][1])
    gh = max(8, int(round(grid_h * world_scale)))
    gw = max(10, int(round(grid_w * world_scale)))
    return preset_name, base, gh, gw


def preview_blueprint_only(
    mgr: ModelManager,
    params: dict[str, Any],
) -> dict[str, Any]:
    model_name = params.get("model_name")
    win, stride, px_size_m, n_cls = 32, 16, 306.0, 36
    cnt = DEFAULT_CNT_36
    if model_name:
        try:
            target = _resolve_model_path(mgr.models_dir, model_name)
            meta = inspect_checkpoint(target)
            win = int(meta["win"])
            stride = int(meta["stride"])
            px_size_m = float(meta["px_size_m"])
            n_cls = int(meta["n_cls"])
            if n_cls != 36:
                cnt = np.full((n_cls,), 1000, dtype=np.int64)
        except FileNotFoundError:
            pass

    preset_name, pcfg, gh, gw = _resolve_grid_and_pcfg(params)
    H_W, W_W = stride * (gh - 1) + win, stride * (gw - 1) + win
    seed_w = int(pcfg["seed"])

    if params.get("use_canvas") and params.get("canvas_b64"):
        bp = build_blueprint_from_canvas(
            params["canvas_b64"], gh, gw, H_W, W_W,
            seed=seed_w, pcfg=pcfg, n_cls=n_cls, cnt=cnt,
            coast_roughness=float(params.get("coast_roughness", 0.20)),
        )
    else:
        bp = build_continent_blueprint(
            preset_name, gh, gw, H_W, W_W,
            seed=seed_w, pcfg=pcfg, n_cls=n_cls, cnt=cnt,
        )

    png_bytes = render_blueprint_preview(bp, px_size_m=px_size_m)
    b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    return {
        "preview_b64": b64,
        "size_px": [H_W, W_W],
        "size_km": [round(H_W * px_size_m / 1000.0, 1), round(W_W * px_size_m / 1000.0, 1)],
        "grid_cells": [gh, gw],
    }


def generate_world_to_dir(
    mgr: ModelManager,
    params: dict[str, Any],
    out_dir: Path,
    progress_cb: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def _emit(pct: float, stage: str, message: str, eta_s: float | None = None, **extra: Any) -> None:
        _check_cancel(cancel_event)
        if progress_cb is not None:
            progress_cb({
                "pct": round(float(pct), 1),
                "stage": stage,
                "message": message,
                "eta_s": round(float(eta_s), 1) if eta_s is not None else None,
                **extra,
            })

    try:
        model_name = str(params["model_name"])
        _emit(2.0, "model", f"Modell betöltése ({model_name})...")
        net, meta, cnt = mgr.load(model_name)
        _check_cancel(cancel_event)
        win = int(meta["win"])
        stride = int(meta["stride"])
        px_size_m = float(meta["px_size_m"])
        in_ch = int(meta["in_ch"])
        n_cls = int(meta["n_cls"])

        preset_name, pcfg, gh, gw = _resolve_grid_and_pcfg(params)
        H_W, W_W = stride * (gh - 1) + win, stride * (gw - 1) + win
        seed_w = int(pcfg["seed"])
        world_scale = float(params.get("world_scale", 0.5))
        s_steps = int(params.get("s_steps", 35))

        _emit(5.0, "blueprint", f"Makro-blueprint számítása ({H_W}×{W_W} px, {gh * gw} ablak)...")
        if params.get("use_canvas") and params.get("canvas_b64"):
            bp = build_blueprint_from_canvas(
                params["canvas_b64"], gh, gw, H_W, W_W,
                seed=seed_w, pcfg=pcfg, n_cls=n_cls, cnt=cnt,
                coast_roughness=float(params.get("coast_roughness", 0.20)),
            )
            source_label = "Rajzolt blueprint"
        else:
            bp = build_continent_blueprint(
                preset_name, gh, gw, H_W, W_W,
                seed=seed_w, pcfg=pcfg, n_cls=n_cls, cnt=cnt,
            )
            source_label = pcfg["title"]

        _emit(8.0, "diffusion", f"Diffúziós mintavétel indítása (0/{s_steps}. lépés)...", step=0, total_steps=s_steps)
        world_all = sample_world(
            mgr, net, meta, bp["cls_grid"],
            w_rel=float(pcfg["w_rel"]),
            w_bio=float(pcfg["w_bio"]),
            seed=seed_w,
            s_steps=s_steps,
            progress_cb=progress_cb,
            bp=bp,
            live_preview=bool(params.get("live_preview", True)),
            cancel_event=cancel_event,
        )

        _emit(87.0, "hydrology", "Fizikai hidrológia (Priority-Flood, tavak, D8 folyóhálózat)...", eta_s=2.0)

        world_rel_n = world_all[0]
        relief_m = denormalize(world_rel_n)
        w_rel_amp = smoothstep(-180.0, 110.0, bp["macro_m"])
        raw_height = bp["macro_m"] + w_rel_amp * relief_m

        land_tmp = raw_height > 0.0
        min_isl_px = max(4, int(round(4 * (306.0 / px_size_m) ** 2)))
        lbl_isl, _, _ = connected_components_bool(land_tmp, min_area=min_isl_px)
        raw_height = np.where(land_tmp & (lbl_isl == 0), -4.0, raw_height)
        inland_protect = smoothstep(0.10, 0.28, bp["coast_sdf"])
        raw_height = np.where(bp["coast_sdf"] > 0.08, np.maximum(raw_height, 3.0 * inland_protect), raw_height)

        if in_ch >= 7:
            bio_frac = np.clip((world_all[1:] + 1) / 2, 0, 1)
            bio_sm = F.avg_pool2d(F.pad(torch.from_numpy(bio_frac)[None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0].numpy()
        else:
            bio_sm = _fallback_biomes(raw_height, bp["lat_cont"])

        r_thresh = float(pcfg["river_thresh_km2"]) * (0.65 if world_scale < 0.6 else 1.0)
        hydro = solve_hydrology(
            raw_height, bio_sm,
            px_size_m=px_size_m,
            river_thresh_km2=r_thresh,
            lake_min_depth_m=float(pcfg["lake_min_depth_m"]),
        )
        _check_cancel(cancel_event)
        height_m = hydro["height_m"]
        ocean_mask = hydro["ocean_mask"]
        lake_mask = hydro["lake_mask"]
        river_alpha = hydro["river_alpha"]

        # Klíma-kontraszt + folyómenti zöldülés
        n_snow_m = float(pcfg.get("north_snow_boost_m", 650.0))
        snow_boost = smoothstep(1400.0, 2300.0, height_m + (-500.0 + (500.0 + n_snow_m) * bp["lat_cont"]))
        bio_adj = bio_sm.copy()
        bio_adj[4] = np.maximum(bio_adj[4], 0.85 * snow_boost)
        arid = float(pcfg.get("south_arid", 0.0))
        if arid > 0.0:
            dry_w = arid * bp["south_mask"] * (1.0 - snow_boost)
            bio_adj[0] *= (1.0 - 0.72 * dry_w)
            bio_adj[2] *= (1.0 - 0.45 * dry_w)
            bio_adj[3] += 0.42 * dry_w
            bio_adj[1] += 0.22 * dry_w
        riparian = F.avg_pool2d(F.pad(torch.from_numpy(river_alpha)[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0].numpy()
        bio_adj[0] += 0.25 * riparian * (1.0 - snow_boost)
        bio_adj[1] += 0.15 * riparian * (1.0 - snow_boost)
        biome_idx = bio_adj.argmax(0)

        land_mask = ~ocean_mask
        _, n_islands, isl_areas = connected_components_bool(land_mask, min_area=1)
        land_px = max(int(land_mask.sum()), 1)
        isl_areas_sorted = sorted(isl_areas, reverse=True)
        n_major_cont = sum(1 for a in isl_areas_sorted if a >= 0.05 * land_px)

        _emit(94.0, "render", "Térképek és 16-bites heightmap renderelése...", eta_s=0.8)
        hs_world = np.where(ocean_mask, 0.72, hillshade(height_m, cell=px_size_m, exag=4.2))
        shaded_rgb = render_shaded_world(height_m, ocean_mask, lake_mask, river_alpha, px_size_m)
        atlas_rgb = render_atlas_map(height_m, ocean_mask, lake_mask, river_alpha, biome_idx, px_size_m)

        fresh_rgb = np.array([0.16, 0.45, 0.78], dtype=np.float32)
        sea_bio_rgb = np.array([0.13, 0.30, 0.48], dtype=np.float32)
        biome_rgb = np.clip(BIO_COLORS[biome_idx] * (0.38 + 0.85 * hs_world[..., None]), 0, 1)
        biome_rgb = np.where(ocean_mask[..., None], sea_bio_rgb * (0.75 + 0.3 * hs_world[..., None]), biome_rgb)
        biome_rgb = np.where(lake_mask[..., None], fresh_rgb * (0.8 + 0.25 * hs_world[..., None]), biome_rgb)
        biome_rgb = (1.0 - river_alpha[..., None]) * biome_rgb + river_alpha[..., None] * fresh_rgb

        min_m, max_m = float(height_m.min()), max(float(height_m.max()), 1.0)
        h16_full = ((height_m - min_m) / max(max_m - min_m, 1.0) * 65535).round().astype(np.uint16)
        Image.fromarray(h16_full).save(out_dir / "world_heightmap_16bit.png")
        Image.fromarray((hs_world * 255).astype(np.uint8)).save(out_dir / "world_hillshade.png")
        Image.fromarray((shaded_rgb * 255).astype(np.uint8)).save(out_dir / "world_shaded.png")
        Image.fromarray((atlas_rgb * 255).astype(np.uint8)).save(out_dir / "world_atlas.png")
        Image.fromarray((biome_rgb * 255).astype(np.uint8)).save(out_dir / "world_biome.png")
        (out_dir / "world_blueprint.png").write_bytes(render_blueprint_preview(bp, px_size_m=px_size_m))

        # Hidrológiai vízgyűjtő ábra
        fig_h, ax_h = plt.subplots(figsize=(8, 6), dpi=130)
        log_acc = np.log10(np.maximum(hydro["acc_km2"], 0.1))
        cmap_flow = plt.get_cmap("YlGnBu").copy()
        cmap_flow.set_bad("#16324a")
        ax_h.imshow(np.ma.masked_where(ocean_mask, log_acc), cmap=cmap_flow)
        ax_h.axis("off")
        plt.tight_layout(pad=0.0)
        plt.savefig(out_dir / "world_hydrology.png", dpi=130, bbox_inches="tight", pad_inches=0)
        plt.close(fig_h)

        land_biomes_pct = {BIO_NAMES[k]: round(100.0 * float((biome_idx[land_mask] == k).mean()), 1) for k in range(K)}
        gen_time_s = round(time.time() - t0, 2)

        meta_out = {
            "model_name": model_name,
            "source": source_label,
            "seed": seed_w,
            "min_m": round(min_m, 1),
            "max_m": round(max_m, 1),
            "sea_level_m": 0.0,
            "px_size_m": px_size_m,
            "size_px": [int(H_W), int(W_W)],
            "biome_names": BIO_NAMES + ["óceán", "folyó", "tó"],
            "credits": "SRTM data courtesy of the U.S. Geological Survey; AWS Terrain Tiles; ESA WorldCover 2021 (CC BY 4.0).",
        }
        stats_out = {
            "model_name": model_name,
            "source": source_label,
            "generation_time_s": gen_time_s,
            "size_px": [int(H_W), int(W_W)],
            "size_km": [round(H_W * px_size_m / 1000.0, 1), round(W_W * px_size_m / 1000.0, 1)],
            "grid_cells": [int(gh), int(gw)],
            "elevation": {
                "min_m": round(min_m, 1),
                "max_m": round(max_m, 1),
                "land_mean_m": round(float(height_m[land_mask].mean()) if land_mask.any() else 0.0, 1),
                "land_p95_m": round(float(np.quantile(height_m[land_mask], 0.95)) if land_mask.any() else 0.0, 1),
            },
            "geography": {
                "land_fraction_pct": round(100.0 * float(land_mask.mean()), 1),
                "n_islands_total": int(n_islands),
                "n_major_continents": int(n_major_cont),
            },
            "hydrology": {
                "river_length_km": hydro["river_length_km"],
                "n_lakes": hydro["n_lakes"],
                "n_river_mouths": hydro["n_river_mouths"],
                "max_discharge_km2": hydro["max_discharge_km2"],
                "monotonic_pct": hydro["monotonic_pct"],
                "sea_connected_pct": hydro["sea_connected_pct"],
            },
            "biomes_on_land_pct": land_biomes_pct,
        }
        (out_dir / "world_meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False))
        (out_dir / "world_stats.json").write_text(json.dumps(stats_out, indent=2, ensure_ascii=False))
        return stats_out
    except GenerationCancelled:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
