# %% [markdown]
# # Valós terepből tanuló világgenerátor – feltételes DDPM + Kontinens- & Hidrológiai Motor
#
# **Egyetlen, önálló Google Colab notebook**: minden telepítés, adatletöltés, előfeldolgozás,
# tanítás, kiértékelés, kontinens-szintézis, összekötött folyóhálózat-építés, statisztika és export
# ebben a fájlban található.
#
# ### Motiváció és újdonságok (v3 – Colab Pro / L4 kiadás)
# A modell **valódi földi domborzaton és műholdas földborításon** tanulja meg a hegyek, völgyek,
# partvidékek és élőhelyek természetes összhangját (`"full"`: `32×32` ablak `~306 m/px`-en;
# `"full-hd"`: `64×64` ablak `~153 m/px`-en), majd átfedéses diffúzióval (**MultiDiffusion**)
# egész **kontinenseket és óceánokat** épít:
#
# * **Feltétel (36 osztály):** *domborzat-osztály* (síkság / dombság / hegység / magashegység)
#   × *szélességi sáv* (trópusi / mérsékelt / boreális) × *magassági sáv* (alföld / közép / magas).
# * **L4 optimalizáció:** automatikus `bfloat16`/`fp16` vegyes pontosság, nagyobb batch (`bs=128`),
#   parti ablakok bevonása, darabolt (OOM-mentes) MultiDiffusion, valamint `"full-hd"` (`Z=10`, `64×64` px) mód.
# * **Kontinens- és szigetvilág-tervező (Game of Thrones / fantasy atlasz stílus):**
#   óceán által határolt főkontinens, szigetek, öblök, tektonikus hegyláncok és északról délre
#   változó klímaöv (boreális észak → mérsékelt közép → trópusi/száraz dél). Több előre definiált
#   konfiguráció (`got_continent`, `twin_continents`, `archipelago`, `highland_inland_sea`).
# * **Fizikai hidrológia (összekötött folyók és tavak):** Priority-Flood mélyedésfeltöltés,
#   természetes tavak megőrzése, D8 vízhozam-felhalmozás (a hó/erdő/csapadék alapján), völgybevágás
#   és 100%-ban lefelé, az óceánig vezető folyóhálózat.
# * **Teljes körű statisztika és export:** minden metrika (`run_summary.json`, `world_stats.json`)
#   és nagy felbontású térkép/atlasz a Drive `worldgen/outputs` mappájába mentődik.
#
# ### Valós, nyílt adatforrások és kreditek
# * **Domborzat:** AWS Terrain Tiles (Terrarium PNG, SRTM/GMTED/3DEP alapú), anonim HTTP-n.
#   *SRTM data courtesy of the U.S. Geological Survey.*
#   Attribúció: <https://github.com/tilezen/joerd/blob/master/docs/attribution.md> ·
#   Adat: <https://registry.opendata.aws/terrain-tiles/>.
# * **Bióm / földborítás:** ESA WorldCover 2021 (10 m, CC BY 4.0, COG, anonim S3 range-olvasás).
#   *© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed
#   by ESA WorldCover consortium* (CC BY 4.0): <https://esa-worldcover.org>.
#
# ### Futtatás
# * Google Colab: `Runtime → Change runtime type → GPU` (pl. **L4 22 GB** vagy T4), majd `Runtime → Run all`.
# * Gyors próba (~2–3 perc): állítsd a konfigurációs (2. kód) cellában `MODE` értékét `"smoke"`-ra.
# * Teljes futás (`"full"`): `Z=9` (`306 m/px`, `32×32` ablak), 20 000 lépés (~35–45 perc L4-en) → `784×1040 px`.
# * Nagy felbontású kiadás (`"full-hd"`): `Z=10` (`153 m/px`, `64×64` ablak, ~`38 M` U-Net), 30 000 lépés → `1568×2080 px` (2K)!

# %%
# 1) Telepítés.
import importlib
import subprocess
import sys

for module, pip_name in {"numpy": "numpy", "PIL": "pillow", "requests": "requests",
                         "matplotlib": "matplotlib", "torch": "torch", "tqdm": "tqdm",
                         "rasterio": "rasterio"}.items():
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

# %%
# 2) Beállítások és konfigurációk
from collections import deque
import copy
import heapq
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

SHOW_PLOTS = "google.colab" in sys.modules  # Colabban megjelennek a diagramok; lokális scriptként csak fájlba ment
if not SHOW_PLOTS:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
if not SHOW_PLOTS:
    plt.ioff()


def finish_fig(fig=None):
    """Megjeleníti vagy bezárja az ábrát a SHOW_PLOTS beállítás szerint (ne akadjon meg / ne ugorjon fel)."""
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig if fig is not None else "all")
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

MODE = "full"  # "smoke" = ~2-3 perc, "full" = L4 306m/px (784×1040), "full-hd" = L4 153m/px 2K (1568×2080)

CFG = {
    "smoke": dict(
        z=9, px_size_m=306.0, win=32, stride=16, sub=4, ch=(64, 128, 256, 256),
        n_coords=150, steps=300, bs=64, lr=2e-4, cap=300, n_eval=8,
        s_steps=30, patch_bs=128, world_scale=0.38,
        presets=["got_continent"],
    ),
    "full": dict(
        z=9, px_size_m=306.0, win=32, stride=16, sub=4, ch=(64, 128, 256, 256),
        n_coords=2000, steps=20000, bs=128, lr=2.5e-4, cap=4000, n_eval=24,
        s_steps=50, patch_bs=256, world_scale=1.0,
        presets=["got_continent", "twin_continents", "archipelago", "highland_inland_sea"],
    ),
    "full-hd": dict(
        z=10, px_size_m=153.0, win=64, stride=32, sub=2, ch=(64, 128, 256, 384),
        n_coords=12000, steps=30000, bs=128, lr=2.5e-4, cap=4000, n_eval=24,
        s_steps=80, patch_bs=128, world_scale=1.0,
        presets=["got_continent", "twin_continents", "archipelago", "highland_inland_sea"],
    ),
}[MODE]

# Több választható világ-konfiguráció (paraméterezhető klíma-kontraszttal és regionális hegyláncokkal)
WORLD_PRESETS = {
    "got_continent": dict(
        title="Trónok harca stílusú főkontinens (fagyos észak + középső folyóvidék + száraz dél)",
        grid=(48, 64),     # full: 784×1040 px | full-hd: 1568×2080 px (~240×318 km)
        seed=42,
        w_rel=0.75,
        w_bio=1.0,
        river_thresh_km2=85.0,
        lake_min_depth_m=24.0,
        north_ridge_m=1200.0,     # Északi fagyos hegység (Frostfangs jelleg)
        south_ridge_m=550.0,      # Déli határhegység (Vörös-hegység jelleg)
        north_snow_boost_m=1050.0,# Alacsonyabb északi hóhatár (havasabb Észak)
        south_arid=0.55,          # Szárazabb/kopárabb déli félsziget (Dorne jelleg, folyóvölgyek zöldek)
        lat_bands=(-0.22, 0.32),  # Tágabb északi boreális zóna
    ),
    "twin_continents": dict(
        title="Ikrek kontinens (Nyugati + Keleti földrész, Keskeny-tenger)",
        grid=(40, 64),     # full: 656×1040 px | full-hd: 1312×2080 px (~201×318 km)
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
        grid=(36, 48),     # full: 592×784 px | full-hd: 1184×1568 px (~181×240 km)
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
        title="Gyűrűs felföld belső tengerrel és tengerszorossal",
        grid=(36, 48),     # full: 592×784 px | full-hd: 1184×1568 px (~181×240 km)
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

# Opcionális felülbírálás (None = a MODE alapértelmezett listáját használja; pl. ["got_continent"])
GENERATE_PRESETS = None

Z = CFG["z"]               # zoom: 9 (~306 m/px) vagy 10 (~153 m/px)
PX_SIZE_M = CFG["px_size_m"]
WIN = CFG["win"]           # ablakméret (32 vagy 64 px)
STRIDE = CFG["stride"]     # MultiDiffusion átfedési lépésköz (16 vagy 32 px)
SUB = CFG["sub"]           # WorldCover COG oversampling (76 m-es felbontáshoz)
T = 400           # diffúziós lépések
N_REL, N_LAT, N_ELV = 4, 3, 3
N_CLS = N_REL * N_LAT * N_ELV
ELV_EDGES = [500.0, 1500.0]   # m: az ablak átlagmagassága -> alföld / közép / magas sáv
S0, DMAX = 100.0, 2000.0     # asinh-skála: globális, rögzített (nem tile-onkénti min-max!)
A_NORM = math.asinh(DMAX / S0)
SEED = 0

IN_COLAB = "google.colab" in sys.modules
WORK = Path("/content/worldgen") if IN_COLAB else Path("data")
# A nyers PNG csempéket Colabban a gyors helyi SSD-n tartjuk (Drive FUSE-on lassú a sok kis fájl)
RAW = Path("/content/worldgen/raw") if IN_COLAB else WORK / "raw"
if IN_COLAB:
    try:  # A kész .npz, checkpoint, statisztikák és képek Drive-ra mennek, hogy ne vesszenek el
        from google.colab import drive
        drive.mount("/content/drive")
        WORK = Path("/content/drive/MyDrive/worldgen")
    except Exception as e:
        print("Drive nem csatolható, helyi tárolót használunk:", e)
OUT = WORK / "outputs"
for p in (RAW, OUT, OUT / "worlds"):
    p.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0
torch.manual_seed(SEED)
np.random.seed(SEED)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

GPU_NAME = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
print(f"Mód: {MODE} | eszköz: {device} ({GPU_NAME}, {VRAM_GB:.1f} GB VRAM) | autocast: {AMP_DTYPE}")
print("Munkakönyvtár:", WORK.resolve())

RUN_STATS = {
    "version": "v3",
    "mode": MODE,
    "env": {
        "device": str(device),
        "gpu_name": GPU_NAME,
        "vram_gb": round(VRAM_GB, 2),
        "amp_dtype": str(AMP_DTYPE),
        "in_colab": IN_COLAB,
    },
    "config": CFG,
}

# %% [markdown]
# ## 3) Adatépítés: Terrarium-csempék + ESA WorldCover letöltése
#
# A Terrarium PNG a magasságot RGB-be kódolja: `h = R·256 + G + B/256 − 32768` (méter).
# Véletlen `z=9` (`"full"`) vagy `z=10` (`"full-hd"`) csempéket töltünk le, a tiszta óceánokat kiszűrjük, de a **partvidéki ablakokat
# (legfeljebb 45% tenger)** megtartjuk, így a háló valódi partvonalakat, öblöket és torkolatokat is lát.

# %%
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def tile_lat(y_float, z):
    """Szélesség fokban, a (törtrészes) csempe-y koordinátához."""
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y_float / 2 ** z))))


def decode_terrarium(rgb):
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    return r * 256.0 + g + b / 256.0 - 32768.0


def fetch_tile(z, x, y):
    path = RAW / str(z) / str(x) / f"{y}.png"
    if path.exists():
        data = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                resp = requests.get(URL.format(z=z, x=x, y=y), timeout=30)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                data = resp.content
                break
            except requests.RequestException:
                if attempt == 2:
                    return None
                time.sleep(1 + attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return decode_terrarium(np.array(Image.open(BytesIO(data)).convert("RGB")))


# ESA WorldCover 2021 (v200, 10 m, CC BY 4.0): 3°×3°-os COG csempék, anonim HTTP-olvasás (range request).
# A 11 osztályt 6 „bióm-csoportra” vonjuk össze; csatornánként a csoport **aránya** a kimeneti pixelben (~306 m vagy ~153 m).
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
BIO_NAMES = ["erdő", "cserje/gyep", "szántó/épített", "kopár", "hó/jég", "víz/vizes élőhely"]
BIO_GROUPS = [(10,), (20, 30), (40, 50), (60, 100), (70,), (80, 90, 95)]
K = len(BIO_NAMES)
BIO_COLORS = np.array([(45, 106, 47), (169, 184, 106), (217, 196, 106),
                       (181, 154, 120), (242, 246, 250), (59, 120, 196)], np.float32) / 255


def wc_tile_name(lat, lon):
    la, lo = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def fetch_biome(z, x, y):
    """(K, 256, 256) uint8 arány-térkép (0..255) a z/x/y csempére, vagy None, ha nincs WorldCover-adat."""
    import rasterio
    from rasterio.windows import from_bounds
    n = 2 ** z
    lon0, lon1 = x / n * 360 - 180, (x + 1) / n * 360 - 180
    lat1, lat0 = tile_lat(y, z), tile_lat(y + 1, z)
    names = {wc_tile_name(a, b) for a in (lat0, lat1) for b in (lon0, lon1)}
    out = None
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1"):
        for nm in names:
            try:
                with rasterio.open(WC_URL.format(name=nm)) as ds:
                    a = ds.read(1, window=from_bounds(lon0, lat0, lon1, lat1, ds.transform),
                                out_shape=(256 * SUB, 256 * SUB), boundless=True, fill_value=0)
            except Exception:
                continue
            out = a if out is None else np.where(out == 0, a, out)
    if out is None or (out == 0).mean() > 0.65:
        return None
    blocks = out.reshape(256, SUB, 256, SUB)
    frac = np.stack([np.isin(blocks, g).mean((1, 3)) for g in BIO_GROUPS])
    return (frac * 255).round().astype(np.uint8)


def sample_coords(n, z, lat_range=(-56.0, 70.0), seed=0):
    rng = np.random.default_rng(seed)
    _, y_top = lonlat_to_tile(0, lat_range[1], z)
    _, y_bot = lonlat_to_tile(0, lat_range[0], z)
    xs = rng.integers(0, 2 ** z, n)
    ys = rng.integers(y_top, y_bot + 1, n)
    return sorted({(int(x), int(y)) for x, y in zip(xs, ys)})


# Ellenőrzés: ismert csúcs magassága (a dekódolás helyes-e?)
x_, y_ = lonlat_to_tile(6.8652, 45.8326, 11)
h_ = fetch_tile(11, x_, y_)
assert h_ is not None, "Nem sikerült letölteni a Mont Blanc ellenőrző csempét!"
print(f"Mont Blanc csempe max: {h_.max():.0f} m (hivatalos: 4806 m)")
assert 4500 < h_.max() < 4900, "A Terrarium-dekódolás nem stimmel!"

# %%
CACHE_NPZ = WORK / f"windows_z{Z}_w{WIN}_n{CFG['n_coords']}_wc_v2.npz"
LEGACY_NPZ = WORK / f"windows_z{Z}_n{CFG['n_coords']}_wc_v2.npz"
if not CACHE_NPZ.exists() and WIN == 32 and LEGACY_NPZ.exists():
    CACHE_NPZ = LEGACY_NPZ

if CACHE_NPZ.exists():
    d = np.load(CACHE_NPZ)
    W_ALL, BIO_ALL, LAT_ALL, TX_ALL, TY_ALL = d["w"], d["bio"], d["lat"], d["tx"], d["ty"]
    print("Betöltve a gyorsítótárból:", CACHE_NPZ)
else:
    coords = sample_coords(CFG["n_coords"], Z, seed=SEED)
    t0 = time.time()
    with ThreadPoolExecutor(24) as ex:
        tiles = list(tqdm(ex.map(lambda c: fetch_tile(Z, *c), coords), total=len(coords), desc="csempék letöltése"))
    print(f"{len(coords)} csempe letöltve/ellenőrizve {time.time() - t0:.0f} s alatt")

    land = [(c, h) for c, h in zip(coords, tiles) if h is not None and (h <= 0).mean() <= 0.65]
    n_ocean = len(coords) - len(land)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        bios = list(tqdm(ex.map(lambda ch: fetch_biome(Z, *ch[0]), land), total=len(land), desc="WorldCover olvasás"))
    print(f"{len(land)} csempe bióm-térképe {time.time() - t0:.0f} s alatt")

    ws, bs, lats, txs, tys = [], [], [], [], []
    n_nobio = 0
    for ((tx, ty), h), bio in tqdm(list(zip(land, bios)), desc="ablakok készítése"):
        if bio is None:
            n_nobio += 1
            continue
        for i in range(h.shape[0] // WIN):
            for j in range(h.shape[1] // WIN):
                win = h[i * WIN:(i + 1) * WIN, j * WIN:(j + 1) * WIN]
                if (win <= 0).mean() > 0.45:   # tiszta tenger kizárva, de partvidék megtartva
                    continue
                ws.append(np.clip(win, 0, None).round().astype(np.int16))
                bs.append(bio[:, i * WIN:(i + 1) * WIN, j * WIN:(j + 1) * WIN])
                lats.append(tile_lat(ty + (i + 0.5) * WIN / 256, Z))
                txs.append(tx)
                tys.append(ty)
    W_ALL = np.stack(ws)
    BIO_ALL = np.stack(bs)
    LAT_ALL, TX_ALL, TY_ALL = (np.array(a) for a in (lats, txs, tys))
    np.savez_compressed(CACHE_NPZ, w=W_ALL, bio=BIO_ALL, lat=LAT_ALL, tx=TX_ALL, ty=TY_ALL)
    print(f"Óceáni csempe kiszűrve: {n_ocean}; WorldCover nélküli: {n_nobio}; mentve: {CACHE_NPZ}")

mean_bio_all = {n: round(float(v), 4) for n, v in zip(BIO_NAMES, BIO_ALL.mean((0, 2, 3)) / 255.0)}
print("Ablakok:", W_ALL.shape, "| magasság min/medián/max:",
      int(W_ALL.min()), int(np.median(W_ALL)), int(W_ALL.max()), "m")
print("Átlagos bióm-arány:", mean_bio_all)

# %% [markdown]
# ## 4) Feltételek, kiegyensúlyozás, térbeli train/val split
#
# * **domborzat-osztály**: az ablak magasság-szórása (kvartilisek) – 4 osztály (sík / domb / hegy / magashegy)
# * **szélességi sáv**: `|lat| < 23,5°` trópusi; `< 50°` mérsékelt; fölötte boreális
# * **magassági sáv**: az ablak átlagmagassága `< 500 m` / `500–1500 m` / `> 1500 m`
# * **Osztályonként plafon (`cap`)** + **Térbeli split** (`8×8` csempés blokkok, ~10% validáció)
# * **Globális `asinh`-normalizálás**: rögzített skála (`S0=100 m`, `DMAX=2000 m`)

# %%
STD_ALL = W_ALL.reshape(len(W_ALL), -1).astype(np.float32).std(1)
REL_EDGES = np.quantile(STD_ALL, [0.25, 0.5, 0.75])
REL_ALL = np.digitize(STD_ALL, REL_EDGES)
LATB_ALL = np.digitize(np.abs(LAT_ALL), [23.5, 50.0])
MEAN_ALL = W_ALL.reshape(len(W_ALL), -1).astype(np.float32).mean(1)
ELV_ALL = np.digitize(MEAN_ALL, ELV_EDGES)


def cls_of(r, l, e):
    return (r * N_LAT + l) * N_ELV + e


CLS_ALL = cls_of(REL_ALL, LATB_ALL, ELV_ALL)

rng = np.random.default_rng(SEED)
keep = []
for c in range(N_CLS):
    idx = np.where(CLS_ALL == c)[0]
    rng.shuffle(idx)
    keep.append(idx[:CFG["cap"]])
keep = np.sort(np.concatenate(keep))

block = ((TX_ALL // 8) * 73856093 ^ (TY_ALL // 8) * 19349663) % 10
is_val = np.zeros(len(W_ALL), bool)
is_val[keep] = block[keep] == 0
is_train = np.zeros(len(W_ALL), bool)
is_train[keep] = block[keep] != 0

print("Szórás-küszöbök (m):", REL_EDGES.round(1))
print("Ablak / osztály (train):", np.bincount(CLS_ALL[is_train], minlength=N_CLS))
print("Train:", int(is_train.sum()), "| val:", int(is_val.sum()))
CLS_NAMES = [f"{r}-{l}-{e}" for r in ("sík", "domb", "hegy", "magashegy")
             for l in ("trop", "mérs", "bor") for e in ("alf", "köz", "mag")]
CNT = np.bincount(CLS_ALL[is_train], minlength=N_CLS)
MAIN = np.array([[cls_of(r, l, int(np.argmax([CNT[cls_of(r, l, e)] for e in range(N_ELV)])))
                  for l in range(N_LAT)] for r in range(N_REL)])
EVAL_CLS = [c for c in range(N_CLS) if (is_val & (CLS_ALL == c)).sum() >= 8]
if not EVAL_CLS:
    EVAL_CLS = [int(c) for c in np.argsort(-np.bincount(CLS_ALL[is_val], minlength=N_CLS))[:3]]

RUN_STATS["dataset"] = {
    "n_windows_total": int(len(W_ALL)),
    "n_train": int(is_train.sum()),
    "n_val": int(is_val.sum()),
    "height_min_m": float(W_ALL.min()),
    "height_median_m": float(np.median(W_ALL)),
    "height_max_m": float(W_ALL.max()),
    "rel_std_thresholds_m": [round(float(x), 2) for x in REL_EDGES],
    "mean_biome_frac": mean_bio_all,
    "train_class_counts": {CLS_NAMES[i]: int(CNT[i]) for i in range(N_CLS)},
}


def normalize(w):
    """Relief (tile-átlag nélkül) -> [-1, 1] globális asinh-skálával."""
    d = w.astype(np.float32) - w.astype(np.float32).mean(axis=(-2, -1), keepdims=True)
    return np.clip(np.arcsinh(d / S0) / A_NORM, -1, 1)


def denormalize(x):
    return S0 * np.sinh(np.asarray(x) * A_NORM)


X_TRAIN = torch.from_numpy(normalize(W_ALL[is_train])).unsqueeze(1).to(device).half()
Y_TRAIN = torch.from_numpy(CLS_ALL[is_train]).long().to(device)
X_VAL = torch.from_numpy(normalize(W_ALL[is_val])).unsqueeze(1).to(device).half()
Y_VAL = torch.from_numpy(CLS_ALL[is_val]).long().to(device)
B_TRAIN = torch.from_numpy(BIO_ALL[is_train]).to(device)
B_VAL = torch.from_numpy(BIO_ALL[is_val]).to(device)
C_TOT = 1 + K


def bio_to_x(b):
    return b.float() / 255.0 * 2 - 1


def decode_biomes(x_bio):
    """[-1, 1] diffúziós bióm-csatornák -> [0, 1] szimplex-normalizált arányok (összeg = 1)."""
    b = np.clip((np.asarray(x_bio, dtype=np.float32) + 1.0) * 0.5, 0.0, 1.0)
    axis = -3 if b.ndim >= 3 else 0
    return b / np.maximum(b.sum(axis=axis, keepdims=True), 1e-6)

# %% [markdown]
# ## 5) Vizualizáció: hillshade + eloszlások

# %%
def hillshade(h, cell=PX_SIZE_M, azimuth=315.0, altitude=40.0, exag=3.0):
    gy, gx = np.gradient(h.astype(np.float32) * exag, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)
    zen, az = math.radians(90 - altitude), math.radians(azimuth)
    hs = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def show_grid(rows, titles, fname=None, size=1.5):
    ncols = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(size * ncols, size * len(rows)))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for r, imgs in enumerate(rows):
        for c, im in enumerate(imgs):
            axes[r, c].imshow(hillshade(im), cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(titles[r], fontsize=8, loc="left")
    plt.tight_layout()
    if fname:
        plt.savefig(OUT / fname, dpi=120)
    finish_fig(fig)


rows, titles = [], []
for c in MAIN.ravel():
    idx = np.where(is_train & (CLS_ALL == c))[0][:6]
    if len(idx):
        rows.append([denormalize(normalize(W_ALL[i])) for i in idx])
        titles.append(f"valós – {CLS_NAMES[c]}")
show_grid(rows, titles, "real_samples.png")

fig, ax = plt.subplots(1, 3, figsize=(13, 3))
ax[0].hist(STD_ALL, 80); ax[0].set_title("ablak-szórás (m)"); ax[0].set_yscale("log")
ax[1].hist(MEAN_ALL, 80); ax[1].set_title("ablak-átlagmagasság (m)")
ax[2].hist(np.abs(LAT_ALL), 60); ax[2].set_title("|szélesség| (°)")
plt.tight_layout(); plt.savefig(OUT / "data_stats.png", dpi=120); finish_fig()

# %% [markdown]
# ## 6) Modell: U-Net (GroupNorm, GELU, szinusz-embedding, Attention, CFG)

# %%
class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.gelu(self.n1(x)))
        h = h + self.e(e)[:, :, None, None]
        h = self.c2(F.gelu(self.n2(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.o = nn.Conv2d(c, c, 1)

    def forward(self, x, e=None):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).transpose(2, 3).unbind(1)
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.o(h.transpose(1, 2).reshape(B, C, H, W))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x, e=None):
        return self.c(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, e=None):
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, n_cls, ch=(64, 128, 256, 256), emb=256, in_ch=1):
        super().__init__()
        self.n_cls = n_cls
        self.t_emb = nn.Sequential(SinEmb(emb), nn.Linear(emb, emb), nn.GELU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(n_cls + 1, emb)
        self.inc = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.downs, skips, c = nn.ModuleList(), [ch[0]], ch[0]
        for i, co in enumerate(ch):
            for _ in range(2):
                self.downs.append(ResBlock(c, co, emb)); c = co; skips.append(c)
            if i < len(ch) - 1:
                self.downs.append(Down(c)); skips.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb), Attn(c), ResBlock(c, c, emb)])
        self.ups = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(3):
                self.ups.append(ResBlock(c + skips.pop(), co, emb)); c = co
            if i > 0:
                self.ups.append(Up(c))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, in_ch, 3, padding=1))

    def forward(self, x, t, y):
        e = self.t_emb(t) + self.c_emb(y)
        h = self.inc(x)
        hs = [h]
        for m in self.downs:
            h = m(h, e); hs.append(h)
        for m in self.mid:
            h = m(h, e)
        for m in self.ups:
            if isinstance(m, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = m(h, e)
        return self.out(h)


model = UNet(N_CLS, ch=CFG["ch"], in_ch=C_TOT).to(device)
N_PARAMS_M = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Paraméterek: {N_PARAMS_M:.1f} M")

# %% [markdown]
# ## 7) Diffúzió (koszinusz zajütemezés) és tanítás
# Zaj-előrejelzés (ε-predikció, 2×-es domborzati csatornasúllyal a síkságok mikrozajának tisztítására) + EMA-súlyok. A checkpoint Drive-ra mentődik.

# %%
def cosine_alpha_bar(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(1e-5, 0.999)
    return betas.float()


betas = cosine_alpha_bar(T).to(device)
alphas = 1 - betas
abar = torch.cumprod(alphas, 0)


def q_sample(x0, t, noise):
    a = abar[t][:, None, None, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


def get_batch(bs):
    i = torch.randint(0, len(X_TRAIN), (bs,), device=device)
    x, y = torch.cat([X_TRAIN[i].float(), bio_to_x(B_TRAIN[i])], 1), Y_TRAIN[i]
    k = int(torch.randint(0, 4, ()))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(()) < 0.5:
        x = x.flip(3)
    return x, y


CKPT = WORK / ("unet_full-hd_v3.pt" if MODE == "full-hd" else f"unet_{MODE}_v2.pt")
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)
use_scaler = (device.type == "cuda" and AMP_DTYPE == torch.float16)
scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
step, losses = 0, []
if CKPT.exists():
    ck = torch.load(CKPT, map_location=device)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"]); step, losses = ck["step"], ck["losses"]
    print("Folytatás a checkpointból, lépés:", step)

P_UNCOND, EMA_DECAY = 0.15, 0.9993
WARMUP_STEPS = min(500, max(1, CFG["steps"] // 20))
# A domborzat-csatorna (ch 0) nagyobb súlyt kap a 6 bióm-csatornához képest, hogy a síkságok mikrozaja is tisztán letisztuljon
CH_W = torch.tensor([2.0] + [1.0] * K, device=device, dtype=torch.float32)
CH_W = (CH_W / CH_W.mean()).view(1, C_TOT, 1, 1)
t0 = time.time()
n0 = len(losses)
model.train()
try:
    while step < CFG["steps"]:
        warmup = min(1.0, (step + 1) / WARMUP_STEPS)
        lr_cur = CFG["lr"] * warmup * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / CFG["steps"])))
        for g in opt.param_groups:
            g["lr"] = lr_cur
        x0, y = get_batch(CFG["bs"])
        y = torch.where(torch.rand(len(y), device=device) < P_UNCOND, torch.full_like(y, N_CLS), y)
        t = torch.randint(0, T, (len(x0),), device=device)
        noise = torch.randn_like(x0)
        with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda"):
            pred = model(q_sample(x0, t, noise), t, y)
            loss = ((pred - noise) ** 2 * CH_W).mean()
        opt.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            d = min(EMA_DECAY, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - d)
        losses.append(float(loss.item()))
        step += 1
        if step in (1, 10, 50) or step % 200 == 0 or step == CFG["steps"]:
            el = time.time() - t0
            dn = max(len(losses) - n0, 1)
            print(f"lépés {step}/{CFG['steps']}  loss {np.mean(losses[-100:]):.4f}  "
                  f"{el:.0f} s  ({el / dn:.3f} s/lépés, hátra ~{el / dn * (CFG['steps'] - step) / 60:.1f} perc)",
                  flush=True)
        if step % 2000 == 0 or step == CFG["steps"]:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            step=step, losses=losses), CKPT)
except KeyboardInterrupt:
    print(f"\nMegszakítva {step}. lépésnél, checkpoint mentése...")
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                    step=step, losses=losses), CKPT)
train_time_s = time.time() - t0
model.eval()

RUN_STATS["training"] = {
    "params_m": round(N_PARAMS_M, 2),
    "step": int(step),
    "target_steps": int(CFG["steps"]),
    "final_loss_ma100": round(float(np.mean(losses[-100:])), 5) if losses else None,
    "train_session_time_s": round(train_time_s, 1),
}

if len(losses) >= 20:
    win_ma = min(100, len(losses))
    plt.figure(figsize=(6, 3))
    plt.plot(np.convolve(losses, np.ones(win_ma) / win_ma, "valid"))
    plt.yscale("log"); plt.title("train loss (mozgóátlag)"); plt.xlabel("lépés")
    plt.tight_layout(); plt.savefig(OUT / "loss.png", dpi=120); finish_fig()

# %% [markdown]
# ## 8) Mintavétel CFG-vel

# %%
@torch.no_grad()
def eps_cfg(net, x, t, y, w):
    if isinstance(w, (int, float)) and w == 0:
        return net(x, t, y).float()
    n = len(x)
    e = net(torch.cat([x, x]), torch.cat([t, t]),
            torch.cat([y, torch.full_like(y, N_CLS)])).float()
    return (1 + w) * e[:n] - w * e[n:]


def wvec(w_rel, w_bio):
    if w_bio is None or w_bio == w_rel:
        return w_rel
    return torch.tensor([w_rel] + [w_bio] * K, device=device).view(1, -1, 1, 1)


S_STEPS = CFG["s_steps"]
TS = np.linspace(T - 1, 0, S_STEPS).round().astype(int)
PAIRS = list(zip(TS, list(TS[1:]) + [-1]))


def ddim_step(x, eps, t, t_prev, return_x0=False):
    a, ap = abar[t], (abar[t_prev] if t_prev >= 0 else torch.ones_like(abar[0]))
    x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
    eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
    x_next = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
    return (x_next, x0) if return_x0 else x_next


@torch.no_grad()
def sample_milestones(labels, w=0.7, seed=123, n_frames=6):
    """Visszaadja a kiválasztott osztályok DDIM mérföldkő-képeit (tényleges x_t állapotok a zajból tisztulásig)."""
    y = torch.as_tensor(labels, device=device).long()
    gen = torch.Generator(device).manual_seed(int(seed))
    x = torch.randn((len(y), C_TOT, WIN, WIN), device=device, generator=gen)
    wg = wvec(w, None)
    snap_idx = sorted({min(len(PAIRS) - 1, max(0, int(round((len(PAIRS) - 1) * f)))) for f in (0.35, 0.68, 0.85, 0.94, 1.0)})
    frames = [(f"zaj (t={int(TS[0])})", x.cpu().numpy())]
    for i, (t, t_prev) in enumerate(PAIRS):
        tt = torch.full((len(y),), t, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda"):
            eps = eps_cfg(ema, x, tt, y, wg)
        x = ddim_step(x, eps.float(), t, t_prev)
        if i in snap_idx:
            pct = int(round(100 * (i + 1) / len(PAIRS)))
            lbl = "kész (t=0)" if i == len(PAIRS) - 1 else f"{pct}% (t={t})"
            frames.append((lbl, x.cpu().numpy()))
    return frames


@torch.no_grad()
def sample(labels, w=0.7, seed=0, net=None, full=False, w_bio=None, patch_bs=None):
    net = net or ema
    patch_bs = patch_bs or CFG["patch_bs"]
    y_all = torch.as_tensor(labels, device=device).long()
    wg = wvec(w, w_bio)
    outs = []
    for s in range(0, len(y_all), patch_bs):
        y = y_all[s:s + patch_bs]
        gen = torch.Generator(device).manual_seed(int(seed) + s)
        x = torch.randn((len(y), C_TOT, WIN, WIN), device=device, generator=gen)
        for t, t_prev in tqdm(PAIRS, desc=f"mintavétel ({len(y)} db)", leave=False):
            tt = torch.full((len(y),), t, device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda"):
                eps = eps_cfg(net, x, tt, y, wg)
            x = ddim_step(x, eps.float(), t, t_prev)
        outs.append(x.cpu().numpy())
    x = np.concatenate(outs, axis=0)
    return x if full else x[:, 0]


t0 = time.time()
rows, titles = [], []
for c in tqdm(MAIN.ravel(), desc="osztályok"):
    rows.append([denormalize(s) for s in sample([c] * 6, w=0.7, seed=int(c))])
    titles.append(f"generált (w=0.7) – {CLS_NAMES[c]}")
print(f"{MAIN.size * 6} minta {time.time() - t0:.0f} s")
show_grid(rows, titles, "generated_samples.png")

ws = [0, 0.7, 1.5, 3.0]
rows, titles, cfg_sweep_stats = [], [], {}
for r in tqdm(range(N_REL), desc="CFG-sweep"):
    c = int(MAIN[r, 1])
    imgs = [denormalize(sample([c], w=w, seed=123)[0]) for w in ws]
    rows.append(imgs)
    titles.append(f"{CLS_NAMES[c]}:  w = " + " | ".join(map(str, ws)))
    cfg_sweep_stats[CLS_NAMES[c]] = {str(w): round(float(im.std()), 2) for w, im in zip(ws, imgs)}
show_grid(rows, titles, "cfg_sweep.png", size=2)

# Diffúziós mérföldkövek (hogyan tisztul ki a terep és bióm a zajból)
ms_cls = [int(MAIN[3, 1]), int(MAIN[2, 2]), int(MAIN[1, 0])]
ms_frames = sample_milestones(ms_cls, w=0.7, seed=123, n_frames=6)
fig_ms, ax_ms = plt.subplots(len(ms_cls), len(ms_frames), figsize=(2.3 * len(ms_frames), 2.1 * len(ms_cls)))
for r_i, c_id in enumerate(ms_cls):
    for c_i, (lbl, arr) in enumerate(ms_frames):
        ax_ms[r_i, c_i].imshow(hillshade(denormalize(np.clip(arr[r_i, 0], -1, 1))), cmap="gray", vmin=0, vmax=1)
        ax_ms[r_i, c_i].set_xticks([]); ax_ms[r_i, c_i].set_yticks([])
        for sp in ax_ms[r_i, c_i].spines.values():
            sp.set_visible(False)
        if r_i == 0:
            ax_ms[r_i, c_i].set_title(lbl, fontsize=9)
    ax_ms[r_i, 0].set_ylabel(CLS_NAMES[c_id], fontsize=9)
fig_ms.suptitle("Diffúziós mintavétel mérföldkövei (x_t → tiszta ablak-relief)", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "diffusion_steps_sample.png", dpi=130); finish_fig(fig_ms)

# %% [markdown]
# ## 9) Kiértékelés – számszerű és vizuális pontosság-elemzés

# %%
n_eval = CFG["n_eval"]
gen_all, gen_y = [], []
for c in tqdm(EVAL_CLS, desc="kiértékelő minták"):
    gen_all.append(sample([c] * n_eval, w=0.7, seed=1000 + c, full=True)); gen_y += [c] * n_eval
gen_all, gen_y = np.concatenate(gen_all), np.array(gen_y)
gen_x = gen_all[:, 0]
gen_bio = decode_biomes(gen_all[:, 1:])
val_x = X_VAL.squeeze(1).float().cpu().numpy()
val_y = Y_VAL.cpu().numpy()

print(f"{'osztály':16s} {'valós szórás (m)':>18s} {'generált szórás (m)':>20s}")
relief_stats = {}
rel_errs = []
for c in EVAL_CLS:
    rs = denormalize(val_x[val_y == c]).reshape(-1, WIN * WIN).std(1)
    gs = denormalize(gen_x[gen_y == c]).reshape(-1, WIN * WIN).std(1)
    rm, gm = float(np.median(rs)), float(np.median(gs))
    err_pct = abs(gm - rm) / max(rm, 1.0) * 100.0
    rel_errs.append(err_pct)
    relief_stats[CLS_NAMES[c]] = {"real_val_median_m": round(rm, 2), "gen_median_m": round(gm, 2), "abs_rel_err_pct": round(err_pct, 1)}
    print(f"{CLS_NAMES[c]:16s} {rm:18.1f} {gm:20.1f}")

print("\nBióm-összetétel (átlagos arány, valós val → generált):")
val_bio = B_VAL.float().cpu().numpy() / 255
print(f"{'osztály':16s} " + " ".join(f"{n[:9]:>9s}" for n in BIO_NAMES))
bio_err, bio_stats = [], {}
for c in EVAL_CLS:
    r = val_bio[val_y == c].mean((0, 2, 3))
    g = np.clip(gen_bio[gen_y == c], 0, 1).mean((0, 2, 3))
    mae_c = float(np.abs(r - g).mean())
    bio_err.append(mae_c)
    bio_stats[CLS_NAMES[c]] = {
        "real_val": [round(float(x), 3) for x in r],
        "gen": [round(float(x), 3) for x in g],
        "mae": round(mae_c, 4),
    }
    print(f"{CLS_NAMES[c]:16s} " + " ".join(f"{a:4.2f}→{b:4.2f}" for a, b in zip(r, g)))
print(f"átlagos abszolút eltérés (arány): {np.mean(bio_err):.3f}")


def radial_psd(imgs):
    f = np.fft.fftshift(np.fft.fft2(imgs - imgs.mean((1, 2), keepdims=True)), axes=(1, 2))
    p = (np.abs(f) ** 2).mean(0)
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - WIN // 2, xx - WIN // 2).astype(int)
    prof = np.bincount(r.ravel(), p.ravel()) / np.bincount(r.ravel())
    return prof[1:WIN // 2]


psd_val = radial_psd(val_x)
psd_gen = radial_psd(gen_x)
psd_log_rmse = float(np.sqrt(np.mean((np.log10(psd_val + 1e-12) - np.log10(psd_gen + 1e-12)) ** 2)))

plt.figure(figsize=(5, 3.5))
plt.loglog(psd_val, label="valós (val)")
plt.loglog(psd_gen, label="generált (w=0.7)")
plt.xlabel("térbeli frekvencia"); plt.ylabel("teljesítmény")
plt.title(f"Radiális PSD (log10 RMSE = {psd_log_rmse:.3f})")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "psd.png", dpi=120); finish_fig()

tr = X_TRAIN.squeeze(1).float().reshape(len(X_TRAIN), -1)


def nn_dist(a):
    a = torch.as_tensor(a, device=device).float().reshape(len(a), -1)
    dists = []
    for s in range(0, len(a), 64):
        dists.append(torch.cdist(a[s:s + 64], tr).min(1).values)
    return torch.cat(dists).cpu().numpy()


sel = np.random.default_rng(0).choice(len(gen_x), min(256, len(gen_x)), replace=False)
sel_v = np.random.default_rng(1).choice(len(val_x), min(256, len(val_x)), replace=False)
nn_gen = float(nn_dist(gen_x[sel]).mean())
nn_val = float(nn_dist(val_x[sel_v]).mean())
print(f"legközelebbi train-szomszéd távolság – generált: {nn_gen:.3f}, valós val: {nn_val:.3f}")

RUN_STATS["evaluation"] = {
    "relief_std_mean_rel_err_pct": round(float(np.mean(rel_errs)), 2),
    "relief_std_by_class": relief_stats,
    "biome_mae": round(float(np.mean(bio_err)), 4),
    "biome_by_class": bio_stats,
    "psd_log10_rmse": round(psd_log_rmse, 4),
    "psd_val": [round(float(x), 4) for x in psd_val],
    "psd_gen": [round(float(x), 4) for x in psd_gen],
    "nn_dist_gen_mean": round(nn_gen, 4),
    "nn_dist_val_mean": round(nn_val, 4),
    "nn_ratio_gen_over_val": round(nn_gen / max(nn_val, 1e-6), 3),
    "cfg_sweep_std_m": cfg_sweep_stats,
}

# %% [markdown]
# ## 10) Kontinens-tervező, MultiDiffusion világ-szintézis és összekötött hidrológia
#
# 1. **Makro-földrajz (`build_continent_blueprint`)**: többskálás (domain-warped) fraktál és tektonikus
#    gerincmező alakítja ki a kontinenst, öblöket, félszigeteket, szigeteket, tengeri selfet és az északtól
#    délig húzódó klímaöveket (boreális észak → mérsékelt közép → trópusi dél).
# 2. **MultiDiffusion szintézis (`sample_world`)**: `patch_bs` adagokban fut, így nagy (`784×1040 px`,
#    illetve `full-hd` módban akár `1568×2080 px`) világoknál sem telíti meg a GPU memóriát.
# 3. **Összekötött folyóhálózat és tavak (`solve_hydrology`)**:
#    - parttól induló árasztásos óceán-maszk (`find_ocean_mask`),
#    - bióm- és domborzatfüggő lefolyás (`runoff`),
#    - **Priority-Flood** mélyedésfeltöltés + természetes tavak kiemelése (`lake_mask`),
#    - **D8** vízhozam-felhalmozás és folyóvölgy-bevágás,
#    - végső ellenőrzés: a folyópontok **100%-a** lefelé folyik és eléri az óceánt.

# %%
def fbm2d(h, w, octaves=(4, 8, 16, 32, 64), weights=(0.45, 0.25, 0.15, 0.10, 0.05), seed=0, ridged=False):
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


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_continent_blueprint(preset_name, gh, gw, H_W, W_W, seed=42, pcfg=None):
    pcfg = pcfg or WORLD_PRESETS.get(preset_name, {})
    yy, xx = np.mgrid[0:H_W, 0:W_W].astype(np.float32)
    ny = (yy / max(H_W - 1, 1)) * 2.0 - 1.0  # -1 (Észak) .. +1 (Dél)
    nx = (xx / max(W_W - 1, 1)) * 2.0 - 1.0  # -1 (Nyugat) .. +1 (Kelet)

    wx = fbm2d(H_W, W_W, octaves=(4, 8, 16, 32), weights=(0.5, 0.28, 0.14, 0.08), seed=seed + 10)
    wy = fbm2d(H_W, W_W, octaves=(4, 8, 16, 32), weights=(0.5, 0.28, 0.14, 0.08), seed=seed + 20)
    px = nx + 0.14 * wx
    py = ny + 0.14 * wy

    # Biztonsági óceán-perem, hogy a kontinens körbeölelhető sziget/földrész legyen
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
        centers = [(-0.42, -0.34, 0.24), (0.34, -0.32, 0.23), (-0.28, 0.28, 0.25),
                   (0.38, 0.28, 0.22), (0.02, -0.02, 0.20), (-0.04, 0.45, 0.16), (0.05, -0.46, 0.16)]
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

    # Tektonikus hegyláncok (összefüggő gerincek a szárazföld belsejében)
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

    # Észak-dél klímazóna (2=boreális észak, 1=mérsékelt közép, 0=trópusi dél) konfigurálható határokkal
    lat_n, lat_s = pcfg.get("lat_bands", (-0.30, 0.34))
    lat_wave = ny + 0.09 * wx
    lat_full = np.where(lat_wave < lat_n, 2, np.where(lat_wave > lat_s, 0, 1))
    lat_cont = np.clip((0.55 - lat_wave) / 1.10, 0.0, 1.0)  # sima 0 (dél) .. 1 (észak) átmenet hóhatárhoz
    south_mask = smoothstep(lat_s - 0.10, lat_s + 0.28, lat_wave)  # sima déli szárazsági maszk (0..1)

    gy, gx = np.gradient(land_base, 1.0, 1.0)
    slope = np.hypot(gx, gy)
    macro_g = F.adaptive_avg_pool2d(torch.from_numpy(macro_m)[None, None], (gh, gw))[0, 0].numpy()
    slope_g = F.adaptive_avg_pool2d(torch.from_numpy(slope)[None, None], (gh, gw))[0, 0].numpy()
    lat_g = np.round(F.adaptive_avg_pool2d(torch.from_numpy(lat_full.astype(np.float32))[None, None], (gh, gw))[0, 0].numpy()).astype(int)

    land_cells = macro_g > 0
    qs = np.quantile(slope_g[land_cells] if land_cells.sum() >= 8 else slope_g, [0.28, 0.58, 0.82])
    rel_g = np.digitize(slope_g, qs)
    elv_g = np.digitize(np.clip(macro_g, 0, None), ELV_EDGES)

    cls_g = np.zeros((gh, gw), dtype=np.int64)
    for i in range(gh):
        for j in range(gw):
            r, l, e = int(rel_g[i, j]), int(lat_g[i, j]), int(elv_g[i, j])
            c = cls_of(r, l, e)
            if CNT[c] < 20:
                ok = [x for x in sorted(range(N_ELV), key=lambda x: abs(x - e)) if CNT[cls_of(r, l, x)] >= 20]
                c = cls_of(r, l, ok[0]) if ok else int(MAIN[r, l])
            cls_g[i, j] = c

    return dict(
        macro_m=macro_m, coast_sdf=coast_sdf, lat_full=lat_full, lat_cont=lat_cont, south_mask=south_mask,
        rel_grid=rel_g, lat_grid=lat_g, elv_grid=elv_g, cls_grid=cls_g,
    )


_h = np.hanning(WIN + 2)[1:-1]
WMASK = torch.from_numpy(np.maximum(np.outer(_h, _h), 1e-3)).float().to(device)


@torch.no_grad()
def sample_world(cls_grid, w=0.75, w_bio=1.0, seed=0, patch_bs=None, n_milestones=0):
    """Darabolt MultiDiffusion világ-mintavétel -> (1+K, H, W), opcionális mérföldkő-képekkel."""
    patch_bs = patch_bs or CFG["patch_bs"]
    gh_, gw_ = cls_grid.shape
    Hc, Wc = STRIDE * (gh_ - 1) + WIN, STRIDE * (gw_ - 1) + WIN
    gen = torch.Generator(device).manual_seed(int(seed))
    x = torch.randn((1, C_TOT, Hc, Wc), device=device, generator=gen)
    y = torch.as_tensor(cls_grid.ravel(), device=device).long()
    pos = [(i * STRIDE, j * STRIDE) for i in range(gh_) for j in range(gw_)]
    wg = wvec(w, w_bio)
    snap_idx = sorted({min(len(PAIRS) - 1, max(0, int(round((len(PAIRS) - 1) * f)))) for f in (0.35, 0.68, 0.85, 0.94, 1.0)}) if n_milestones > 1 else []
    milestones = [(f"zaj (t={int(TS[0])})", x[0].cpu().numpy())] if n_milestones > 1 else []
    for i, (t, t_prev) in enumerate(tqdm(PAIRS, desc=f"világ-mintavétel ({Hc}×{Wc})", leave=False)):
        acc = torch.zeros_like(x); wsum = torch.zeros_like(x)
        for s in range(0, len(pos), patch_bs):
            e = min(s + patch_bs, len(pos))
            sub_pos = pos[s:e]
            patches = torch.cat([x[:, :, a:a + WIN, b:b + WIN] for a, b in sub_pos], dim=0)
            tt = torch.full((len(sub_pos),), t, device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda"):
                eps_sub = eps_cfg(ema, patches, tt, y[s:e], wg)
            for k_idx, (a, b) in enumerate(sub_pos):
                acc[:, :, a:a + WIN, b:b + WIN] += eps_sub[k_idx:k_idx + 1] * WMASK
                wsum[:, :, a:a + WIN, b:b + WIN] += WMASK
        x = ddim_step(x, (acc / wsum).float(), t, t_prev)
        if i in snap_idx:
            pct = int(round(100 * (i + 1) / len(PAIRS)))
            lbl = "kész (t=0)" if i == len(PAIRS) - 1 else f"{pct}% (t={t})"
            milestones.append((lbl, x[0].cpu().numpy()))
    out = x[0].cpu().numpy()
    return (out, milestones) if n_milestones > 1 else out


def seam_ratio(img, period):
    g = np.abs(np.diff(img, axis=1))
    cols = np.arange(g.shape[1])
    on = (cols + 1) % period == 0
    return float(g[:, on].mean() / g[:, ~on].mean())


def connected_components_bool(mask, min_area=1):
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    cur = 0
    areas = []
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


def find_ocean_mask(height_m):
    """A térkép szélével érintkező <= 0 m-es vizek az óceánok (belső mélyedések tóvá válhatnak)."""
    H, W = height_m.shape
    water0 = height_m <= 0.0
    ocean = np.zeros((H, W), dtype=bool)
    q = deque()
    for r in range(H):
        for c in (0, W - 1):
            if water0[r, c] and not ocean[r, c]:
                ocean[r, c] = True; q.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if water0[r, c] and not ocean[r, c]:
                ocean[r, c] = True; q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and water0[rr, cc] and not ocean[rr, cc]:
                ocean[rr, cc] = True; q.append((rr, cc))
    return ocean


def priority_flood(dem, ocean_mask, eps=1e-3):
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


def d8_receiver_and_acc(filled, ocean_mask, runoff):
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


def solve_hydrology(height_m, bio_frac, px_size_m=PX_SIZE_M, river_thresh_km2=85.0, lake_min_depth_m=12.0):
    H, W = height_m.shape
    ocean_mask = find_ocean_mask(height_m)

    # Lefolyás (runoff): magashegység/hó és erdő sok csapadékot ad, kopár kevesebbet
    snow, forest, shrub, barren, water_b = bio_frac[4], bio_frac[0], bio_frac[1], bio_frac[3], bio_frac[5]
    runoff = np.clip(0.30 + 1.15 * np.clip(height_m / 2200.0, 0, 1)
                     + 0.9 * snow + 0.7 * forest + 0.35 * shrub + 0.8 * water_b - 0.25 * barren,
                     0.08, 3.0).astype(np.float32)

    filled1 = priority_flood(height_m, ocean_mask, eps=1e-3)
    pit_depth = np.maximum(0.0, filled1 - height_m)

    # Természetes tavak: csak a jelentősebb, mélyebb zárt medencék (fizikai területhez skálázva, ~3.5 km²-től)
    cell_km2 = (px_size_m / 1000.0) ** 2
    min_lake_px = max(25, int(round(3.5 / cell_km2)))
    lake_cand = (~ocean_mask) & (pit_depth > lake_min_depth_m)
    lake_labels, n_lakes, _ = connected_components_bool(lake_cand, min_area=min_lake_px)
    lake_mask = lake_labels > 0

    _, acc_px1 = d8_receiver_and_acc(filled1, ocean_mask, runoff)
    cell_km2 = (px_size_m / 1000.0) ** 2
    acc_km2_1 = acc_px1 * cell_km2
    river_core = (~ocean_mask) & (~lake_mask) & (acc_km2_1 >= river_thresh_km2)

    # Folyóvölgy finom bevágása (oldalirányú lejtővel)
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

    # Folyó szélessége rendereléshez (a nagyobb vízhozamú folyamok 2-4 px szélesek HD-ben is)
    r_scale = max(1.0, 306.0 / px_size_m)
    river_width = np.where(river_mask, np.clip((0.55 + 0.65 * np.log10(np.maximum(acc_km2 / river_thresh_km2, 1.0))) * r_scale, 0.55, 2.5 * r_scale), 0.0)
    river_alpha = np.where(river_mask, 1.0, 0.0).astype(np.float32)
    wide = np.where(river_width > 1.0, river_width - 0.8, 0.0).astype(np.float32)
    if (wide > 0).any():
        dil = F.max_pool2d(torch.from_numpy(wide)[None, None], 3, stride=1, padding=1)[0, 0].numpy()
        if r_scale >= 1.8:
            dil = F.max_pool2d(torch.from_numpy(dil)[None, None], 3, stride=1, padding=1)[0, 0].numpy()
        river_alpha = np.clip(np.maximum(river_alpha, dil * 0.72), 0.0, 1.0)
        river_alpha[ocean_mask | lake_mask] = 0.0

    # Ellenőrzés: monotonitás, óceán-kapcsolat, torkolatok és vízgyűjtők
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
                reached = True; mouths.add(cur); break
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
        height_m=final_height, ocean_mask=ocean_mask, lake_mask=lake_mask,
        n_lakes=int(n_lakes), river_mask=river_mask, river_alpha=river_alpha,
        acc_km2=acc_km2, n_river_px=int(len(riv_idx)),
        river_length_km=round(float(len(riv_idx)) * px_size_m / 1000.0, 1),
        n_river_mouths=int(len(mouths)),
        monotonic_pct=round(100.0 * mono_ok / max(len(riv_idx), 1), 2),
        sea_connected_pct=round(100.0 * sea_ok / max(len(riv_idx), 1), 2),
        max_discharge_km2=round(float(acc_km2[~ocean_mask].max()) if (~ocean_mask).any() else 0.0, 1),
    )


def render_shaded_world(height_m, ocean_mask, lake_mask, river_alpha, px_size_m=PX_SIZE_M):
    """Batimetrikus óceán + hipszometrikus szárazföld + hillshade + tavak és folyók."""
    from matplotlib.colors import LinearSegmentedColormap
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
    # Tavak és folyók
    fresh_col = np.array([0.19, 0.48, 0.78], dtype=np.float32)
    rgb = np.where(lake_mask[..., None], fresh_col * (0.75 + 0.3 * hs[..., None]), rgb)
    a = river_alpha[..., None]
    rgb = (1.0 - a) * rgb + a * fresh_col
    return np.clip(rgb, 0, 1)


def render_atlas_map(height_m, ocean_mask, lake_mask, river_alpha, biome_idx, px_size_m=PX_SIZE_M):
    """Game of Thrones / Fantasy Atlasz stílusú kartográfiai nézet (sima partvonal-gyűrűkkel)."""
    H, W = height_m.shape
    scale = max(1.0, 306.0 / px_size_m)
    n_ring = int(round(18 * scale))
    # Sima euklideszi/chamfer távolság a parttól a tenger felé (8-szomszédsággal)
    d = torch.where(torch.from_numpy(ocean_mask), float(n_ring * 4), 0.0)
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    for _ in range(n_ring):
        dp = F.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        cand = [d] + [dp[1 + dr:1 + dr + H, 1 + dc:1 + dc + W] + step for dr, dc, step in offsets]
        d = torch.stack(cand, 0).min(0).values
    dist_sea = d.numpy()

    # Óceán: pergamenes-palakék + sima partmenti hullámvonalak
    sea_rgb = np.full((H, W, 3), [0.58, 0.70, 0.76], dtype=np.float32)
    shallow = np.clip(1.0 - dist_sea / float(n_ring), 0.0, 1.0)
    sea_rgb = sea_rgb + shallow[..., None] * np.array([0.14, 0.12, 0.08], dtype=np.float32)
    d_n = dist_sea / scale
    ripple = ((d_n >= 2.7) & (d_n <= 3.7)) | ((d_n >= 6.8) & (d_n <= 7.8)) | ((d_n >= 11.4) & (d_n <= 12.4))
    sea_rgb = np.where(ripple[..., None], sea_rgb * 0.88, sea_rgb)

    # Szárazföld: meleg kartográfiai tónusok bióm és magasság alapján + lágy hillshade
    atlas_bio = np.array([
        [0.42, 0.55, 0.34],  # erdő (mélyzöld)
        [0.68, 0.71, 0.48],  # cserje/gyep (olívás sztyeppe)
        [0.79, 0.74, 0.52],  # szántó/mező
        [0.76, 0.66, 0.52],  # kopár/sivatag
        [0.93, 0.95, 0.97],  # hó/jég
        [0.46, 0.58, 0.49],  # mocsár/lápos (különbözik az élénk folyó/tó kéktől)
    ], dtype=np.float32)
    hs = hillshade(height_m, cell=px_size_m, exag=4.2)
    land_rgb = atlas_bio[np.clip(biome_idx, 0, K - 1)] * (0.50 + 0.68 * hs[..., None])
    rgb = np.where(ocean_mask[..., None], sea_rgb, land_rgb)

    # Partvonal tinta-kontúr + tavak + folyók
    pad_oc = np.pad(ocean_mask, 1, constant_values=True)
    shore_land = (~ocean_mask) & (pad_oc[:-2, 1:-1] | pad_oc[2:, 1:-1] | pad_oc[1:-1, :-2] | pad_oc[1:-1, 2:])
    rgb = np.where(shore_land[..., None], np.array([0.19, 0.16, 0.13], dtype=np.float32), rgb)
    river_col = np.array([0.16, 0.42, 0.68], dtype=np.float32)
    rgb = np.where(lake_mask[..., None], river_col * 1.08, rgb)
    a = river_alpha[..., None]
    rgb = (1.0 - a) * rgb + a * river_col
    return np.clip(rgb, 0, 1)


def generate_and_export_world(preset_name, is_primary=False):
    pcfg = WORLD_PRESETS[preset_name]
    gh = max(8, int(round(pcfg["grid"][0] * CFG["world_scale"])))
    gw = max(10, int(round(pcfg["grid"][1] * CFG["world_scale"])))
    H_W, W_W = STRIDE * (gh - 1) + WIN, STRIDE * (gw - 1) + WIN
    seed_w = pcfg["seed"]

    t0 = time.time()
    bp = build_continent_blueprint(preset_name, gh, gw, H_W, W_W, seed=seed_w, pcfg=pcfg)
    if is_primary:
        world_all, world_ms = sample_world(bp["cls_grid"], w=pcfg["w_rel"], w_bio=pcfg["w_bio"], seed=seed_w, n_milestones=6)
    else:
        world_all, world_ms = sample_world(bp["cls_grid"], w=pcfg["w_rel"], w_bio=pcfg["w_bio"], seed=seed_w), []
    world_rel_n = world_all[0]
    seam_md = seam_ratio(world_rel_n, STRIDE)

    # Összehasonlítás független ablakokkal (max 8×8-as alrácson, hogy ne fusson feleslegesen sokáig)
    nh, nw = min(gh, 8), min(gw, 8)
    ind = sample(bp["cls_grid"][:nh, :nw].ravel(), w=pcfg["w_rel"], seed=seed_w + 1).reshape(nh, nw, WIN, WIN)
    naive_n = np.concatenate([np.concatenate(list(r), 1) for r in ind], 0)
    seam_nv = seam_ratio(naive_n, WIN)

    # Relief összeépítése a kontinens makro-magasságával (óceánban simítva, parton/szárazföldön teljes erővel)
    relief_m = denormalize(world_rel_n)
    w_rel_amp = smoothstep(-180.0, 110.0, bp["macro_m"])
    raw_height = bp["macro_m"] + w_rel_amp * relief_m

    # Apró tengeri zaj-szemcsék tisztítása (fizikai területhez igazítva) + belső szárazföld védelme
    land_tmp = raw_height > 0.0
    min_isl_px = max(4, int(round(4 * (306.0 / PX_SIZE_M) ** 2)))
    lbl_isl, _, _ = connected_components_bool(land_tmp, min_area=min_isl_px)
    raw_height = np.where(land_tmp & (lbl_isl == 0), -4.0, raw_height)
    inland_protect = smoothstep(0.10, 0.28, bp["coast_sdf"])
    raw_height = np.where(bp["coast_sdf"] > 0.08, np.maximum(raw_height, 3.0 * inland_protect), raw_height)

    # Bióm csatornák előfeldolgozása (szimplex-normalizált arányok + enyhe térbeli simítás)
    bio_frac = decode_biomes(world_all[1:])
    bio_sm = F.avg_pool2d(F.pad(torch.from_numpy(bio_frac)[None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0].numpy()

    # Fizikai hidrológia (Priority-Flood + tavak + D8 összekötött folyók + völgybevágás)
    r_thresh = pcfg["river_thresh_km2"] * (0.65 if CFG["world_scale"] < 0.6 else 1.0)
    hydro = solve_hydrology(raw_height, bio_sm, px_size_m=PX_SIZE_M,
                            river_thresh_km2=r_thresh, lake_min_depth_m=pcfg["lake_min_depth_m"])
    height_m = hydro["height_m"]
    ocean_mask = hydro["ocean_mask"]
    lake_mask = hydro["lake_mask"]
    river_mask = hydro["river_mask"]
    river_alpha = hydro["river_alpha"]

    # Fizikailag konzisztens, konfigurálható klíma-kontraszt (hóhatár, déli szárazság, folyómenti zöldülés)
    n_snow_m = float(pcfg.get("north_snow_boost_m", 650.0))
    snow_boost = smoothstep(1400.0, 2300.0, height_m + (-500.0 + (500.0 + n_snow_m) * bp["lat_cont"]))
    bio_adj = bio_sm.copy()
    bio_adj[4] = np.maximum(bio_adj[4], 0.85 * snow_boost)
    arid = float(pcfg.get("south_arid", 0.0))
    if arid > 0.0:
        dry_w = arid * bp["south_mask"] * (1.0 - snow_boost)
        bio_adj[0] *= (1.0 - 0.72 * dry_w)   # kevesebb déli esőerdő
        bio_adj[2] *= (1.0 - 0.45 * dry_w)
        bio_adj[3] += 0.42 * dry_w            # több sivatag/kopár
        bio_adj[1] += 0.22 * dry_w            # száraz sztyeppe/cserje
    riparian = F.avg_pool2d(F.pad(torch.from_numpy(river_alpha)[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0].numpy()
    bio_adj[0] += 0.25 * riparian * (1.0 - snow_boost)
    bio_adj[1] += 0.15 * riparian * (1.0 - snow_boost)
    biome_idx = bio_adj.argmax(0)

    # Szárazföldek, szigetek és klíma-gradiens statisztikák
    land_mask = ~ocean_mask
    _, n_islands, isl_areas = connected_components_bool(land_mask, min_area=1)
    land_px = max(int(land_mask.sum()), 1)
    isl_areas_sorted = sorted(isl_areas, reverse=True)
    n_major_cont = sum(1 for a in isl_areas_sorted if a >= 0.05 * land_px)

    pad_oc = np.pad(ocean_mask, 1, constant_values=True)
    coastal_land = land_mask & (pad_oc[:-2, 1:-1] | pad_oc[2:, 1:-1] | pad_oc[1:-1, :-2] | pad_oc[1:-1, 2:])
    coastal_px = int(coastal_land.sum())

    # Klíma-gradiens ellenőrzés (Észak vs Közép vs Dél a szárazföldön)
    climate_stats = {}
    for zname, zmask in [("north_boreal", (bp["lat_full"] == 2) & land_mask),
                         ("central_temperate", (bp["lat_full"] == 1) & land_mask),
                         ("south_tropical", (bp["lat_full"] == 0) & land_mask)]:
        if zmask.any():
            climate_stats[zname] = {
                "land_px": int(zmask.sum()),
                "mean_height_m": round(float(height_m[zmask].mean()), 1),
                "snow_pct": round(100.0 * float((biome_idx[zmask] == 4).mean()), 1),
                "forest_pct": round(100.0 * float((biome_idx[zmask] == 0).mean()), 1),
                "barren_pct": round(100.0 * float((biome_idx[zmask] == 3).mean()), 1),
            }

    land_biomes_pct = {BIO_NAMES[k]: round(100.0 * float((biome_idx[land_mask] == k).mean()), 2) for k in range(K)}

    # Renderelések
    hs_world = np.where(ocean_mask, 0.72, hillshade(height_m, cell=PX_SIZE_M, exag=4.2))
    shaded_rgb = render_shaded_world(height_m, ocean_mask, lake_mask, river_alpha, PX_SIZE_M)
    atlas_rgb = render_atlas_map(height_m, ocean_mask, lake_mask, river_alpha, biome_idx, PX_SIZE_M)

    fresh_rgb = np.array([0.16, 0.45, 0.78], dtype=np.float32)
    sea_bio_rgb = np.array([0.13, 0.30, 0.48], dtype=np.float32)
    biome_rgb = np.clip(BIO_COLORS[biome_idx] * (0.38 + 0.85 * hs_world[..., None]), 0, 1)
    biome_rgb = np.where(ocean_mask[..., None], sea_bio_rgb * (0.75 + 0.3 * hs_world[..., None]), biome_rgb)
    biome_rgb = np.where(lake_mask[..., None], fresh_rgb * (0.8 + 0.25 * hs_world[..., None]), biome_rgb)
    biome_rgb = (1.0 - river_alpha[..., None]) * biome_rgb + river_alpha[..., None] * fresh_rgb

    # Kiterjesztett bióm-maszk: 0..5 = földi biómok, 6 = óceán, 7 = folyó, 8 = tó
    ext_mask = biome_idx.astype(np.uint8).copy()
    ext_mask[ocean_mask] = 6
    ext_mask[river_mask] = 7
    ext_mask[lake_mask] = 8

    gen_time_s = round(time.time() - t0, 1)
    w_stats = {
        "preset": preset_name,
        "title": pcfg["title"],
        "grid_cells": [int(gh), int(gw)],
        "size_px": [int(H_W), int(W_W)],
        "size_km": [round(H_W * PX_SIZE_M / 1000.0, 1), round(W_W * PX_SIZE_M / 1000.0, 1)],
        "px_size_m": PX_SIZE_M,
        "generation_time_s": gen_time_s,
        "seam_ratio_multidiffusion": round(seam_md, 3),
        "seam_ratio_naive": round(seam_nv, 3),
        "elevation": {
            "min_m": round(float(height_m.min()), 1),
            "max_m": round(float(height_m.max()), 1),
            "land_mean_m": round(float(height_m[land_mask].mean()), 1),
            "land_median_m": round(float(np.median(height_m[land_mask])), 1),
            "land_p95_m": round(float(np.quantile(height_m[land_mask], 0.95)), 1),
        },
        "geography": {
            "land_fraction_pct": round(100.0 * float(land_mask.mean()), 2),
            "ocean_fraction_pct": round(100.0 * float(ocean_mask.mean()), 2),
            "coastal_length_px": coastal_px,
            "coastal_length_km": round(coastal_px * PX_SIZE_M / 1000.0, 1),
            "n_islands_total": int(n_islands),
            "n_major_continents": int(n_major_cont),
            "largest_landmass_share_pct": round(100.0 * isl_areas_sorted[0] / land_px, 1) if isl_areas_sorted else 0.0,
        },
        "biomes_on_land_pct": land_biomes_pct,
        "climate_gradient": climate_stats,
        "hydrology": {
            "n_river_px": hydro["n_river_px"],
            "river_length_km": hydro["river_length_km"],
            "river_density_pct": round(100.0 * hydro["n_river_px"] / land_px, 3),
            "n_lakes": hydro["n_lakes"],
            "lake_area_px": int(lake_mask.sum()),
            "lake_area_km2": round(float(lake_mask.sum()) * (PX_SIZE_M / 1000.0) ** 2, 1),
            "n_river_mouths": hydro["n_river_mouths"],
            "max_discharge_km2": hydro["max_discharge_km2"],
            "river_monotonic_downhill_pct": hydro["monotonic_pct"],
            "river_sea_connected_pct": hydro["sea_connected_pct"],
        },
    }

    wdir = OUT / "worlds" / preset_name
    wdir.mkdir(parents=True, exist_ok=True)

    # Export fájlok mentése
    min_m, max_m = float(height_m.min()), max(float(height_m.max()), 1.0)
    h16_full = ((height_m - min_m) / max(max_m - min_m, 1.0) * 65535).round().astype(np.uint16)
    h16_land = (np.clip(height_m, 0, None) / max_m * 65535).round().astype(np.uint16)
    Image.fromarray(h16_full).save(wdir / "world_heightmap_16bit.png")
    Image.fromarray(h16_land).save(wdir / "world_land_heightmap_16bit.png")
    Image.fromarray((hs_world * 255).astype(np.uint8)).save(wdir / "world_hillshade.png")
    Image.fromarray((shaded_rgb * 255).astype(np.uint8)).save(wdir / "world_shaded.png")
    Image.fromarray((atlas_rgb * 255).astype(np.uint8)).save(wdir / "world_atlas.png")
    Image.fromarray((biome_rgb * 255).astype(np.uint8)).save(wdir / "world_biome.png")
    Image.fromarray(ext_mask).save(wdir / "world_biome_mask.png")
    riv_u8 = np.where(river_mask, np.clip(64 + 60 * np.log10(np.maximum(hydro["acc_km2"] / r_thresh, 1.0)), 64, 255), 0).astype(np.uint8)
    Image.fromarray(riv_u8).save(wdir / "world_river_mask.png")
    Image.fromarray((ocean_mask.astype(np.uint8) * 255)).save(wdir / "world_ocean_mask.png")

    # Hidrológiai diagnosztikai ábra
    fig_h, ax_h = plt.subplots(1, 2, figsize=(13, 5))
    log_acc = np.log10(np.maximum(hydro["acc_km2"], 0.1))
    cmap_flow = plt.get_cmap("YlGnBu").copy()
    cmap_flow.set_bad("#1c3f5c")
    ax_h[0].imshow(np.ma.masked_where(ocean_mask, log_acc), cmap=cmap_flow)
    ax_h[0].set_title(f"Vízgyűjtő log10(km²) | max {hydro['max_discharge_km2']:.0f} km²")
    ax_h[1].imshow(atlas_rgb)
    ax_h[1].set_title(f"Folyók: {hydro['river_length_km']:.0f} km | torkolat: {hydro['n_river_mouths']} | tavak: {hydro['n_lakes']}")
    for a in ax_h:
        a.axis("off")
    plt.tight_layout(); plt.savefig(wdir / "world_hydrology.png", dpi=140); finish_fig(fig_h)

    if world_ms:
        n_m = len(world_ms)
        fig_wm, ax_wm = plt.subplots(2, n_m, figsize=(3.2 * n_m, 5.4))
        for m_i, (lbl, arr) in enumerate(world_ms):
            rel_i = denormalize(np.clip(arr[0], -1, 1))
            hs_i = np.where(ocean_mask, 0.72, hillshade(bp["macro_m"] + smoothstep(-180.0, 110.0, bp["macro_m"]) * rel_i, cell=PX_SIZE_M, exag=4.2))
            bio_i = decode_biomes(arr[1:]).argmax(0)
            bio_rgb_i = np.where(ocean_mask[..., None], sea_bio_rgb, np.clip(BIO_COLORS[bio_i] * (0.42 + 0.78 * hs_i[..., None]), 0, 1))
            ax_wm[0, m_i].imshow(hs_i, cmap="gray", vmin=0, vmax=1)
            ax_wm[0, m_i].set_title(lbl, fontsize=9)
            ax_wm[1, m_i].imshow(bio_rgb_i)
            for rr in (0, 1):
                ax_wm[rr, m_i].axis("off")
        fig_wm.suptitle(f"{preset_name} — MultiDiffusion mérföldkövek (felül: relief, alul: bióm)", fontsize=11)
        plt.tight_layout(); plt.savefig(wdir / "world_diffusion_steps.png", dpi=140); finish_fig(fig_wm)

    # 6 paneles áttekintő ábra
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes[0, 0].imshow(bp["macro_m"], cmap="terrain"); axes[0, 0].set_title("1) Kontinens makro-terv (m)")
    axes[0, 1].imshow(hs_world, cmap="gray"); axes[0, 1].set_title(f"2) Hillshade (varrat: {seam_md:.2f} vs {seam_nv:.2f})")
    axes[0, 2].imshow(shaded_rgb); axes[0, 2].set_title(f"3) Domborzat + folyók (max {max_m:.0f} m)")
    axes[1, 0].imshow(biome_rgb); axes[1, 0].set_title("4) Bióm + hidrológia")
    axes[1, 1].imshow(np.ma.masked_where(ocean_mask, log_acc), cmap=cmap_flow)
    axes[1, 1].set_title("5) Vízhozam / vízgyűjtők")
    axes[1, 2].imshow(atlas_rgb); axes[1, 2].set_title(f"6) Fantasy Atlasz ({w_stats['size_km'][0]:.0f}×{w_stats['size_km'][1]:.0f} km)")
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"{preset_name} — {pcfg['title']} | lefelé folyás: {hydro['monotonic_pct']}% | óceán-kapcsolat: {hydro['sea_connected_pct']}%",
                 fontsize=12)
    plt.tight_layout(); plt.savefig(wdir / "world.png", dpi=140)
    finish_fig(fig)

    meta = dict(
        preset=preset_name, min_m=min_m, max_m=max_m, sea_level_m=0.0,
        px_size_m=PX_SIZE_M, size_px=[int(H_W), int(W_W)],
        biome_names=BIO_NAMES + ["óceán", "folyó", "tó"],
        credits="SRTM data courtesy of the U.S. Geological Survey; AWS Terrain Tiles (Mapzen/Tilezen); "
                "contains data from ESA WorldCover 2021 (© ESA WorldCover project, CC BY 4.0).",
    )
    (wdir / "world_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (wdir / "world_stats.json").write_text(json.dumps(w_stats, indent=2, ensure_ascii=False))

    if is_primary:
        for fpath in wdir.iterdir():
            if fpath.is_file():
                shutil.copy2(fpath, OUT / fpath.name)

    print(f"[{preset_name}] {H_W}×{W_W} px ({w_stats['size_km'][0]}×{w_stats['size_km'][1]} km) | "
          f"varrat={seam_md:.2f} | szárazföld={w_stats['geography']['land_fraction_pct']}% | "
          f"szigetek={n_islands} | folyók={hydro['river_length_km']} km "
          f"(monoton={hydro['monotonic_pct']}%, óceán={hydro['sea_connected_pct']}%) | {gen_time_s}s")
    return w_stats


presets_to_run = GENERATE_PRESETS or CFG["presets"]
RUN_STATS["worlds"] = {}
for idx_p, pname in enumerate(presets_to_run):
    RUN_STATS["worlds"][pname] = generate_and_export_world(pname, is_primary=(idx_p == 0))

# %% [markdown]
# ## 11) Teljes statisztika és export összegzés
# Minden metrika (`run_summary.json`), valamint a generált kontinensek képei és 16 bites
# heightmapjei mentésre kerültek a Google Drive `worldgen/outputs` mappájába.

# %%
import zipfile

(OUT / "run_summary.json").write_text(json.dumps(RUN_STATS, indent=2, ensure_ascii=False))

zip_path = OUT / f"worldgen_{MODE}_results.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fpath in sorted(OUT.rglob("*")):
        if fpath.is_file() and fpath.suffix != ".zip":
            zf.write(fpath, arcname=fpath.relative_to(OUT))

print(f"ZIP archívum kész: {zip_path} ({zip_path.stat().st_size / (1024 ** 2):.2f} MB)")
print("Kimenetek (fő mappa):", sorted(p.name for p in OUT.iterdir() if p.is_file()))
print("Generált világ-konfigurációk:", sorted(p.name for p in (OUT / "worlds").iterdir()))
print("\n--- Összefoglaló statisztika (run_summary.json) ---")
print(json.dumps({
    "mode": RUN_STATS["mode"],
    "training": RUN_STATS["training"],
    "eval_summary": {
        "relief_std_mean_rel_err_pct": RUN_STATS["evaluation"]["relief_std_mean_rel_err_pct"],
        "biome_mae": RUN_STATS["evaluation"]["biome_mae"],
        "psd_log10_rmse": RUN_STATS["evaluation"]["psd_log10_rmse"],
        "nn_ratio_gen_over_val": RUN_STATS["evaluation"]["nn_ratio_gen_over_val"],
    },
    "worlds": {k: {
        "size_px": v["size_px"], "size_km": v["size_km"],
        "seam_md": v["seam_ratio_multidiffusion"],
        "land_pct": v["geography"]["land_fraction_pct"],
        "n_islands": v["geography"]["n_islands_total"],
        "river_km": v["hydrology"]["river_length_km"],
        "n_lakes": v["hydrology"]["n_lakes"],
        "monotonic_pct": v["hydrology"]["river_monotonic_downhill_pct"],
        "sea_connected_pct": v["hydrology"]["river_sea_connected_pct"],
    } for k, v in RUN_STATS["worlds"].items()},
}, indent=2, ensure_ascii=False))

if IN_COLAB:
    try:
        from google.colab import files
        files.download(str(zip_path))
    except Exception as e:
        print("Automatikus böngésző-letöltés kihagyva (Drive-on minden elérhető):", e)

# %% [markdown]
# ## 12) Korlátok
# * A diffúziós modell `"full"` módban `32×32`-es (`~306 m/px`), `"full-hd"` módban `64×64`-es (`~153 m/px`)
#   ablakokon tanul lokális domborzatot és 6 biómot; a kontinens makro-alakja és a tektonikus övek
#   procedurális fraktál-alaprajzból származnak.
# * A hidrológia (Priority-Flood + D8 + völgybevágás) fizikailag konzisztens, lefelé folyó
#   folyóhálózatot és tavakat biztosít, de ez post-processing, nem teljes időbeli erózió-szimuláció.
# * A bióm-címkék az ESA WorldCover 2021 (CC BY 4.0) osztályozójából származnak.

# %% [markdown]
# ## 13) Mentett futási eredmények összefoglalója (`full-hd v3`)
#
# Az alábbi eredmények a leadott **`worldgen_full-hd_results v3.zip`** futásból származnak, és közvetlenül a notebookba vannak ágyazva, így a teljes újrafuttatás nélkül is megtekinthetők.
#
# ### Hardver, adathalmaz és tanítási idő
# | Paraméter | Érték |
# |---|---|
# | **GPU / pontosság** | **NVIDIA L4** (22.03 GB VRAM), `torch.bfloat16` vegyes pontosság |
# | **Mód / felbontás** | `"full-hd"` (`Z=10`, `153 m/px`, `64×64` px ablak, `stride=32`) |
# | **Modell** | `37.87M` paraméteres feltételes U-Net (`ch = [64, 128, 256, 384]`, 36 osztály + CFG) |
# | **Adathalmaz** | `12 000` koordináta → `64 659` ablak (`50 626` train / `5 488` validáció) |
# | **Tanítás** | `30 000` lépés (`bs=128`, `lr=2.5e-4`, 2× domborzat-súly) |
# | **Tanítási idő** | **`18 052.7 s` (~5 óra 1 perc)** |
# | **Végső train loss (`MA100`)** | **`0.02344`** |
#
# ### Kvantitatív kiértékelési metrikák (`s_steps=80`, `w=0.7`)
# | Metrika | `v2` (`full-hd`, 25k) | **`v3` (`full-hd`, 30k)** | Megjegyzés |
# |---|---:|---:|---|
# | **Domborzat-szórás átl. rel. hiba** | 42.34% | **21.01%** | `sík`: 21.9%, `domb`: 11.0%, `hegy`: 10.9%, `magashegy`: 38.2% |
# | **Radiális PSD `log10 RMSE`** | 0.2430 | **0.0868** | Szoros spektrális egyezés minden frekvencián |
# | **Bióm-összetétel `MAE`** | 0.1355 | **0.1004** | Valósághűbb klíma- és magasságfüggő borítás |
# | **NN-távolság arány (`gen / val`)** | 1.564 | **1.080** | Nincs túltanulás / memorizálás és nincs extra zaj-eltolódás |
#
# ### Generált világok és hidrológia (`153 m/px`)
# | Világ preset | Méret (px / km) | Generálási idő | Varrat (`MD / naiv`) | Szárazföld | Folyók / tavak | Lefelé folyó & óceánba jutó |
# |---|---|---:|---:|---:|---|---|
# | `got_continent` | `1568×2080` (`240×318 km`) | 933.6 s (~15.6 p) | **1.005** / 4.234 | 31.27% | 1125.2 km / 42 tó | **100.0% / 100.0%** |
# | `twin_continents` | `1312×2080` (`201×318 km`) | 776.5 s (~12.9 p) | **1.003** / 4.736 | 32.50% | 831.6 km / 30 tó | **100.0% / 100.0%** |
# | `archipelago` | `1184×1568` (`181×240 km`) | 526.3 s (~8.8 p) | **1.001** / 4.016 | 16.06% | 144.9 km / 9 tó | **100.0% / 100.0%** |
# | `highland_inland_sea` | `1184×1568` (`181×240 km`) | 530.2 s (~8.8 p) | **1.000** / 4.372 | 33.44% | 612.3 km / 30 tó | **100.0% / 100.0%** |

# %% [markdown]
# ### 13.1) Tanítási görbe, spektrális hűség, CFG-érzékenység és generált minták (`full-hd v3`)
# Az alábbi ábrák fixen a `full-hd v3` (30 000 lépéses) futásból származnak, így egy gyors `"smoke"` tesztfutás sem írja felül őket.
#
# #### Tanítási loss (`loss.png`)
# ![Tanítási loss görbe (full-hd v3)](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/loss.png)
#
# #### Radiális teljesítményspektrum (`psd.png`)
# ![Radiális PSD (full-hd v3)](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/psd.png)
#
# #### CFG-érzékenységi sweep (`cfg_sweep.png`)
# ![CFG sweep (full-hd v3)](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/cfg_sweep.png)
#
# #### Generált terep-ablakok osztályonként (`generated_samples.png`)
# ![Generált minták (full-hd v3)](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/generated_samples.png)

# %% [markdown]
# ### 13.2) Generált világok, MultiDiffusion mérföldkövek és hidrológiai ellenőrzés (`full-hd v3`)
#
# #### `got_continent` — 6 paneles áttekintő (`240×318 km`, `1568×2080 px`)
# ![got_continent áttekintő](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/got_continent_world.png)
#
# #### `got_continent` — MultiDiffusion tisztulási mérföldkövek
# ![got_continent MultiDiffusion lépések](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/got_continent_diffusion_steps.png)
#
# #### `got_continent` — Vízgyűjtők és folyóhálózat (`100%` monoton & óceán-kapcsolat)
# ![got_continent hidrológia](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/got_continent_hydrology.png)
#
# #### `twin_continents` — Fantasy Atlasz (`201×318 km`, `1312×2080 px`)
# ![twin_continents atlasz](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/twin_continents_atlas.png)
#
# #### `archipelago` — Fantasy Atlasz (`181×240 km`, `1184×1568 px`)
# ![archipelago atlasz](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/archipelago_atlas.png)
#
# #### `highland_inland_sea` — Fantasy Atlasz (`181×240 km`, `1184×1568 px`)
# ![highland_inland_sea atlasz](https://raw.githubusercontent.com/Psychol0g1st/generative-networks-project/master/docs/results_v3/highland_inland_sea_atlas.png)
