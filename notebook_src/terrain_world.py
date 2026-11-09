# %% [markdown]
# # Valós terepből tanuló világgenerátor – feltételes DDPM (CFG)
#
# **Egyetlen, önálló notebook**: minden telepítés, adatletöltés, tanítás és kiértékelés ebben van.
#
# **Ötlet:** egy osztályfeltételes DDPM (órai U-Net + classifier-free guidance) valódi domborzatot tanul
# 32×32-es ablakokon (~306 m/px, ~10 km-es terepdarabok). A feltétel:
# *domborzat-osztály* (síkság → magashegység) × *szélességi sáv* (trópusi / mérsékelt / boreális).
# A modell **egyszerre** generál relief + 6 bióm-arány csatornát (erdő, cserje/gyep, szántó, kopár, hó/jég, víz).
# A ablakokból átfedéses mintavétellel (MultiDiffusion-stílus) összefüggő **világ** áll össze,
# amit 16 bites heightmapként és bióm-maszkként exportálunk.
#
# **Adat (valós, nem szintetikus):** AWS Terrain Tiles (Terrarium PNG, SRTM/GMTED/3DEP alapú),
# anonim HTTP-n, a notebook maga tölti le; bióm: ESA WorldCover 2021 (10 m, CC BY 4.0, COG, anonim S3-olvasás).
#
# **Kreditek:** *SRTM data courtesy of the U.S. Geological Survey.* A Terrain Tiles forrásonkénti
# attribúciója: <https://github.com/tilezen/joerd/blob/master/docs/attribution.md>.
# Adat: <https://registry.opendata.aws/terrain-tiles/>.
# *© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium*
# (CC BY 4.0): <https://esa-worldcover.org>.
#
# **Futtatás:** Colab → Runtime → GPU, majd "Run all". A `MODE = "smoke"` pár perces gyors próba.

# %%
# 1) Telepítés: csak azt telepítjük, ami hiányzik (Colabon minden alapból megvan)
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
# 2) Beállítások
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

MODE = "full"  # "smoke" = pár perces próba, "full" = a teljes futás

CFG = {
    "smoke": dict(n_coords=150, steps=300, bs=64, cap=300, n_eval=8, world=(3, 4)),
    "full": dict(n_coords=1500, steps=20000, bs=64, cap=3000, n_eval=16, world=(10, 14)),
}[MODE]

Z = 9             # zoom: ~306 m/px az Egyenlítőn
WIN = 32          # ablakméret (px)
T = 400           # diffúziós lépések
N_REL, N_LAT, N_ELV = 4, 3, 3
N_CLS = N_REL * N_LAT * N_ELV
ELV_EDGES = [500.0, 1500.0]   # m: az ablak átlagmagassága -> alföld / közép / magas sáv
S0, DMAX = 100.0, 2000.0     # asinh-skála: globális, rögzített (nem tile-onkénti min-max!)
A_NORM = math.asinh(DMAX / S0)
SEED = 0

IN_COLAB = "google.colab" in sys.modules
WORK = Path("/content/worldgen") if IN_COLAB else Path("data")
if IN_COLAB:
    try:  # Drive-ra mentünk, hogy a futás megszakadása után ne vesszen el az adat / checkpoint
        from google.colab import drive
        drive.mount("/content/drive")
        WORK = Path("/content/drive/MyDrive/worldgen")
    except Exception as e:
        print("Drive nem csatolható, helyi tárolót használunk:", e)
RAW, OUT = WORK / "raw", WORK / "outputs"
for p in (RAW, OUT):
    p.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
print("Mód:", MODE, "| eszköz:", device,
      torch.cuda.get_device_name(0) if device.type == "cuda" else "(CPU – lassú lesz!)")
print("Munkakönyvtár:", WORK.resolve())

# %% [markdown]
# ## 3) Adatépítés: Terrarium-csempék + ESA WorldCover letöltése
#
# A Terrarium PNG a magasságot RGB-be kódolja: `h = R·256 + G + B/256 − 32768` (méter).
# Véletlen z9-es csempéket töltünk le, az óceánosakat kiszűrjük, a szárazföldiekből
# 64 db 32×32-es ablakot vágunk.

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
# A 11 osztályt 6 „bióm-csoportra” vonjuk össze; csatornánként a csoport **aránya** a ~306 m-es pixelben.
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
BIO_NAMES = ["erdő", "cserje/gyep", "szántó/épített", "kopár", "hó/jég", "víz/vizes élőhely"]
BIO_GROUPS = [(10,), (20, 30), (40, 50), (60, 100), (70,), (80, 90, 95)]
K = len(BIO_NAMES)
BIO_COLORS = np.array([(45, 106, 47), (169, 184, 106), (217, 196, 106),
                       (181, 154, 120), (242, 246, 250), (59, 120, 196)], np.float32) / 255
SUB = 4   # a 10 m-es térképet ~76 m-en olvassuk (COG-overview), majd 4×4-es blokkokban arányt számolunk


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
    names = {wc_tile_name(a, b) for a in (lat0, lat1) for b in (lon0, lon1)}   # akár 4 WC-csempe is érintett
    out = None
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1"):
        for nm in names:
            try:
                with rasterio.open(WC_URL.format(name=nm)) as ds:
                    a = ds.read(1, window=from_bounds(lon0, lat0, lon1, lat1, ds.transform),
                                out_shape=(256 * SUB, 256 * SUB), boundless=True, fill_value=0)
            except Exception:       # 404: ott nincs szárazföld; hálózati hiba: kihagyjuk a csempét
                continue
            out = a if out is None else np.where(out == 0, a, out)
    if out is None or (out == 0).mean() > 0.5:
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
print(f"Mont Blanc csempe max: {h_.max():.0f} m (hivatalos: 4806 m)")
assert 4500 < h_.max() < 4900, "A Terrarium-dekódolás nem stimmel!"

# %%
CACHE_NPZ = WORK / f"windows_z{Z}_n{CFG['n_coords']}_wc.npz"

if CACHE_NPZ.exists():
    d = np.load(CACHE_NPZ)
    W_ALL, BIO_ALL, LAT_ALL, TX_ALL, TY_ALL = d["w"], d["bio"], d["lat"], d["tx"], d["ty"]
    print("Betöltve a gyorsítótárból:", CACHE_NPZ)
else:
    coords = sample_coords(CFG["n_coords"], Z, seed=SEED)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        tiles = list(tqdm(ex.map(lambda c: fetch_tile(Z, *c), coords), total=len(coords), desc="csempék letöltése"))
    print(f"{len(coords)} csempe letöltve/ellenőrizve {time.time() - t0:.0f} s alatt")

    land = [(c, h) for c, h in zip(coords, tiles) if h is not None and (h <= 0).mean() <= 0.5]
    n_ocean = len(coords) - len(land)   # óceán / üres csempe kiszűrve
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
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
                if (win <= 0).mean() > 0.2:   # túl sok tenger az ablakban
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

print("Ablakok:", W_ALL.shape, "| magasság min/medián/max:",
      W_ALL.min(), int(np.median(W_ALL)), W_ALL.max(), "m")
print("Átlagos bióm-arány:", dict(zip(BIO_NAMES, (BIO_ALL.mean((0, 2, 3)) / 255).round(3))))

# %% [markdown]
# ## 4) Feltételek, kiegyensúlyozás, térbeli train/val split
#
# * **domborzat-osztály**: az ablak magasság-szórása (kvartilisek) – 4 osztály
# * **szélességi sáv**: |lat| < 23,5° trópusi; < 50° mérsékelt; fölötte boreális
# * **magassági sáv**: az ablak átlagmagassága < 500 m / 500–1500 m / > 1500 m – a relief az átlagot nem tartalmazza,
#   a bióm (hó-, erdőhatár) viszont az **abszolút magasságtól** függ, ezért ez külön feltétel
# * 4 × 3 × 3 = 36 osztály; a ritkán előforduló kombinációk (pl. magashegység tengerszinten) üresek maradnak# * Osztályonként plafon (`cap`), hogy a Szahara/Szibéria ne nyomja el a többit
# * A split **térbeli**: 8×8 csempés blokkok (kb. 10% validáció), így a szomszédos ablakok nem szivárognak át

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
print("Train:", is_train.sum(), "| val:", is_val.sum())
CLS_NAMES = [f"{r}-{l}-{e}" for r in ("sík", "domb", "hegy", "magashegy")
             for l in ("trop", "mérs", "bor") for e in ("alf", "köz", "mag")]
CNT = np.bincount(CLS_ALL[is_train], minlength=N_CLS)
# osztályonként a legtöbb tanítóadattal rendelkező magassági sáv (a rács-ábrákhoz)
MAIN = np.array([[cls_of(r, l, int(np.argmax([CNT[cls_of(r, l, e)] for e in range(N_ELV)])))
                  for l in range(N_LAT)] for r in range(N_REL)])
EVAL_CLS = [c for c in range(N_CLS) if (is_val & (CLS_ALL == c)).sum() >= 8]   # elég validációs adatú osztályok
if not EVAL_CLS:   # nagyon kis (smoke) adatnál: a legtöbb validációs ablakú osztályok
    EVAL_CLS = [int(c) for c in np.argsort(-np.bincount(CLS_ALL[is_val], minlength=N_CLS))[:3]]


def normalize(w):
    """Relief (tile-átlag nélkül) -> [-1, 1] globális asinh-skálával. Az átlagot külön tartjuk."""
    d = w.astype(np.float32) - w.astype(np.float32).mean(axis=(-2, -1), keepdims=True)
    return np.clip(np.arcsinh(d / S0) / A_NORM, -1, 1)


def denormalize(x):
    return S0 * np.sinh(np.asarray(x) * A_NORM)


X_TRAIN = torch.from_numpy(normalize(W_ALL[is_train])).unsqueeze(1).to(device).half()
Y_TRAIN = torch.from_numpy(CLS_ALL[is_train]).long().to(device)
X_VAL = torch.from_numpy(normalize(W_ALL[is_val])).unsqueeze(1).to(device).half()
Y_VAL = torch.from_numpy(CLS_ALL[is_val]).long().to(device)
B_TRAIN = torch.from_numpy(BIO_ALL[is_train]).to(device)   # uint8 (N, K, 32, 32): bióm-arányok
B_VAL = torch.from_numpy(BIO_ALL[is_val]).to(device)
C_TOT = 1 + K                                              # csatornák: relief + K bióm-arány


def bio_to_x(b):
    return b.float() / 255.0 * 2 - 1

# %% [markdown]
# ## 5) Vizualizáció: hillshade + eloszlások
# Szürke heightmapen a részletek elvesznek, ezért **hillshade**-et (árnyékolt domborzat) nézünk.

# %%
def hillshade(h, cell=250.0, azimuth=315.0, altitude=40.0, exag=3.0):
    gy, gx = np.gradient(h.astype(np.float32) * exag, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)
    zen, az = math.radians(90 - altitude), math.radians(azimuth)
    hs = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def shaded_color(h, exag=3.0, cell=306.0, vmax=None):
    """Színezett magasság (terrain colormap) × hillshade -> RGB kép (0..1)."""
    from matplotlib.colors import LinearSegmentedColormap
    land = LinearSegmentedColormap.from_list("land", [  # csak szárazföld: zöld -> barna -> szürke -> hó
        (0.0, "#4c7a3a"), (0.25, "#a3a85a"), (0.5, "#8a6a45"), (0.75, "#9a9a9a"), (1.0, "#ffffff")])
    vmax = vmax or float(h.max())
    rgb = land(np.clip(h / vmax, 0, 1))[..., :3]
    hs = hillshade(h, cell=cell, exag=exag)
    return np.clip(rgb * (0.35 + 0.9 * hs[..., None]), 0, 1)


def show_grid(rows, titles, fname=None, size=1.5):
    """rows: lista, minden elem képek (numpy WINxWIN relief) listája."""
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)))
    axes = np.atleast_2d(axes)
    for r, imgs in enumerate(rows):
        for c, im in enumerate(imgs):
            axes[r, c].imshow(hillshade(im), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].set_title(titles[r], fontsize=8, loc="left")
    plt.tight_layout()
    if fname:
        plt.savefig(OUT / fname, dpi=120)
    plt.show()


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
plt.tight_layout(); plt.savefig(OUT / "data_stats.png", dpi=120); plt.show()

# %% [markdown]
# ## 6) Modell: órai U-Net (GroupNorm, GELU, szinusz-embedding, residual) + osztály-embedding (CFG)
# A `n_cls`-edik index a „nincs feltétel” token; tanítás közben 15%-ban erre cseréljük a címkét.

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
        self.c_emb = nn.Embedding(n_cls + 1, emb)   # +1 = „nincs feltétel”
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


model = UNet(N_CLS, in_ch=C_TOT).to(device)
print(f"Paraméterek: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

# %% [markdown]
# ## 7) Diffúzió (koszinusz zajütemezés) és tanítás
# Zaj-előrejelzés (ε-predikció) + EMA-súlyok + fp16 autocast. A checkpoint a munkakönyvtárba mentődik,
# a futás **folytatható**.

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
abar_prev = torch.cat([torch.ones(1, device=device), abar[:-1]])
post_var = betas * (1 - abar_prev) / (1 - abar)


def q_sample(x0, t, noise):
    a = abar[t][:, None, None, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


def get_batch(bs):
    i = torch.randint(0, len(X_TRAIN), (bs,), device=device)
    x, y = torch.cat([X_TRAIN[i].float(), bio_to_x(B_TRAIN[i])], 1), Y_TRAIN[i]
    k = int(torch.randint(0, 4, ()))       # a terep nem „orientált”: forgatás/tükrözés szabad
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(()) < 0.5:
        x = x.flip(3)
    return x, y


CKPT = WORK / f"unet_{MODE}_bio_elv.pt"
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
step, losses = 0, []
if CKPT.exists():
    ck = torch.load(CKPT, map_location=device)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"]); step, losses = ck["step"], ck["losses"]
    print("Folytatás a checkpointból, lépés:", step)

P_UNCOND, EMA_DECAY = 0.15, 0.999
t0 = time.time()
n0 = len(losses)   # folytatásnál a sebességbecslés csak az új lépésekre vonatkozik
model.train()
while step < CFG["steps"]:
    for g in opt.param_groups:   # koszinusz lr-lecsengés (a végén finomhangolás)
        g["lr"] = 2e-4 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / CFG["steps"])))
    x0, y = get_batch(CFG["bs"])
    y = torch.where(torch.rand(len(y), device=device) < P_UNCOND, torch.full_like(y, N_CLS), y)
    t = torch.randint(0, T, (len(x0),), device=device)
    noise = torch.randn_like(x0)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        loss = F.mse_loss(model(q_sample(x0, t, noise), t, y), noise)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    with torch.no_grad():
        d = min(EMA_DECAY, (1 + step) / (10 + step))
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.lerp_(p, 1 - d)
    losses.append(loss.item())
    step += 1
    if step in (1, 10, 50) or step % 100 == 0 or step == CFG["steps"]:
        el = time.time() - t0
        print(f"lépés {step}/{CFG['steps']}  loss {np.mean(losses[-100:]):.4f}  "
              f"{el:.0f} s  ({el / (len(losses) - n0):.2f} s/lépés, hátra ~{el / (len(losses) - n0) * (CFG['steps'] - step) / 60:.0f} perc)", flush=True)
    if step % 2000 == 0 or step == CFG["steps"]:
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        step=step, losses=losses), CKPT)
model.eval()
plt.figure(figsize=(6, 3)); plt.plot(np.convolve(losses, np.ones(100) / 100, "valid"))
plt.yscale("log"); plt.title("train loss (mozgóátlag)"); plt.savefig(OUT / "loss.png", dpi=120); plt.show()

# %% [markdown]
# ## 8) Mintavétel CFG-vel
# `ε = (1+w)·ε(x,c) − w·ε(x,∅)`. Az x₀-becslést [-1, 1]-re vágjuk. A tanulás után az **EMA** súlyokat használjuk.

# %%
@torch.no_grad()
def eps_cfg(net, x, t, y, w):
    if isinstance(w, (int, float)) and w == 0:
        return net(x, t, y)
    n = len(x)
    e = net(torch.cat([x, x]), torch.cat([t, t]),
            torch.cat([y, torch.full_like(y, N_CLS)])).float()
    return (1 + w) * e[:n] - w * e[n:]


def wvec(w_rel, w_bio):
    """Csatornánkénti guidance: a relief és a bióm-csatornák külön erősséget kaphatnak."""
    if w_bio is None or w_bio == w_rel:
        return w_rel
    return torch.tensor([w_rel] + [w_bio] * K, device=device).view(1, -1, 1, 1)


S_STEPS = 50                                   # DDIM: 400 helyett 50 háló-kiértékelés
TS = np.linspace(T - 1, 0, S_STEPS).round().astype(int)
PAIRS = list(zip(TS, list(TS[1:]) + [-1]))


def ddim_step(x, eps, t, t_prev):
    """Determinisztikus DDIM-lépés a becsült x0 vágásával."""
    a, ap = abar[t], (abar[t_prev] if t_prev >= 0 else torch.ones_like(abar[0]))
    x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
    eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
    return ap.sqrt() * x0 + (1 - ap).sqrt() * eps


@torch.no_grad()
def sample(labels, w=0.5, seed=0, net=None, full=False, w_bio=None):
    """full=False: csak a relief (n, 32, 32); full=True: minden csatorna (n, 1+K, 32, 32)."""
    net = net or ema
    gen = torch.Generator(device).manual_seed(seed)
    y = torch.as_tensor(labels, device=device).long()
    x = torch.randn((len(y), C_TOT, WIN, WIN), device=device, generator=gen)
    for t, t_prev in tqdm(PAIRS, desc=f"mintavétel ({len(y)} db)", leave=False):
        tt = torch.full((len(y),), t, device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            eps = eps_cfg(net, x, tt, y, wvec(w, w_bio))
        x = ddim_step(x, eps.float(), t, t_prev)
    x = x.cpu().numpy()
    return x if full else x[:, 0]


t0 = time.time()
rows, titles = [], []
for c in tqdm(MAIN.ravel(), desc="osztályok"):
    rows.append([denormalize(s) for s in sample([c] * 6, w=0.5, seed=int(c))])
    titles.append(f"generált (w=0.5) – {CLS_NAMES[c]}")
print(f"{MAIN.size * 6} minta {time.time() - t0:.0f} s")
show_grid(rows, titles, "generated_samples.png")

# CFG-sweep: ugyanaz a zaj, növekvő guidance, mérsékelt öv, 4 domborzat-osztály
ws = [0, 1, 2, 4]
rows, titles = [], []
for r in tqdm(range(N_REL), desc="CFG-sweep"):
    c = int(MAIN[r, 1])
    rows.append([denormalize(sample([c], w=w, seed=123)[0]) for w in ws])
    titles.append(f"{CLS_NAMES[c]}:  w = " + " | ".join(map(str, ws)))
show_grid(rows, titles, "cfg_sweep.png", size=2)

# %% [markdown]
# ## 9) Kiértékelés – nem FID, hanem ami a terepnél számít
# 1. szórás-eloszlás osztályonként (valós val vs generált) – „nem lett-e színfolt / sík”
# 2. radiális teljesítmény-spektrum (valós vs generált)
# 3. legközelebbi szomszéd a tanító halmazban (memorizálás-ellenőrzés)

# %%
n_eval = CFG["n_eval"]
gen_x, gen_y = [], []
for c in tqdm(EVAL_CLS, desc="kiértékelő minták"):
    gen_x.append(sample([c] * n_eval, w=0.5, seed=1000 + c)); gen_y += [c] * n_eval
gen_x, gen_y = np.concatenate(gen_x), np.array(gen_y)
val_x = X_VAL.squeeze(1).float().cpu().numpy()
val_y = Y_VAL.cpu().numpy()

print(f"{'osztály':16s} {'valós szórás (m)':>18s} {'generált szórás (m)':>20s}")
for c in EVAL_CLS:
    rs = denormalize(val_x[val_y == c]).reshape(-1, WIN * WIN).std(1)
    gs = denormalize(gen_x[gen_y == c]).reshape(-1, WIN * WIN).std(1)
    print(f"{CLS_NAMES[c]:16s} {np.median(rs):18.1f} {np.median(gs):20.1f}")


# bióm-összetétel osztályonként: valós val vs generált (átlagos arány) – a bióm-csatornák „értenek-e” a feltételhez
print("\nBióm-összetétel (átlagos arány, valós val → generált):")
gen_full, gen_full_y = [], []
for c in tqdm(EVAL_CLS, desc="bióm-minták"):
    gen_full.append(sample([c] * n_eval, w=0.5, seed=2000 + c, full=True)[:, 1:]); gen_full_y += [c] * n_eval
gen_full, gen_full_y = (np.concatenate(gen_full) + 1) / 2, np.array(gen_full_y)
val_bio = B_VAL.float().cpu().numpy() / 255
print(f"{'osztály':16s} " + " ".join(f"{n[:9]:>9s}" for n in BIO_NAMES))
bio_err = []
for c in EVAL_CLS:
    r, g = val_bio[val_y == c].mean((0, 2, 3)), np.clip(gen_full[gen_full_y == c], 0, 1).mean((0, 2, 3))
    bio_err.append(np.abs(r - g).mean())
    print(f"{CLS_NAMES[c]:16s} " + " ".join(f"{a:4.2f}→{b:4.2f}" for a, b in zip(r, g)))
print(f"átlagos abszolút eltérés (arány): {np.mean(bio_err):.3f}")


def radial_psd(imgs):
    f = np.fft.fftshift(np.fft.fft2(imgs - imgs.mean((1, 2), keepdims=True)), axes=(1, 2))
    p = (np.abs(f) ** 2).mean(0)
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - WIN // 2, xx - WIN // 2).astype(int)
    prof = np.bincount(r.ravel(), p.ravel()) / np.bincount(r.ravel())
    return prof[1:WIN // 2]


plt.figure(figsize=(5, 3.5))
plt.loglog(radial_psd(val_x), label="valós (val)")
plt.loglog(radial_psd(gen_x), label="generált (w=0.5)")
plt.xlabel("térbeli frekvencia"); plt.ylabel("teljesítmény"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "psd.png", dpi=120); plt.show()

# memorizálás-ellenőrzés: generált -> legközelebbi train ablak vs val -> legközelebbi train ablak
tr = X_TRAIN.squeeze(1).float().reshape(len(X_TRAIN), -1)
def nn_dist(a):
    a = torch.as_tensor(a, device=device).float().reshape(len(a), -1)
    return torch.cdist(a, tr).min(1).values.cpu().numpy()
sel = np.random.default_rng(0).choice(len(gen_x), min(256, len(gen_x)), replace=False)
sel_v = np.random.default_rng(1).choice(len(val_x), min(256, len(val_x)), replace=False)
print(f"legközelebbi train-szomszéd távolság – generált: {nn_dist(gen_x[sel]).mean():.2f}, "
      f"valós val: {nn_dist(val_x[sel_v]).mean():.2f}  "
      "(ha a generált ≪ val → memorizál)")

# %% [markdown]
# ## 10) Világ-összeállítás: átfedéses mintavétel (MultiDiffusion-stílus)
# Egy nagy vásznon minden lépésben minden 32×32-es ablakra (16 px-es lépéssel) külön becsüljük a zajt
# a saját feltételével, majd a becslések súlyozott átlagát használjuk a **közös** vásznon.
# Így a szomszédos ablakok összeilleszkednek (nincs utólagos összeragasztás).
# A „térképet” egy osztály-rács adja: ezt kézzel is rajzolhatod.

# %%
STRIDE = 16
gh, gw = CFG["world"]
H_W, W_W = STRIDE * (gh - 1) + WIN, STRIDE * (gw - 1) + WIN

# osztály-rács: sima véletlen mező -> 4 domborzat-osztály (állítható / kézzel felülírható)
r_ = np.random.default_rng(7)
field = r_.normal(size=(gh + 4, gw + 4))
for _ in range(3):
    field = sum(np.roll(np.roll(field, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
field = field[2:-2, 2:-2]
REL_GRID = np.digitize(field, np.quantile(field, [0.3, 0.55, 0.8]))
LAT_BAND = 1   # 0 trópusi, 1 mérsékelt, 2 boreális
# magassági sáv: részben a domborzathoz kötött, részben független sima mező (fennsíkok, mély völgyek)
field2 = r_.normal(size=(gh + 4, gw + 4))
for _ in range(3):
    field2 = sum(np.roll(np.roll(field2, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
field2 = field2[2:-2, 2:-2]
zf = lambda a: (a - a.mean()) / a.std()
elv_f = 0.7 * zf(field) + 0.7 * zf(field2)
ELV_GRID = np.digitize(elv_f, np.quantile(elv_f, [0.4, 0.75]))
CLS_GRID = cls_of(REL_GRID, LAT_BAND, ELV_GRID)
for i in range(gh):          # betanítatlan (üres) kombinációk -> a legközelebbi betanított magassági sáv
    for j in range(gw):
        if CNT[CLS_GRID[i, j]] < 20:
            r, e = REL_GRID[i, j], ELV_GRID[i, j]
            ok = [x for x in sorted(range(N_ELV), key=lambda x: abs(x - e)) if CNT[cls_of(r, LAT_BAND, x)] >= 20]
            CLS_GRID[i, j] = cls_of(r, LAT_BAND, ok[0]) if ok else MAIN[r, LAT_BAND]
print("Domborzat-osztály rács (0 = síkság … 3 = magashegység):\n", REL_GRID)
print("Magassági sáv rács (0 = alföld … 2 = magas):\n", ELV_GRID)

_h = np.hanning(WIN + 2)[1:-1]
WMASK = torch.from_numpy(np.maximum(np.outer(_h, _h), 1e-3)).float().to(device)


@torch.no_grad()
def sample_world(cls_grid, w=0.5, seed=0, w_bio=None):
    """Visszaad: (1+K, H, W) – 0. csatorna a relief, a többi a bióm-arány ([-1,1])."""
    gh_, gw_ = cls_grid.shape
    Hc, Wc = STRIDE * (gh_ - 1) + WIN, STRIDE * (gw_ - 1) + WIN
    gen = torch.Generator(device).manual_seed(seed)
    x = torch.randn((1, C_TOT, Hc, Wc), device=device, generator=gen)
    y = torch.as_tensor(cls_grid.ravel(), device=device).long()
    pos = [(i * STRIDE, j * STRIDE) for i in range(gh_) for j in range(gw_)]
    for t, t_prev in tqdm(PAIRS, desc="világ-mintavétel"):
        acc = torch.zeros_like(x); wsum = torch.zeros_like(x)
        patches = torch.cat([x[:, :, a:a + WIN, b:b + WIN] for a, b in pos])
        tt = torch.full((len(pos),), t, device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            eps = eps_cfg(ema, patches, tt, y, wvec(w, w_bio)).float()
        for k, (a, b) in enumerate(pos):
            acc[:, :, a:a + WIN, b:b + WIN] += eps[k:k + 1] * WMASK
            wsum[:, :, a:a + WIN, b:b + WIN] += WMASK
        x = ddim_step(x, acc / wsum, t, t_prev)
    return x[0].cpu().numpy()


t0 = time.time()
world_all = sample_world(CLS_GRID, w=0.5, seed=42)
world_rel_n = world_all[0]
print(f"Világ {H_W}×{W_W} px ({H_W * 0.306:.0f}×{W_W * 0.306:.0f} km) {time.time() - t0:.0f} s")

# Összehasonlítás: független ablakok egyszerű egymás mellé rakása (varratos)
ind = sample(CLS_GRID.ravel(), w=0.5, seed=43).reshape(gh, gw, WIN, WIN)
naive_n = np.concatenate([np.concatenate(list(r), 1) for r in ind], 0)


def seam_ratio(img, period):
    """Átlagos |vízszintes különbség| a varrat-oszlopoknál / máshol (≈1 → nincs látható varrat)."""
    g = np.abs(np.diff(img, axis=1))
    cols = np.arange(g.shape[1])
    on = (cols + 1) % period == 0
    return g[:, on].mean() / g[:, ~on].mean()


print(f"varrat-arány – átfedéses: {seam_ratio(world_rel_n, STRIDE):.2f} | "
      f"független ablakok: {seam_ratio(naive_n, WIN):.2f}   (1.0 = nincs varrat)")

# %%
# Abszolút magasság: relief + osztályfüggő alapmagasság (a tanító adat ablak-átlagaiból)
#
# Az alapmagasságot térben korrelált zajmezőből kapjuk: a zaj kvantilisét az adott osztály
# tanító ablak-átlagainak eloszlásából olvassuk ki. Így minden cella eloszlása helyes,
# de a szomszédos cellák nem ugrálnak függetlenül (a korábbi véletlen választás ezt tette).
rng_w = np.random.default_rng(5)
_k = torch.exp(-0.5 * (torch.arange(-4, 5).float() / 1.5) ** 2); _k /= _k.sum()   # gauss, σ=1.5 cella
_z = torch.from_numpy(rng_w.standard_normal((gh, gw))).float()[None, None]
_z = F.pad(_z, (4, 4, 4, 4), mode="replicate")
_z = F.conv2d(F.conv2d(_z, _k.view(1, 1, 1, 9)), _k.view(1, 1, 9, 1))[0, 0]
u = (_z - _z.mean()) / (_z.std() + 1e-8)     # újra egységnyi szórás
q = (0.5 * (1 + torch.erf(u / 2 ** 0.5))).numpy()   # normál CDF -> ~egyenletes [0,1]
base = np.zeros((gh, gw), np.float32)
for i in range(gh):
    for j in range(gw):
        pool = MEAN_ALL[is_train & (CLS_ALL == CLS_GRID[i, j])]
        base[i, j] = np.quantile(pool, q[i, j])
base_full = F.interpolate(torch.from_numpy(base)[None, None], size=(H_W, W_W),
                          mode="bicubic", align_corners=True)[0, 0].numpy()
relief_m = denormalize(world_rel_n)
height_m = np.clip(base_full + relief_m, 0, None)

# Bióm-térkép: a generált arány-csatornákból a legnagyobb arányú csoport (argmax)
bio_frac = np.clip((world_all[1:] + 1) / 2, 0, 1)
# simítás (5×5 átlag a csatornákon) az argmax előtt: kiszedi a pixel-szintű „só-bors” zajt
bio_sm = F.avg_pool2d(F.pad(torch.from_numpy(bio_frac)[None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0].numpy()
biome_idx = bio_sm.argmax(0)
hs_world = hillshade(height_m, cell=306.0, exag=6.0)
biome_rgb = np.clip(BIO_COLORS[biome_idx] * (0.35 + 0.9 * hs_world[..., None]), 0, 1)

fig, ax = plt.subplots(1, 4, figsize=(21, 5))
ax[0].imshow(REL_GRID, cmap="terrain"); ax[0].set_title("osztály-rács (domborzat)")
ax[1].imshow(hillshade(relief_m), cmap="gray"); ax[1].set_title("generált világ – hillshade")
ax[2].imshow(shaded_color(height_m, exag=6.0)); ax[2].set_title("magasság + árnyékolás (max %.0f m)" % height_m.max())
ax[3].imshow(biome_rgb); ax[3].set_title("generált bióm + árnyékolás")
ax[3].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BIO_COLORS[k]) for k in range(K)], labels=BIO_NAMES,
             loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7, frameon=False)
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "world.png", dpi=130); plt.show()

# %% [markdown]
# ## 11) Export (játék- / térképmotorba importálható)
# * `world_heightmap_16bit.png` – 16 bites szürkeárnyalatos heightmap
# * `world_meta.json` – a PNG-érték → méter átváltáshoz (`méter = érték / 65535 · max_m`)
# * `world_hillshade.png` – szürke árnyékolt előnézet
# * `world_shaded.png` – színezett magasság + árnyékolás
# * `world_biome.png` / `world_biome_mask.png` – bióm-térkép (színes, árnyékolt / index-maszk)

# %%
max_m = float(height_m.max())
Image.fromarray((height_m / max_m * 65535).round().astype(np.uint16)).save(OUT / "world_heightmap_16bit.png")
Image.fromarray((hillshade(height_m, cell=306.0, exag=1.0) * 255).astype(np.uint8)).save(OUT / "world_hillshade.png")
Image.fromarray((shaded_color(height_m, exag=6.0) * 255).astype(np.uint8)).save(OUT / "world_shaded.png")
Image.fromarray((biome_rgb * 255).astype(np.uint8)).save(OUT / "world_biome.png")
Image.fromarray(biome_idx.astype(np.uint8)).save(OUT / "world_biome_mask.png")   # pixelérték = bióm-index
(OUT / "world_meta.json").write_text(json.dumps(dict(
    max_m=max_m, px_size_m=306.0, size_px=[int(H_W), int(W_W)],
    biome_names=BIO_NAMES,
    credits="SRTM data courtesy of the U.S. Geological Survey; AWS Terrain Tiles (Mapzen/Tilezen); "
            "contains data from ESA WorldCover 2021 (© ESA WorldCover project, CC BY 4.0).",
), indent=2))
print("Kimenetek:", sorted(p.name for p in OUT.iterdir()))
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT / "world_heightmap_16bit.png"))

# %% [markdown]
# ## 12) Korlátok (őszintén)
# * A kimenet **relief** (domborzat-forma); az abszolút magasságot osztályonkénti mintavétellel adjuk hozzá, ez heurisztika.
# * A felbontás ~306 m/px: völgyek, gerincek látszanak, de nincsenek finom részletek.
# * A forrás SRTM-alapú (DSM jelleg), a magas szélességeken más forrásból (GMTED) származó adat durvább lehet.
# * A MultiDiffusion-szerű összefűzés képekre igazolt módszer, a terepre való alkalmazása itt kísérleti; a varrat-arány méri a hatását.
# * A generált terep nem fizikai erózió-szimuláció: statisztikailag hasonló, de nem hidrológiailag garantáltan konzisztens.
# * A bióm-csatornák az ESA WorldCover 2021 (CC BY 4.0) **osztályozó-kimenetéből** jönnek, nem terepi mérésből; a „valós” a termék pontosságáig igaz.
# * A bióm 6 összevont csoport (erdő, cserje/gyep, szántó+épített, kopár, hó/jég, víz); a diszkrét térképet arány-csatornák argmaxából kapjuk.
# * A víz-csatorna a magasságtól független: a generált vízfelület nem feltétlenül „lefelé folyik” (nincs hidrológia).
