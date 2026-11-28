# Valós terepből tanuló világgenerátor (feltételes DDPM + CFG)

Egyetlen, Google Colabban önállóan futtatható notebook ([`notebooks/terrain_world.ipynb`](notebooks/terrain_world.ipynb)), amely **valódi földi domborzati és földborítási adatokból** tanul, majd **osztályfeltételes diffúziós modellel** (U-Net + Classifier-Free Guidance) és átfedéses (MultiDiffusion-stílusú) mintavétellel összefüggő, játék- vagy térképmotorba exportálható világokat generál.

## Miért jött létre a projekt?

A projekt célja egy **fantasy világépítéshez is használható térkép- és világgenerátor** létrehozása a kurzuson tanult generatív hálózatokkal (U-Net, DDPM, Classifier-Free Guidance). Mivel a kész, szabad licencű fantasy térkép-gyűjtemények túl kicsik egy diffúziós modell betanításához, a modell **valódi földi domborzati és műholdas földborítás-adatokon** tanulja meg a hegyek, völgyek és az élőhelyek természetes összhangját — így az eredményből saját világok építhetők.

---

## Adatforrások (valós, nyílt adatok)

A notebook a szükséges adatokat anonim HTTP/S3-eléréssel maga tölti le és gyorsítótárazza (`.npz`):

| Adat | Forrás | Szerep | Licenc / Kredit |
|---|---|---|---|
| **Domborzat (DEM)** | [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Terrarium PNG, `z=9`, ~306 m/px) | 1 csatorna relatív domborzat (relief), globális `asinh`-skálázással | SRTM / GMTED / 3DEP — *SRTM data courtesy of the U.S. Geological Survey* ([attribúció](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)) |
| **Bióm / földborítás** | [ESA WorldCover 2021](https://esa-worldcover.org) (10 m COG, anonim S3 range-olvasás) | 6 bióm-arány csatorna: *erdő, cserje/gyep, szántó/épített, kopár, hó/jég, víz/vizes élőhely* | CC BY 4.0 — *© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021)* |

### Adat-előkészítés és feltételek
- **Ablakok:** 1500 véletlen `z=9` csempéből (óceán kiszűrése után) **30 583 db** `32×32`-es ablak (~10×10 km / ablak).
- **36 osztály (4 × 3 × 3):**
  - *domborzat-osztály* (4): síkság, dombság, hegység, magashegység (ablak-szórás kvartilisek: 8,6 / 20,4 / 63,0 m)
  - *szélességi sáv* (3): trópusi (`< 23,5°`), mérsékelt (`< 50°`), boreális (`≥ 50°`)
  - *magassági sáv* (3): alföld (`< 500 m`), közép (`500–1500 m`), magas (`> 1500 m`)
- **Kiegyensúlyozás és térbeli split:** osztályonkénti plafon (`cap=3000`) + 8×8 csempés blokk-split, így **25 166 train** és **3 771 validációs** ablak (a szomszédos ablakok nem szivárognak át).
- **Globális `asinh`-skálázás:** nem csempénkénti min-max (az eltüntetné a különbséget síkság és magashegység között), hanem átlaglevonás után rögzített skála (`S0=100 m`, `DMAX=2000 m`).

---

## Modell és módszer

- **Architektúra:** órai modernizált **U-Net** (~24,0 M paraméter), `7` bemeneti/kimeneti csatorna (1 relief + 6 bióm-arány), 4 felbontási szint `(64, 128, 256, 256)`, `GroupNorm`, `GELU`, `ResBlock`, `SinEmb` időbeágyazás, középső `Self-Attention` blokk, 36 + 1 osztály-embedding.
- **Diffúzió és tanítás:** koszinusz zajütemezés (`T=400`), ε-predikció (MSE), CFG feltétel-eldobás (`p_uncond=0.15`), `AdamW` + koszinusz lr-lecsengés, `fp16` autocast, `EMA` súlyok (`decay=0.999`), forgatás/tükrözés augmentáció, 20 000 lépés (`batch_size=64`).
- **Mintavétel:** determinisztikus **DDIM** (50 lépés) + Classifier-Free Guidance (`w=0.5`, továbbá CFG-sweep `w ∈ {0, 1, 2, 4}`).
- **Világ-összeállítás:** **MultiDiffusion-stílusú** átfedéses mintavétel (16 px lépésköz, Hanning-súlyozás) egy `10×14`-es osztályrácson → `176×240 px` (~54×73 km) egybefüggő világ; az abszolút magasságot osztályfüggő, térben korrelált alapmagasság-mező adja hozzá.

---

## Főbb eredmények (`MODE = "full"`, 20 000 lépés)

| Metrika | Eredmény | Jelentése |
|---|---|---|
| **Végső train loss (mozgóátlag)** | `~0.037` (40 perc, RTX 3060) | Stabil konvergencia |
| **Osztályonkénti relief-szórás** | sík ~4–5 m → domb ~12–15 m → hegy ~30–37 m → magashegy ~105–234 m | A feltétel jól irányítja a domborzat karakterét |
| **Bióm-összetétel (átl. absz. eltérés)** | `0.117` (pl. hó/jég `0.01` alföldön → `0.48–0.74` boreális magas sávban) | A modell tanulja a klíma- és magasságfüggő biómokat |
| **Radiális teljesítmény-spektrum (PSD)** | Valós és generált görbe szinte egybeesik | Valósághű több léptékű terepszerkezet |
| **Memorizálás-ellenőrzés (NN távolság)** | generált `2.36` vs. valós val `1.84` | Nem másolja a tanító ablakokat |
| **Varrat-arány (világ-összeállítás)** | **átfedéses `1.09`** vs. független ablakok `7.39` (`1.0` = nincs varrat) | Varratmentes világ-összefűzés |

### Exportált kimenetek (`outputs/`)
- `world_heightmap_16bit.png` — 16 bites szürkeárnyalatos heightmap (Unity / Godot / Blender importra kész)
- `world_meta.json` — skálázási metaadatok (`max_m`, `px_size_m`, méret, bióm-nevek, kreditek)
- `world_biome_mask.png` és `world_biome.png` — pixelenkénti bióm-index maszk és árnyékolt bióm-előnézet
- `world_hillshade.png`, `world_shaded.png`, `world.png` — vizuális előnézetek
- Diagnosztikai ábrák: `real_samples.png`, `data_stats.png`, `loss.png`, `generated_samples.png`, `cfg_sweep.png`, `psd.png`

---

## Futtatás

### Google Colab (ajánlott)
1. Nyisd meg a [`notebooks/terrain_world.ipynb`](notebooks/terrain_world.ipynb) fájlt Google Colabban.
2. Válassz GPU futtatókörnyezetet: `Runtime → Change runtime type → GPU`.
3. Gyors kipróbáláshoz állítsd a 2. cellában `MODE = "smoke"`-ra (~2–3 perc); teljes tanításhoz hagyd `MODE = "full"` értéken.
4. `Runtime → Run all`. Colabban a tömörített adat (`.npz`), a checkpoint és a kimenetek Google Drive-ra (`/MyDrive/worldgen`) mentődnek, így a futás megszakítás után is folytatható.

### Helyi szerkesztés / notebook újraépítés
A notebook forrása verziókezelhető Python-fájlban van:
```bash
# Notebook generálása a forrásból (full vagy smoke mód)
python scripts/build_notebook.py --mode full
```

---

## Projektstruktúra

- [`notebooks/terrain_world.ipynb`](notebooks/terrain_world.ipynb) — a beadandó, önálló Google Colab notebook
- [`notebook_src/terrain_world.py`](notebook_src/terrain_world.py) — a notebook `# %%` cellás Python forrása
- [`scripts/build_notebook.py`](scripts/build_notebook.py) — `.py → .ipynb` konvertáló script
- [`webapp/`](webapp/) — lokális FastAPI + interaktív webes stúdió (sablonok, kézi rajzvászon, megszakítható élő diffúziós generálás)
- `course_notebooks/` — órai referencia notebookok (I–VII)
- `docs/` — tervezési és kutatási jegyzetek:
  - [`docs/01-kurzus-atmenet.md`](docs/01-kurzus-atmenet.md) — kurzusáttekintés és beadási követelmények
  - [`docs/06-research-vilaggenerator-valos-adat.md`](docs/06-research-vilaggenerator-valos-adat.md) — adatforrás- és módszerkutatás
  - [`docs/07-video-script.md`](docs/07-video-script.md) — 2 perces bemutató videó skriptje és felvételi útmutató

## Ismert korlátok
- A felbontás ~306 m/px: gerincek és völgyek jól látszanak, finom lokális részletekhez második szuperfelbontási szint kellene.
- Az abszolút magasság hozzáadása a generált reliefhez heurisztikus (osztályonkénti eloszlásból vett, térben korrelált alapmező).
- Nincs fizikai hidrológiai/eróziós kényszer, így a generált vízfelületek nem garantáltan „lefelé folynak”.
- A bióm-címkék az ESA WorldCover 2021 osztályozó kimenetéből származnak (a 11 osztály 6 csoportba vonva).
