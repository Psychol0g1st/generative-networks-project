# Hierarchikus fantasy térkép-generálás diffúzióval – kutatási jegyzet

**Dátum:** 2026-11-06  
**Cél:** Egyéni Colab-notebook projekt megvalósíthatósága (~2026.12.04 beadási határidő).  
**Koncepció:** (1) alacsony felbontású bióma/régió térkép → (2) osztályfeltételes CFG DDPM/U-Net tile-ok → (3) összeragasztott overworld.

## Vezetői összefoglaló

**Ajánlás: FELTÉTELES GO** — a pipeline *iskolai demóra* működhet, de **nem** azért, mert van kész, nagy, címkézett fantasy-tile dataset. Ilyen **nincs** megbízható, Colab-barát formában. A CC0 art pack-ek **stílusmintát / seedet** adnak, nem FashionMNIST-méretű osztályonkénti mintát. A realista útvonal: **saját procedurális + erősen augmentált CC0 seed**, **4–6 bióma**, **32×32**, **Perlin biómatérkép**, varratok **elfogadása vagy egyszerű blend**, és a videóban a *hierarchia + CFG* eladása — nem a pixel-tökéletes seamless világ.

**Fő kockázat:** kevés egyedi tile / osztály → módösszeomlás vagy „színfolt-generátor”; varratok; FID elvárások túlzóak lennének.

---

## A) Elérhető tile / terrain adat & art pack-ek (elsődleges források)

### Licenc-keret (amit a pack-ekre hivatkozunk)

| Licenc | Mit jelent gyakorlatban | Forrás |
|---|---|---|
| **CC0 1.0** | Nincs szerzői jogi korlátozás a deed szerint; módosítás, redistribúció, kereskedelmi használat OK; attribution nem kötelező | [CC0 1.0 Deed](https://creativecommons.org/publicdomain/zero/1.0/) |
| **CC BY 4.0** | Szabad használat **attribution** mellett | [CC BY 4.0 Deed](https://creativecommons.org/licenses/by/4.0/) |
| **CC BY-SA 3.0** | Attribution + **ShareAlike** (származékos mű ugyanazon licenc alatt) | [CC BY-SA 3.0 Deed](https://creativecommons.org/licenses/by-sa/3.0/) |

Kenney hivatalos FAQ: az asset oldalakon lévő game asset-ek **CC0 / public domain**; attribution nem kötelező. → [Kenney Support](https://kenney.nl/support)

### Ajánlott / értékelhető pack-ek

| Pack | URL | Licenc (oldal szerint) | Méret / mennyiség | Biómák / tartalom | Slicing? | Fantasy vs real |
|---|---|---|---|---|---|---|
| **Kenney – RPG Base** | [kenney.nl/assets/rpg-base](https://www.kenney.nl/assets/rpg-base) · OGA tükör: [rpg-pack-base-set](https://opengameart.org/content/rpg-pack-base-set) | CC0 ([Kenney](https://www.kenney.nl/assets/rpg-base), [OGA](https://opengameart.org/content/rpg-pack-base-set)) | **230** külön PNG + spritesheet ([Kenney Files 230×](https://www.kenney.nl/assets/rpg-base); [OGA: 230x separate PNG](https://opengameart.org/content/rpg-pack-base-set)) | Grass, dirt, water + épületek, tető, ablak, láda — **nem** tiszta bióma-dataset | Van külön PNG; spritesheet is | Flat / stylized RPG (nem fotorealisztikus) |
| **Kenney – Map Pack** | [kenney.nl/assets/map-pack](https://www.kenney.nl/assets/map-pack) · OGA: [map-pack-180-assets](https://opengameart.org/content/map-pack-180-assets) | CC0 ([OGA](https://opengameart.org/content/map-pack-180-assets); Kenney FAQ [CC0](https://kenney.nl/support)) | **180** asset ([OGA](https://opengameart.org/content/map-pack-180-assets)) | Overworld / map tile-ok, utak, karakterek, objektumok | Separate PNG + sheets ([OGA](https://opengameart.org/content/map-pack-180-assets)) | Stylized map / overworld |
| **Kenney – Block Pack** | [itch.io Block Pack](https://kenney-assets.itch.io/block-pack) | CC0 1.0 ([itch page](https://kenney-assets.itch.io/block-pack)) | **100+** sprite | Block-stílusú terrain + épület/objektum/karakter | Pack ZIP | Stylized RPG/adventure |
| **Kenney – Micro Roguelike** | [kenney.nl](https://kenney.nl/assets/micro-roguelike) · [itch](https://kenney-assets.itch.io/micro-roguelike) · [OGA](https://opengameart.org/content/micro-roguelike) | CC0 ([itch](https://kenney-assets.itch.io/micro-roguelike); [OGA](https://opengameart.org/content/micro-roguelike)) | **280+ / 320+** 8×8 tile (verziótól függ; itch: „Over 320”, OGA 1.2: 280) | Fal, ellenség, item, UI — terrain **kevés**, inkább roguelike atlas | Sheets + separate | Tiny pixel fantasy |
| **Puny World 16×16** | [itch](https://merchant-shade.itch.io/16x16-puny-world) · [OGA](https://opengameart.org/content/16x16-puny-world-tileset) | CC0 ([itch LICENSE + metadata](https://merchant-shade.itch.io/16x16-puny-world); [OGA](https://opengameart.org/content/16x16-puny-world-tileset)) | 16×16 canvas; spritesheet (~98 kB sheet a download listában) | Grass, tree, elevation, dirt path, river, seawater, buildings, resource nodes — **nincs teljes snow/desert pack a főoldalon** (szerző komment: snow/desert WIP) | **Igen**, spritesheet slice | Old-school RPG fantasy |
| **Micro Tileset – Overworld & Dungeon** | [itch](https://thkaspar.itch.io/micro-tileset-overworld-dungeon) | Oldal: **CC0 1.0** + itch metadata CC0; *figyelem:* régebbi kommentekben CC BY 4.0 szerepelt → **ZIP-beli LICENSE fájlt ellenőrizni** | **Százas** 8×8 tile, 2 paletta | Grass, Dirt, Snow, Sand, Water (+ dungeon) — **jó bióma-lefedés** | Sheets | Tiny pixel fantasy |
| **Overworld Autotiles** | [itch](https://dandeliondino.itch.io/overworld-autotiles) | CC0 ([itch](https://dandeliondino.itch.io/overworld-autotiles)) | 16px blob/autotile (Zelda-like) | Terrain autotile set (sarok/él készletek) — **varrat-mitigációra** hasznos, nem nagy train set | Autotile layout / Aseprite | Fantasy Zelda-like |
| **Beast Pixels – Overworld Grass Biome** | [itch](https://beast-pixels.itch.io/overworld-tileset-grass-biome) | CC-0 a leírásban ([itch](https://beast-pixels.itch.io/overworld-tileset-grass-biome)); itch metadata mező **nem** mindig kitöltve → ZIP license ellenőrzés | 1 bióma pack (ZIP 232 kB) | **Főleg grass** — több bióma **nincs** a packban (szerző: nincs terv bővíteni) | Várhatóan sheet | 16-bit overworld fantasy |
| **karsiori – Mountains tileset** | [itch](https://karsiori.itch.io/free-pixel-art-mountains-tileset-and-backgrounds) | CC0 ([itch](https://karsiori.itch.io/free-pixel-art-mountains-tileset-and-backgrounds)) | **120× 32×32** grass/dirt/water + 31 dekor + háttérrétegek | Grass, dirt, water (+ mountain **háttér**, nem feltétlenül top-down bióma osztály) | Részben kész 32×32 tile-ok | Pixel platformer / side-ish |
| **OGA – 12×12 Pixel Terrain (YCbCr)** | [OGA](https://opengameart.org/content/12x12-2d-pixel-art-terrain-tiles) · HF tükör meta: [OpenGameArt-CC0](https://huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0) | CC0 ([OGA / HF licenses mező](https://huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0)) | **16** tile, 12×12 | Kis terrain set (dirt stb.) — **túl kicsi** önálló trainhez | Separate PNG elérhető | Tiny pixel |
| **OGA – Basic Hex Tile Set Plus** | [OGA](https://opengameart.org/content/basic-hex-tile-set-plus-16x16) | CC0 ([OGA](https://opengameart.org/content/basic-hex-tile-set-plus-16x16)) | 16×16 hex; WIP (~cél 64 tile) | Grass, mountain, snow, sand, water, lava, forest… — **hex**, nem négyzetrács | Sheet | Fantasy strategy |
| **OGA – 300+ Isometric Overworld** | [OGA](https://opengameart.org/content/300-isometric-overworld-tiles) | CC0 ([OGA](https://opengameart.org/content/300-isometric-overworld-tiles)) | 360 tile; 256×128 / 128×64 iso | Forest / terrain / water sheet-ek | Sheets + Tiled `.tsx` | Isometric (más pipeline) |
| **[LPC] Overworld** | [OGA](https://opengameart.org/content/lpc-overworld-0) | **CC-BY-SA 3.0 + GPL 3.0** ([OGA](https://opengameart.org/content/lpc-overworld-0)) | Gazdag overworld (grass, sand, snow, water, mountains…) | Jó bióma-lefedés, de **ShareAlike** kötelez | Sheets | Fantasy LPC |
| **Universal Fantasy Roguelike 16×16** | [OGA](https://opengameart.org/content/universal-fantasy-roguelike-tileset-16x16) | **CC-BY 4.0** ([OGA search/snippet](https://opengameart.org/content/universal-fantasy-roguelike-tileset-16x16)) | Bióma szerint tagolt tiles (Grassland, Forest, Mountain, Desert, Swamp, Water, Lava…) | Jó osztály-lefedés; **attribution kell** | Sheet kategóriák | Fantasy roguelike |
| **HF – OpenGameArt-CC0 meta-dataset** | [huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0](https://huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0) | Meta: OGA CC0 tételek listája (~7.3k 2d_art sor a viewer szerint) | **Nem** előkészített (image, label) tile dataset | Kereshető forrásindex; manuális szűrés + letöltés + címkézés kell | Változó | Vegyes |

### Mit *ne* használd train adatként (szerzői jog)

| Forrás | Miért NO | Elsődleges |
|---|---|---|
| **Pokémon / Nintendo sprite-ok** | Kereskedelmi IP; nincs CC0/CC-BY engedély ML trainhez | Ne támaszkodj rajongói scrapekre; nincs szabad licenc |
| **RPG Maker RTP / beépített anyag** (licenc nélkül / csak termékfeltételekkel) | RTP EULA: használat játék futtatására / termékfeltételekhez kötött; **nem** „szabad dataset” | [RPG Maker RTP page / EULA](https://www.rpgmakerweb.com/run-time-package); [GGG Rules (anyaghasználat vásárlókra)](https://rpgmakerofficial.com/en/support/rule/); [JP RTP figyelmeztetések](https://rpgmakerofficial.com/support/rtp/) |
| **Ismeretlen „free tileset” blog-tükör** | Licenc gyakran hiányzik vagy másodkézből jön | Csak pack-oldal + LICENSE fájl |

### Őszinte adat-diagnózis

- A „230 tile” / „180 asset” **összes** sprite, nem 230 minta *osztályonként*.
- Egy bióma osztályra tipikusan **tucatnyi vagy kevesebb** egyedi terrain tile jut egy packból — autotile sarkokkal együtt sem FashionMNIST-szint.
- Stíluskeverés (Kenney flat + Puny pixel + LPC) **káros** CFG-nek, ha összeöntöd: inkább **egy stíluscslád** + procedurális bővítés.
- **Nincs** Torchvision „TerrainTiles” dataset. Összehasonlítás: [FashionMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html), [Flowers102](https://pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html) (102 osztály, **40–258 kép/osztály** a docstring szerint).

---

## B) Használható CFG tanítókészlet 4–8 osztállyal Colabon?

### Rövid válasz

**Igen, de csak ha a „minták” nagy részét te állítod elő (procedurális + augmentáció).** Kész CC0 pack-ekből **önmagukban** 4–8 jól elváló biómaosztályhoz **nincs** elegendő *egyedi* minta egy stabil DDPM-hez.

### Referencia-méretek (elsődleges / hivatalos)

| Dataset | Méret-jelleg | Forrás |
|---|---|---|
| Oxford Flowers102 | 40–258 kép / osztály | [torchvision Flowers102](https://pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html) |
| FashionMNIST | 28×28, 10 osztály (kurzus baseline) | [torchvision FashionMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) |
| DDPM (CIFAR-10 eredmények) | Teljes CIFAR-skálán FID 3.17 (SOTA-korabeli) — **nem** tile-toy elvárás | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) |
| CFG módszer | Conditional + unconditional közös train, conditioning dropout | [arXiv:2207.12598](https://arxiv.org/abs/2207.12598) |

### Gyakorlati minimum (mérnöki becslés, nem papír-tétel)

| Felbontás | Egyedi seed / osztály (CC0 slice) | Cél „effektív” minta / osztály aug után | Megjegyzés |
|---|---|---|---|
| **32×32** | ≥ **30–50** vizuálisan különböző seed *vagy* erős procedurális generátor | **~1k–5k** | Toy CFG Colabban reális |
| **64×64** | ≥ **80–150** seed *vagy* ugyanaz procedurálisan | **~2k–8k** | Több VRAM/idő; Free GPU szűkebb |
| 8 osztály | Kerüld MVP-ben | — | Osztályonkénti adat elvékonyodik |

**Alsó „működik-e egyáltalán” határ 32×32-nél:** ha osztályonként csak ~10–20 egyedi tile van és az aug csak flip/szín, a modell gyakran **színátlagot** tanul. Flowers alsó sávja (~40/osztály) *realisztikus fotóknál* már éppen tanítható — pixel-tile-nál a diverzitás más: jobb **több procedurális variáns**, mint 8 gyenge osztály.

### Augmentáció (ha a pack kicsi)

1. **Geometria:** 90°/180°/270° forgatás, flip (top-down tile-nál OK).  
2. **Palette jitter:** HSV shift szűk sávban (biómaidentitás megmaradjon).  
3. **Mikro-zaj / dither:** kis Gaussian / quantize — pixel-look.  
4. **Crop-resize:** nagyobb sheet-ből 16→32 upscale (nearest) + kis random crop.  
5. **Autotile darabolás:** blob/corner set → külön minták (de címke = bióma, ne „saroktípus”, hacsak nem az a cél).  
6. **Ne:** agresszív RandomResizedCrop, ami elrontja a tile-szerkezetet; ne keverj ellentétes stílusú packeket egy osztályba.

---

## C) Szintetikus adat opciók

| Opció | Leírás | Pros | Cons | Licenc |
|---|---|---|---|---|
| **A. Procedurális tile (zaj + szín + egyszerű alakzatok)** | Perlin/simplex + bióma színramp + random foltok (fűszál, hab, szikla blob) | Korlátlan minta; Colabban gyors; tiszta címke | „Játékasset” minőség gyenge; könnyen felismerhető synth | Saját kód → te birtokolod |
| **B. CC0 seed + procedurális variáns** | 1–N CC0 tile → recolor / noise overlay / partial mask | Jobb vizuális hitelesség | Stílus-drift; túl sok recolor = ugyanaz a mód | Seed CC0 ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)) + saját módosítás |
| **C. Autotile / Wang-sarok készletek expandálása** | Blob set → sok lokális konfiguráció képként | Több minta egy packból | Nem független i.i.d.; modell a sarkokat memorizálhatja | Pack license |
| **D. „Pokémon / RPG Maker stílusú” scrap** | Ismerős JRPG look | — | **Szerzői jogi NO** (lásd A) | TILOS iskolai beadónak |
| **E. Második diffúzió / GAN synth** | Gen → train | Komplexitás robban | Idő/ Cap / értékelés zavaros | Kerüld MVP-ben |

**Ajánlott synth stratégia:** A+B. A notebook elején `generate_dataset(n_per_class=2000)` — ez a projekt *adatpipe*-ja, nem melléklet.

---

## D) Biómatérkép-generálás (egyszerű, nem nehéz GAN)

| Megközelítés | Pros | Cons | Colab demo fit |
|---|---|---|---|
| **Perlin / Simplex → küszöbök → diszkrét biómák** | Gyors, determinisztikus seed, érthető, nulla train | Nem „tanult”; kevésbé „AI wow” önmagában | **★ MVP default** |
| **Szabályalapú cellular automata** (pl. water flood, erdő cluster) | Szép szigetek/partok; kontrollálható | Több kézi szabály; biómaátmenet heurisztika | ★★ kiegészítő a Perlinhez |
| **Kis unkondicionális DDPM a biómatérképre** | Kétszintű diffúzió = erős story | Dupla train;  low-res class-map tanulása adathiányos; idő | ★ csak ha van rá idő **után** a tile modellnek |
| **Kézi / semi-random grid** | Demo-biztos | Gyenge „generatív” érzet | Backup |

**Ajánlás:** biómatérkép = **zaj + szabály**, tile = **CFG DDPM**. Így az órai súly a feltételes diffúzión marad, nem két félkész modellén.

---

## E) Élvarrat-probléma (szomszédos tile-ok)

Független mintavétel osztályonként → **nincs garancia** a szomszédos élek folytonosságára. Ez a koncepció leggyengébb vizuális pontja.

| Mitigáció | Effort | Minőség | Megjegyzés |
|---|---|---|---|
| **1. Elfogadni a varratokat** + videóban kimondani | 0 | Alacsony | **Iskolai OK**, ha a CFG grid látványos |
| **2. Overlap + blend / feather** (4–8 px átfedés, alpha mix) | Alacsony | Közepes | Colabban egyszerű; elmoshatja a pixel-éleket |
| **3. Postprocess:** szomszéd élek átlagolása / Poisson-ish egyszerűsítve | Közepes | Közepes | Ne ígérj tökéletes seamless-t |
| **4. Autotile / corner set a ragasztáskor** | Közepes | Jó *ha* van készlet | Diffúzió helyett/ mellett szabályos átmenet; kevésbé „tiszta gen” |
| **5. Neighbor-conditioned generálás** (maszk / edge channel / partial denoise) | Magas | Legjobb elvben | Out of scope solo Dec MVP-hez |
| **6. Nagyobb „chunk” (pl. 2×2 bióma patch) generálása** | Magas | Jobb | Több feltétel, több adat |

**MVP:** (1) + opcionális (2). Ha van idő: Puny/Autotile packból **víz–fű átmenet** szabályosan, a „belső” cellák diffúzióval.

---

## F) Ajánlott MVP (1 fő, Colab Free/Pro)

### Scope

| Paraméter | Érték |
|---|---|
| Osztályok | **6:** `water`, `grass`, `forest`, `mountain`, `sand`, `snow` (swamp/lava = stretch goal) |
| Tile felbontás | **32×32** RGB (nearest upscale a demógridhez) |
| Biómatérkép | **16×16** vagy **32×32** cella, Perlin → argmax bióma |
| Modell | Órai **U-Net + DDPM + CFG** ([DDPM](https://arxiv.org/abs/2006.11239), [CFG](https://arxiv.org/abs/2207.12598)) |
| Train lépés (becslés) | **~30k–80k** step, batch 64–128, Free GPU-n **2–8 óra**; Pro-n gyorsabb. Előtte 5–10 perc smoke test |
| Sampling | 50–200 DDPM step / tile; demóhoz kevesebb step is OK |
| Metrika | Osztályonkénti mintarács + „guidance scale” sweep; **FID opcionális**, ne legyen sikerfeltétel |
| Varrat | Elfogadás + könnyű blend |

### Notebook szekciók (egy fájl)

1. **Setup** – seed, GPU, függőségek  
2. **Licenc & adatforrás** – CC0 linkek, saját synth leírás  
3. **Dataset build** – procedurális + opcionális CC0 seed slice/aug → `(image, class_id)`  
4. **DataLoader + viz** – osztályonként 8 minta  
5. **Model** – U-Net (óra VI) + class embedding + CFG dropout  
6. **Train loop** – loss görbe, checkpoint Drive-ra  
7. **Sample grid** – CFG scale 1 / 3 / 7  
8. **World pipeline** – Perlin bióma → tile sample → stitch (+ opcionális blend)  
9. **Demo export** – nagy PNG + rövid animáció (seed → világ)  
10. **Limitációk** – varrat, adat, FID

### Videó storyboard (&lt; 50 MB MP4, kurzuskeret)

1. **0:00–0:20** Probléma: „kell egy fantasy overworld, de kézzel tile-ozni lassú”  
2. **0:20–0:50** Hierarchia ábra: biómatérkép → feltételes tile → stitch  
3. **0:50–1:20** Adat: 6 osztály, synth+CC0; mutasd a train mintákat  
4. **1:20–2:10** Train: loss + GPU; CFG magyarázat egy mondatban  
5. **2:10–2:50** Sampling: ugyanaz a zaj, más class label → más bióma  
6. **2:50–3:40** Élő világgenerálás: seed slider / új térkép → összeragasztott map  
7. **3:40–4:10** Limitáció: varratok közeli crop; mit csinálnál tovább  
8. **4:10–4:30** Összegzés + Colab link

---

## G) Kockázatok

| Kockázat | Súly | Mit tegyél |
|---|---|---|
| **Szerzői jog** (nem-CC0, RTP, Pokémon) | Magas | Csak CC0/saját; BY esetén attribution a notebookban; BY-SA-t inkább kerüld |
| **Túl kevés adat** | Magas | Synth elsődleges; 6 osztály max MVP |
| **Train idő / Colab disconnect** | Közepes | Checkpoint; kisebb U-Net; 32×32; Pro ha elérhető |
| **FID elvárás** | Közepes | Ne ígérj CIFAR-szintű FID-et ([DDPM paper](https://arxiv.org/abs/2006.11239) más domain); vizuális grid + világdemo = értékelhető |
| **Varratok** | Magas vizuálisan | Előre kommunikáld; blend |
| **Stíluskeverés packekből** | Közepes | Egy stíluscsalád |
| **„Ez csak zajszínezés” kritika** | Közepes | Mutasd a CFG class-control-t és a hierarchikus pipeline-t |

---

## H) GO / NO-GO / FELTÉTELES

### **FELTÉTELES GO**

**GO, ha** mind igaz:

1. Az adat **saját procedurális (± CC0 seed)**, nem scrapelt játék IP.  
2. Scope: **≤6 osztály, 32×32, egy CFG DDPM**, biómatérkép **nem** második nehéz modell.  
3. A demó sikere = **hierarchia + feltételes generálás + összerakott térkép**, nem seamless AAA map.  
4. A notebookban explicit **limitációk** (adatvékonyság, varrat).

**NO-GO, ha** a terv:

- 8+ bióma *csak* kézi CC0 tile-okból, synth nélkül; **vagy**
- 64–128 px + neighbor-conditioned seamless + második diffúzió biómára **egy hónap alatt egyedül**; **vagy**
- RPG Maker / Pokémon / licenc nélküli sheet trainadat.

**Tiszta GO** csak akkor lenne, ha létezne kész, osztályozott, több ezer mintás CC0 terrain dataset — **ilyen jelenleg nincs** a vizsgált elsődleges forrásokban.

---

## Ajánlott adat-terv

1. Válassz **egy** stílusmagot: pl. [Puny World CC0](https://merchant-shade.itch.io/16x16-puny-world) *vagy* [Micro Tileset](https://thkaspar.itch.io/micro-tileset-overworld-dungeon) (LICENSE ellenőrzés) *vagy* tiszta synth Kenney flat nélkül.  
2. Slice-olj **seed tile-okat** osztályonként (cél: ≥20–40 vizuális variáns, ha a pack engedi).  
3. Írj `make_tile(class_id, rng)` procedurális generátort → **≥2000 minta/osztály**.  
4. Mentés: `tiles/{class}/00000.png` + `labels.csv`.  
5. Tartsd a nyers pack ZIP-et és a LICENSE/Deed linkeket a notebook markdown cellájában.  
6. Opcionális index: [HF OpenGameArt-CC0](https://huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0) — csak böngészéshez, nem kész loader.

## Ajánlott architektúra-terv

```
Perlin height/moisture  →  discrete biome grid (H×W)
         │
         ▼
for each cell:  z ~ N(0,I),  y = biome_id
         │
         ▼
CFG-DDPM U-Net (óra VI)  →  32×32 RGB tile
         │
         ▼
stitch (+ optional overlap blend)  →  overworld PNG
```

- Train: class dropout ~0.1–0.2 ([CFG paper](https://arxiv.org/abs/2207.12598)).  
- Infer: guidance scale sweep a videóhoz.  
- Ne építs külön CNN osztályozót „fő megoldásként” — a kurzuskeret CFG.

## Nyitott kérdések a hallgatónak

1. **Colab Free vagy Pro?** (meghatározza a 32 vs 64 px és a step budgetot)  
2. Elfogadod-e, hogy a trainadat **többségében szintetikus**, és a CC0 csak stílus/seed?  
3. A videóban a varrat **feature vagy bug**? (ha bugnak érzed → overlap blend kötelező)  
4. Kell-e BY/BY-SA pack (LPC, Universal Fantasy), vagy maradunk **szigorú CC0 + saját** mellett?  
5. Van-e már órai VI notebook, amit 1:1 átírsz Flowers → biome classes-re?  
6. Stretch goal: swamp/lava / autotile partok — **beadás után** vagy beleszuszakolod (kockázatos)?  
7. Micro Tileset: leellenőrzöd a ZIP LICENSE-t (oldal CC0, de volt BY említés a kommentekben)?

---

## Forráslista (elsődleges)

- [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)  
- [Kenney Support (CC0)](https://kenney.nl/support) · [RPG Base](https://www.kenney.nl/assets/rpg-base) · [Map Pack](https://www.kenney.nl/assets/map-pack)  
- [Puny World](https://merchant-shade.itch.io/16x16-puny-world) · [Micro Tileset](https://thkaspar.itch.io/micro-tileset-overworld-dungeon) · [Overworld Autotiles](https://dandeliondino.itch.io/overworld-autotiles) · [Beast Pixels Grass](https://beast-pixels.itch.io/overworld-tileset-grass-biome) · [karsiori Mountains](https://karsiori.itch.io/free-pixel-art-mountains-tileset-and-backgrounds) · [Kenney Block Pack](https://kenney-assets.itch.io/block-pack)  
- OGA példák: [RPG pack base](https://opengameart.org/content/rpg-pack-base-set), [Map pack 180](https://opengameart.org/content/map-pack-180-assets), [12×12 terrain](https://opengameart.org/content/12x12-2d-pixel-art-terrain-tiles), [Hex plus](https://opengameart.org/content/basic-hex-tile-set-plus-16x16), [300+ iso overworld](https://opengameart.org/content/300-isometric-overworld-tiles), [LPC Overworld](https://opengameart.org/content/lpc-overworld-0), [Universal Fantasy Roguelike](https://opengameart.org/content/universal-fantasy-roguelike-tileset-16x16)  
- [HF OpenGameArt-CC0](https://huggingface.co/datasets/nyuuzyou/OpenGameArt-CC0)  
- [torchvision FashionMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) · [Flowers102](https://pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html)  
- [DDPM arXiv:2006.11239](https://arxiv.org/abs/2006.11239) · [CFG arXiv:2207.12598](https://arxiv.org/abs/2207.12598)  
- [RPG Maker RTP / EULA](https://www.rpgmakerweb.com/run-time-package) · [GGG Rules](https://rpgmakerofficial.com/en/support/rule/)

---

*Jegyzet vége. Következő lépés döntés után: adatgenerátor prototípus + órai U-Net átültetés biome labelre.*
