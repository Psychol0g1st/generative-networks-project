# Világ-/térkép-/terepgenerátor VALÓS, nagy, szabad licencű adaton – kutatási jegyzet

**Dátum:** 2026-11-09  
**Cél:** Egyéni Colab-notebook projekt (Generatív hálózatok), beadás 2026.12.04. 24:00, MP4 < 50 MB (lásd [01](01-kurzus-atmenet.md)).  
**Keret:** órai DDPM + U-Net + classifier-free guidance ([CFG, arXiv:2207.12598](https://arxiv.org/abs/2207.12598)); egyetlen Colab Free notebook, 28–64 px tile, 1–2 óra tréning.  
**Előzmény:** a [03-as jegyzet](03-research-fantasy-map-tiles.md) fantasy overworld ötlete azért bukott, mert az adat **szintetikus és kicsi** volt; az emoji/Twemoji irány ([05](05-research-uj-tema.md)) elvetve.  
**Jelölések:** *(forrás)* = elsődleges forráson ellenőrizve; **[becslés]** = saját mérnöki becslés; **[nem ellenőrzött]** = csak másodlagos forrás vagy nem sikerült megerősíteni; **[mérés]** = ebben a munkamenetben (2026-11-09, WSL) saját magam mértem; **[javaslat]** = tervezési döntés, nem tény.

## Vezetői összefoglaló

**Ajánlott irány (A): „Valós domborzat + bióm” generátor** – egyetlen CFG-DDPM, amely **egyszerre** generál magasságot (heightmap) és bióma-csatornákat 64×64-es ablakokra, valós **SRTM/Copernicus-alapú domborzaton** (AWS Terrain Tiles) és **ESA WorldCover** (CC BY 4.0) földborítás-párokon. Mindkét „szint” valós: a magasság és a bióm is mért adat, nem Perlin-zaj. A világ-összeállítás **RePaint-/MultiDiffusion-szerű átfedéses kiegészítéssel** történik (nincs újratanítás, [RePaint](https://arxiv.org/abs/2201.09865), [MultiDiffusion](https://arxiv.org/abs/2302.08113)). Kimenet: 16 bites heightmap + biome-mask, amit játék/térkép/világépítő eszköz közvetlenül importálhat – ez a „jövőbeli projektekben is hasznos” kritérium.

**Tartalék (B): EuroSAT CFG** – valós Sentinel-2 RGB, 27 000 kép, 64×64, 10 osztály, **MIT** licenc, torchvision/HF betöltés; a CFG osztálycímke közvetlenül az órai VI. notebook. A világ-réteg: valós (ESA WorldCover-ből vett) osztálytérkép → cellánként EuroSAT-szerű tile. Gyengébb: nincs szomszédság-folytonosság, a hasznosság a jövőbeli projektekre alacsony.

**Fő kockázatok (A):** (1) az adatépítő pipeline (GeoTIFF/COG ablakolvasás, mintavétel) a legnagyobb munka – 2-3 nap [becslés]; (2) a bióm-csatornák diszkrét természete diffúzióban; (3) a varrat-mentes összeállítás terepre **nem bizonyított ebben a konkrét beállításban** [nem ellenőrzött]; (4) a Colab Free erőforrásai nem garantáltak ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).

**Mérföldkő-kapu (kockázatcsökkentés):** A0 (csak heightmap, 1. hét) → A (+bióm, 2. hét) → A+ (+4× részletező szint, csak ha marad idő). Ha A0 után a pipeline nem megy, a **novaia kész HF heightmap-dataset** (apache-2.0 címke, 574k kép) vagy a **B (EuroSAT)** tartalék azonnal belép.

---

## A) Értékelési szempontok

Minden szempont 1–5 (5 = a legjobb), összesen max. 40.

| Jel | Szempont | 5 pont jelentése |
|---|---|---|
| V | Valós + nagy adat | mért/valós, ≥ 10⁵ minta vagy gyakorlatilag korlátlan |
| L | Licenc | elsődleges forráson ellenőrzött, szabad (CC0/MIT/PD/CC BY); 2 = ShareAlike/NC/nem ellenőrzött |
| C | Colab Free fit (28–64 px, 1–2 óra) | kis letöltés, belefér |
| F | CFG-feltétel | természetes, kész címke az órai CFG-hez |
| W | Varrat / összeállíthatóság | folytonos mező, átfedéses mintavétel működhet |
| D | Videó-demó | látványos, érthető 4 perc alatt |
| H | Jövőbeli hasznosság (játék/térkép/world-building) | kimenet közvetlenül importálható/újrahasznosítható |
| K | Adatkockázat | 5 = kevés (letölthető, tiszta, dokumentált) |

---

## B) Pontszámtáblázat

| # | Jelölt | V | L | C | F | W | D | H | K | **Össz. (40)** |
|---|---|---|---|---|---|---|---|---|---|---|
| A | **Saját építésű DEM + ESA WorldCover (heightmap + bióm együtt)** | 5 | 4 | 4 | 4 | 4 | 5 | 5 | 3 | **34** |
| A0 | Csak heightmap (AWS Terrain Tiles, saját építés) | 5 | 4 | 5 | 3 | 4 | 4 | 4 | 4 | **33** |
| A+ | Kétszintű kaszkád: A + 4× részletező (SR3-szerű) szint | 5 | 4 | 3 | 4 | 4 | 5 | 5 | 2 | **32** |
| F | Valós PBR-textúrák (ambientCG, CC0) bióm-feltétellel | 3 | 5 | 4 | 4 | 4 | 3 | 4 | 3 | **30** |
| B | EuroSAT RGB (MIT, 27k, 64×64, 10 osztály) | 3 | 5 | 5 | 5 | 2 | 3 | 2 | 5 | **30** |
| A1 | Kész HF heightmap: `novaia/world-heightmaps-256px` | 4 | 3 | 5 | 2 | 4 | 3 | 3 | 4 | **28** |
| D | Major TOM Core-DEM + Core-S2L2A párok (CC BY-SA) | 5 | 2 | 2 | 3 | 3 | 5 | 4 | 2 | **26** |
| C | BigEarthNet v2 (CDLA-Permissive, 549k) | 5 | 5 | 2 | 3 | 2 | 3 | 2 | 3 | **25** |
| H | Minecraft: Dream-Cubed (SakanaAI) | 4 | 2 | 2 | 4 | 3 | 4 | 4 | 2 | **25** |
| G | OSM-ből renderelt térkép-tile-ok | 4 | 2 | 2 | 3 | 3 | 4 | 4 | 2 | **24** |
| I | CC0 játék-tileset gyűjtemények (Kenney, Puny stb.) | 1 | 5 | 5 | 2 | 3 | 3 | 3 | 1 | **23** |
| E | SEN12MS | 4 | 2 | 1 | 2 | 2 | 3 | 2 | 2 | **18** |
| J | Fantasy-térkép datasetek (HF/Azgaar/Wonderdraft) | 1 | 1 | 3 | 2 | 2 | 3 | 2 | 1 | **15** |

A pontok szubjektívek; az indoklás a jelöltenkénti szakaszokban. A és A0 közel van egymáshoz **szándékosan**: A0 az A első mérföldköve.

---

## C) Jelöltek részletesen

### Közös előfeltétel: a három fő nyílt adatforrás (A / A0 / A+)

| Adat | Link | Licenc (elsődleges forrás) | Felbontás / méret | Hozzáférés Colabban |
|---|---|---|---|---|
| **AWS Terrain Tiles** (Mapzen/Tilezen) | [registry.opendata.aws/terrain-tiles](https://registry.opendata.aws/terrain-tiles/) | Nincs egyetlen licenc: forrásonként más. SRTM: public domain, de a szerző kéri a krediteket („SRTM data courtesy of the U.S. Geological Survey”), külföldön szerzői jogot jelezhetnek; GMTED2010: korlátozás nélkül, kredit kérve; US 3DEP: PD; Ausztrália/Norvégia stb.: CC BY. *(forrás: [Joerd attribution.md](https://github.com/tilezen/joerd/blob/master/docs/attribution.md))* | Web Mercator csempék 256/260/512/516 px, **Terrarium PNG**: `h = R·256 + G + B/256 − 32768` *(forrás: [formats.md](https://github.com/tilezen/joerd/blob/master/docs/formats.md))*. Egy csempe a z8…z15 szinteken **40–103 kB** [mérés] | Anonim HTTP(S): `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png` – a `z8/136/90` és `z12..z15` csempék 200-as válaszát [mérés] ellenőriztem; a bucket: `s3://elevation-tiles-prod` (us-east-1), EU-replika: `elevation-tiles-prod-eu` *(forrás: [AWS Registry](https://registry.opendata.aws/terrain-tiles/))*. A válasz-fejléc listázza a forrás-GeoTIFF-eket (pl. `srtm/N46E011.tif`, `gmted/…`) [mérés] |
| **Copernicus DEM GLO-30** | [registry.opendata.aws/copernicus-dem](https://registry.opendata.aws/copernicus-dem/) | „free of charge” a nyilvánosságnak; a Google Earth Engine katalógus szerint világszerte szabad licenc **két ország (Örményország, Azerbajdzsán) kivételével**; kredit: „© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA, all rights reserved” *(forrás: [AWS](https://registry.opendata.aws/copernicus-dem/), [GEE katalógus](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30))*. Módosított adatra más szöveg kell („produced using Copernicus WorldDEM-30”) – **[nem ellenőrzött]** a hivatalos licenc-PDF-ben (a PDF-et nem tudtam szövegként kiolvasni) | 30 m, Cloud-Optimized GeoTIFF, egy 1°×1° cella ~43 MB [mérés: `Copernicus_DSM_COG_10_N46_00_E012_00_DEM.tif` = 43 246 901 bájt]. **DSM** (felület: épület, növényzet is benne), EGM2008 magassági datum *(forrás: GEE katalógus)* | `s3://copernicus-dem-30m/` (eu-central-1), anonim: `aws s3 ls --no-sign-request …`; Colabban `rasterio`/GDAL `/vsicurl/` ablakolvasás [javaslat] |
| **ESA WorldCover 10 m** (2020 v100, 2021 v200) | [esa-worldcover.org](https://esa-worldcover.org/en/data-access) · [AWS Registry](https://registry.opendata.aws/esa-worldcover-vito/) | **CC BY 4.0**; kredit: „© ESA WorldCover project [év]” *(forrás: esa-worldcover.org)* | 10 m, **11 osztály**: 10 Tree cover, 20 Shrubland, 30 Grassland, 40 Cropland, 50 Built-up, 60 Bare/sparse vegetation, 70 Snow and ice, 80 Permanent water, 90 Herbaceous wetland, 95 Mangroves, 100 Moss and lichen *(forrás: [GEE katalógus](https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200))*; 3°×3° COG csempék, 2651 db, összesen 124 GB *(forrás: [Zenodo](https://zenodo.org/records/7254221), esa-worldcover.org)*. Egy csempe (`…v200_N45E012_Map.tif`) 85 040 674 bájt [mérés] | `s3://esa-worldcover` (eu-central-1), anonim; a v200/2021 útvonal: `v200/2021/map/ESA_WorldCover_10m_2021_v200_N45E012_Map.tif` [mérés: HTTP 200]. Csempe-nevek a 3°-os rács bal-alsó sarkát jelölik (az `N46E012` 404-et adott [mérés]) |

**Megjegyzés a „valós” szintről:** a WorldCover maga is **modell-/osztályozó-kimenet** (Sentinel-1/2-ből), nem terepi mérés. Ez még mindig valós-adat alapú, de az eredményben a bióm „igazság” = a termék osztályozási pontossága. A validációs jelentés pontosságát nem olvastam el **[nem ellenőrzött]**.

---

### A) Saját építésű DEM + WorldCover „heightmap + bióm” (ajánlott)

**Story:** „Rajzolj egy durva térkép-vázat (domborzat-típus + éghajlat-sáv), és a modell valódi földrajzi statisztikájú terepet és biómákat generál, amit egyből betöltesz Unity/Godot/Blender-be.”

| Mező | Érték |
|---|---|
| Adatforrás | Terrain Tiles (vagy Copernicus GLO-30) + ESA WorldCover (fent) |
| Méret | Korlátlan: a Föld szárazföldje. A z9 szinten 4⁹ = 262 144 csempe van globálisan (számítás); ennek a szárazföldi része **[becslés]** ~29 % ≈ 76 000. 5 000 csempe ≈ 80 000 db 64×64 ablak (16/csempe) – FashionMNIST (60 000, [01](01-kurzus-atmenet.md)) skálája, de valós |
| Felbontás | Web Mercator képlettel (számítás): m/px az egyenlítőn = 156 543 / 2^z → z8: ~612 m, **z9: ~306 m**, z10: ~153 m, z11: ~76 m; szélességi körön ×cos φ. 64 px ablak z9-en ≈ 19,6 km·cos φ. A forrás (SRTM) ~30 m *(forrás: Joerd attribution)*, tehát z11-ig nem „hazudik” a felbontás |
| Csatornák | 1 magasság + K bióm-csatorna (K=6–7 játék-biómára összevont WorldCover osztály [javaslat], lásd lent) |
| CFG feltétel | **Ingyen, az adatból számolható** címkék [javaslat]: (a) *domborzat-osztály* – az ablak magasság-szórásának kvantilis-sávja (pl. 4 sáv: síkság / dombság / hegység / magashegység); (b) *szélességi sáv* – a csempe középpontjából (trópusi / mérsékelt / boreális-sarki). Kombinált címke 4×3 = 12 osztály, vagy két embedding összege. Opcionális: Köppen–Geiger (Beck et al.) – **[nem ellenőrzött]**, nem néztem meg a licencét |
| Colab-letöltés | Terrain Tiles: sima HTTP-GET PNG-k párhuzamos szálakkal; WorldCover: `rasterio` ablakolvasás COG-ról (HTTP range) – a COG overview-támogatás és az olvasási sebesség **[nem ellenőrzött]**; egyszeri futtatás után `.npz`-be mentés Drive-ra (pl. 80 000 × 64×64 × 8 csatorna, float16 ≈ 80 000·4096·8·2 B ≈ 5,2 GB – kevesebb csatornával/uint8 bióm-maszkkal ~1,5–2 GB [becslés]) |
| Tile-varrat | Folytonos mezők (magasság, bióm-arányok) → átfedéses mintavétel értelmes: **RePaint-stílus** („csak a reverse lépések módosulnak, a képi részt az ismert pixelekből vesszük, újratanítás nélkül”, [arXiv:2201.09865](https://arxiv.org/abs/2201.09865)) vagy **MultiDiffusion** („több diffúziós út összefűzése, tanítás nélkül”, [arXiv:2302.08113](https://arxiv.org/abs/2302.08113)). Mindkettő **képekre** igazolt; terepre alkalmazni **[javaslat], nem ellenőrzött** |
| Fő kockázat | Az adatépítés (koordináta-transzformációk: Web Mercator csempe ↔ EPSG:4326 WorldCover-ablak), a diszkrét bióm-csatornák, és a magasság-skálázás (lásd anti-színfolt szakasz) |

**WorldCover → játék-bióm összevonás [javaslat]:** `forest` (10), `shrub_grass` (20, 30), `cropland` (40), `built` (50), `bare` (60, 100), `snow_ice` (70), `water_wet` (80, 90, 95). 10 m → ~306 m csökkentésnél ne egyetlen „többségi” osztály legyen, hanem **osztályarány-térkép** (fraction), lásd lent.

**Demo-ötlet (videó):**
1. Kvíz: 8 valódi vs 8 generált hillshade-ablak.
2. Ugyanaz a zaj, 4 domborzat-osztály (síkság → magashegység): CFG-sweep w = 0 / 2 / 5.
3. Fizikai plauzibilitás: valós vs generált **magasság–bióm eloszlás** (hó csak magasan, víz alacsonyan) – egy ábra, ami bizonyítja, hogy nem színfolt.
4. „Rajzolj világot”: 10×10 cellás címke-rács → ~200 km-es átfedéses világ (z9 mellett) → 3D forgó nézet (matplotlib/plotly) → MP4.
5. Export: 16 bites PNG heightmap + bióm-maszk PNG.

**Pontozás:** V5 (mért + gyakorlatilag korlátlan), L4 (több forrás-attribúció + CC BY, kreditkezelés kell), C4, F4, W4, D5, H5, K3 = **34**.

---

### A0) Csak heightmap (saját építés Terrain Tilesból) – 1. mérföldkő

Mint A, de bióm nélkül: DDPM egy csatornán; címke = domborzat-osztály × szélességi sáv. Előny: **nincs WorldCover-olvasás**, csak PNG-k letöltése és Terrarium-dekódolás. Ez a legbiztosabb első eredmény. V5 L4 C5 F3 W4 D4 H4 K4 = **33**.

---

### A1) Kész HF dataset: `novaia/world-heightmaps-256px` (és 360px)

| Mező | Érték |
|---|---|
| Link | [256 px](https://huggingface.co/datasets/novaia/world-heightmaps-256px) · [360 px](https://huggingface.co/datasets/novaia/world-heightmaps-360px) |
| Licenc | **apache-2.0** (dataset-kártya címke). Forrás: SRTM 1 Arc-Second Global; az `novaia/srtm-1-arc-second-global` kártyán **nincs licenc** *(forrás: kártyák)* |
| Méret | 573 995 minta; 256 px: 13,4 GB, 360 px: 22,8 GB; Parquet, PNG bájtok + `latitude`/`longitude` oszlop *(forrás: kártyák)* |
| Készítés | GeoTIFF → szürke PNG (Rasterio + Matplotlib) → 100 db (10×10) négyzet → saját diszkriminátor szűrte a sérült képeket *(forrás: 360px kártya)* |
| Letöltés | `load_dataset(…, streaming=True)` vagy egy shard (`0000.parquet` = 234 822 867 bájt, 10 000 minta [mérés]) |
| CFG feltétel | csak lat/lon (string, pl. `n47`, `e006`) → szélességi sáv; domborzat-osztály a képből számolható |
| **Saját mérés (0000-s shard, 10 000 db)** | 8 bites, 256×256, `L` mód; **egyik kép sem fedi le a teljes 0–255 tartományt** (a minimumok mediánja 58, a maximumoké 164); a kép-értéktartomány mediánja 97; a 30-nál kisebb értéktartományú képek aránya 0,3 % (az első 3000-ben) [mérés] |
| Következtetés | A normalizálás módja a kártyán nincs leírva; a mérés alapján az értékek **nem tile-onkénti min-max-ok**, de **abszolút magasság nem rekonstruálható** (8 bit, a skálázás ismeretlen – valószínűleg a forrás-GeoTIFF szintű, **[nem ellenőrzött]**). Lapos területek ritkák (a szűrő vagy a mintavétel miatt) → torzított eloszlás |
| Fő kockázat | 8 bit → lépcsősödés sima lejtőkön; ismeretlen skálázás → nincs fizikai magasság; nincs bióm |
| Demo | gyors „hegység-generátor”, de a világ-eszközhöz kevésbé használható |

**Pontozás:** V4, L3, C5, F2, W4, D3, H3, K4 = **28**. Használat: A0 gyors előzetes (smoke) és tartalék, nem fő adat.

---

### A+) Kétszintű kaszkád, mindkét szint valós adaton

| Szint | Feladat | Adat | Modell | Feltétel |
|---|---|---|---|---|
| **L1 (makró)** | 64×64 heightmap + bióm, ~306 m/px | Terrain Tiles z9 + WorldCover (lásd A) | CFG-DDPM (órai U-Net) | domborzat × szélességi sáv |
| **L2 (részlet)** | 64→256 px (4×), ~76 m/px | ugyanazon helyek **z11** Terrain Tiles + WorldCover finomabb ablaka | feltételes U-Net: bemenet = L1 fölmintavételezett kimenete (csatorna-konkatenáció) + zaj | L1 kimenet (+ CFG-dropout a feltételre) |

Az L2 ötlete a diffúziós szuperfelbontás: SR3 – „DDPM-et adaptál feltételes generálásra, az alacsony felbontású bemenet vezeti a mintavételt, kaszkádolható” ([arXiv:2104.07636](https://arxiv.org/abs/2104.07636)). Terepre: **Terrain Diffusion** („hierarchia diffúziós modellekből, amely a bolygó-léptékű kontextust a helyi részletekkel köti össze”, „Laplace-kódolás a Föld-méretű értéktartományhoz”, [arXiv:2512.08309](https://arxiv.org/abs/2512.08309)), kódja MIT ([GitHub](https://github.com/xandergos/terrain-diffusion); a súlyok licence nincs megadva) – ez a szakirodalmi igazolás arra, hogy a hierarchikus felépítés valós terepre működik, de az ő rendszerük nagyobb a Colab-keretnél **[becslés]**.  
**Kockázat:** 2 modell = dupla tréning-idő és hibaforrás; csak az A kész állapota után. Pontozás: V5 L4 C3 F4 W4 D5 H5 K2 = **32**.

---

### F) Valós PBR-textúrák (ambientCG, CC0) bióm-feltétellel – a „2. szint” alternatívája

| Mező | Érték |
|---|---|
| Link / licenc | [ambientCG](https://docs.ambientcg.com/license/): minden asset **CC0 1.0**; kereskedelmi felhasználás, játékba illesztés engedélyezett; kredit nem kötelező *(forrás: licenc-oldal)*. A licenc-oldal az AI-tréningről **nem szól** *(forrás: ugyanott)* |
| Méret | **2041 anyag** (`numberOfResults`) az API-n [mérés: `ambientcg.com/api/v2/full_json?type=Material&limit=1`]; kategóriák: Ground 128, Rock 67, Gravel 44, Snow 23, Grass 8, Moss 4 (a `Sand` kategória 0 találatot adott – a név eltérhet) [mérés] |
| Felbontás | Több felbontású letöltések; a pontos fájlformátum/méret **[nem ellenőrzött]** |
| Feltétel | anyag-kategória (Ground/Rock/Snow/…) → egyenesen bióm-szerű CFG-címke |
| Varrat | A textúrák többsége csempézhetőnek készül – ezt **nem ellenőriztem** minden anyagra **[nem ellenőrzött]**; kördiffúziós (periodikus padding) trükk is lehet |
| Kockázat | 2041 anyag kevés → véletlen kivágás-augmentáció kell; a tömeges letöltés szabályait nem néztem meg. A Poly Haven licenc-oldala szerint az API használata **külön API-feltételek** alá esik, amelyeket nem olvastam el *(forrás: [Poly Haven license](https://www.polyhaven.com/license))* |
| Demo | „bióm-festő”: az L1 bióm-térkép fölé generált valós-jellegű talaj-textúra |

Pontozás: V3 L5 C4 F4 W4 D3 H4 K3 = **30**. Az A irányhoz **kiegészítő** (nem alternatíva): a 2. szint „bióm → textúra” lehetne, de a két szint között nincs geometriai kapcsolat (nem SR).

---

### B) EuroSAT RGB (tartalék)

| Mező | Érték |
|---|---|
| Link | [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT) · [Zenodo 7711810](https://zenodo.org/records/7711810) |
| Licenc | **MIT**; a Sentinel-adatra az EU-s nyílt szabály vonatkozik, a Copernicus Sentinel Data T&C ellenőrzését kéri *(forrás: GitHub README, Zenodo)* |
| Méret | 27 000 címkézett kép, 10 osztály, 13 sáv (MS) vagy RGB; `EuroSAT_RGB.zip` 94,7 MB (JPEG), `EuroSAT_MS.zip` 2,1 GB *(forrás: Zenodo)*. HF: `blanchon/EuroSAT_RGB` 27 000 sor, 174 MB (train 16,2k / val 5,4k / test 5,4k); a **HF kártya licence „unknown”** → licenc-alap a Zenodo/GitHub *(forrás: HF kártya)* |
| Felbontás | 64×64 px *(forrás: HF kártya)*. A **földi mintavételi távolságot** a Zenodo és a GitHub oldal **nem közli**; Sentinel-2 RGB natívan 10 m *(forrás: [Major TOM sáv-táblázat](https://huggingface.co/datasets/Major-TOM/Core-S2L2A))* → ≈ 640 m/tile **[becslés]** (a HF kártya „64x64m”-ként is említi, ez ellentmond a 64 px-nek) |
| Osztályok | Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial Buildings, Pasture, Permanent Crop, Residential Buildings, River, SeaLake *(forrás: HF kártya)* |
| Letöltés | `torchvision.datasets.EuroSAT(root, download=True)` (az RGB változat) *(forrás: [torchvision doc](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html))* – a README a régi DFKI tükröket „deprecated”-nek jelöli, a **működőképességet nem teszteltem** **[nem ellenőrzött]**; biztosabb: HF `load_dataset("blanchon/EuroSAT_RGB")` |
| CFG feltétel | az osztálycímke (10) – közvetlen átültetés a VI. notebookból |
| Varrat | A tile-ok **független, különböző helyről származó** foltok; nincs szomszédság-folytonosság → mozaik-hatás; csak blend segít |
| Fő kockázat | Világ-eszközként gyenge (tile-mozaik); osztályok félrevezetők világra (Highway, Industrial); 27k kicsi egy 10 osztályra [becslés: osztályonként ~2–3k] |
| Demo | CFG-rács 10 osztályra; „műholdkép-világ”: valós WorldCover-osztálytérkép → cellánként EuroSAT-tile (osztály-megfeleltetés [javaslat]: Forest→10, Pasture/Herbaceous→30, Annual/Permanent Crop→40, Residential/Industrial/Highway→50, River/SeaLake→80) |

Pontozás: V3 L5 C5 F5 W2 D3 H2 K5 = **30**.

---

### D) Major TOM Core-DEM + Core-S2L2A (nagy, párosított, de ShareAlike és hatalmas)

| Mező | Érték |
|---|---|
| Link | [Core-DEM](https://huggingface.co/datasets/Major-TOM/Core-DEM) · [Core-S2L2A](https://huggingface.co/datasets/Major-TOM/Core-S2L2A) · [GitHub](https://github.com/ESA-PhiLab/Major-TOM) |
| Licenc | **CC BY-SA 4.0** (mindkettő; a szervezet datasetjeinek többsége is) *(forrás: HF kártyák, szervezeti lista)* |
| Core-DEM | 1 837 843 minta, 973 GB; 356×356 px, 30 m (Copernicus GLO-30 alapján); oszlopok: `grid_cell`, `DEM` (GeoTIFF bájt), `thumbnail` (hillshade), `compressed` (PNG) *(forrás: kártya)* |
| Core-S2L2A | 2 245 886 minta, 23 TB; 1068×1068 px, 10 m; 12 sáv + `cloud_mask` + `thumbnail` (RGB PNG) *(forrás: kártya)* |
| Párosítás | Közös `grid_cell` azonosító; **de** a DEM-et a cella UTM-zónájába vetítették, ezért ~2,5 %-nál (41 998 / 1 679 898) inkonzisztens a S2-vel; kivételek: pólusok, dátumvonal, Örményország/Azerbajdzsán hiányzik, -32767 hiányzó érték *(forrás: Core-DEM README)* |
| Letöltés | `fsspec` + `pyarrow` HTTP-n, **egy parquet-fájl** (≈500 sor) oszlopszelektív olvasása; így nem kell a teljes adat *(forrás: kártya)*. Kisebb S2-részhalmaz: [`Core-S2L2A-249k`](https://huggingface.co/datasets/Major-TOM/Core-S2L2A-249k) (248 719 minta, 384×384 px, 352 GB, CC BY-SA 4.0) |
| **Core-LULC** | A [`Major-TOM/Core-LULC`](https://huggingface.co/datasets/Major-TOM/Core-LULC) oldal **üres** (2,49 kB, nincs README) *(forrás: kártya, 2026-11-09)* → földborítás-címkét nem kapunk tőle; ESA WorldCover-t külön kell kötni |
| Hasonló publikált munka | **MESA** (szöveg→terep, 1,3 M 10×10 km-es 2.5D minta, DEM 30 m + S2 10 m, Stable Diffusion 2.1-ből adaptálva; 8 × A100, 80 000 iteráció) – **Colab Free-re nem átültethető**, de az adatötlet igazolt *(forrás: [arXiv:2504.07210](https://arxiv.org/html/2504.07210v1))*. **Geodiffussr**: 380 000 DEM–S2–felirat hármas, 32×32-es alap-textúrák (~30 m/px); az adat kiadása „tervezett”, nincs megerősítve *(forrás: [arXiv:2511.23029](https://arxiv.org/html/2511.23029v1))* |
| Fő kockázat | ShareAlike (az eredmény-adatra); letöltési volumen (egy S2-sor sok MB); pár-illesztés hibák |
| Demo | „satellite-fotó-világ” heightmap-ből: erős vizuál |

Pontozás: V5 L2 C2 F3 W3 D5 H4 K2 = **26**. Későbbi, nagyobb projektbe jó; 4 hétre túl nehéz.

---

### C) BigEarthNet v2

[bigearth.net](https://bigearth.net/): **CDLA-Permissive-1.0**, 549 488 Sentinel-1/Sentinel-2 pár, 19 osztályú CORINE (CLC2018) alapú **multi-label** nómenklatúra; BigEarthNet-S2 ≈ 59 GiB, S1 ≈ 51 GiB; Zenodo `.tar.zst` (10891137); betöltő: ConfigILM. A patch-méretet a főoldal nem közli. A multi-label osztályok CFG-hez egy domináns osztályra egyszerűsítendők; a Colab-letöltés 59 GiB-os (részhalmazzal 5–10 GB) **[becslés]**. Pontozás: V5 L5 C2 F3 W2 D3 H2 K3 = **25**.

### E) SEN12MS

180 662 Sentinel-1/2 + MODIS hármas, 421,3 GiB; a földborítás-címke MODIS-alapú (500 m, durva) *(forrás: [arXiv:1906.07789](https://arxiv.org/abs/1906.07789) másodlagos keresési összefoglaló)*. A **licencet** az elsődleges oldalon nem tudtam megnyitni (hozzáférés megtagadva) → **[nem ellenőrzött]**. Colab Free-re alkalmatlan méret. Pontozás: **18**.

### G) OSM-ből renderelt térkép-tile-ok

- A **hivatalos OSM csempeszerver tiltja a tömeges letöltést és az offline használatot** („Bulk download (scrape) tiles… not permitted”, „Offline use is not permitted”; a szabály az AI/ML-tréningről külön nem szól) *(forrás: [OSM Tile Usage Policy](https://operations.osmfoundation.org/policies/tiles/))*. Tehát saját renderelés kell (vektoradat → raszter), ami Colabban nehéz.
- Az OSM-adat licence (ODbL) **[nem ellenőrzött az elsődleges oldalon]**.
- A kimenet (utcahálózat/épületfoltok) kevésbé „világ-terep”, inkább városi térkép. Pontozás: **24**; kizárva az MVP-ből.

### H) Minecraft: Dream-Cubed

- 2 026 543 chunk (1 667 781 procedurális + 358 762 emberi alkotású), 32×32×32 blokk, 15 bióm-osztály (13 természetes + barlang + falu; az emberi térképekkel 21), hat engedéllyel használt emberi térkép *(forrás: [arXiv:2604.22847](https://arxiv.org/html/2604.22847v1))*. Dataset: [`SakanaAI/DreamCubed2M`](https://huggingface.co/datasets/SakanaAI/DreamCubed2M), kód: [GitHub](https://github.com/SakanaAI/DreamCubed). **Licenc: a README nem közli; a cikk „permissive open-source”-t ír név nélkül** → **[nem ellenőrzött]**. A cikk modellje 3D-DiT ~280M paraméter: Colab Free-re nem fér; a 3D-adat nálunk 2D felsőnézetre lenne vetítendő, és a chunkok folytonossága nem ellenőrzött.
- Más Minecraft-világ-datasetet (ingyenes, valós játékosok térképei) nem találtam, amelynek licence tiszta lenne **[nem ellenőrzött]**. Pontozás: **25**.

### I) CC0 játék-tileset gyűjtemények

A [03-as jegyzet](03-research-fantasy-map-tiles.md) A) része már átvizsgálta: Kenney (CC0, [Kenney Support](https://kenney.nl/support)), Puny World, Micro Tileset stb. Összesen darabszám: száz-pár asset csomagonként; a HF `nyuuzyou/OpenGameArt-CC0` csak forrás-index, nem kész címkézett dataset. **Mennyiségileg a „kis adat” problémát ismétli** (V=1). Egyetlen hasznos szerepe: stílus-referencia vagy a végső render „sprite-réteg” (fák/házak), nem tanítóadat.

### J) Fantasy-térkép datasetek

- HF-en **nem találtam** egyértelműen címkézett, világ-méretű fantasy-térkép datasetet; a legközelebbi a `Angry-Wizard/rpg_grid_maps` (D&D harcrácsok, nem kontinens-térképek, licenc nem ellenőrzött) és a `JAWCF/maps` (nincs kártya) *(forrás: HF keresési találatok, kártyák nem olvasva)* → **[nem ellenőrzött]**.
- **Azgaar Fantasy Map Generator**: web-app, exportja PNG/SVG/JSON; a kódja MIT licencű *(másodlagos forrás: [awesome.ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fazgaar%2Ffantasy-map-generator)), **[nem ellenőrzött az elsődleges repón]***. De: az Azgaar-térképek **procedurálisan generáltak** → ugyanaz a szintetikus-adat probléma, mint a 03-as jegyzetben. A felhasználók által megosztott Wonderdraft/Azgaar térképek licence egyedi, nincs gyűjtemény.
- Pontozás: **15**.

---

## D) HF dataset-keresések eredménye (2026-11-09, HF API, letöltésszám szerint rendezve)

| Téma | Releváns találatok (ID · licenc-címke) | Értékelés |
|---|---|---|
| `heightmap` | `novaia/world-heightmaps-256px/-360px` (apache-2.0, 574k) · `silviaarellano/heightmaps` (mit, 652 sor, README üres) · `SmonkingSheep/Erosion_heightmaps` (cc-by-nc-sa-4.0 – NC!) | Csak a novaia használható nagy adatként |
| `terrain` | `scholarly360/terrain_generation_from_sketch_for_game_assets` (apache-2.0, 2,1k sor, vázlat–eredeti kép pár, tartalma nem tisztázott) · `Project-Ground-Zero/Veloren-terrain-gen-v0` (gpl-3.0) · `tay10r/terrain-erosion` (apache-2.0) | Kicsi/ismeretlen tartalom |
| `satellite` / `sentinel-2` | `sshh12/sentinel-2-rgb-captioned` (**cc-by-nc-4.0**, 4200 kép, CLIP-feliratok) · `falafel-hockey/sentinel2-lejepa-global-diverse-256` (cc-by-sa-4.0, nem olvastam) | NC kizárja a későbbi (játék) használatot |
| `landcover` | `dragon7/LandCover.ai`, `isaaccorley/landcoverai` (**cc-by-nc-sa-4.0**) · `Zongrong/DeepGlobe_LandCover_Classification_Dataset` (licenc-címke nincs) | NC / ismeretlen → kerülendő |

**Tanulság:** a nagy, szabad licencű, használható földborítás/domborzat adat **nem a HF-en**, hanem az AWS Open Data-n (Terrain Tiles, Copernicus DEM, WorldCover) van – ezt kell Colabban saját kóddal feldolgozni.

---

## E) Ajánlott pipeline (A irány)

```
[AWS Terrain Tiles z9 PNG]   [ESA WorldCover COG]
        │ Terrarium dekód          │ ablak + osztályarány (10m → ~306m)
        └──────────┬───────────────┘
                   ▼
   Szűrés: óceán/üres (>50% h<=0), void, sérült
   Stratifikált mintavétel: domborzat-osztály × szélességi sáv × földrész
   64×64 ablakok (16/csempe), térbeli (blokk) train/val split
   Normalizálás: magasság (lásd lent) + bióm-arány csatornák → [-1, 1]
   Mentés: Drive/.npz   (egyszeri futtatás)
                   ▼
   Órai U-Net (GroupNorm, GELU, rearrange, sin-embedding, residual – V. notebook)
   + osztály-embedding (domborzat × szélesség) + CFG-dropout 0.1–0.2 (VI. notebook)
   in/out csatorna: 1 + K     (K≈7)
                   ▼
   Mintavétel w=… ; kimenet: h (float), bióm = argmax(arány-csatornák)
                   ▼
   Világ-összeállítás: címke-rács → sorfolytonos átfedéses (RePaint-/MultiDiffusion-stílus)
   16 bites PNG heightmap + biome-mask PNG + hillshade + 3D-előnézet + MP4
```

### Notebook-szekciók (egy fájl)

1. Setup, seed, GPU-ellenőrzés  
2. Licenc- és kredit-cella (SRTM/USGS, ESA WorldCover, Copernicus DEM ha használt)  
3. Adatépítés: Terrarium-dekód, WorldCover-ablak, mentés; **1 cella a notebook elején kisebb futtatás** („mini-dataset”), a teljes a Drive-ról töltődik  
4. Adat-vizualizáció: hillshade + bióm-szín + a tanító eloszlások (magasság-hisztogram, lejtő, magasság–bióm)  
5. Modell: órai U-Net + CFG (VI) + `K+1` csatorna  
6. Tréning (loss-görbe, checkpoint Drive-ra)  
7. Mintavétel: CFG-sweep, valós vs generált kvíz  
8. Világ-összeállítás (átfedéses), varrat-metrika  
9. Export + 3D-render + MP4  
10. Limitációk (bióm-pontosság, felbontás, nem bizonyított varrat-mentesség)

### Idő- és erőforrás-becslés [becslés]

| Lépés | Becslés |
|---|---|
| Adatépítés (5 000 csempe, párhuzamos HTTP) | 20–60 perc egyszer, majd Drive-ról |
| Tréning (64×64, 8 csatorna, kis U-Net ~10–30 M paraméter, 30–60 ezer lépés) | 1–2 óra Free T4-en (**nem garantált**, [Colab FAQ](https://research.google.com/colaboratory/faq.html)) |
| Mintavétel egy 64×64-es ablak (T=400 lépés, [01](01-kurzus-atmenet.md): a Flowers-gyakorlat T≈400) | másodperc nagyságrend; világ 10×10 ablak átfedéssel 100–400 mintavétel |

### Ütemezés (nap: 2026-11-09, határidő 2026-12-04)

| Dátum | Cél |
|---|---|
| 11-09 → 11-12 | Terrarium-letöltő + dekód + A0 smoke-adat (1000 csempe); A1 (novaia shard) mint összehasonlító |
| 11-13 → 11-19 | A0 tréning + CFG-sweep; **döntés:** kész-e a heightmap-minőség (kapu) |
| 11-20 → 11-26 | WorldCover-csatornák (bióm), A tréning, kiértékelés |
| 11-27 → 12-01 | Világ-összeállítás, export, videó (< 50 MB) |
| 12-02 → 12-04 | Notebook tisztítás, linkek, Neptun, beadás |
A+ (részletező szint) csak ha 11-26-ig az A kész.

---

## F) Hogyan kerüljük el, hogy megint „színfolt-generátor” legyen

Minden pont forrás- vagy mérés-alapú, ahol lehet.

1. **Valós, strukturált adat, nem foltok.** A domborzat statisztikai szerkezete (völgyhálózat, gerincek) a mért adatból jön. A szintetikus 03-as terv hibája (kis N, Perlin) kikerül.
2. **Ne normalizálj tile-onként min-max-szal.** Az novaia-adat 8 bites és a skálázása ismeretlen [mérés] → abszolút relief elveszik, minden terület „ugyanolyan hegyes”. Ehelyett: **float vagy 16 bit**, tile-középértéket levonva, **globális rögzített skála** (pl. aszinh-transzformáció `asinh(h/s0)` [javaslat]) – a Föld-méretű értéktartomány valós probléma; a Terrain Diffusion cikk is külön „kompakt Laplace-kódolást” alkalmaz rá *(forrás: [arXiv:2512.08309](https://arxiv.org/abs/2512.08309) absztrakt)*. A tile átlagmagasságát külön skalár (feltétel vagy utólagos eloszlásból mintavételezett).
3. **Felbontás: legalább 64×64**, és olyan zoom (z9 ≈ 306 m/px), amelyen a gerinc/völgy 5–20 px széles. 28–32 px-en a terep simává mosódik [becslés]. (Hivatkozás: Geodiffussr is 32×32-es alap-textúrákkal dolgozik, de ~30 m/px felbontáson és 380 000 mintán *(forrás: arXiv:2511.23029)*, vagyis más a skála/adatmennyiség.)
4. **Adat-eloszlás kiegyensúlyozása.** A globális mintavétel a Szahara/Szibéria/óceán felé torzul. Ezt a mintavételnél stratifikáld (domborzat × szélesség × földrész), és szűrd az óceánt, a hiányzó értékeket (Copernicus: -32767 hiányzó érték *(forrás: Core-DEM README)*) és a sérült képeket.
5. **Bióm-csatorna: osztályarány, nem többségi címke.** 10 m → 306 m között ~900× terület-összevonás történik [számítás: (306/10)² ≈ 936]; egy „többségi osztály” zajos foltokat adna. Soft arány-csatornák (7 db), generálás után `argmax`.
6. **Közös csatornák → koherencia.** Magasság és bióm egyetlen modellben → a hó magasan, a víz alacsonyan jelenik meg. Ezt **mérd**: valós vs generált *P(bióm | magasság)* hisztogram.
7. **Ne FID legyen a sikerkritérium.** Mérőszámok: magasság- és lejtő-hisztogram, **radiális teljesítmény-spektrum** (valós vs generált), legközelebbi szomszéd a tanító halmazban (memorizálás-ellenőrzés), varrat-metrika (átfedés-sávban a gradiens ugrása). [javaslat]
8. **Térbeli split.** Ha a train és a val ablakok szomszédosak, a memorizálás rejtve marad: blokkonként (pl. 1°×1° cellánként) oszd a halmazt. [javaslat]
9. **Vizualizáció hillshade-del.** Szürke heightmap-en a részletek elvesznek; hillshade + színes bióm az igazi ellenőrzés.
10. **Mód-összeomlás ellen:** CFG-dropout 0.1–0.2 ([CFG](https://arxiv.org/abs/2207.12598)), sok osztály-kombináció, hosszabb tréning, EMA-súlyok (az utóbbi nem órai anyag [javaslat]).
11. **Varrat:** átfedéses kiegészítés; a tisztán független csempe-összeragasztás varratos lenne (03-as jegyzet E szakasz). Ellenőrizd a varrat-metrikával, és mondd ki a videóban, ha marad.

---

## G) GO / NO-GO

**FELTÉTELES GO az A iránynál**, ha mind teljesül:

1. **11-12-ig** az A0 smoke-adat (≥ 1000 csempe) beolvasható, a Terrarium-dekód visszaadja a valós magasságot (egy ismert hegy csúcsmagassága ± néhány 10 m a szomszédos pixelekben).  
2. **11-19-ig** az A0 modell hillshade-en felismerhetően domborzat-szerű, és a kvíz-mintán nem 100 %-ban azonosítható.  
3. A WorldCover-ablakolvasás 5 000 csempére belefér ~1 órába (nem mérve) **[nem ellenőrzött]**; különben bióm helyett *szélességi-sáv + magasság-szabály* csak vizualizációra (és a bióm-csatorna elhagyása).

**NO-GO / váltás B-re (EuroSAT), ha:** 11-19-ig az A0 sem ad elfogadható heightmapet, vagy az adatépítés blokkol.

---

## H) Nyitott kérdések a hallgatónak

1. Elég-e a „valós Föld-terep + valós bióm” mint **világ**, vagy fantasy-hangulat kell? (Utóbbihoz utómunka: más színpaletta/stílus-render, a generált terep megmarad.)  
2. Colab Free vagy Pro? (A 64 px-es, ~30 M paraméteres modell Free T4-en kockázatos; 48 px-szel kisebb a kockázat.)  
3. Elfogadható a **CC BY 4.0 + forrás-kreditek** szöveg a notebookban (SRTM/USGS, ESA WorldCover)?  
4. A jövőbeli projektben milyen formátum a cél (Unity/Godot/Blender/saját motor)? Ez dönti el a 16 bites PNG vs raw vs Terrarium export.  
5. A Copernicus DEM licenc-szövegét (módosított adat jelzése) elolvassuk a hivatalos PDF-ből, vagy maradunk a Terrain Tiles forrás-kreditjeinél?  
6. Mennyire fontos a „kétszintű” ábra a videóban? Ha nagyon, az A+ (4× részletező) a kockázatosabb, de látványosabb.

---

## Forráslista

**Adat**
- [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) · [Joerd attribution.md](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) · [Joerd formats.md](https://github.com/tilezen/joerd/blob/master/docs/formats.md)
- [AWS Copernicus DEM](https://registry.opendata.aws/copernicus-dem/) · [GEE: Copernicus DEM GLO-30](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30)
- [ESA WorldCover – data access](https://esa-worldcover.org/en/data-access) · [AWS Registry](https://registry.opendata.aws/esa-worldcover-vito/) · [Zenodo 7254221](https://zenodo.org/records/7254221) · [GEE WorldCover v200](https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200)
- [EuroSAT GitHub](https://github.com/phelber/EuroSAT) · [Zenodo 7711810](https://zenodo.org/records/7711810) · [HF EuroSAT_RGB](https://huggingface.co/datasets/blanchon/EuroSAT_RGB) · [torchvision EuroSAT](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html)
- [BigEarthNet](https://bigearth.net/) · [SEN12MS arXiv:1906.07789](https://arxiv.org/abs/1906.07789)
- [Major TOM Core-DEM](https://huggingface.co/datasets/Major-TOM/Core-DEM) · [Core-S2L2A](https://huggingface.co/datasets/Major-TOM/Core-S2L2A) · [Core-S2L2A-249k](https://huggingface.co/datasets/Major-TOM/Core-S2L2A-249k) · [Core-LULC](https://huggingface.co/datasets/Major-TOM/Core-LULC) · [Major-TOM GitHub](https://github.com/ESA-PhiLab/Major-TOM)
- [novaia/world-heightmaps-256px](https://huggingface.co/datasets/novaia/world-heightmaps-256px) · [360px](https://huggingface.co/datasets/novaia/world-heightmaps-360px) · [novaia/srtm-1-arc-second-global](https://huggingface.co/datasets/hayden-donnelly/srtm-1-arc-second-global)
- [ambientCG licenc](https://docs.ambientcg.com/license/) · [Poly Haven licenc](https://www.polyhaven.com/license)
- [OSM Tile Usage Policy](https://operations.osmfoundation.org/policies/tiles/)
- [Dream-Cubed GitHub](https://github.com/SakanaAI/DreamCubed) · [HF DreamCubed2M](https://huggingface.co/datasets/SakanaAI/DreamCubed2M)
- Kisebb HF találatok: [sshh12/sentinel-2-rgb-captioned](https://huggingface.co/datasets/sshh12/sentinel-2-rgb-captioned) · [scholarly360/terrain…](https://huggingface.co/datasets/scholarly360/terrain_generation_from_sketch_for_game_assets) · [silviaarellano/heightmaps](https://huggingface.co/datasets/silviaarellano/heightmaps)

**Módszer / irodalom**
- [DDPM arXiv:2006.11239](https://arxiv.org/abs/2006.11239) · [CFG arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- [RePaint arXiv:2201.09865](https://arxiv.org/abs/2201.09865) · [MultiDiffusion arXiv:2302.08113](https://arxiv.org/abs/2302.08113) · [SR3 arXiv:2104.07636](https://arxiv.org/abs/2104.07636)
- [Terrain Diffusion arXiv:2512.08309](https://arxiv.org/abs/2512.08309) · [GitHub](https://github.com/xandergos/terrain-diffusion)
- [MESA arXiv:2504.07210](https://arxiv.org/abs/2504.07210) · [TerraFusion arXiv:2505.04050](https://arxiv.org/abs/2505.04050) · [Geodiffussr arXiv:2511.23029](https://arxiv.org/abs/2511.23029) · [Dream-Cubed arXiv:2604.22847](https://arxiv.org/abs/2604.22847)
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)

---

*Jegyzet vége. Következő lépés a döntés után: Terrarium-letöltő + dekód prototípus (A0), 1000 csempével, hillshade-nézettel.*
