# Új téma kutatás: osztály-/szövegfeltételes generálás valós termékhez – kutatási jegyzet

**Dátum:** 2026-11-09  
**Cél:** Egyéni Colab-notebook projekt (Generatív hálózatok), beadás 2026.12.04., MP4 < 50 MB.  
**Keret:** órai DDPM + U-Net + classifier-free guidance ([Ho & Salimans, arXiv:2207.12598](https://arxiv.org/abs/2207.12598)), opcionálisan szövegtisztítás (óra VII). A régi fantasy overworld/tile ötlet **nem** folytatódik; a saját szintetikus adatgenerálástól függő témákat kerüljük.  
**Jelölések:** *(forrás)* = elsődleges forrásban ellenőrizve; **[becslés]** = saját mérnöki becslés, nem ellenőrzött; **[nem ellenőrzött]** = csak másodlagos forrás vagy nem sikerült az elsődleges oldalon megerősíteni.

## Vezetői összefoglaló

**Ajánlás: 1. hely – egyedi emoji/sticker-csomag generátor (Twemoji, CC BY 4.0), 2. hely (tartalék) – Nouns avatar-generátor (HF `m1guelpf/nouns`, CC0, szöveg-/attribútumfeltétellel).**

- **Emoji:** a legerősebb eladható story (cégek/közösségek egyedi emoji-/sticker-csomagja: Slack/Discord/Teams jellegű használat), a 72×72 PNG forrás hivatalosan elérhető, osztály = Unicode group/subgroup (kinyerhető a Unicode `emoji-test.txt`-ből), a kimenet látványos 32×32 / 64×64-en. Fő kockázat: kis adatméret (néhány ezer fájl, **[becslés]**) → memorizálás; attribúció kötelező (CC BY 4.0).
- **Nouns:** a legkisebb adatkockázat – kész, nyilvános HF dataset (≈49,9k kép, kép+szöveg oszlop, CC0 a dataset kártya szerint), natív 32×32-es pixelart (a kártyán 320×320 JPEG). Gyengébb story (avatar-generátor), és a képek maguk is alkatrész-kombinációk (könnyű a feladat, kevésbé „valós”).
- **Kizárva / nem ajánlott:** olyan „MIT” címkés emoji HF dataset-ek, amelyek valójában Apple/Google stb. gyártói glyphjeit tartalmazzák; DTD textúra (nincs formális licenc); Fashion Product Images (licenc nem ellenőrizhető); Fashion-MNIST mint *új* téma (túl közel az órához).

**Fő megjegyzés:** a dátum közel van (beadás ~3,5 hét múlva), ezért a két ajánlott téma közül azt érdemes választani, ahol a *tanító adat az első napon betölthető*. Döntési szabály a „Következő lépés” szakaszban.

---

## A) Értékelési szempontok

| # | Szempont | Mit jelent az 1–5 skálán (5 = a legjobb) |
|---|---|---|
| S | Valós probléma / eladható story | 5 = közvetlen termék-use-case, egy mondatban eladható |
| L | Licenc | 5 = elsődleges forráson ellenőrzött, korlátozás nélküli (CC0/CC BY/MIT); 3 = ShareAlike vagy ellentmondó jelzések |
| R | Felbontás / méret illeszkedés | 5 = natívan 28–64 px, kész formátum |
| C | Colab Free-n ~1–2 óra | 5 = kis adat/felbontás, biztosan belefér |
| D | Látványos demo | 5 = vizuálisan erős rács/widget/animáció |
| K | Adatkockázat (5 = kevés kockázat) | 5 = kész, tiszta, letölthető, labelezett |

Colab Free keret: az erőforrások **nem garantáltak**, a GPU-típus változik, a maximális futásidő legfeljebb 12 óra, az üresjárati időtúllépés nem publikus ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). Ezért minden terv: checkpoint Drive-ra, smoke test előbb.

## B) Pontszámtáblázat (összesítve)

| Jelölt | S | L | R | C | D | K | **Össz. (max 30)** |
|---|---|---|---|---|---|---|---|
| 1. Egyedi emoji/sticker-csomag (Twemoji, CC BY 4.0) | 5 | 4 | 4 | 5 | 5 | 3 | **26** |
| 2. Nouns avatar-generátor (CC0, szöveg/attribútum) | 3 | 4 | 5 | 5 | 4 | 4 | **25** |
| 3. Quick, Draw! doodle-ikon/sticker (CC BY 4.0) | 3 | 5 | 4 | 5 | 3 | 3 | **23** |
| 4. EuroSAT műholdkép szintetikus bővítés (MIT) | 4 | 4 | 4 | 3 | 3 | 4 | **22** |
| 5. Fruits-360 termékkatalógus-illusztráció (CC BY-SA 4.0) | 3 | 3 | 4 | 4 | 4 | 3 | **21** |

A pontszámok szubjektívek; az indoklás a jelöltenkénti szakaszokban van.

---

## C) Jelöltek

### 1. Egyedi emoji / sticker-csomag generátor (Twemoji + Unicode kategóriák)

**Story:** „Egy csapatnak/közösségnek/márkának egyedi emoji-csomag kell (Slack, Discord, Teams); kézzel rajzolni lassú. Add meg a kategóriát (vagy rövid szöveget), a modell új, a készlet stílusában lévő emojit generál.”

| Mező | Érték |
|---|---|
| Dataset | [Twemoji](https://github.com/jdecked/twemoji) (v17.0, minden RGI emoji a Unicode 17.0 / Emoji 17.0 szerint) *(forrás)* |
| Licenc | **Grafika: CC BY 4.0**, kód: MIT; az attribúció README-ben/About-ban/láblécben elfogadott *(forrás: [Twemoji README](https://github.com/jdecked/twemoji))* |
| Felbontás | Alapértelmezett PNG **72×72**; SVG is elérhető *(forrás: ugyanott)* |
| Méret | A repo oldal nem közli a darabszámot; **[becslés]** néhány ezer fájl, bőr-/hajszín-variánsok, zászlók és ZWJ-szekvenciák kiszűrése után ~1–2 ezer használható alap-emoji |
| Osztálycímkék | A Twemoji fájlnevei kódpontok, **nem** kategóriák. Címke forrása: [Unicode `emoji-test.txt`](https://unicode.org/Public/emoji/latest/emoji-test.txt) (kódpont, státusz, név, `# group:` és `# subgroup:` sorok; a fejléc szerint jelenleg v18.0, 2026-04-30; Unicode © + [terms of use](https://www.unicode.org/terms_of_use.html)). A Twemoji v17-hez a **v17-es** emoji-test.txt a verziótartó választás **[javaslat]** |
| Ajánlott felbontás / modell | 32×32 RGBA→RGB fehér háttérre vagy 64×64; órai U-Net, kisebb csatornaszám (pl. 64–128 base ch) **[becslés]** |
| Colab idő | **[becslés]** 32 px-en 20–60 perc, 64 px-en 1–2 óra T4-en; kis adat miatt hamar konvergál |

**Fő kockázat:** kis N → memorizálás (a modell másolja a tanító emojikat). Mérséklés: stílusegységes forrás (csak Twemoji, ne keverd Fluent/Noto/OpenMoji-val), 10–12 szűk subgroup mint osztály, enyhe augmentáció (kis eltolás; flip csak szimmetrikus kategóriáknál), videóban nearest-neighbour ellenőrzés („ez nem másolat”). Másodlagos kockázat: attribúció és az emoji-test.txt ↔ Twemoji verzió-eltérés.

**Demo-ötlet (videó):**
1. Probléma: „egyedi emoji-csomag kell, a rajzolás drága”.
2. Osztály-rács: azonos zaj, 10 kategória (animal, food-fruit, …).
3. Guidance-sweep w = 0 / 2 / 5 / 8 egy kategórián (CFG látványos hatása).
4. Widget: kategória + seed + guidance → 16 emoji „sticker sheet”, PNG letöltés.
5. Opcionális szöveg-híd (óra VII): emoji-név → `clean_text` → kulcsszó → kategória (tisztítás: kisbetű, írásjelek, stopword).

**Pontozás:** S5 (közvetlen termék), L4 (CC BY 4.0 + attribúció; Unicode terms külön), R4 (72→32/64 egyszerű), C5, D5, K3 (kis N, címkeépítés kell) = **26**.

---

### 2. Nouns avatar-generátor (szöveg-/attribútumfeltétellel)

**Story:** „Alkalmazás/közösség profilkép-generátora: válassz szemüveget, fejformát, testszínt, háttérhangulatot – kapsz egyedi, pixelart avatart.” Szöveges feltétel = a dataset saját, sablonos leírása.

| Mező | Érték |
|---|---|
| Dataset | [`m1guelpf/nouns`](https://huggingface.co/datasets/m1guelpf/nouns) (HF) *(forrás)* |
| Licenc | **CC0-1.0** a dataset kártya szerint *(forrás)*. A Nouns-művészet CC0 jellegét csak másodlagos források említik ([pl. összefoglaló cikk](https://decrypt.co/resources/what-are-nouns-the-nft-dao-building-open-source-ip)); a Nouns saját monorepo README/assets README oldalán a CC0 említése **nem** volt megerősíthető **[nem ellenőrzött az elsődleges forrásnál]** |
| Méret | ~49,9k sor (49 859), ~328 MB, egyetlen train split, Parquet *(forrás)* |
| Felbontás | A kártyán 320×320 JPEG; a Nouns avatar natívan 32×32 pixelart (másodlagos források, **[nem ellenőrzött]**) → 32×32-re downscale (nearest) |
| Címkék | `text` oszlop (108–160 karakter), automatikusan generált sablon: szemüveg stílus+szín, fej (tárgy/lény alakú), test szín, háttér meleg/hideg; példa: „a pixel art character with square black glasses, a hotdog-shaped head and a peachy-colored body on a warm background” *(forrás: dataset viewer)* |
| Ajánlott felbontás / modell | 32×32, órai CFG U-Net; feltétel: (a) háttér meleg/hideg + test-szín osztály (4–8 osztály) vagy (b) szavas bag-of-words embedding a `text`-ből |
| Colab idő | **[becslés]** 32 px, ~50k kép: 30–90 perc T4-en |

**Fő kockázat:** a képek egy kis alkatrészkészlet kombinációi (másodlagos források: ~240 fej, ~140 kiegészítő, 30 test, ~23 szemüveg, 2 háttér; **[nem ellenőrzött]**), ezért a feladat könnyű és a „valós probléma” gyengébb; a Nouns NFT-kötődés miatt a story-t avatar-generátor appként kell keretezni. Az auto-caption sablonos – a szövegfeltétel valójában néhány attribútum.

**Demo-ötlet:** attribútum-menü (szemüveg × fej × háttér) → 4×4 avatar rács; guidance-sweep; „ugyanaz a zaj, más háttér/szín” mátrix; reverse-diffúzió animáció egy avatarra.

**Pontozás:** S3, L4, R5, C5, D4, K4 = **25**.

---

### 3. Quick, Draw! doodle-ikon / sticker generátor

**Story:** „Egyszerű vonalas ikon/sticker-készlet app UI-hoz kategória szerint (cat, apple, car, …)”.

| Mező | Érték |
|---|---|
| Dataset | [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) *(forrás)* |
| Licenc | **CC BY 4.0** (Google, Inc.) *(forrás: repo README)* |
| Méret / osztályok | ~50 millió rajz, **345** kategória *(forrás)* |
| Felbontás | Egyszerűsített rajzok **28×28 szürkeárnyalatos** `.npy` bitmapként (a rajz bounding boxára középre igazítva) *(forrás)*; fájlméretet a README nem közöl |
| Letöltés | Google Cloud Storage (`gsutil`), kategóriánként; a repo 2025-03-11-én archiválva, csak olvasható *(forrás)* |
| Ajánlott modell | 28×28 (vagy 32×32 padding), 8–12 kategória × ~5–10k rajz; az óra FashionMNIST-kódja szinte változtatás nélkül |
| Colab idő | **[becslés]** 20–45 perc |

**Fő kockázat:** a rajzok moderáltak, de „még tartalmazhatnak nem megfelelő tartalmat” (a README figyelmeztet); zajos, emberi rajzok → a minőség egyenetlen. Story gyenge (a pontos „eladható termék” nem egyértelmű), és a kimenet szürke, a videóban kevésbé látványos. Előnye: tiszta, elsődleges forráson ellenőrzött licenc és gyors tanítás.

**Demo-ötlet:** 10 kategória rács; guidance-sweep; osztályok közötti interpoláció (cat→dog); „doodle-ból ikon” utófeldolgozás (küszöbölés, színezés).

**Pontozás:** S3, L5, R4, C5, D3, K3 = **23**.

---

### 4. EuroSAT műholdkép: szintetikus bővítés ritka földhasználati osztályra

**Story:** „Földhasználat-osztályozókhoz kevés példa van egyes osztályokra; osztályfeltételes generátor szintetikus mintákat ad.”

| Mező | Érték |
|---|---|
| Dataset | [EuroSAT](https://github.com/phelber/EuroSAT) · [torchvision `EuroSAT`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html) (RGB verzió; `download=True`) *(forrás)* |
| Licenc | **MIT** a repo szerint; a Sentinel adatra az EU Copernicus feltételek vonatkoznak (a repo hivatkozza) *(forrás)* |
| Méret / osztályok | 27 000 címkézett, geo-referált kép, **10** osztály *(forrás: repo + [arXiv:1709.00029](https://arxiv.org/abs/1709.00029))*; osztálynevek (HF RGB tükör): AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake ([giswqs/EuroSAT_RGB](https://huggingface.co/datasets/giswqs/EuroSAT_RGB), másodlagos) |
| Felbontás | **64×64** px, osztályonként 2000–3000 kép (a paper alapján, [keresési összegzés](https://arxiv.org/pdf/1709.00029)); a torchvision doksi nem közöl felbontást vagy osztályszámot |
| Ajánlott modell | 64×64 RGB, U-Net 64–96 base ch; vagy 32×32-re csökkentve a gyorsabb tanításért |
| Colab idő | **[becslés]** 64 px-en 1,5–3 óra T4-en – a keret felső határán |

**Fő kockázat:** 64 px + 27k kép → a tanítás a Free GPU határán van; a paper szerint a képek nincsenek atmoszféra-korrigálva (színeltolódás); az „adatbővítés javít-e” állításhoz külön osztályozó-kísérlet kellene (és a projekt nem klasszifikációs). A kimenet nem „csinos”, a demo kevésbé látványos.

**Demo-ötlet:** 10 osztály rács, guidance-sweep, „Residential vs Industrial” kontraszt, opcionális kis osztályozó-teszt valós vs. valós+szintetikus.

**Pontozás:** S4, L4, R4, C3, D3, K4 = **22**.

---

### 5. Fruits-360: termékkatalógus-illusztráció

**Story:** „Zöldséges/étel-app vagy webshop egységes stílusú termékikonjai fajta szerint.”

| Mező | Érték |
|---|---|
| Dataset | [Fruits-360 (100×100)](https://github.com/fruits-360/fruits-360-100x100) *(forrás)* |
| Licenc | **CC BY-SA 4.0** az új repóban *(forrás)*. A régi [Horea94/Fruit-Images-Dataset](https://github.com/Horea94/Fruit-Images-Dataset) oldal **MIT**-et jelez (és 90 483 kép/131 osztály régi verziót) → **ellentmondó jelzések, ShareAlike a konzervatív olvasat** |
| Méret / osztályok | 200 201 kép (150 179 train / 50 022 test), **278** osztály *(forrás: új repo)* |
| Felbontás | 100×100 *(forrás)*; 32/64 px-re csökkenthető |
| Ajánlott modell | 32×32, 8–12 osztály; 64×64 opcionális |
| Colab idő | **[becslés]** 32 px-en 30–60 perc |

**Fő kockázat:** a fájlnév-előtagok („r”, „r2”) szerint a képek forgatott felvételek ugyanarról a gyümölcsről (turntable) → sok közel-duplikátum, egységes háttér/póz → könnyű, de „unalmas” és memorizálásra hajlamos; CC BY-SA 4.0 miatt a származék is ShareAlike-os; a story (termékillusztráció) gyenge a már létező vektoros ikon-készletek mellett.

**Demo-ötlet:** faj-rács, guidance-sweep, „fajták közötti” interpoláció (alma→körte).

**Pontozás:** S3, L3, R4, C4, D4, K3 = **21**.

---

## D) Megvizsgált, de elvetett források

| Forrás | Miért elvetve | Hivatkozás |
|---|---|---|
| HF `ChengAoShen/emoji_with_text` | A kártya „MIT”-et jelöl, 64×64 RGBA, 47 192 példa, a képleírás gyártót is nevez (több platform emojija); a tényleges glyph-jogok (pl. Apple/Google) **nem** feltétlenül MIT → licenc-kockázat. Az oldal közvetlen lekérése 401 hibát adott; az adatok keresési kivonatból valók | [keresési eredmény, másodlagos](https://huggingface.co/datasets/ChengAoShen/emoji_with_text/blob/main/README.md) **[nem ellenőrzött]** |
| HF `permutans/emoji-liif` | Apple-eredetű, „Research/Academic Use Only”, nincs képleírás | [kártya](https://huggingface.co/datasets/permutans/emoji-liif) **[másodlagos]** |
| OpenMoji | Grafika CC BY-SA 4.0 (ShareAlike), de 72×72 és 618×618 PNG elérhető; stílusegységes – szükség esetén Twemoji tartaléka | [OpenMoji](https://github.com/hfg-gmuend/openmoji) *(forrás)* |
| Noto Emoji | Képek főleg Apache 2.0, fontok SIL OFL 1.1; PNG méret az oldalon nem szerepel | [noto-emoji](https://github.com/googlefonts/noto-emoji) *(forrás)* |
| Microsoft Fluent UI Emoji | Repo licenc MIT (Microsoft Corporation) *(forrás: [LICENSE](https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/LICENSE))*; HF-tükör (Norod78, 768×768, 7 564 sor, MIT) stílusváltozatokat (flat/color/high contrast, light/dark) kever → stílusok szétválasztása kell; a szöveges címke („person supervillain high contrast default”) hasznos lehet | [HF tükör](https://huggingface.co/datasets/Norod78/microsoft-fluentui-emoji-768) – **jó tartalék az 1. témához** |
| DTD (textúrák) | 5 640 kép, 47 osztály, 300–640 px; az oldal nem közöl formális licencet, csak „research purposes”-t | [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) *(forrás)* |
| Kaggle/HF „Fashion Product Images (small)” | Licenc nem ellenőrizhető az eredeti oldalon (HF tükör: üres metaadat); max. 512 px | [ceyda tükör](https://huggingface.co/datasets/ceyda/fashion-products-small) **[nem ellenőrzött]** |
| game-icons.net | ~4 100 ikon, CC BY 3.0, de ikononként eltérő lehet (CC0 is), SVG; címke = tag-ek | [about](https://game-icons.net/about.html) *(forrás)* – a stílusa fekete-fehér szilueit; releváns lehet, de nem ellenőriztem teljesen |
| Fashion-MNIST mint *új* téma | MIT, 70k, 28×28 szürke, 10 osztály ([repo](https://github.com/zalandoresearch/fashion-mnist)), de pontosan az órai anyag → nincs új tartalom a beadáshoz | – |

---

## E) Összehasonlítás a 03-as (fantasy tile) jegyzettel

| Szempont | Fantasy tile (03) | Emoji (ajánlott) | Nouns (tartalék) |
|---|---|---|---|
| Adatforrás | Nincs kész, osztályozott dataset | Hivatalos PNG-készlet + Unicode kategória | Kész HF dataset |
| Szintetikus adatgyártás szükséges? | Igen (elsődleges) | Nem (csak szűrés/címkézés) | Nem |
| Licenc-tisztaság | Pack-onként eltérő | CC BY 4.0 (egy forrás) | CC0 (kártya) |
| Story | Játékfejlesztés | Csapat-/márkaemoji | Avatar-app |

---

## F) Ajánlás és következő lépés

**1. hely: Twemoji emoji-csomag generátor.** **2. hely (tartalék): Nouns avatar-generátor.**

**Indoklás:** az emoji témának van a legközvetlenebb termék-története, a forrásadat kis (72×72) és egy licenc alatt áll, a kategóriák a Unicode-ból származnak, és a kimenet látványos. A Nouns témának a legkisebb a technikai kockázata (egysoros betöltés), így biztos tartalék.

**Következő lépés (1–2 nap, még kód előtt):**
1. **Smoke-adatletöltés (kb. 1 óra):** Twemoji 72×72 PNG-k letöltése a repo megfelelő verziójából; Unicode `emoji-test.txt` ugyanazon verzióban; kódpont→(group, subgroup) összekötés.
2. **Szűrés:** zászlók, bőrszín-modifikátorok és ZWJ-szekvenciák kiszedése; számold meg, hány alap-emoji marad subgroup-onként. **Döntési szabály [javaslat]:** ha ≥10 subgroup-ban van legalább ~40–60 emoji, és a minták vizuálisan egységesek → emoji marad; ha összesen < ~800 használható kép, vagy a címkézés 1 nap alatt nem megy, váltás Nouns-ra.
3. **Colab smoke test:** 32×32, órai VI. notebook átültetése (Flowers → emoji osztályok), 5–10 percnyi tanítás, majd nearest-neighbour memorizálás-ellenőrzés.
4. **Licenc-szakasz a notebookban:** Twemoji „Graphics licensed under CC BY 4.0” + attribúció; Unicode terms-of-use hivatkozás.
5. **Videó-vázlat (kb. 4 perc):** probléma → CFG magyarázat egy mondatban → osztály-rács → guidance-sweep → widget → limitáció (kis N, memorizálás).

## Nyitott kérdések a hallgatónak

1. Elfogadható-e az **attribúció** (CC BY 4.0) a notebookban, vagy szigorúan CC0 kell (→ Nouns)?
2. Kell-e **szöveg** bemenet (óra VII híd), vagy elég az osztálycímke?
3. Colab Free vagy Pro? (32 vs 64 px, lépésszám)
4. Megerősíted, hogy a Nouns CC0 státuszát az elsődleges Nouns-forrásnál is ellenőrizzük, mielőtt tartaléknak tekintjük?

---

## Forráslista

- [Classifier-Free Diffusion Guidance, arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Twemoji](https://github.com/jdecked/twemoji) · [Unicode emoji-test.txt](https://unicode.org/Public/emoji/latest/emoji-test.txt) · [Unicode Terms of Use](https://www.unicode.org/terms_of_use.html)
- [HF m1guelpf/nouns](https://huggingface.co/datasets/m1guelpf/nouns) · [nouns-assets README](https://github.com/nounsDAO/nouns-monorepo/blob/master/packages/nouns-assets/README.md)
- [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
- [EuroSAT](https://github.com/phelber/EuroSAT) · [arXiv:1709.00029](https://arxiv.org/abs/1709.00029) · [torchvision EuroSAT](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html) · [HF EuroSAT_RGB](https://huggingface.co/datasets/giswqs/EuroSAT_RGB)
- [Fruits-360 100×100](https://github.com/fruits-360/fruits-360-100x100) · [régi repo](https://github.com/Horea94/Fruit-Images-Dataset)
- [OpenMoji](https://github.com/hfg-gmuend/openmoji) · [Noto Emoji](https://github.com/googlefonts/noto-emoji) · [Fluent UI Emoji](https://github.com/microsoft/fluentui-emoji) · [Fluent HF tükör](https://huggingface.co/datasets/Norod78/microsoft-fluentui-emoji-768)
- [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) · [game-icons.net about](https://game-icons.net/about.html) · [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
