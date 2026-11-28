# 2 perces bemutató videó skript

**Célhossz:** ~2:00 (**269 szó**, nyugodt tempóban)  
**Beadási követelmény:** MP4, **< 50 MB**

---

## Felvétel előtti gyors előkészület

1. Nyisd meg a lefuttatott notebookot (Colabban a lefuttatott `terrain_world.ipynb` vagy [`notebooks/terrain_world.ipynb`](../notebooks/terrain_world.ipynb)), hogy minden kép már betöltve ott legyen.
2. Állítsd a böngésző nagyítását **115–125%**-ra, hogy a képek jól látszódjanak a videón.
3. Készítsd be ezt a 6 megállót, ezeken fogsz végiggörgetni a 2 perc alatt:
   1. A notebook teteje (cím + rövid áttekintés) és egy gyors pillantás a kész világra (`world.png` / `world_atlas.png`)
   2. A letöltött adatok: valós minták és eloszlások (`real_samples.png`, `data_stats.png`)
   3. Az U-Net architektúra és a tanítási görbe (`loss.png`)
   4. A generált minták, irányíthatóság és kiértékelés (`cfg_sweep.png`, `generated_samples.png`, `psd.png`, bióm-táblázat, NN-távolság)
   5. A nagy világ rétegei (`world.png`, `world_hydrology.png`, `world_atlas.png`), opcionálisan a [webes felület](../webapp/app.py) rajzvászna, és az exportált fájlok listája
   6. A notebook „Korlátok” szekciója vagy `world_shaded.png`

---

## A felolvasandó történet (2 perc)

### 1. Motiváció (0:00–0:18)
> *Képernyő: A notebook teteje (cím + rövid áttekintés), majd gyors ránézés egy kész világképre (`world.png` / `world_atlas.png`).*

Sziasztok! A projekt témaválasztásánál fontos szempont volt, hogy az órán tanult módszereket egy olyan problémán próbáljam ki, ami a saját hobbimhoz is közel áll. Mivel szabadidőmben fantasy világépítéssel foglalkozom, egy olyan generatív rendszert készítettem, amely földrajzilag hihető domborzatot és felszínborítást állít elő.

---

### 2. Adatgyűjtés (0:18–0:38)
> *Képernyő: Valós adatos cellák (`real_samples.png`, `data_stats.png`).*

Kezdetben meglévő fantasy térképeken gondolkodtam, de ezekből nincs elég nagy és egységes adatbázis. A hiteles fiktív világok alapját viszont a valódi természet összefüggései adják. Ezért nyílt műholdas domborzati és felszínborítási adatokból felépítettem egy több mint hatvannégyezer, egyenként nagyjából tízszer tíz kilométeres területet lefedő adathalmazt, partvidékekkel együtt.

---

### 3. A modell tanítása (0:38–1:00)
> *Képernyő: U-Net architektúra és tanítási görbe (`loss.png`).*

A rendszer alapja egy feltételes U-Net diffúziós modell, amely fokozatos zajeltávolítással generál új tájrészleteket. A hálózat egyszerre tanulja a magassági adatokat és hat felszínborítási kategóriát – például erdőt, füves területet, kopár sziklákat, havat és vizet –, egy 36 osztályos földrajzi címkével, amely a domborzatot, a klímaövet és a tengerszint feletti magasságot írja le.

---

### 4. Irányítás és kiértékelés (1:00–1:22)
> *Képernyő: `cfg_sweep.png`, `generated_samples.png`, majd a kiértékelési metrikák (`psd.png`, bióm-táblázat, NN-távolság).*

Az irányíthatóságot classifier-free guidance segítségével valósítottam meg, amivel szabályozható a feltételek erőssége. A kiértékelés során igazoltam, hogy a generált tájak követik a földrajzi szabályokat – például a hó a hideg, magas régiókba kerül –, spektrális szerkezetük illeszkedik a valós adatokéhoz, és a modell másolás nélkül hoz létre új mintákat.

---

### 5. Nagy kiterjedésű térképek és export (1:22–1:46)
> *Képernyő: A nagy világ rétegei (`world.png`, `world_hydrology.png`, `world_atlas.png`), opcionálisan a webes felület rajzvászna, valamint az exportált fájlok.*

Összefüggő kontinensekhez egy előre megtervezett – vagy a webes felületen kézzel rajzolt – térképvázlaton alkalmaztam MultiDiffusion-alapú, átfedéses mintavételt. A közös zajeltávolítás eltünteti az illesztési éleket, így 240-szer 318 kilométeres világot kapunk, amelyet lefelé folyó folyóhálózat és tavak egészítenek ki, és 16 bites magasságtérképként játékmotorokba exportálható.

---

### 6. Összegzés (1:46–2:00)
> *Képernyő: A notebook „Korlátok” szekciója vagy `world_shaded.png`.*

Jelenlegi korlát a nagyjából 153 méteres felbontás, illetve hogy a folyóhálózat utólagos hidrológiai lépés, nem teljes időbeli eróziószimuláció. A rendszer ugyanakkor stabil alapot ad hihető fiktív világok procedurális létrehozásához és továbbfejlesztéséhez. Köszönöm a figyelmet!

---

## Gyors cserejegyzetek felvételhez

- Ha a **`full`** (`z=9`) futás képeit mutatod a `full-hd` helyett: cseréld a *„hatvannégyezer”* szót *„negyvenötezer”*-re, a *„153 méteres”*-t pedig *„306 méteres”*-re.
- Ha a **webes felületet** nem mutatod meg a videóban: az 5. pont elejéről hagyd ki a *„– vagy a webes felületen kézzel rajzolt –”* közbevetést.

---

## Ha túl nagy lenne a videófájl (> 50 MB)

Ha a felvétel mérete 50 MB fölé megy, ezzel a paranccsal szép minőségben 10–20 MB köré kicsinyítheted:

```bash
ffmpeg -i nyers_felvetel.mp4 \
  -vf "scale=1280:-2" -r 30 \
  -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p \
  -c:a aac -b:a 128k \
  -movflags +faststart \
  terrain_world_demo.mp4
```
