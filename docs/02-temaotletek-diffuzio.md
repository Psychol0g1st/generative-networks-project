# Projektötletek – csak diffúzió (egyéni, Colab)

**Keret:** egy notebook, Google Colab, órai DDPM / U-Net / CFG (és opcionálisan szövegelőkészítés).  
**Nem cél:** klasszikus CNN osztályozó mint fő megoldás.  
**Szűrés:** valós / jól eladható probléma, egyedül megcsinálható, Colab GPU-n demózható ~1 hónap alatt.

Jelölések:
- **Colab★★★** – kis adat, gyors demo (FashionMNIST / 28–64px)
- **Colab★★** – közepes (64–128px, pár ezer kép, órák tréning)
- **Colab★** – szűkebb (előtanított + finetune, vagy nagyon rövid train + erős demo pipeline)
- **Órai kapcsolat:** DDPM / CFG / U-Net / Flowers-szint / szöveg

---

## A) Restaurálás, javítás, zajszűrés (klasszikus „valós probléma”)

1. **Régi fotók zajtalanítása** – DDPM denoise / reverse a sérült képen (scan noise). ★★★  
2. **JPEG-artefakt eltávolítás** – tömörített képek „kijavítása” diffúzióval. ★★  
3. **Motion blur eltávolítás** – elmosott mobilos fotók. ★★  
4. **Eső/hó/csepp eltávolítás** képről (szintetikus eső + reverse). ★★  
5. **Karcolás / por a szkenen** – filmnegatív digitalizálás javítása. ★★  
6. **Alul-/túlexponált fotók helyreállítása** – brightness corruption → generate. ★★  
7. **Hiányzó sávok / torn image inpainting** – maszkolt régió kitöltése. ★★  
8. **Watermark / logo eltávolítás** (etikus: saját watermark). ★★  
9. **QR / barcode körüli zajtisztítás** szkennelés után. ★★★  
10. **Orvosi-szerű zajszűrés demo** – szintetikus „ultrahang-zaj” FashionMNIST/medmnist jellegű adat. ★★ (óvatosan: ne állítsd orvosi diagnózisnak)

## B) Inpainting & szerkesztés

11. **Bútorkatalógus: tárgy eltávolítása a szobából** (maszk + inpaint). ★★  
12. **Selfie háttér kitöltés** – személy kivágása után háttér javítás. ★  
13. **Dokumentum foltok kitöltése** – pecsét/kávéfolt a szöveg körül. ★★  
14. **Térkép / diagram hiányzó részeinek pótlása** (szintetikus). ★★★  
15. **Ruha-textúra javítás** szakadásnál (FashionMNIST → ruhadarab). ★★★  
16. **Logó-hely kitöltés** termékfotón. ★★  
17. **Ablak/tükröződés eltávolítás** üvegen keresztül fotózott képen. ★  

## C) Super-resolution & upscale

18. **Kis ikon → nagyobb pixel-art megőrző upscale** (CFG: stílus). ★★  
19. **Régi 32×32 avatar → 128×128** face-ish / emoji dataset. ★★  
20. **Játék textúra upscale** (kenney / open game art). ★★  
21. **Handwritten digit / sketch feljavítás** diffúziós SR-rel. ★★★  

## D) Feltételes generálás (CFG) – termék, design, oktatás

22. **Ruhacikk generátor osztály szerint** (óra VI erősítése: shop mock). ★★★  
23. **Virágfajta generátor** TF Flowers-re építve (óra VI folytatás). ★★  
24. **Emoji / ikon generátor kategóriára** (smile, food, animal). ★★  
25. **Táblajáték-figura sprite** osztályokkal (warrior, mage…). ★★  
26. **Csomagolás design vázlat** szín/forma osztályokkal. ★  
27. **Tananyag: anatomia / sejt diagram** egyszerű ikon-stílusban (osztálycímke). ★★  
28. **Étel-kategória illusztráció** (salad, dessert…) kártyához. ★★  
29. **Időjárás ikon pack** (sunny, rainy…) app UI-hoz. ★★★  
30. **Kártyajáték lap** ritkaság + típus feltétellel. ★★  

## E) Domain-specifikus „mini termék”

31. **Cipő / sneaker design vázlat** márka-stílus osztályokkal. ★★  
32. **Kávéházi menü illusztráció** ital-típusra. ★★  
33. **Lakberendezés mood tile** (scandi, industrial…) 64px tile. ★★  
34. **Tetoválás flash design** stílus-címkével. ★★  
35. **Gyerekmesés háttér** hangulat szerint (erdő, kastély). ★★  
36. **Board game map tile** (water, forest, mountain). ★★★  
37. **Pixel character walk-cycle frame** irány/osztály szerint. ★  
38. **Növényfajta azonosító + „hasonló növény” generálás** (CFG). ★★  

## F) Adatbővítés (augmentation) – nagyon jól eladható „valós probléma”

39. **Ritka hibák szintetikus mintái** ipari ellenőrzéshez (scratch, dent osztály). ★★  
40. **Handwriting bővítés** kevés minta → több szintetikus. ★★★  
41. **OCR előtti karaktervariánsok** (zajos számjegyek). ★★★  
42. **Állatfaj / madár ritka osztály kiegyenlítés** kis dataseten. ★★  
43. **Skin lesion-szerű szintetikus demo** (csak publikus, nem klinikai claim). ★  
44. **Forgalmi tábla ritka osztály** bővítése. ★★  

## G) Anomália / „mi a hiányzó”

45. **Normál minták tanulása → anomália mint out-of-distribution reconstruction hiba**. ★★  
46. **Pénzérme / gomb „hibás vs jó”** szintetikus defekt. ★★  
47. **Textúra anomália** (szövet szakadás). ★★  

## H) Sketch / edge / layout → kép

48. **Szabadkézi vázlat → termékikon** (edge map conditioning). ★★  
49. **Címke layout box → csomagolás mock**. ★  
50. **Sziluett → állat/virág** (binary mask conditioning). ★★  
51. **Éldetektált épület → színes homlokzat**. ★★  

## I) Szín, stílus, domain transfer (diffúzióval)

52. **Szürkeáárnyalatos → színes** (colorization diffusion). ★★  
53. **Nappal → éjszaka** városfotó párok (kis adat). ★  
54. **Nyár → tél** hangulatváltás. ★  
55. **Fotó → pixel-art** (és fordítva) stílus-CFG. ★★  
56. **Line art → flat color** (képregény panel). ★★  

## J) Idősor / nem „fotó” modalitás (mégis diffúzió)

57. **Mel-spectrogram generálás** hangszerosztályra (képként kezelve). ★★  
58. **Egyszerű drum pattern „kép”** generálás. ★★★  
59. **1D jel → 2D spectrogram javítás** zajos hangra. ★  
60. **Molekula / graph kép-reprezentáció** egyszerű struktúrákra (demo). ★  

## K) Szövegtisztítás + feltételes kép (óra VII híd)

61. **Terméknév / rövid leírás tisztítva → ikon generálás** (embedding vagy osztályra map). ★★  
62. **Tweet/review hangulat → hangulatikon**. ★★★  
63. **Recept cím → ételillusztráció** (kevés osztály). ★★  
64. **Hibaüzenet típus → illusztrált empty-state grafika**. ★★★  
65. **Hashtag → sticker**. ★★  

## L) Interaktív „alkalmazás” a notebookban (erős videó)

66. **Colab widget: osztály + guidance scale + seed → ruha/virág**. ★★★  
67. **Feltöltök zajos képet → denoise gomb**. ★★★  
68. **Maszkot rajzolok → inpaint**. ★★  
69. **„Design studio”**: 3 osztály + 2 guidance → galéria + letöltés**. ★★  
70. **Oktató demó**: élőben mutatja a reverse lépéseket (animáció, mint óra). ★★★  

---

## Gyors rangsor – egyedül + Colab + órai illeszkedés

**Top ajánlók (erős órai illeszkedés, kevés kockázat):**

| # | Ötlet | Miért erős |
|---|---|---|
| 22/66 | Ruhagenerátor CFG + widget | Közvetlen óra VI, demózható |
| 23 | Virággenerátor + UI | Óra VI Flowers folytatás |
| 1/67 | Fotózaj-szűrő alkalmazás | U-Net+DDPM, valós use-case |
| 7/68 | Inpainting (folt/kitöltés) | Látványos videó |
| 39/40 | Adatbővítés ritka osztályokra | Üzleti/akadémiai „valós probléma” |
| 64 | Empty-state illusztráció szövegből | VII + CFG, termékízű |
| 36 | Map tile generátor | Jól érthető, sprite-méret Colab-barát |
| 18 | Icon upscale / SR | Rövid tréning, tiszta metrika |
| 52 | Colorization | Egyértelmű before/after a videóban |
| 45 | Anomália detekció reconstructionnel | Nem „csak pretty pictures” |

**Kerülendők egyedül Colabon (idő/adat/GPU):** teljes Stable Diffusion from scratch, nagy felbontású fotórealisztikus arcok, video diffusion, többnapos train előtanított súlyok nélkül.

---

## Téma-szűrő kérdések (válaszd ki a top 3-at)

1. **Látvány** kell a videóba (szép képek), vagy **metrika** (PSNR, FID, accuracy boost)?  
2. Maradsz **FashionMNIST/Flowers** közelben, vagy hozol **saját/HF** adatot?  
3. Kell-e **szöveges** bemenet (óra VII), vagy elég az **osztálycímke / maszk**?  
4. Inkább **generálás** (új minta) vagy **javítás** (denoise/inpaint/SR)?

Ha megvan 3 kedvenc szám, abból kiválasztjuk az egyet, és felírjuk a konkrét scope-ot (adat, architektúra, Colab runtime, videóvázlat).
