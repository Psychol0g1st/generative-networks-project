# Generatív hálózatok – kurzusáttekintés és projektkeret

Dokumentum célja: rögzíteni, **mit vettünk az órákon**, és milyen **projektkövetelményeknek** kell megfelelni.
A témaválasztás és a megvalósítás későbbi lépés.

---

## Projektkövetelmények (összefoglaló)

| Követelmény | Részlet |
|---|---|
| Cél | Működő alkalmazás, **valós problémára**, az órán tanult megoldásokkal/modellekkel |
| Forma | **Egyetlen Jupyter notebook**, Google Colab-ban futtathatóan |
| Nyelv | Python |
| Csapat | 1 fő, vagy 2–4 fős csapat |
| Beadás | **2026.12.04. 24:00** |
| Kötelező mezők | Neptun kód(ok), Video link, Source link |
| Source | 1 notebook Colab-ban hibátlanul futtatható (Drive/Colab preferált) |
| Video | MP4, **&lt; 50 MB** |
| Extra | Ha lehet, engedélyezni a következő féléves hallgatóknak a megosztást |

**Következmény a témára:** nem elég egy „tanuló notebook” – legyen **konkrét use-case**, látható eredmény, és a megoldás kapcsolódjon a kurzus magjához (ideálisan: diffúzió / U-Net / feltételes generálás, esetleg szövegelőkészítéssel).

---

## Órai anyag – progresszió (I → VII)

A kurzus egy ívet jár be: **alap NN → CNN → U-Net zajszűrés → DDPM → architektúra-optimalizálás → classifier-free guidance → szövegelőkészítés**.

```
Digits MLP  →  CIFAR CNN  →  FashionMNIST U-Net (denoise)
                                    ↓
                              DDPM (zaj-előrejelzés)
                                    ↓
                         GroupNorm / GELU / rearrange / sin embed / residual
                                    ↓
                    Classifier-free guidance (+ Flowers színes adat)
                                    ↓
                         Szövegtisztítás (HF datasets)  →  szöveges gen. előkészítés
```

---

## I. Neurális hálózat alapok (`I_neural_network.ipynb`)

**Téma:** hogyan működik egy NN „kézzel”, majd PyTorchban.

| Elem | Tartalom |
|---|---|
| Adat | `sklearn` digits (8×8, 64 feature, 10 osztály) |
| Aktivációk | ReLU, Sigmoid, Softmax (stabil) |
| Architektúra | 64 → 64 → 32 → 10 (numpy) |
| Tanítás | forward / backward / GD manuálisan |
| Framework | PyTorch `SimpleNN` ugyanarra a feladatra |

**Kulcsfogalmak:** normalizálás, one-hot, cross-entropy jellegű gradiens (`A3 - Y`), learning rate, accuracy.

---

## II. Konvolúciós hálózatok (`II_cnn_nn.ipynb`)

**Téma:** 2D CNN képosztályozásra.

| Elem | Tartalom |
|---|---|
| Adat | CIFAR-10 (`datasets` / Hugging Face `mteb/cifar10`) |
| Modell | `SimpleCNN` – Conv, ReLU, Pool, FC |
| Loss / Opt | CrossEntropyLoss, Adam |
| Regularizáció | Data augmentation, Dropout (`SimpleCNNWithDropout`) |
| Haladó | Transfer learning – ResNet18 feature extraction CIFAR-10-re |

**Kulcsfogalmak:** preprocess (ToTensor, Normalize), augmentation, overfitting vs. generalizáció, transfer learning.

---

## III. U-Net (`III_UNets.ipynb`)

**Téma:** U-Net mint kép→kép modell; ideális „zajból kép” gondolat előkészítése.

| Elem | Tartalom |
|---|---|
| Motiváció | Orvosi szegmentálásból ered; itt: zaj hozzáadása → denoise |
| Adat | FashionMNIST (Torchvision), resize, RandomHorizontalFlip |
| Blokkok | `DownBlock` (Conv + ReLU + MaxPool), `UpBlock` (ConvTranspose + skip) |
| Teljes modell | `UNet` skip connectionökkel |
| Feladat | MSE: eredeti kép vs. denoised predikció |
| Extra | `torch.compile`, torchview vizualizáció |

**Tanulási célok (óra):** FashionMNIST, U-Net építés, down/up blokk, zajszűrés tanítása, ruhadarab-generálás kísérlet.

**Fontos felismerés a kurzusban:** egylépéses denoise **nem** elég jó új képek generálásához → innen jön a diffúzió.

---

## IV. Diffúziós modellek / DDPM (`IV_Diffusion_Models.ipynb`)

**Téma:** Denoising Diffusion Probabilistic Models (Ho et al., 2020).

| Elem | Tartalom |
|---|---|
| Adat | FashionMNIST |
| Forward `q` | Többlépéses zaj, β schedule; closed-form `x_t` (`ᾱ_t`) |
| Modell | U-Net + **időlépés `t` beágyazás** (`EmbedBlock`) |
| Loss | MSE a **valódi zaj** és a **becsült zaj** között (nem közvetlenül a képen) |
| Reverse | `reverse_q` – zajból fokozatos mintavétel |
| Kimenet | Mintavétel / animáció |

**Tanulási célok:** variance schedule, `q`, időfeltételes U-Net, zajpredikció, reverse folyamat, generálás.

---

## V. Optimalizációk (`V_Optimizations.ipynb`)

**Téma:** a „sakktábla-artefakt” és a gyengébb generálás elleni architektúra-javítások.

| Technika | Miért |
|---|---|
| Group Normalization | Stabilabb, mint BatchNorm kis batchnél |
| GELU | ReLU „dying” probléma enyhítése |
| Rearrange pooling (`einops`) | MaxPool helyett információőrzőbb downsampling |
| Sinusoidal position embedding | Jobb idő (`t`) reprezentáció |
| Residual conv blokkok | Mélyebb háló taníthatósága |
| DDPM helper osztály | `q`, `get_loss`, `reverse_q`, `sample_images` egységbe zárva |

**Adat továbbra is:** FashionMNIST.

---

## VI. Classifier-Free Guidance (`VI_Classifier_Free_Diffusion.ipynb`)

**Téma:** feltételes generálás felhasználói kontrollal (osztálycímke).

| Elem | Tartalom |
|---|---|
| Probléma | Unconditional modell: nem választható, *mit* generáljon |
| Megoldás | Conditional diffusion + **Classifier-Free Guidance** (CFG) |
| Mechanika | Kategorikus embedding; Bernoulli maszk (`c_drop_prob`) – random unconditional |
| Sampling | `sample_w` – guidance weight a reverse során |
| Gyakorlat 1 | FashionMNIST osztályvezérelt ruhagenerálás + GIF |
| Gyakorlat 2 | **TF Flowers** – színes, nehezebb adat; saját `Dataset`, hosszabb `T` (pl. 400) |

**Ez a kurzus „legprojektszerűbb” órája:** irányított generálás + nehezebb adat = közel áll egy alkalmazáshoz.

---

## VII. Szövegtisztítás (`VII_text_cleaning.ipynb`)

**Téma:** szöveges generatív modellek előkészítése (még nem full LLM/transformer pipeline).

| Lépés | Példa |
|---|---|
| Forrás | Hugging Face datasets (pl. IMDB) |
| Tisztítás | lowercasing, punctuation, numbers, stopwords |
| Normalizálás | stemming, lemmatization, whitespace, special chars |
| Egyéb | HTML eltávolítás, contractions, ékezetek, wordlists |
| Feladat („Last Mission”) | Új HF dataset → tisztítás → karakter/szó szám mérése; erős normalizálás, de érthető szöveg |

**Kapcsolat a projekthez:** ha szöveg→kép / szöveg→szöveg irányba megyünk, ez az adatpipeline alapja.

---

## Órai „eszköztár” a projekthez (gyors referencia)

**Modellek / technikák, amiket „tanultnak” tekinthetünk:**

1. MLP (numpy + PyTorch)
2. CNN + augmentation + dropout + transfer learning
3. U-Net (encode–decode + skip)
4. DDPM (forward/reverse, noise prediction)
5. Modern U-Net trükkök (GroupNorm, GELU, rearrange, sinusoidal, residual)
6. Classifier-free guided conditional diffusion
7. NLP preprocessing (HF)

**Tipikus adatkészletek az órákon:** Digits, CIFAR-10, FashionMNIST, TF Flowers, IMDB (és HF általánosan).

**Stack:** Python, NumPy, PyTorch, Torchvision, Hugging Face `datasets`, Matplotlib, (einops), Google Colab GPU.

---

## Beadandó forma – checklist (későbbre)

- [ ] Egy Colab notebook, futtatás felülről lefelé hibátlan
- [ ] Valós / jól megfogalmazott probléma + megoldás
- [ ] Látható eredmény (generált képek / demo UI a notebookban)
- [ ] Kapcsolat az órai anyaghoz (ne csak külső API black-box)
- [ ] Rövid MP4 videó (&lt; 50 MB): probléma → módszer → demo → eredmény
- [ ] Source + Video link (Drive/Colab), Neptun kód(ok)

---

## Következő lépés

**Témakutatás:** olyan projektötletek, amelyek:

1. **valós problémát** oldanak meg (vagy legalább jól eladható use-case),
2. **Colabban** betaníthatók / demo-zhatók (idő- és GPU-korlát),
3. **az órai modellekre** épülnek – elsősorban **diffúzió + CFG / U-Net**, esetleg szövegelőkészítéssel kombinálva,
4. egy notebookban elmesélhetők és videóra vihetők.

A kutatás külön dokumentumban / beszélgetésben következik.
