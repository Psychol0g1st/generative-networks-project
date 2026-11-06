# MVP scope – Fantasy overworld diffúzió

**Státusz:** locked (local-first)  
**Beadás cél:** egy Colab notebook + MP4 (később)  
**Colab:** Free → 32×32, kisebb U-Net, checkpointok

## Mit építünk

1. Procedurális 32×32 bióma-tile dataset (6 osztály)
2. CFG DDPM U-Net (óra VI mintájára)
3. Perlin biómatérkép → cellánkénti sampling → stitch (+ feather blend)

## Osztályok

`water`, `grass`, `forest`, `mountain`, `sand`, `snow`

## Korlátok (szándékos)

- Adat főleg szintetikus (CC0 seed később)
- Varratok elfogadottak / egyszerű blend
- Eszköz: **CUDA GPU ha elérhető, különben CPU** (`src/device.py`)
- Helyi smoke CPU/GPU-n; hosszabb train Colab Free GPU-n
- Nincs neighbor-conditioned seamless, nincs második diffúzió a biómára

## Helyi sikerkritérium

- Dataset build gyors, osztályok megkülönböztethetők
- Modell forward/backward CPU-n
- World pipeline PNG-t ad
- Notebook végigfuttatható rövid smoke trainnel
