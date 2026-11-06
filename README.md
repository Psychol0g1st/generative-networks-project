# Fantasy Overworld Diffusion

Egyéni generatív hálózatok projekt (MVP): Perlin biómatérkép → CFG DDPM tile-ok → stitch.

## Setup (helyi)

```bash
uv venv .venv
uv pip install -r requirements.txt --python .venv/bin/python
source .venv/bin/activate
```

Eszközválasztás: **GPU (CUDA) ha van, különben CPU**.

```bash
python -m src.train --smoke
python -m src.train --steps 10000 --batch-size 64
```

Demo checkpoint: `checkpoints/unet_demo.pt` (residual CFG + EMA)  
Eval images: `outputs/eval/demo_*.png` / `20_*.png`

A modell a **textúra-residualt** tanulja; a bióma színét az osztály mean adja vissza samplingnél (így nincs neon/magenta blow-up).

Notebook: [`notebooks/fantasy_world_diffusion.ipynb`](notebooks/fantasy_world_diffusion.ipynb)

## Struktúra

- `src/` – biomes, tile synth, perlin, DDPM, CFG U-Net, train, world
- `docs/` – kurzusáttekintés, témakutatás, MVP scope
- `course_notebooks/` – órai anyag referencia
