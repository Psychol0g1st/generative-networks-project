"""notebook_src/terrain_world.py (# %% cellák) -> notebooks/terrain_world.ipynb

Használat: python scripts/build_notebook.py [--mode smoke|full]
A notebook önálló; ez a script csak a szerkesztést könnyíti (egyszerű .py forrás).
"""

import argparse
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="full", choices=["smoke", "full"])
ap.add_argument("--out", default=str(ROOT / "notebooks" / "terrain_world.ipynb"))
args = ap.parse_args()

src = (ROOT / "notebook_src" / "terrain_world.py").read_text()
src = src.replace('MODE = "full"', f'MODE = "{args.mode}"', 1)

cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    if "[markdown]" in head:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").split("\n"))
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip("\n")))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, args.out)
print(f"{len(cells)} cella -> {args.out}")
