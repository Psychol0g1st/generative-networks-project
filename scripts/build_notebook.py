"""notebook_src/terrain_world.py (# %% cellák) -> notebooks/terrain_world.ipynb

Használat: python scripts/build_notebook.py [--mode smoke|full|full-hd]
A notebook önálló; ez a script csak a szerkesztést könnyíti (egyszerű .py forrás).
"""

import argparse
import base64
from io import BytesIO
import re
from pathlib import Path
import zipfile

import nbformat
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def encode_png_from_zip(zf: zipfile.ZipFile, rel_path: str, max_width: int) -> str:
    """Beolvassa a PNG-t a ZIP-ből, szükség esetén átméretezi, és base64 sztringként adja vissza."""
    raw = zf.read(rel_path)
    if max_width > 0:
        with Image.open(BytesIO(raw)) as im:
            if im.width > max_width:
                new_h = max(1, round(im.height * max_width / im.width))
                im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
                buf = BytesIO()
                im.save(buf, format="PNG", optimize=True)
                raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii")


ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="full", choices=["smoke", "full", "full-hd"])
ap.add_argument("--out", default=str(ROOT / "notebooks" / "terrain_world.ipynb"))
ap.add_argument("--results-zip", default=str(ROOT / "worldgen_full-hd_results v3.zip"))
ap.add_argument("--max-img-width", type=int, default=1280)
args = ap.parse_args()

src = (ROOT / "notebook_src" / "terrain_world.py").read_text()
src = src.replace('MODE = "full"', f'MODE = "{args.mode}"', 1)

zip_path = Path(args.results_zip)
zf = zipfile.ZipFile(zip_path, "r") if zip_path.exists() else None

try:
    cells = []
    for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        if "[markdown]" in head:
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            code_lines = []
            embed_paths = []
            for line in body.strip("\n").split("\n"):
                if line.startswith("# EMBED_OUTPUT:"):
                    embed_paths.append(line.split(":", 1)[1].strip())
                else:
                    code_lines.append(line)
            cell = nbformat.v4.new_code_cell("\n".join(code_lines))
            if embed_paths and zf is not None:
                for rel_path in embed_paths:
                    if rel_path in zf.namelist():
                        b64 = encode_png_from_zip(zf, rel_path, args.max_img_width)
                        cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": b64}))
                    else:
                        print(f"Figyelem: {rel_path} nem található itt: {zip_path}")
            cells.append(cell)
finally:
    if zf is not None:
        zf.close()

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, args.out)
print(f"{len(cells)} cella -> {args.out}")
