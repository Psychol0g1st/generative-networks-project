# Világgenerátor Stúdió (Webes felület + FastAPI backend)

Önálló webes alkalmazás a betanított diffúziós modellek futtatásához, paraméterezéséhez és egyedi kontinensek rajzolásához.

## Mappastruktúra
- `models/` — ide másold (vagy linkeld) a `.pt` / `.pth` checkpointokat; a felület automatikusan felismeri és választhatóvá teszi őket.
- `engine.py` — U-Net betöltő, MultiDiffusion mintavételező, procedurális és rajzolt blueprint-készítő, hidrológia és renderelés.
- `app.py` — FastAPI szerver (`/api/models`, `/api/blueprint-preview`, `/api/generate`, `/api/jobs`, `/api/jobs/{job_id}/cancel`).
- `static/` — HTML + CSS + Vanilla JS felület interaktív blueprint rajzvászonnal, élő előnézettel és megszakítható generálással.
- `outputs/` — a legenerált világok képei, 16-bites heightmapjei és JSON metaadatai.

## Indítás
A projekt gyökeréből (`.venv` környezettel):

```bash
.venv/bin/uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000
```

Majd nyisd meg böngészőben: `http://localhost:8000`
