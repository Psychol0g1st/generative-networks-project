"""FastAPI backend a generatív világgenerátor webes felületéhez."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import (
    WORLD_PRESETS,
    GenerationCancelled,
    ModelManager,
    generate_world_to_dir,
    list_available_models,
    preview_blueprint_only,
    render_preset_canvas_png,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("WORLDGEN_MODELS_DIR", str(BASE_DIR / "models")))
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Világgenerátor Stúdió", version="1.0.0")
manager = ModelManager(MODELS_DIR)
_gen_lock = threading.Lock()
_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


def _build_result_payload(run_id: str, stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "stats": stats,
        "images": {
            "atlas": f"/outputs/{run_id}/world_atlas.png",
            "shaded": f"/outputs/{run_id}/world_shaded.png",
            "biome": f"/outputs/{run_id}/world_biome.png",
            "hillshade": f"/outputs/{run_id}/world_hillshade.png",
            "hydrology": f"/outputs/{run_id}/world_hydrology.png",
            "blueprint": f"/outputs/{run_id}/world_blueprint.png",
        },
        "downloads": {
            "heightmap_16bit": f"/outputs/{run_id}/world_heightmap_16bit.png",
            "atlas": f"/outputs/{run_id}/world_atlas.png",
            "shaded": f"/outputs/{run_id}/world_shaded.png",
            "meta_json": f"/outputs/{run_id}/world_meta.json",
            "stats_json": f"/outputs/{run_id}/world_stats.json",
        },
    }


class BlueprintRequest(BaseModel):
    model_name: str | None = None
    preset: str = "got_continent"
    seed: int = 42
    world_scale: float = Field(0.5, ge=0.25, le=1.5)
    grid_h: int | None = None
    grid_w: int | None = None
    north_ridge_m: float = 1200.0
    south_ridge_m: float = 550.0
    lat_n: float = -0.22
    lat_s: float = 0.32
    use_canvas: bool = False
    canvas_b64: str | None = None
    coast_roughness: float = Field(0.20, ge=0.0, le=0.5)


class GenerateRequest(BlueprintRequest):
    model_name: str
    s_steps: int = Field(30, ge=5, le=100)
    w_rel: float = Field(0.75, ge=0.0, le=4.0)
    w_bio: float = Field(1.0, ge=0.0, le=4.0)
    north_snow_boost_m: float = 1050.0
    south_arid: float = Field(0.55, ge=0.0, le=1.0)
    river_thresh_km2: float = Field(85.0, ge=5.0, le=500.0)
    lake_min_depth_m: float = Field(24.0, ge=2.0, le=150.0)
    live_preview: bool = True


class PresetCanvasRequest(BaseModel):
    preset: str = "got_continent"
    seed: int = 42
    north_ridge_m: float = 1200.0
    south_ridge_m: float = 550.0
    lat_n: float = -0.22
    lat_s: float = 0.32
    width: int = Field(512, ge=128, le=1024)
    height: int = Field(384, ge=128, le=1024)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    return {
        "hardware": manager.hardware_info(),
        "models_dir": str(MODELS_DIR.resolve()),
        "models": list_available_models(MODELS_DIR),
        "presets": WORLD_PRESETS,
    }


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {
        "models_dir": str(MODELS_DIR.resolve()),
        "models": list_available_models(MODELS_DIR),
    }


@app.post("/api/preset-canvas")
def api_preset_canvas(req: PresetCanvasRequest) -> dict[str, str]:
    pcfg = dict(WORLD_PRESETS.get(req.preset, WORLD_PRESETS["got_continent"]))
    pcfg["north_ridge_m"] = req.north_ridge_m
    pcfg["south_ridge_m"] = req.south_ridge_m
    pcfg["lat_bands"] = (req.lat_n, req.lat_s)
    data_url = render_preset_canvas_png(
        req.preset, w=req.width, h=req.height, seed=req.seed, pcfg=pcfg
    )
    return {"canvas_b64": data_url}


@app.post("/api/blueprint-preview")
async def api_blueprint_preview(req: BlueprintRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(preview_blueprint_only, manager, req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/generate")
async def api_generate(req: GenerateRequest) -> dict[str, Any]:
    run_id = f"{int(time.time() * 1000)}_{req.seed}"
    out_dir = OUTPUTS_DIR / run_id

    def _run() -> dict[str, Any]:
        with _gen_lock:
            return generate_world_to_dir(manager, req.model_dump(), out_dir)

    try:
        stats = await asyncio.to_thread(_run)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _build_result_payload(run_id, stats)


@app.post("/api/jobs")
def api_start_job(req: GenerateRequest) -> dict[str, Any]:
    job_id = f"{int(time.time() * 1000)}_{req.seed}"
    out_dir = OUTPUTS_DIR / job_id
    params = req.model_dump()
    t_created = time.time()
    cancel_event = threading.Event()

    with _jobs_lock:
        # Régi befejezett jobok takarítása memóriából
        if len(_jobs) > 40:
            old_ids = [k for k, v in _jobs.items() if v["status"] in ("done", "error", "cancelled")][:-20]
            for k in old_ids:
                _jobs.pop(k, None)
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "cancel_requested": False,
            "cancel_event": cancel_event,
            "pct": 0.0,
            "stage": "queue",
            "message": "Előkészítés...",
            "step": 0,
            "total_steps": req.s_steps,
            "eta_s": None,
            "preview_seq": 0,
            "preview_b64": None,
            "preview_label": None,
            "created_at": t_created,
            "started_at": None,
            "result": None,
            "error": None,
        }

    def _on_progress(ev: dict[str, Any]) -> None:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is not None:
                if "preview_b64" in ev and ev["preview_b64"]:
                    job["preview_seq"] += 1
                job.update(ev)

    def _worker() -> None:
        if cancel_event.is_set():
            with _jobs_lock:
                _jobs[job_id].update({
                    "status": "cancelled",
                    "stage": "cancelled",
                    "message": "A generálás leállítva.",
                    "eta_s": None,
                })
            return

        with _gen_lock:
            if cancel_event.is_set():
                with _jobs_lock:
                    _jobs[job_id].update({
                        "status": "cancelled",
                        "stage": "cancelled",
                        "message": "A generálás leállítva.",
                        "eta_s": None,
                    })
                return
            with _jobs_lock:
                _jobs[job_id]["status"] = "running"
                _jobs[job_id]["started_at"] = time.time()
            try:
                stats = generate_world_to_dir(
                    manager, params, out_dir, progress_cb=_on_progress, cancel_event=cancel_event
                )
                payload = _build_result_payload(job_id, stats)
                with _jobs_lock:
                    _jobs[job_id].update({
                        "status": "done",
                        "pct": 100.0,
                        "stage": "done",
                        "message": f"Kész ({stats['generation_time_s']} mp)",
                        "eta_s": 0.0,
                        "result": payload,
                    })
            except GenerationCancelled:
                with _jobs_lock:
                    _jobs[job_id].update({
                        "status": "cancelled",
                        "stage": "cancelled",
                        "message": "A generálás leállítva.",
                        "eta_s": None,
                        "error": None,
                    })
            except Exception as exc:
                with _jobs_lock:
                    _jobs[job_id].update({
                        "status": "error",
                        "message": str(exc),
                        "error": str(exc),
                    })

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ismeretlen job azonosító")
        if job["status"] in ("done", "error", "cancelled"):
            return {"job_id": job_id, "status": job["status"]}
        job["cancel_event"].set()
        job["cancel_requested"] = True
        if job["status"] == "queued":
            job["status"] = "cancelled"
            job["stage"] = "cancelled"
            job["message"] = "A generálás leállítva."
        else:
            job["message"] = "Leállítás folyamatban..."
        return {"job_id": job_id, "status": job["status"], "cancel_requested": True}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str, since_preview: int = 0) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ismeretlen job azonosító")
        snap = {k: v for k, v in job.items() if k != "cancel_event"}
    if snap.get("preview_seq", 0) <= since_preview:
        snap["preview_b64"] = None
    t_ref = snap["started_at"] or snap["created_at"]
    snap["elapsed_s"] = round(max(0.0, time.time() - t_ref), 1)
    return snap


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
