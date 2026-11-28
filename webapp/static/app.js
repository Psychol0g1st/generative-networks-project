const state = {
  models: [],
  presets: {},
  mode: "preset", // "preset" | "canvas"
  activeView: "atlas",
  images: {},
  lastImgSize: null,
  tool: "brush", // "brush" | "pan"
  spaceHeld: false,
  brushColor: "#4c8c4a",
  brushSize: 24,
  drawing: false,
  lastPt: null,
  history: [],
  activeJobId: null,
  cancelling: false,
};

const els = {
  hwBadge: document.getElementById("hw-badge"),
  modelSelect: document.getElementById("model-select"),
  modelMeta: document.getElementById("model-meta"),
  refreshModelsBtn: document.getElementById("refresh-models-btn"),
  presetSelect: document.getElementById("preset-select"),
  presetDesc: document.getElementById("preset-desc"),
  seedInput: document.getElementById("seed-input"),
  randomSeedBtn: document.getElementById("random-seed-btn"),
  scaleSelect: document.getElementById("scale-select"),
  coastRoughInput: document.getElementById("coast-rough-input"),
  canvasExtraControls: document.getElementById("canvas-extra-controls"),
  loadPresetCanvasBtn: document.getElementById("load-preset-canvas-btn"),
  stepsInput: document.getElementById("steps-input"),
  wrelInput: document.getElementById("wrel-input"),
  wbioInput: document.getElementById("wbio-input"),
  livePreviewInput: document.getElementById("live-preview-input"),
  nridgeInput: document.getElementById("nridge-input"),
  sridgeInput: document.getElementById("sridge-input"),
  nsnowInput: document.getElementById("nsnow-input"),
  saridInput: document.getElementById("sarid-input"),
  latnInput: document.getElementById("latn-input"),
  latsInput: document.getElementById("lats-input"),
  riverInput: document.getElementById("river-input"),
  lakeInput: document.getElementById("lake-input"),
  previewBpBtn: document.getElementById("preview-bp-btn"),
  generateBtn: document.getElementById("generate-btn"),
  cancelBtn: document.getElementById("cancel-btn"),
  canvasCard: document.getElementById("canvas-card"),
  canvasViewport: document.getElementById("canvas-viewport"),
  canvasStage: document.getElementById("canvas-stage"),
  canvas: document.getElementById("bp-canvas"),
  canvasZoomLabel: document.getElementById("canvas-zoom-label"),
  undoCanvasBtn: document.getElementById("undo-canvas-btn"),
  clearCanvasBtn: document.getElementById("clear-canvas-btn"),
  brushSizeInput: document.getElementById("brush-size-input"),
  statusBar: document.getElementById("status-bar"),
  statusText: document.getElementById("status-text"),
  statusMeta: document.getElementById("status-meta"),
  progressTrack: document.getElementById("progress-track"),
  progressFill: document.getElementById("progress-fill"),
  viewerViewport: document.getElementById("viewer-viewport"),
  viewerStage: document.getElementById("viewer-stage"),
  viewerZoomLabel: document.getElementById("viewer-zoom-label"),
  emptyState: document.getElementById("empty-state"),
  resultImage: document.getElementById("result-image"),
  livePill: document.getElementById("live-pill"),
  downloadBar: document.getElementById("download-bar"),
  dlHeightmap: document.getElementById("dl-heightmap"),
  dlAtlas: document.getElementById("dl-atlas"),
  dlMeta: document.getElementById("dl-meta"),
  statsCard: document.getElementById("stats-card"),
  statsTime: document.getElementById("stats-time"),
  statsGrid: document.getElementById("stats-grid"),
  biomeBars: document.getElementById("biome-bars"),
};

const ctx = els.canvas.getContext("2d");

function bindRange(inputEl, labelId, decimals = 0) {
  const lbl = document.getElementById(labelId);
  const update = () => {
    lbl.textContent = decimals > 0 ? Number(inputEl.value).toFixed(decimals) : inputEl.value;
  };
  inputEl.addEventListener("input", update);
  update();
}

bindRange(els.coastRoughInput, "val-coast-rough", 2);
bindRange(els.stepsInput, "val-steps", 0);
bindRange(els.wrelInput, "val-wrel", 2);
bindRange(els.wbioInput, "val-wbio", 2);
bindRange(els.nridgeInput, "val-nridge", 0);
bindRange(els.sridgeInput, "val-sridge", 0);
bindRange(els.nsnowInput, "val-nsnow", 0);
bindRange(els.saridInput, "val-sarid", 2);
bindRange(els.latnInput, "val-latn", 2);
bindRange(els.latsInput, "val-lats", 2);
bindRange(els.riverInput, "val-river", 0);
bindRange(els.lakeInput, "val-lake", 0);
bindRange(els.brushSizeInput, "val-brush", 0);

// ----------------- Közös Pan & Zoom vezérlő -----------------

function createPanZoom({
  viewport,
  stage,
  zoomLabel,
  getContentSize,
  minScale = 0.25,
  maxScale = 12.0,
  canLeftPan = () => true,
}) {
  const pz = {
    scale: 1,
    tx: 0,
    ty: 0,
    panning: false,
    panPointerId: null,
    startX: 0,
    startY: 0,
    startTx: 0,
    startTy: 0,
  };

  function apply() {
    stage.style.transform = `translate(${pz.tx}px, ${pz.ty}px) scale(${pz.scale})`;
    stage.classList.toggle("pixelated", pz.scale >= 2.2);
    if (zoomLabel) {
      zoomLabel.textContent = `${Math.round(pz.scale * 100)}%`;
    }
  }

  function setScaleAt(newScale, clientX, clientY) {
    const clamped = Math.min(maxScale, Math.max(minScale, newScale));
    const rect = viewport.getBoundingClientRect();
    const mx = clientX !== undefined ? clientX - rect.left : rect.width / 2;
    const my = clientY !== undefined ? clientY - rect.top : rect.height / 2;
    const wx = (mx - pz.tx) / pz.scale;
    const wy = (my - pz.ty) / pz.scale;
    pz.scale = clamped;
    pz.tx = mx - wx * clamped;
    pz.ty = my - wy * clamped;
    apply();
  }

  function fit(padding = 20) {
    const { width, height } = getContentSize();
    const rect = viewport.getBoundingClientRect();
    if (!width || !height || !rect.width || !rect.height) return;
    const s = Math.min(
      (rect.width - padding * 2) / width,
      (rect.height - padding * 2) / height
    );
    pz.scale = Math.min(maxScale, Math.max(minScale, s));
    pz.tx = (rect.width - width * pz.scale) / 2;
    pz.ty = (rect.height - height * pz.scale) / 2;
    apply();
  }

  function setExact100() {
    const { width, height } = getContentSize();
    const rect = viewport.getBoundingClientRect();
    if (!width || !height || !rect.width || !rect.height) return;
    pz.scale = 1.0;
    pz.tx = (rect.width - width) / 2;
    pz.ty = (rect.height - height) / 2;
    apply();
  }

  viewport.addEventListener("contextmenu", (e) => e.preventDefault());

  viewport.addEventListener(
    "wheel",
    (e) => {
      const { width, height } = getContentSize();
      if (!width || !height) return;
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0014);
      setScaleAt(pz.scale * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  viewport.addEventListener("pointerdown", (e) => {
    const isPanButton = e.button === 1 || e.button === 2 || (e.button === 0 && canLeftPan());
    if (!isPanButton) return;
    e.preventDefault();
    pz.panning = true;
    pz.panPointerId = e.pointerId;
    pz.startX = e.clientX;
    pz.startY = e.clientY;
    pz.startTx = pz.tx;
    pz.startTy = pz.ty;
    viewport.classList.add("panning");
    viewport.setPointerCapture(e.pointerId);
  });

  viewport.addEventListener("pointermove", (e) => {
    if (!pz.panning || e.pointerId !== pz.panPointerId) return;
    pz.tx = pz.startTx + (e.clientX - pz.startX);
    pz.ty = pz.startTy + (e.clientY - pz.startY);
    apply();
  });

  function stopPan(e) {
    if (!pz.panning || e.pointerId !== pz.panPointerId) return;
    pz.panning = false;
    pz.panPointerId = null;
    viewport.classList.remove("panning");
  }

  viewport.addEventListener("pointerup", stopPan);
  viewport.addEventListener("pointercancel", stopPan);

  return {
    fit,
    setExact100,
    zoomIn: () => setScaleAt(pz.scale * 1.25),
    zoomOut: () => setScaleAt(pz.scale / 1.25),
    isPanning: () => pz.panning,
  };
}

const canvasPZ = createPanZoom({
  viewport: els.canvasViewport,
  stage: els.canvasStage,
  zoomLabel: els.canvasZoomLabel,
  getContentSize: () => ({ width: els.canvas.width, height: els.canvas.height }),
  minScale: 0.4,
  maxScale: 8.0,
  canLeftPan: () => state.tool === "pan" || state.spaceHeld,
});

const viewerPZ = createPanZoom({
  viewport: els.viewerViewport,
  stage: els.viewerStage,
  zoomLabel: els.viewerZoomLabel,
  getContentSize: () => ({
    width: els.resultImage.naturalWidth || 0,
    height: els.resultImage.naturalHeight || 0,
  }),
  minScale: 0.2,
  maxScale: 14.0,
  canLeftPan: () => !els.viewerStage.classList.contains("hidden"),
});

document.getElementById("canvas-zoom-in").addEventListener("click", () => canvasPZ.zoomIn());
document.getElementById("canvas-zoom-out").addEventListener("click", () => canvasPZ.zoomOut());
document.getElementById("canvas-zoom-fit").addEventListener("click", () => canvasPZ.fit(16));

document.getElementById("viewer-zoom-in").addEventListener("click", () => viewerPZ.zoomIn());
document.getElementById("viewer-zoom-out").addEventListener("click", () => viewerPZ.zoomOut());
document.getElementById("viewer-zoom-fit").addEventListener("click", () => viewerPZ.fit(18));
document.getElementById("viewer-zoom-100").addEventListener("click", () => viewerPZ.setExact100());
els.viewerViewport.addEventListener("dblclick", () => {
  if (!els.viewerStage.classList.contains("hidden")) viewerPZ.fit(18);
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
    if (state.mode === "canvas") {
      e.preventDefault();
      state.spaceHeld = true;
      els.canvasViewport.classList.add("pan-mode");
    }
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    state.spaceHeld = false;
    els.canvasViewport.classList.toggle("pan-mode", state.tool === "pan");
  }
});

// ----------------- Rajzvászon -----------------

function pushHistory() {
  if (state.history.length >= 25) state.history.shift();
  state.history.push(ctx.getImageData(0, 0, els.canvas.width, els.canvas.height));
}

function clearCanvasOcean(record = true) {
  if (record) pushHistory();
  ctx.fillStyle = "#123552";
  ctx.fillRect(0, 0, els.canvas.width, els.canvas.height);
}

function drawStarterIsland() {
  clearCanvasOcean(false);
  ctx.fillStyle = "#4c8c4a";
  ctx.beginPath();
  ctx.ellipse(256, 192, 145, 115, -0.15, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#8e4b2b";
  ctx.lineWidth = 22;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(210, 120);
  ctx.quadraticCurveTo(250, 175, 290, 235);
  ctx.stroke();
  pushHistory();
}

function getCanvasPoint(evt) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) * els.canvas.width) / rect.width,
    y: ((evt.clientY - rect.top) * els.canvas.height) / rect.height,
  };
}

function paintLine(p1, p2) {
  ctx.strokeStyle = state.brushColor;
  ctx.fillStyle = state.brushColor;
  ctx.lineWidth = state.brushSize;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.stroke();
}

els.canvasViewport.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || state.tool === "pan" || state.spaceHeld) return;
  pushHistory();
  state.drawing = true;
  els.canvasViewport.setPointerCapture(e.pointerId);
  const pt = getCanvasPoint(e);
  state.lastPt = pt;
  paintLine(pt, pt);
});

els.canvasViewport.addEventListener("pointermove", (e) => {
  if (!state.drawing || canvasPZ.isPanning()) return;
  const pt = getCanvasPoint(e);
  paintLine(state.lastPt, pt);
  state.lastPt = pt;
});

function stopDrawing() {
  state.drawing = false;
  state.lastPt = null;
}

els.canvasViewport.addEventListener("pointerup", stopDrawing);
els.canvasViewport.addEventListener("pointercancel", stopDrawing);

document.querySelectorAll(".brush-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".brush-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.tool = btn.dataset.tool || "brush";
    if (btn.dataset.color) state.brushColor = btn.dataset.color;
    els.canvasViewport.classList.toggle("pan-mode", state.tool === "pan" || state.spaceHeld);
  });
});

els.brushSizeInput.addEventListener("input", () => {
  state.brushSize = Number(els.brushSizeInput.value);
});

els.undoCanvasBtn.addEventListener("click", () => {
  if (state.history.length > 0) {
    const prev = state.history.pop();
    ctx.putImageData(prev, 0, 0);
  }
});

els.clearCanvasBtn.addEventListener("click", () => clearCanvasOcean(true));

els.loadPresetCanvasBtn.addEventListener("click", async () => {
  setStatus("Sablon betöltése a vászonra...");
  try {
    const res = await fetch("/api/preset-canvas", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: els.presetSelect.value,
        seed: Number(els.seedInput.value),
        north_ridge_m: Number(els.nridgeInput.value),
        south_ridge_m: Number(els.sridgeInput.value),
        lat_n: Number(els.latnInput.value),
        lat_s: Number(els.latsInput.value),
        width: els.canvas.width,
        height: els.canvas.height,
      }),
    });
    const data = await res.json();
    const img = new Image();
    img.onload = () => {
      pushHistory();
      ctx.drawImage(img, 0, 0, els.canvas.width, els.canvas.height);
      hideStatus();
    };
    img.src = data.canvas_b64;
  } catch (err) {
    setStatus(`Hiba a sablon betöltésekor: ${err.message}`, true);
  }
});

// ----------------- UI Állapot -----------------

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
    const isCanvas = state.mode === "canvas";
    els.canvasCard.classList.toggle("hidden", !isCanvas);
    els.canvasExtraControls.classList.toggle("hidden", !isCanvas);
    if (isCanvas) {
      requestAnimationFrame(() => canvasPZ.fit(16));
    }
  });
});

document.querySelectorAll("#view-tabs .tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    state.activeView = tab.dataset.view;
    updateTabView();
  });
});

els.resultImage.addEventListener("load", () => {
  const w = els.resultImage.naturalWidth;
  const h = els.resultImage.naturalHeight;
  const sameSize = state.lastImgSize && state.lastImgSize[0] === w && state.lastImgSize[1] === h;
  state.lastImgSize = [w, h];
  if (!sameSize) {
    viewerPZ.fit(18);
  }
});

function updateTabView() {
  document.querySelectorAll("#view-tabs .tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.view === state.activeView);
  });
  const url = state.images[state.activeView];
  if (url) {
    els.emptyState.classList.add("hidden");
    els.viewerStage.classList.remove("hidden");
    els.resultImage.src = url;
  }
}

function formatSec(sec) {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "—";
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s} mp`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m} p ${r.toString().padStart(2, "0")} mp`;
}

function setStatus(msg, isError = false, progress = null, isCancelled = false) {
  els.statusBar.classList.remove("hidden");
  els.statusBar.classList.toggle("error", isError);
  els.statusBar.classList.toggle("cancelled", isCancelled);
  els.statusBar.querySelector(".spinner").classList.toggle("hidden", isError || isCancelled);
  els.statusText.textContent = msg;

  if (progress && !isError && !isCancelled) {
    els.progressTrack.classList.remove("hidden");
    const pct = Math.max(0, Math.min(100, Number(progress.pct || 0)));
    els.progressFill.style.width = `${pct}%`;
    const parts = [`${Math.round(pct)}%`];
    if (progress.elapsed_s !== undefined) parts.push(`Eltelt: ${formatSec(progress.elapsed_s)}`);
    if (progress.eta_s !== null && progress.eta_s !== undefined) {
      parts.push(`Hátra: ~${formatSec(progress.eta_s)}`);
    }
    els.statusMeta.textContent = parts.join(" · ");
  } else {
    els.progressTrack.classList.add("hidden");
    els.progressFill.style.width = "0%";
    els.statusMeta.textContent = "";
  }
}

function hideStatus() {
  els.statusBar.classList.add("hidden");
}

function setBusy(busy, canCancel = false) {
  els.previewBpBtn.disabled = busy;
  if (busy && canCancel) {
    els.generateBtn.classList.add("hidden");
    els.generateBtn.disabled = true;
    els.cancelBtn.classList.remove("hidden");
    els.cancelBtn.disabled = false;
    els.cancelBtn.textContent = "⏹ Leállítás";
  } else {
    els.generateBtn.classList.remove("hidden");
    els.generateBtn.disabled = busy;
    els.cancelBtn.classList.add("hidden");
    els.cancelBtn.disabled = true;
  }
}

function renderModelDropdown(models) {
  state.models = models;
  els.modelSelect.innerHTML = "";
  if (!models.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Nincs .pt modell a webapp/models/ mappában";
    els.modelSelect.appendChild(opt);
    els.modelMeta.innerHTML = `<span class="pill warn">Tegyél .pt fájlt a models/ mappába</span>`;
    return;
  }
  models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = m.error ? `${m.name} (hibás)` : `${m.name} (${m.size_mb} MB)`;
    els.modelSelect.appendChild(opt);
  });
  updateSelectedModelMeta();
}

function updateSelectedModelMeta() {
  const m = state.models.find((x) => x.name === els.modelSelect.value);
  if (!m) return;
  if (m.error) {
    els.modelMeta.innerHTML = `<span class="pill warn">Betöltési hiba: ${m.error}</span>`;
    return;
  }
  els.modelMeta.innerHTML = `
    <span class="pill">${m.mode_label}</span>
    <span class="pill">${m.cls_label}</span>
    <span class="pill">${m.win}×${m.win} px · ${m.px_size_m} m/px</span>
    <span class="pill">${m.n_params_m} M param · ${m.step ?? "?"} lépés</span>
  `;
}

els.modelSelect.addEventListener("change", updateSelectedModelMeta);

els.refreshModelsBtn.addEventListener("click", async () => {
  const res = await fetch("/api/models");
  const data = await res.json();
  renderModelDropdown(data.models);
});

function applyPresetDefaults(presetKey) {
  const p = state.presets[presetKey];
  if (!p) return;
  els.presetDesc.textContent = p.description || "";
  els.seedInput.value = p.seed;
  els.wrelInput.value = p.w_rel;
  els.wbioInput.value = p.w_bio;
  els.nridgeInput.value = p.north_ridge_m;
  els.sridgeInput.value = p.south_ridge_m;
  els.nsnowInput.value = p.north_snow_boost_m;
  els.saridInput.value = p.south_arid;
  els.latnInput.value = p.lat_bands[0];
  els.latsInput.value = p.lat_bands[1];
  els.riverInput.value = p.river_thresh_km2;
  els.lakeInput.value = p.lake_min_depth_m;
  document.querySelectorAll('input[type="range"]').forEach((r) => r.dispatchEvent(new Event("input")));
}

els.presetSelect.addEventListener("change", () => applyPresetDefaults(els.presetSelect.value));
els.randomSeedBtn.addEventListener("click", () => {
  els.seedInput.value = Math.floor(Math.random() * 99999);
});

function collectPayload() {
  const payload = {
    model_name: els.modelSelect.value,
    preset: els.presetSelect.value,
    seed: Number(els.seedInput.value),
    world_scale: Number(els.scaleSelect.value),
    s_steps: Number(els.stepsInput.value),
    w_rel: Number(els.wrelInput.value),
    w_bio: Number(els.wbioInput.value),
    north_ridge_m: Number(els.nridgeInput.value),
    south_ridge_m: Number(els.sridgeInput.value),
    north_snow_boost_m: Number(els.nsnowInput.value),
    south_arid: Number(els.saridInput.value),
    lat_n: Number(els.latnInput.value),
    lat_s: Number(els.latsInput.value),
    river_thresh_km2: Number(els.riverInput.value),
    lake_min_depth_m: Number(els.lakeInput.value),
    live_preview: els.livePreviewInput ? els.livePreviewInput.checked : true,
    use_canvas: state.mode === "canvas",
    coast_roughness: Number(els.coastRoughInput.value),
  };
  if (state.mode === "canvas") {
    payload.canvas_b64 = els.canvas.toDataURL("image/png");
  }
  return payload;
}

els.previewBpBtn.addEventListener("click", async () => {
  setBusy(true);
  setStatus("Blueprint előnézet számítása...");
  try {
    const res = await fetch("/api/blueprint-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Előnézeti hiba");
    state.images.blueprint = data.preview_b64;
    state.activeView = "blueprint";
    updateTabView();
    hideStatus();
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    setBusy(false);
  }
});

els.cancelBtn.addEventListener("click", async () => {
  if (!state.activeJobId || state.cancelling) return;
  state.cancelling = true;
  els.cancelBtn.disabled = true;
  els.cancelBtn.textContent = "Leállítás...";
  try {
    const res = await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    if (res.ok) {
      els.statusText.textContent = "Leállítás folyamatban...";
    }
  } catch (err) {
    // A polling ciklus úgyis jelzi az állapotot
  }
});

els.generateBtn.addEventListener("click", async () => {
  const payload = collectPayload();
  if (!payload.model_name) {
    setStatus("Előbb tegyél legalább egy .pt modellt a webapp/models/ mappába!", true);
    return;
  }
  state.cancelling = false;
  state.activeJobId = null;
  setBusy(true, true);
  setStatus("Generálási feladat indítása...", false, { pct: 1, elapsed_s: 0 });
  try {
    const startRes = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const startData = await startRes.json();
    if (!startRes.ok) throw new Error(startData.detail || "Indítási hiba");

    const jobId = startData.job_id;
    state.activeJobId = jobId;
    let data = null;
    let seenPreviewSeq = 0;
    while (true) {
      await new Promise((r) => setTimeout(r, 250));
      const pollRes = await fetch(`/api/jobs/${jobId}?since_preview=${seenPreviewSeq}`);
      const job = await pollRes.json();
      if (!pollRes.ok) throw new Error(job.detail || "Állapot-lekérdezési hiba");

      if (job.preview_b64 && job.preview_seq > seenPreviewSeq && !state.cancelling && job.status !== "cancelled") {
        seenPreviewSeq = job.preview_seq;
        els.emptyState.classList.add("hidden");
        els.viewerStage.classList.remove("hidden");
        els.resultImage.src = job.preview_b64;
        if (job.preview_label && els.livePill) {
          els.livePill.textContent = job.preview_label;
          els.livePill.classList.remove("hidden");
        }
      }

      if (job.status === "cancelled") {
        if (els.livePill) els.livePill.classList.add("hidden");
        if (state.images[state.activeView]) {
          updateTabView();
        } else {
          els.viewerStage.classList.add("hidden");
          els.emptyState.classList.remove("hidden");
        }
        setStatus(job.message || "A generálás leállítva.", false, null, true);
        return;
      }
      if (job.status === "error") {
        throw new Error(job.error || job.message || "Generálási hiba");
      }
      if (job.status === "done") {
        data = job.result;
        break;
      }
      setStatus(job.message || "Generálás folyamatban...", false, {
        pct: job.pct,
        elapsed_s: job.elapsed_s,
        eta_s: job.eta_s,
      });
    }

    if (els.livePill) els.livePill.classList.add("hidden");
    state.images = data.images;
    if (state.activeView === "blueprint" || !state.images[state.activeView]) {
      state.activeView = "atlas";
    }
    updateTabView();

    els.downloadBar.classList.remove("hidden");
    els.dlHeightmap.href = data.downloads.heightmap_16bit;
    els.dlAtlas.href = data.downloads.atlas;
    els.dlMeta.href = data.downloads.meta_json;

    renderStats(data.stats);
    hideStatus();
  } catch (err) {
    if (els.livePill) els.livePill.classList.add("hidden");
    setStatus(err.message, true);
  } finally {
    state.activeJobId = null;
    state.cancelling = false;
    setBusy(false);
  }
});

const BIOME_COLORS = {
  "erdő": "#2d6a2f",
  "cserje/gyep": "#a9b86a",
  "szántó/épített": "#d9c46a",
  "kopár": "#b59a78",
  "hó/jég": "#eef4fa",
  "víz/vizes élőhely": "#3b78c4",
};

function renderStats(s) {
  els.statsCard.classList.remove("hidden");
  els.statsTime.textContent = `${s.model_name} · ${s.generation_time_s} mp`;

  const cards = [
    ["Méret (px / km)", `${s.size_px[0]}×${s.size_px[1]} px · ${s.size_km[0]}×${s.size_km[1]} km`],
    ["Max. magasság", `${s.elevation.max_m} m (átl. ${s.elevation.land_mean_m} m)`],
    ["Szárazföld / szigetek", `${s.geography.land_fraction_pct}% · ${s.geography.n_islands_total} db`],
    ["Folyóhálózat", `${s.hydrology.river_length_km} km (${s.hydrology.n_river_mouths} torkolat)`],
    ["Tavak / max vízhozam", `${s.hydrology.n_lakes} tó · ${s.hydrology.max_discharge_km2} km²`],
    ["Hidrológia ellenőrzés", `lefelé ${s.hydrology.monotonic_pct}% · óceán ${s.hydrology.sea_connected_pct}%`],
  ];
  els.statsGrid.innerHTML = cards
    .map(([k, v]) => `<div class="stat-box"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");

  els.biomeBars.innerHTML = Object.entries(s.biomes_on_land_pct || {})
    .map(([name, pct]) => `
      <div class="bio-row">
        <div class="bio-row-top"><span>${name}</span><strong>${pct}%</strong></div>
        <div class="bio-track"><div class="bio-fill" style="width:${Math.min(100, pct)}%;background:${BIOME_COLORS[name] || "#4aa8d8"}"></div></div>
      </div>
    `)
    .join("");
}

async function init() {
  drawStarterIsland();
  try {
    const res = await fetch("/api/info");
    const data = await res.json();
    const hw = data.hardware;
    els.hwBadge.textContent = hw.device === "cuda"
      ? `GPU: ${hw.gpu_name} (${hw.vram_gb} GB)`
      : `CPU mód (lassabb)`;

    renderModelDropdown(data.models);

    state.presets = data.presets;
    els.presetSelect.innerHTML = "";
    Object.entries(state.presets).forEach(([k, p]) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = p.title;
      els.presetSelect.appendChild(opt);
    });
    applyPresetDefaults(els.presetSelect.value);
  } catch (err) {
    setStatus(`Nem sikerült csatlakozni a backendhez: ${err.message}`, true);
  }
}

init();
