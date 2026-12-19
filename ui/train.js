const SPEEDS = [
  { label: "1x", mode: "step", delayMs: 650, stepsPerTick: 1 },
  { label: "2x", mode: "step", delayMs: 300, stepsPerTick: 1 },
  { label: "5x", mode: "fast", delayMs: 140, stepsPerTick: 2 },
  { label: "20x", mode: "fast", delayMs: 90, stepsPerTick: 10 },
  { label: "Turbo", mode: "fast", delayMs: 60, stepsPerTick: 30 },
];

let speedIdx = 0;
let autoRunning = false;
let autoTimer = null;
let autoPhaseNext = "forward";
let currentState = null;
let selectedNeuron = { layer: 1, index: 0 };
let busyRequest = false;

const btnForward = document.getElementById("btn-forward");
const btnBackward = document.getElementById("btn-backward");
const btnAuto = document.getElementById("btn-auto");
const btnSpeed = document.getElementById("btn-speed");
const speedLabel = document.getElementById("speed-label");
const btnReset = document.getElementById("btn-reset");
const btnExport = document.getElementById("btn-export");
const chkPinSample = document.getElementById("chk-pin-sample");

const selArch = document.getElementById("sel-arch");
const selLr = document.getElementById("sel-lr");
const selBatch = document.getElementById("sel-batch");

const stepBadge = document.getElementById("step-badge");
const epochBadge = document.getElementById("epoch-badge");
const valAccBadge = document.getElementById("val-acc-badge");
const phaseBadge = document.getElementById("phase-badge");

const sampleCanvas = document.getElementById("sample-canvas");
const sampleCtx = sampleCanvas.getContext("2d");
const targetLabelEl = document.getElementById("target-label");
const predLabelEl = document.getElementById("pred-label");
const predConfEl = document.getElementById("pred-conf");
const sampleLossEl = document.getElementById("sample-loss");
const batchMetricsEl = document.getElementById("batch-metrics");
const lossDeltaBox = document.getElementById("loss-delta-box");
const miniProbList = document.getElementById("mini-prob-list");

const nnSvg = document.getElementById("nn-svg");
const stage2d = document.getElementById("stage-2d");
const stage3d = document.getElementById("stage-3d");
const btnToggle3d = document.getElementById("btn-toggle-3d");
const sel3dMode = document.getElementById("sel-3d-mode");
const range3dThresh = document.getElementById("range-3d-thresh");
const chk3dSpin = document.getElementById("chk-3d-spin");
const btn3dResetCam = document.getElementById("btn-3d-reset-cam");
const nn3dCanvas = document.getElementById("nn-3d-canvas");
const hud3d = document.getElementById("hud-3d");
const stripH1 = document.getElementById("strip-h1");
const stripH2 = document.getElementById("strip-h2");

const rfCanvas = document.getElementById("rf-canvas");
const rfCtx = rfCanvas.getContext("2d");
const inspectorTitle = document.getElementById("inspector-title");
const inspectorBias = document.getElementById("inspector-bias");
const rfMeta = document.getElementById("rf-meta");
const weightTable = document.getElementById("weight-table");

const accChart = document.getElementById("acc-chart");
const lossChart = document.getElementById("loss-chart");
const accReadout = document.getElementById("acc-readout");
const lossReadout = document.getElementById("loss-readout");

// Computed node coordinates stored for wave animations.
let layerNodePositions = { input: [], h1: [], h2: [], output: [] };
let view3dEnabled = false;
let latestWeights3d = null;
let latestFocusedNeuron = null;

const view3d = new NeuralNet3DView(nn3dCanvas, hud3d, (layer, index) => {
  selectNeuron(layer, index);
});

async function apiJson(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function initMiniProbList() {
  miniProbList.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "mini-prob-row";
    row.id = `mini-prob-${d}`;
    row.innerHTML = `
      <span class="mini-digit">${d}</span>
      <div class="mini-prob-track"><div class="mini-prob-fill" id="mini-fill-${d}" style="width:0%"></div></div>
      <span id="mini-pct-${d}">0.0%</span>
      <span class="err-val" id="mini-err-${d}">–</span>
    `;
    miniProbList.appendChild(row);
  }
}

function renderSampleCanvas(pixels) {
  const img = sampleCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(pixels[i] * 255);
    const p = i * 4;
    img.data[p] = v;
    img.data[p + 1] = v;
    img.data[p + 2] = v;
    img.data[p + 3] = 255;
  }
  sampleCtx.putImageData(img, 0, 0);
}

function weightColor(w, scale = 0.25) {
  const norm = Math.max(-1, Math.min(1, w / scale));
  if (norm >= 0) {
    return `rgba(56, 189, 248, ${(0.12 + 0.72 * norm).toFixed(2)})`;
  }
  return `rgba(248, 113, 113, ${(0.12 + 0.72 * -norm).toFixed(2)})`;
}

function activationFill(val, maxVal = 2.0) {
  if (val <= 0) return "#0f172a";
  const t = Math.min(1, val / maxVal);
  const r = Math.round(15 + 35 * t);
  const g = Math.round(23 + 185 * t);
  const b = Math.round(42 + 210 * t);
  return `rgb(${r}, ${g}, ${b})`;
}

function renderNetworkSvg(state) {
  const topo = state.topology;
  const width = 860;
  const height = 470;
  const xCols = [95, 325, 555, 765];
  const topPad = 62;
  const usableH = height - topPad - 26;

  function computePositions(count, x) {
    const step = usableH / Math.max(1, count - 1);
    const pts = [];
    for (let i = 0; i < count; i++) {
      pts.push({ x, y: count === 1 ? topPad + usableH / 2 : topPad + i * step });
    }
    return pts;
  }

  layerNodePositions = {
    input: computePositions(topo.node_indices.input.length, xCols[0]),
    h1: computePositions(topo.node_indices.h1.length, xCols[1]),
    h2: computePositions(topo.node_indices.h2.length, xCols[2]),
    output: computePositions(topo.node_indices.output.length, xCols[3]),
  };

  const parts = [];

  // Column Headers
  const headers = [
    { x: xCols[0], title: `Input (${topo.layer_sizes[0]})`, sub: "28×28 pixels" },
    { x: xCols[1], title: `Hidden 1 (${topo.layer_sizes[1]})`, sub: "Dense + ReLU" },
    { x: xCols[2], title: `Hidden 2 (${topo.layer_sizes[2]})`, sub: "Dense + ReLU" },
    { x: xCols[3], title: `Output (${topo.layer_sizes[3]})`, sub: "Softmax (0–9)" },
  ];
  headers.forEach((h) => {
    parts.push(`<text x="${h.x}" y="22" text-anchor="middle" fill="#f8fafc" font-size="13" font-weight="700">${h.title}</text>`);
    parts.push(`<text x="${h.x}" y="38" text-anchor="middle" fill="#94a3b8" font-size="11">${h.sub}</text>`);
  });

  function drawEdges(fromPts, toPts, matrix, scale) {
    for (let i = 0; i < fromPts.length; i++) {
      for (let j = 0; j < toPts.length; j++) {
        const w = matrix[i][j];
        const absW = Math.abs(w);
        if (absW < 0.025) continue;
        const sw = Math.min(3.2, 0.5 + (absW / scale) * 2.1).toFixed(2);
        const col = weightColor(w, scale);
        parts.push(
          `<line class="nn-edge" x1="${fromPts[i].x}" y1="${fromPts[i].y}" x2="${toPts[j].x}" y2="${toPts[j].y}" stroke="${col}" stroke-width="${sw}" />`
        );
      }
    }
  }

  drawEdges(layerNodePositions.input, layerNodePositions.h1, topo.edges.w1, 0.14);
  drawEdges(layerNodePositions.h1, layerNodePositions.h2, topo.edges.w2, 0.22);
  drawEdges(layerNodePositions.h2, layerNodePositions.output, topo.edges.w3, 0.35);

  const trueLabel = state.sample.true_label;
  const predLabel = state.sample.predicted_digit;

  function drawLayerNodes(pts, indices, acts, layerIdx, isOutput = false) {
    const r = isOutput ? 15 : 10;
    pts.forEach((pt, pos) => {
      const neuronIdx = indices[pos];
      const act = acts[pos] || 0;
      const fill = isOutput ? activationFill(act, 0.85) : activationFill(act, layerIdx === 0 ? 1.0 : 2.5);
      let stroke = "#475569";
      let strokeW = 1.5;
      if (isOutput && neuronIdx === trueLabel) {
        stroke = "#10b981";
        strokeW = 3;
      } else if (isOutput && neuronIdx === predLabel) {
        stroke = "#ef4444";
        strokeW = 2.5;
      }
      const isSelected = selectedNeuron.layer === layerIdx && selectedNeuron.index === neuronIdx;
      const cls = `nn-node${isSelected ? " selected" : ""}`;
      const clickable = layerIdx >= 1 ? `data-layer="${layerIdx}" data-index="${neuronIdx}"` : "";

      parts.push(`<g class="${cls}" ${clickable}>`);
      parts.push(`<circle cx="${pt.x}" cy="${pt.y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeW}" />`);
      if (isOutput) {
        parts.push(`<text x="${pt.x}" y="${pt.y + 4}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">${neuronIdx}</text>`);
        parts.push(`<text x="${pt.x + 22}" y="${pt.y + 4}" fill="#cbd5e1" font-size="10">${(act * 100).toFixed(0)}%</text>`);
      } else if (layerIdx >= 1) {
        parts.push(`<title>Layer ${layerIdx} · Neuron #${neuronIdx} (activation: ${act.toFixed(3)})</title>`);
      }
      parts.push(`</g>`);
    });
  }

  drawLayerNodes(layerNodePositions.input, topo.node_indices.input, topo.node_activations.input, 0);
  drawLayerNodes(layerNodePositions.h1, topo.node_indices.h1, topo.node_activations.h1, 1);
  drawLayerNodes(layerNodePositions.h2, topo.node_indices.h2, topo.node_activations.h2, 2);
  drawLayerNodes(layerNodePositions.output, topo.node_indices.output, topo.node_activations.output, 3, true);

  // Layer group for animated wave dots
  parts.push(`<g id="pulse-layer"></g>`);
  nnSvg.innerHTML = parts.join("");

  nnSvg.querySelectorAll(".nn-node[data-layer]").forEach((node) => {
    node.addEventListener("click", () => {
      const layer = Number(node.getAttribute("data-layer"));
      const index = Number(node.getAttribute("data-index"));
      selectNeuron(layer, index);
    });
  });
}

function animateWave(direction) {
  const pulseLayer = document.getElementById("pulse-layer");
  if (!pulseLayer) return;

  const sequence =
    direction === "forward"
      ? [
          [layerNodePositions.input, layerNodePositions.h1],
          [layerNodePositions.h1, layerNodePositions.h2],
          [layerNodePositions.h2, layerNodePositions.output],
        ]
      : [
          [layerNodePositions.output, layerNodePositions.h2],
          [layerNodePositions.h2, layerNodePositions.h1],
          [layerNodePositions.h1, layerNodePositions.input],
        ];

  const color = direction === "forward" ? "#10b981" : "#f59e0b";
  const dur = SPEEDS[speedIdx].mode === "step" ? 210 : 100;

  sequence.forEach(([fromPts, toPts], stageIdx) => {
    const startTime = performance.now() + stageIdx * (dur * 0.75);
    const pairs = [];
    for (let k = 0; k < Math.min(fromPts.length, 10); k++) {
      const f = fromPts[Math.floor((k * fromPts.length) / 10)];
      const t = toPts[Math.floor(((k * 3 + 1) % toPts.length))];
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("r", "3.5");
      dot.setAttribute("fill", color);
      dot.setAttribute("class", "pulse-dot");
      dot.setAttribute("opacity", "0");
      pulseLayer.appendChild(dot);
      pairs.push({ dot, f, t });
    }

    function frame(now) {
      const elapsed = now - startTime;
      if (elapsed < 0) {
        requestAnimationFrame(frame);
        return;
      }
      const p = Math.min(1, elapsed / dur);
      pairs.forEach(({ dot, f, t }) => {
        dot.setAttribute("cx", (f.x + (t.x - f.x) * p).toFixed(1));
        dot.setAttribute("cy", (f.y + (t.y - f.y) * p).toFixed(1));
        dot.setAttribute("opacity", p < 1 ? "0.95" : "0");
      });
      if (p < 1) {
        requestAnimationFrame(frame);
      } else {
        pairs.forEach(({ dot }) => dot.remove());
      }
    }
    requestAnimationFrame(frame);
  });
}

function renderNeuronStrips(state) {
  function fillStrip(container, activations, layerIdx) {
    container.innerHTML = "";
    activations.forEach((act, idx) => {
      const tile = document.createElement("div");
      const isSel = selectedNeuron.layer === layerIdx && selectedNeuron.index === idx;
      tile.className = `neuron-tile${isSel ? " selected" : ""}`;
      tile.style.background = activationFill(act, 2.5);
      tile.title = `Hidden ${layerIdx} · Neuron #${idx} | ReLU: ${act.toFixed(3)}`;
      tile.addEventListener("click", () => selectNeuron(layerIdx, idx));
      container.appendChild(tile);
    });
  }

  fillStrip(stripH1, state.sample.h1_activations || [], 1);
  fillStrip(stripH2, state.sample.h2_activations || [], 2);
}

async function selectNeuron(layer, index) {
  selectedNeuron = { layer, index };
  if (currentState) {
    renderNetworkSvg(currentState);
    renderNeuronStrips(currentState);
  }
  await refreshNeuronInspector();
}

async function refreshNeuronInspector() {
  try {
    const info = await apiJson(`/api/train/neuron?layer=${selectedNeuron.layer}&index=${selectedNeuron.index}`);
    const layerLabel = info.layer_idx === 3 ? "Output" : `Hidden ${info.layer_idx}`;
    inspectorTitle.textContent = `${layerLabel} · Neuron #${info.neuron_idx}`;
    inspectorBias.textContent = `Bias: ${info.bias >= 0 ? "+" : ""}${info.bias}`;

    const weights = info.incoming_weights;
    const maxAbs = Math.max(0.05, ...weights.map((v) => Math.abs(v)));

    if (info.layer_idx === 1 && weights.length === 784) {
      const img = rfCtx.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const norm = weights[i] / maxAbs;
        const p = i * 4;
        if (norm >= 0) {
          img.data[p] = 15;
          img.data[p + 1] = Math.round(140 * norm);
          img.data[p + 2] = Math.round(255 * norm);
        } else {
          img.data[p] = Math.round(255 * -norm);
          img.data[p + 1] = Math.round(70 * -norm);
          img.data[p + 2] = 60;
        }
        img.data[p + 3] = 255;
      }
      rfCtx.putImageData(img, 0, 0);
    } else {
      // Draw incoming weight bar grid on 28x28 canvas for Hidden 2 / Output neurons.
      rfCtx.fillStyle = "#0b1220";
      rfCtx.fillRect(0, 0, 28, 28);
      const cols = Math.ceil(Math.sqrt(weights.length));
      const cell = Math.max(1, Math.floor(28 / cols));
      weights.forEach((w, idx) => {
        const r = Math.floor(idx / cols);
        const c = idx % cols;
        const norm = w / maxAbs;
        rfCtx.fillStyle = norm >= 0 ? `rgba(56,189,248,${Math.abs(norm)})` : `rgba(248,113,113,${Math.abs(norm)})`;
        rfCtx.fillRect(c * cell, r * cell, cell, cell);
      });
    }

    const actLine = info.activation !== undefined ? `<div>Activation: <strong>${info.activation}</strong></div>` : "";
    rfMeta.innerHTML = `
      ${actLine}
      <div>Weights: <strong>${weights.length}</strong></div>
      <div>Range: <strong>[${info.weight_min}, ${info.weight_max}]</strong></div>
      <div>Std Dev: <strong>${info.weight_std}</strong></div>
    `;
    latestFocusedNeuron = info;
    if (view3dEnabled && currentState) {
      view3d.updateData(currentState, latestWeights3d, latestFocusedNeuron, selectedNeuron);
    }
  } catch (err) {
    console.warn("Neuron inspect error:", err);
  }
}

function renderWeightTable(weightStats) {
  weightTable.innerHTML = weightStats
    .map(
      (s) => `
      <div class="weight-row">
        <div class="weight-row-title">
          <span>${s.name}</span>
          <span class="muted">${s.shape[0]}×${s.shape[1]}</span>
        </div>
        <div class="weight-row-grid">
          <span>Mean: <strong>${s.mean}</strong></span>
          <span>Std: <strong>${s.std}</strong></span>
          <span>||∇W||: <strong>${s.grad_norm}</strong></span>
          <span>||ΔW||: <strong>${s.delta_norm}</strong></span>
        </div>
      </div>
    `
    )
    .join("");
}

function renderLineChart(canvas, steps, trainSeries, valSteps, valSeries, options) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { left: 46, right: 16, top: 18, bottom: 28 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allVals = [...trainSeries, ...valSeries].filter((v) => v !== null && v !== undefined);
  let yMin = options.yMin ?? 0;
  let yMax = options.yMax ?? (allVals.length ? Math.max(...allVals) * 1.1 : 1);
  if (yMax <= yMin) yMax = yMin + 1;
  const maxStep = Math.max(1, steps[steps.length - 1] || 1);

  const toX = (s) => pad.left + (s / maxStep) * plotW;
  const toY = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  // Grid lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const val = yMin + ((yMax - yMin) * i) / 4;
    const y = toY(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    const label = options.percent ? `${Math.round(val * 100)}%` : val.toFixed(2);
    ctx.fillText(label, 6, y + 4);
  }

  ctx.fillText("Step 0", pad.left, h - 8);
  ctx.fillText(`Step ${maxStep}`, w - pad.right - 46, h - 8);

  function drawSeries(xs, ys, color, lineWidth) {
    if (xs.length === 0) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    xs.forEach((s, idx) => {
      const x = toX(s);
      const y = toY(ys[idx]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  drawSeries(steps, trainSeries, "#38bdf8", 1.8);
  drawSeries(valSteps, valSeries, "#f59e0b", 2.4);

  // Legend
  ctx.fillStyle = "#38bdf8";
  ctx.fillRect(w - 145, 8, 10, 3);
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText("Train", w - 130, 13);

  ctx.fillStyle = "#f59e0b";
  ctx.fillRect(w - 82, 8, 10, 3);
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText("Val", w - 67, 13);
}

function renderState(state) {
  currentState = state;
  stepBadge.textContent = String(state.step);
  epochBadge.textContent = `${state.epoch} (${Math.round(state.epoch_progress * 100)}%)`;

  const lastValAcc = state.history.val_acc[state.history.val_acc.length - 1];
  const lastTrainAcc = state.history.train_acc[state.history.train_acc.length - 1];
  const lastValLoss = state.history.val_loss[state.history.val_loss.length - 1];
  const lastTrainLoss = state.history.train_loss[state.history.train_loss.length - 1];

  valAccBadge.textContent = lastValAcc !== undefined ? `${(lastValAcc * 100).toFixed(1)}%` : "–";
  accReadout.textContent = `Train: ${(lastTrainAcc * 100).toFixed(1)}% | Val: ${(lastValAcc * 100).toFixed(1)}%`;
  lossReadout.textContent = `Train: ${lastTrainLoss.toFixed(3)} | Val: ${lastValLoss.toFixed(3)}`;

  const phaseText =
    state.phase === "initial"
      ? "Initial Weights (Untrained)"
      : state.phase === "forwarded"
      ? "Forward Computed (Check Output)"
      : "Weights Updated (Backprop)";
  phaseBadge.textContent = phaseText;

  // Enable/disable Backward button cleanly based on state (still allows clicking to run forward+backward if desired, or guides user)
  btnBackward.disabled = autoRunning;
  btnForward.disabled = autoRunning;

  const s = state.sample;
  renderSampleCanvas(s.sample_pixels);
  targetLabelEl.textContent = String(s.true_label);
  predLabelEl.textContent = s.predicted_digit === null ? "–" : String(s.predicted_digit);
  predConfEl.textContent = s.predicted_digit === null ? "–" : `${(s.confidence * 100).toFixed(1)}%`;
  sampleLossEl.textContent = s.sample_loss === null ? "–" : s.sample_loss.toFixed(4);
  batchMetricsEl.textContent =
    s.batch_loss === null ? "–" : `${s.batch_loss.toFixed(3)} / ${(s.batch_acc * 100).toFixed(1)}%`;

  if (state.backward) {
    const diff = state.backward.loss_after - state.backward.loss_before;
    const arrow = diff <= 0 ? "↓" : "↑";
    lossDeltaBox.classList.remove("hidden");
    lossDeltaBox.textContent = `After weight update: Loss ${state.backward.loss_before} → ${state.backward.loss_after} (${arrow} ${Math.abs(diff).toFixed(4)}) · New Pred: ${state.backward.pred_after}`;
  } else {
    lossDeltaBox.classList.add("hidden");
  }

  for (let d = 0; d < 10; d++) {
    const prob = s.probabilities[d] || 0;
    const row = document.getElementById(`mini-prob-${d}`);
    row.classList.toggle("target", d === s.true_label);
    row.classList.toggle("pred", d === s.predicted_digit);
    document.getElementById(`mini-fill-${d}`).style.width = `${(prob * 100).toFixed(1)}%`;
    document.getElementById(`mini-pct-${d}`).textContent = `${(prob * 100).toFixed(1)}%`;

    const errEl = document.getElementById(`mini-err-${d}`);
    if (s.predicted_digit === null) {
      errEl.textContent = "–";
      errEl.className = "err-val";
    } else {
      const target = d === s.true_label ? 1 : 0;
      const err = prob - target;
      errEl.textContent = `${err >= 0 ? "+" : ""}${err.toFixed(2)}`;
      errEl.className = `err-val ${err >= 0 ? "pos" : "neg"}`;
    }
  }

  renderNetworkSvg(state);
  renderNeuronStrips(state);
  renderWeightTable(state.weight_stats);
  renderLineChart(accChart, state.history.steps, state.history.train_acc, state.history.val_steps, state.history.val_acc, {
    yMin: 0,
    yMax: 1,
    percent: true,
  });
  renderLineChart(lossChart, state.history.steps, state.history.train_loss, state.history.val_steps, state.history.val_loss, {
    yMin: 0,
    percent: false,
  });
  refreshNeuronInspector();
  if (view3dEnabled) {
    refresh3dWeights(state);
  }
}

async function refresh3dWeights(state) {
  try {
    latestWeights3d = await apiJson("/api/train/weights3d");
    view3d.updateData(state, latestWeights3d, latestFocusedNeuron, selectedNeuron);
  } catch (err) {
    console.warn("3D weights fetch error:", err);
  }
}

async function doForward() {
  if (busyRequest) return;
  busyRequest = true;
  try {
    const snap = await apiJson("/api/train/forward", "POST", { reuse_sample: chkPinSample.checked });
    renderState(snap);
    animateWave("forward");
    if (view3dEnabled) view3d.triggerPulse("forward");
  } finally {
    busyRequest = false;
  }
}

async function doBackward() {
  if (busyRequest) return;
  busyRequest = true;
  try {
    const snap = await apiJson("/api/train/backward", "POST", {});
    renderState(snap);
    animateWave("backward");
    if (view3dEnabled) view3d.triggerPulse("backward");
  } finally {
    busyRequest = false;
  }
}

async function autoLoopTick() {
  if (!autoRunning) return;
  const speed = SPEEDS[speedIdx];

  if (speed.mode === "step") {
    if (autoPhaseNext === "forward") {
      await doForward();
      autoPhaseNext = "backward";
    } else {
      await doBackward();
      autoPhaseNext = "forward";
    }
  } else {
    if (!busyRequest) {
      busyRequest = true;
      try {
        const snap = await apiJson("/api/train/auto", "POST", { count: speed.stepsPerTick });
        renderState(snap);
        animateWave("forward");
        if (view3dEnabled) view3d.triggerPulse("forward");
      } finally {
        busyRequest = false;
      }
    }
  }

  if (autoRunning) {
    autoTimer = setTimeout(autoLoopTick, SPEEDS[speedIdx].delayMs);
  }
}

function setAutoRunning(running) {
  autoRunning = running;
  clearTimeout(autoTimer);
  btnAuto.textContent = running ? "⏸ Pause Auto" : "▶ Auto Train";
  btnAuto.classList.toggle("running", running);
  btnForward.disabled = running;
  btnBackward.disabled = running;
  if (running) {
    autoPhaseNext = currentState && currentState.phase === "forwarded" ? "backward" : "forward";
    autoLoopTick();
  }
}

btnForward.addEventListener("click", doForward);
btnBackward.addEventListener("click", doBackward);
btnAuto.addEventListener("click", () => setAutoRunning(!autoRunning));

btnSpeed.addEventListener("click", () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  speedLabel.textContent = SPEEDS[speedIdx].label;
});

async function resetModel() {
  setAutoRunning(false);
  const hidden = selArch.value.split(",").map(Number);
  selectedNeuron = { layer: 1, index: 0 };
  const snap = await apiJson("/api/train/reset", "POST", {
    hidden_layers: hidden,
    learning_rate: Number(selLr.value),
    batch_size: Number(selBatch.value),
  });
  renderState(snap);
}

btnReset.addEventListener("click", resetModel);
selArch.addEventListener("change", resetModel);
selLr.addEventListener("change", resetModel);
selBatch.addEventListener("change", resetModel);

btnExport.addEventListener("click", async () => {
  const res = await apiJson("/api/train/export", "POST", {});
  btnExport.textContent = `Saved (Step ${res.step})`;
  setTimeout(() => {
    btnExport.textContent = "Save to Tester";
  }, 1800);
});

btnToggle3d.addEventListener("click", async () => {
  view3dEnabled = !view3dEnabled;
  btnToggle3d.classList.toggle("active", view3dEnabled);
  btnToggle3d.textContent = view3dEnabled ? "⬡ Back to 2D Topology" : "⬡ 3D Detailed Nodes & Weights";
  stage2d.classList.toggle("hidden", view3dEnabled);
  stage3d.classList.toggle("hidden", !view3dEnabled);
  view3d.setActive(view3dEnabled);
  if (view3dEnabled && currentState) {
    await refresh3dWeights(currentState);
  }
});

sel3dMode.addEventListener("change", () => {
  view3d.edgeMode = sel3dMode.value;
});

range3dThresh.addEventListener("input", () => {
  view3d.weightThreshold = Number(range3dThresh.value);
});

chk3dSpin.addEventListener("change", () => {
  view3d.autoSpin = chk3dSpin.checked;
});

btn3dResetCam.addEventListener("click", () => {
  view3d.resetCamera();
});

(async function init() {
  initMiniProbList();
  const snap = await apiJson("/api/train/state");
  renderState(snap);
})();
