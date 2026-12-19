const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d");

const tabDraw = document.getElementById("tab-draw");
const tabUpload = document.getElementById("tab-upload");
const drawPanel = document.getElementById("draw-panel");
const uploadPanel = document.getElementById("upload-panel");

const brushSizeInput = document.getElementById("brush-size");
const autoPredictInput = document.getElementById("auto-predict");
const invertUploadInput = document.getElementById("invert-upload");
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");

const clearBtn = document.getElementById("clear-btn");
const sampleBtn = document.getElementById("sample-btn");
const predictBtn = document.getElementById("predict-btn");

const predictedDigitEl = document.getElementById("predicted-digit");
const confidenceValueEl = document.getElementById("confidence-value");
const sampleTruthEl = document.getElementById("sample-truth");
const previewCaptionEl = document.getElementById("preview-caption");
const probListEl = document.getElementById("prob-list");
const hiddenStatsEl = document.getElementById("hidden-stats");

let isDrawing = false;
let lastPoint = null;
let autoPredictTimer = null;
let uploadedImage = null;
let activeSamplePixels = null;
let activeSampleTrueLabel = null;

function initProbabilityBars() {
  probListEl.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.id = `prob-row-${d}`;
    row.innerHTML = `
      <span class="prob-digit">${d}</span>
      <div class="prob-track"><div class="prob-fill" id="prob-fill-${d}" style="width: 0%"></div></div>
      <span class="prob-pct" id="prob-pct-${d}">0.0%</span>
    `;
    probListEl.appendChild(row);
  }
}

function clearCanvas() {
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  activeSamplePixels = null;
  activeSampleTrueLabel = null;
  uploadedImage = null;
  sampleTruthEl.classList.add("hidden");
  previewCaptionEl.textContent = "Centered & scaled to match MNIST (784 normalized pixels).";
  predictedDigitEl.textContent = "–";
  confidenceValueEl.textContent = "0.0%";
  hiddenStatsEl.innerHTML = '<div class="muted">Draw or load a digit to inspect active neurons.</div>';
  for (let d = 0; d < 10; d++) {
    document.getElementById(`prob-row-${d}`).classList.remove("top");
    document.getElementById(`prob-fill-${d}`).style.width = "0%";
    document.getElementById(`prob-pct-${d}`).textContent = "0.0%";
  }
}

function getCanvasPoint(event) {
  const rect = drawCanvas.getBoundingClientRect();
  const scaleX = drawCanvas.width / rect.width;
  const scaleY = drawCanvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function drawStroke(from, to) {
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.lineWidth = Number(brushSizeInput.value);
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.beginPath();
  drawCtx.moveTo(from.x, from.y);
  drawCtx.lineTo(to.x, to.y);
  drawCtx.stroke();
}

function scheduleAutoPredict() {
  if (!autoPredictInput.checked) return;
  clearTimeout(autoPredictTimer);
  autoPredictTimer = setTimeout(() => {
    predictFromCanvas();
  }, 150);
}

drawCanvas.addEventListener("pointerdown", (e) => {
  activeSamplePixels = null;
  activeSampleTrueLabel = null;
  sampleTruthEl.classList.add("hidden");
  previewCaptionEl.textContent = "Centered & scaled to match MNIST (784 normalized pixels).";
  isDrawing = true;
  drawCanvas.setPointerCapture(e.pointerId);
  lastPoint = getCanvasPoint(e);
  drawStroke(lastPoint, { x: lastPoint.x + 0.01, y: lastPoint.y + 0.01 });
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawing) return;
  const next = getCanvasPoint(e);
  drawStroke(lastPoint, next);
  lastPoint = next;
  scheduleAutoPredict();
});

function stopDrawing() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  scheduleAutoPredict();
}

drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);

/**
 * Convert an arbitrary source canvas into a centered 28x28 MNIST-style float vector [0..1].
 * Steps: extract grayscale -> find bounding box -> scale into 20x20 -> place at center of mass on 28x28.
 */
function preprocessCanvasToMnist(sourceCanvas, invert = false) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const srcCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const imgData = srcCtx.getImageData(0, 0, w, h).data;

  const gray = new Float32Array(w * h);
  let minX = w, minY = h, maxX = -1, maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      let lum = (0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2]) / 255;
      if (invert) lum = 1 - lum;
      gray[y * w + x] = lum;
      if (lum > 0.12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return null;
  }

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const scale = 20 / Math.max(boxW, boxH);
  const scaledW = Math.max(1, Math.round(boxW * scale));
  const scaledH = Math.max(1, Math.round(boxH * scale));

  // Render cropped grayscale into a temporary canvas, then scale to 20x20 box.
  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = boxW;
  cropCanvas.height = boxH;
  const cropCtx = cropCanvas.getContext("2d");
  const cropImg = cropCtx.createImageData(boxW, boxH);
  for (let y = 0; y < boxH; y++) {
    for (let x = 0; x < boxW; x++) {
      const v = Math.round(gray[(minY + y) * w + (minX + x)] * 255);
      const p = (y * boxW + x) * 4;
      cropImg.data[p] = v;
      cropImg.data[p + 1] = v;
      cropImg.data[p + 2] = v;
      cropImg.data[p + 3] = 255;
    }
  }
  cropCtx.putImageData(cropImg, 0, 0);

  const scaledCanvas = document.createElement("canvas");
  scaledCanvas.width = scaledW;
  scaledCanvas.height = scaledH;
  const scaledCtx = scaledCanvas.getContext("2d");
  scaledCtx.imageSmoothingEnabled = true;
  scaledCtx.imageSmoothingQuality = "high";
  scaledCtx.drawImage(cropCanvas, 0, 0, scaledW, scaledH);

  const scaledData = scaledCtx.getImageData(0, 0, scaledW, scaledH).data;
  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < scaledH; y++) {
    for (let x = 0; x < scaledW; x++) {
      const val = scaledData[(y * scaledW + x) * 4] / 255;
      mass += val;
      sumX += x * val;
      sumY += y * val;
    }
  }

  const comX = mass > 0 ? sumX / mass : scaledW / 2;
  const comY = mass > 0 ? sumY / mass : scaledH / 2;
  const offsetX = Math.round(14 - comX);
  const offsetY = Math.round(14 - comY);

  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  previewCtx.drawImage(scaledCanvas, offsetX, offsetY);

  const finalData = previewCtx.getImageData(0, 0, 28, 28).data;
  const pixels = new Array(784);
  for (let i = 0; i < 784; i++) {
    pixels[i] = Number((finalData[i * 4] / 255).toFixed(4));
  }
  return pixels;
}

function renderPixelsToCanvas(pixels, targetCanvas) {
  const ctx = targetCanvas.getContext("2d");
  const small = document.createElement("canvas");
  small.width = 28;
  small.height = 28;
  const sCtx = small.getContext("2d");
  const img = sCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(pixels[i] * 255);
    const p = i * 4;
    img.data[p] = v;
    img.data[p + 1] = v;
    img.data[p + 2] = v;
    img.data[p + 3] = 255;
  }
  sCtx.putImageData(img, 0, 0);

  previewCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(small, 0, 0, targetCanvas.width, targetCanvas.height);
}

function renderPrediction(result) {
  const digit = result.predicted_digit;
  const confPct = (result.confidence * 100).toFixed(1);
  predictedDigitEl.textContent = String(digit);
  confidenceValueEl.textContent = `${confPct}%`;

  if (activeSampleTrueLabel !== null) {
    const matched = digit === activeSampleTrueLabel;
    sampleTruthEl.textContent = matched
      ? `True Label: ${activeSampleTrueLabel} (Correct)`
      : `True Label: ${activeSampleTrueLabel} (Misclassified)`;
    sampleTruthEl.className = `sample-truth ${matched ? "match" : "mismatch"}`;
  } else {
    sampleTruthEl.classList.add("hidden");
  }

  result.probabilities.forEach((prob, d) => {
    const pct = (prob * 100).toFixed(1);
    const row = document.getElementById(`prob-row-${d}`);
    row.classList.toggle("top", d === digit);
    document.getElementById(`prob-fill-${d}`).style.width = `${pct}%`;
    document.getElementById(`prob-pct-${d}`).textContent = `${pct}%`;
  });

  if (result.hidden_layers && result.hidden_layers.length > 0) {
    hiddenStatsEl.innerHTML = result.hidden_layers
      .map(
        (layer) => `
        <div class="stat-tile">
          <strong>${layer.layer} (${layer.units} units)</strong>
          <span>Active ReLU: ${layer.active_units}/${layer.units}</span><br/>
          <span class="muted">Mean activation: ${layer.mean_activation}</span>
        </div>
      `
      )
      .join("");
  }
}

async function sendPredictRequest(pixels) {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pixels }),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Prediction request failed");
  }
  renderPrediction(data);
}

async function predictFromCanvas() {
  if (activeSamplePixels) {
    await sendPredictRequest(activeSamplePixels);
    return;
  }

  let pixels = null;
  if (uploadedImage && !uploadPanel.classList.contains("hidden")) {
    const offscreen = document.createElement("canvas");
    offscreen.width = uploadedImage.width;
    offscreen.height = uploadedImage.height;
    offscreen.getContext("2d").drawImage(uploadedImage, 0, 0);
    pixels = preprocessCanvasToMnist(offscreen, invertUploadInput.checked);
  } else {
    pixels = preprocessCanvasToMnist(drawCanvas, false);
  }

  if (!pixels) return;
  await sendPredictRequest(pixels);
}

function handleUploadedFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      uploadedImage = img;
      activeSamplePixels = null;
      activeSampleTrueLabel = null;
      sampleTruthEl.classList.add("hidden");

      // Auto-detect bright background so black-on-white images invert automatically.
      const probe = document.createElement("canvas");
      probe.width = img.width;
      probe.height = img.height;
      const pCtx = probe.getContext("2d");
      pCtx.drawImage(img, 0, 0);
      const corner = pCtx.getImageData(0, 0, 1, 1).data;
      const cornerBrightness = (corner[0] + corner[1] + corner[2]) / 3;
      invertUploadInput.checked = cornerBrightness > 128;

      previewCaptionEl.textContent = `Uploaded "${file.name}" preprocessed to 28×28.`;
      predictFromCanvas();
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

tabDraw.addEventListener("click", () => {
  tabDraw.classList.add("active");
  tabUpload.classList.remove("active");
  drawPanel.classList.remove("hidden");
  uploadPanel.classList.add("hidden");
});

tabUpload.addEventListener("click", () => {
  tabUpload.classList.add("active");
  tabDraw.classList.remove("active");
  uploadPanel.classList.remove("hidden");
  drawPanel.classList.add("hidden");
});

clearBtn.addEventListener("click", clearCanvas);
predictBtn.addEventListener("click", predictFromCanvas);
invertUploadInput.addEventListener("change", () => {
  if (uploadedImage) predictFromCanvas();
});

fileInput.addEventListener("change", (e) => handleUploadedFile(e.target.files[0]));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  handleUploadedFile(e.dataTransfer.files[0]);
});

sampleBtn.addEventListener("click", async () => {
  const res = await fetch("/api/sample");
  const data = await res.json();
  if (!res.ok) return;

  tabDraw.click();
  activeSamplePixels = data.pixels;
  activeSampleTrueLabel = data.true_label;
  previewCaptionEl.textContent = `MNIST test sample #${data.sample_index} (raw 28×28).`;
  renderPixelsToCanvas(data.pixels, drawCanvas);
  renderPrediction(data);
});

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const m = await res.json();
    if (!m.architecture) return;

    document.getElementById("arch-badge").textContent = m.architecture.join(" → ");
    document.getElementById("acc-badge").textContent = `${(m.test_accuracy * 100).toFixed(2)}%`;

    document.getElementById("metrics-pills").innerHTML = `
      <span class="badge">Epochs: <strong>${m.epochs}</strong></span>
      <span class="badge">Batch Size: <strong>${m.batch_size}</strong></span>
      <span class="badge">LR: <strong>${m.learning_rate}</strong></span>
      <span class="badge">Test Loss: <strong>${m.test_loss}</strong></span>
      <span class="badge">Train Time: <strong>${m.training_seconds}s</strong></span>
    `;
  } catch (err) {
    console.warn("Could not load training metrics:", err);
  }
}

initProbabilityBars();
clearCanvas();
loadMetrics();
