/* Interactive 3D Neural Network Node & Weight Visualizer (Pure HTML5 Canvas 3D Projection) */

class NeuralNet3DView {
  constructor(canvas, hudEl, onSelectNeuron) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.hudEl = hudEl;
    this.onSelectNeuron = onSelectNeuron;

    this.active = false;
    this.yaw = -0.52;
    this.pitch = 0.24;
    this.zoom = 1.05;
    this.autoSpin = false;
    this.edgeMode = "node"; // "node" | "both" | "network"
    this.weightThreshold = 0.03;

    this.state = null;
    this.weights3d = null;
    this.focusedNeuron = null; // response from /api/train/neuron
    this.selected = { layer: 1, index: 0 };
    this.hovered = null;

    this.nodes = []; // { layer, index, x, y, z, radius, label }
    this.nodeLookup = new Map(); // "layer:index" -> node
    this.projectedNodes = []; // sorted back-to-front for hit-testing & drawing
    this.pulses = []; // { from, to, start, dur, color }

    this.dragging = false;
    this.dragMoved = false;
    this.lastPointer = { x: 0, y: 0 };
    this.rafId = null;

    this._bindEvents();
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.dragMoved = false;
      this.lastPointer = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * this.canvas.width;
      const my = ((e.clientY - rect.top) / rect.height) * this.canvas.height;

      if (this.dragging) {
        const dx = e.clientX - this.lastPointer.x;
        const dy = e.clientY - this.lastPointer.y;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) this.dragMoved = true;
        this.yaw += dx * 0.007;
        this.pitch = Math.max(-1.25, Math.min(1.25, this.pitch + dy * 0.007));
        this.lastPointer = { x: e.clientX, y: e.clientY };
        return;
      }

      const hit = this._pickNode(mx, my);
      this.hovered = hit;
      this.canvas.style.cursor = hit && hit.layer >= 1 ? "pointer" : "grab";
      this._updateHud(hit);
    });

    this.canvas.addEventListener("pointerup", (e) => {
      if (!this.dragMoved) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * this.canvas.width;
        const my = ((e.clientY - rect.top) / rect.height) * this.canvas.height;
        const hit = this._pickNode(mx, my);
        if (hit && hit.layer >= 1) {
          this.selected = { layer: hit.layer, index: hit.index };
          if (this.onSelectNeuron) this.onSelectNeuron(hit.layer, hit.index);
        }
      }
      this.dragging = false;
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 0.92 : 1.08;
        this.zoom = Math.max(0.55, Math.min(2.4, this.zoom * factor));
      },
      { passive: false }
    );

    window.addEventListener("resize", () => {
      if (this.active) this._resizeCanvas();
    });
  }

  resetCamera() {
    this.yaw = -0.52;
    this.pitch = 0.24;
    this.zoom = 1.05;
  }

  setActive(isActive) {
    this.active = isActive;
    if (isActive && !this.rafId) {
      this._resizeCanvas();
      this._loop();
    } else if (!isActive && this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  _resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      this.canvas.width = Math.round(rect.width * dpr);
      this.canvas.height = Math.round(rect.height * dpr);
    }
  }

  updateData(state, weights3d, focusedNeuron, selected) {
    const archChanged =
      !this.state ||
      JSON.stringify(this.state.topology.layer_sizes) !== JSON.stringify(state.topology.layer_sizes);
    this.state = state;
    if (weights3d) this.weights3d = weights3d;
    if (focusedNeuron) this.focusedNeuron = focusedNeuron;
    if (selected) this.selected = { ...selected };

    if (archChanged) {
      this._buildGeometry(state.topology.layer_sizes);
    }
    this._updateHud(this.hovered);
  }

  _buildGeometry(layerSizes) {
    this.nodes = [];
    this.nodeLookup.clear();

    const addNode = (layer, index, x, y, z, radius, label = "") => {
      const node = { layer, index, x, y, z, radius, label };
      this.nodes.push(node);
      this.nodeLookup.set(`${layer}:${index}`, node);
    };

    // Layer 0: 28x28 input grid in 3D space (x = -300)
    const inSpacing = 8.4;
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const idx = r * 28 + c;
        const y = (r - 13.5) * inSpacing;
        const z = (c - 13.5) * inSpacing;
        addNode(0, idx, -300, y, z, 2.7);
      }
    }

    // Helper for 2D grid planes in Y-Z for Hidden 1 & Hidden 2
    const buildPlane = (layer, count, xPos, cols, spacing, radius) => {
      const rows = Math.ceil(count / cols);
      for (let i = 0; i < count; i++) {
        const r = Math.floor(i / cols);
        const c = i % cols;
        const y = (r - (rows - 1) / 2) * spacing;
        const z = (c - (cols - 1) / 2) * spacing;
        addNode(layer, i, xPos, y, z, radius);
      }
    };

    const h1 = layerSizes[1];
    const h2 = layerSizes[2];
    buildPlane(1, h1, -90, h1 >= 128 ? 16 : 8, 17, 5.2);
    buildPlane(2, h2, 120, 8, 22, 6.2);

    // Layer 3: Output 0..9 in a clean vertical 3D arc (x = +300)
    for (let d = 0; d < 10; d++) {
      const t = d - 4.5;
      const y = t * 24;
      const z = Math.sin(t * 0.35) * 42;
      addNode(3, d, 300, y, z, 11.5, String(d));
    }
  }

  triggerPulse(direction) {
    if (!this.active || !this.state) return;
    const now = performance.now();
    const layers = direction === "forward" ? [0, 1, 2, 3] : [3, 2, 1, 0];
    const color = direction === "forward" ? "#10b981" : "#f59e0b";

    for (let s = 0; s < 3; s++) {
      const lFrom = layers[s];
      const lTo = layers[s + 1];
      const fromList = this.nodes.filter((n) => n.layer === lFrom);
      const toList = this.nodes.filter((n) => n.layer === lTo);
      for (let k = 0; k < 14; k++) {
        const f = fromList[Math.floor((k * fromList.length) / 14)];
        const t = toList[Math.floor(((k * 5 + 2) % toList.length))];
        this.pulses.push({
          from: f,
          to: t,
          start: now + s * 160,
          dur: 220,
          color,
        });
      }
    }
  }

  _project(x, y, z, cx, cy) {
    const cosY = Math.cos(this.yaw);
    const sinY = Math.sin(this.yaw);
    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;

    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);
    const y2 = y * cosP - z1 * sinP;
    const z2 = y * sinP + z1 * cosP;

    const fov = 780 * this.zoom;
    const dist = 760;
    const scale = fov / Math.max(120, dist + z2);
    return {
      sx: cx + x1 * scale,
      sy: cy + y2 * scale,
      depth: z2,
      scale,
    };
  }

  _pickNode(mx, my) {
    // Search front-to-back (reverse of back-to-front draw order)
    for (let i = this.projectedNodes.length - 1; i >= 0; i--) {
      const p = this.projectedNodes[i];
      if (p.node.layer === 0) continue; // prioritize clickable hidden/output spheres
      const r = Math.max(6, p.r + 3);
      const dx = mx - p.sx;
      const dy = my - p.sy;
      if (dx * dx + dy * dy <= r * r) {
        return p.node;
      }
    }
    return null;
  }

  _updateHud(hoveredNode) {
    if (!this.hudEl) return;
    const target = hoveredNode || this.selected;
    const layerNames = ["Input", "Hidden 1 (ReLU)", "Hidden 2 (ReLU)", "Output (Softmax)"];
    if (!target || !this.state) return;

    const act = this._nodeActivation(target.layer, target.index);
    const prefix = hoveredNode ? "Hover" : "Selected";
    let extra = "";
    if (this.focusedNeuron && this.focusedNeuron.layer_idx === this.selected.layer && this.focusedNeuron.neuron_idx === this.selected.index && !hoveredNode) {
      extra = ` · Bias: ${this.focusedNeuron.bias} · Incoming: ${this.focusedNeuron.incoming_weights.length} weights · Outgoing: ${this.focusedNeuron.outgoing_weights.length} weights`;
    }
    this.hudEl.textContent = `${prefix}: ${layerNames[target.layer]} #${target.index} · Activation: ${act.toFixed(3)}${extra}`;
  }

  _nodeActivation(layer, index) {
    if (!this.state) return 0;
    const s = this.state.sample;
    if (layer === 0) return s.sample_pixels[index] || 0;
    if (layer === 1) return (s.h1_activations && s.h1_activations[index]) || 0;
    if (layer === 2) return (s.h2_activations && s.h2_activations[index]) || 0;
    if (layer === 3) return (s.probabilities && s.probabilities[index]) || 0;
    return 0;
  }

  _drawEdges(projMap) {
    const ctx = this.ctx;
    const thresh = this.weightThreshold;

    const drawWeightedLine = (fromKey, toKey, w, maxScale, alphaBoost = 1.0) => {
      if (Math.abs(w) < thresh) return;
      const a = projMap.get(fromKey);
      const b = projMap.get(toKey);
      if (!a || !b) return;
      const norm = Math.min(1, Math.abs(w) / maxScale);
      const alpha = Math.min(0.92, (0.1 + 0.72 * norm) * alphaBoost);
      ctx.strokeStyle = w >= 0 ? `rgba(56, 189, 248, ${alpha.toFixed(2)})` : `rgba(248, 113, 113, ${alpha.toFixed(2)})`;
      ctx.lineWidth = Math.max(0.5, 0.5 + norm * 2.2 * alphaBoost);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    };

    // Network-level top weights
    if (this.weights3d && (this.edgeMode === "network" || this.edgeMode === "both")) {
      const dim = this.edgeMode === "both" ? 0.45 : 0.85;
      for (const [i, j, w] of this.weights3d.w1_top) {
        drawWeightedLine(`0:${i}`, `1:${j}`, w, 0.16, dim);
      }
      for (const [i, j, w] of this.weights3d.w2_top) {
        drawWeightedLine(`1:${i}`, `2:${j}`, w, 0.24, dim);
      }
      const w3 = this.weights3d.w3_all;
      for (let i = 0; i < w3.length; i++) {
        for (let j = 0; j < w3[i].length; j++) {
          drawWeightedLine(`2:${i}`, `3:${j}`, w3[i][j], 0.35, dim * 0.7);
        }
      }
    }

    // All incoming & outgoing weights of the selected node
    if (this.focusedNeuron && (this.edgeMode === "node" || this.edgeMode === "both")) {
      const L = this.focusedNeuron.layer_idx;
      const idx = this.focusedNeuron.neuron_idx;
      const inWeights = this.focusedNeuron.incoming_weights || [];
      const outWeights = this.focusedNeuron.outgoing_weights || [];
      const inScale = L === 1 ? 0.14 : L === 2 ? 0.22 : 0.32;
      const outScale = L === 1 ? 0.22 : 0.32;

      for (let i = 0; i < inWeights.length; i++) {
        drawWeightedLine(`${L - 1}:${i}`, `${L}:${idx}`, inWeights[i], inScale, 1.05);
      }
      for (let k = 0; k < outWeights.length; k++) {
        drawWeightedLine(`${L}:${idx}`, `${L + 1}:${k}`, outWeights[k], outScale, 1.15);
      }
    }
  }

  _drawFrame() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!this.state || this.nodes.length === 0) return;

    if (this.autoSpin && !this.dragging) {
      this.yaw += 0.004;
    }

    const cx = w / 2;
    const cy = h / 2 + 8;

    const projMap = new Map();
    this.projectedNodes = this.nodes.map((node) => {
      const p = this._project(node.x, node.y, node.z, cx, cy);
      const r = Math.max(1.5, node.radius * p.scale);
      const item = { node, sx: p.sx, sy: p.sy, depth: p.depth, scale: p.scale, r };
      projMap.set(`${node.layer}:${node.index}`, item);
      return item;
    });

    // Draw layer plane titles in 3D space
    const arch = this.state.topology.layer_sizes;
    const titles = [
      { x: -300, y: -150, z: 0, text: `Input (${arch[0]})` },
      { x: -90, y: -150, z: 0, text: `Hidden 1 (${arch[1]})` },
      { x: 120, y: -150, z: 0, text: `Hidden 2 (${arch[2]})` },
      { x: 300, y: -150, z: 0, text: `Output (${arch[3]})` },
    ];
    ctx.font = "600 12px sans-serif";
    ctx.textAlign = "center";
    titles.forEach((t) => {
      const pt = this._project(t.x, t.y, t.z, cx, cy);
      ctx.fillStyle = "rgba(203, 213, 225, 0.85)";
      ctx.fillText(t.text, pt.sx, pt.sy);
    });

    // 1. Draw weighted edges behind/between nodes
    this._drawEdges(projMap);

    // 2. Sort nodes back-to-front by depth and draw shaded 3D spheres
    this.projectedNodes.sort((a, b) => b.depth - a.depth);
    const trueLabel = this.state.sample.true_label;
    const predLabel = this.state.sample.predicted_digit;

    for (const item of this.projectedNodes) {
      const { node, sx, sy, r } = item;
      const act = this._nodeActivation(node.layer, node.index);
      const isSel = this.selected.layer === node.layer && this.selected.index === node.index;
      const isHov = this.hovered && this.hovered.layer === node.layer && this.hovered.index === node.index;

      if (node.layer === 0) {
        // Input pixel lattice: show pixel intensity + subtle weight tint if H1 neuron is focused
        const bright = Math.min(1, act);
        let fill = `rgba(${Math.round(30 + 225 * bright)}, ${Math.round(41 + 214 * bright)}, ${Math.round(59 + 196 * bright)}, ${(0.3 + 0.7 * bright).toFixed(2)})`;
        if (this.focusedNeuron && this.focusedNeuron.layer_idx === 1 && bright < 0.15) {
          const wVal = this.focusedNeuron.incoming_weights[node.index] || 0;
          if (Math.abs(wVal) > 0.06) {
            fill = wVal > 0 ? "rgba(56, 189, 248, 0.35)" : "rgba(248, 113, 113, 0.35)";
          }
        }
        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
        continue;
      }

      const maxAct = node.layer === 3 ? 0.9 : 2.2;
      const t = Math.min(1, Math.max(0, act / maxAct));
      const baseR = Math.round(24 + 32 * t);
      const baseG = Math.round(42 + 175 * t);
      const baseB = Math.round(74 + 175 * t);

      const grad = ctx.createRadialGradient(sx - r * 0.32, sy - r * 0.32, r * 0.1, sx, sy, r);
      grad.addColorStop(0, `rgb(${Math.min(255, baseR + 95)}, ${Math.min(255, baseG + 95)}, ${Math.min(255, baseB + 95)})`);
      grad.addColorStop(1, `rgb(${baseR}, ${baseG}, ${baseB})`);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      // Ring highlighting for target/predicted/selected/hovered
      if (isSel || isHov) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.6;
        ctx.stroke();
      } else if (node.layer === 3 && node.index === trueLabel) {
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 2.4;
        ctx.stroke();
      } else if (node.layer === 3 && node.index === predLabel) {
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2.2;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      if (node.layer === 3) {
        ctx.fillStyle = "#f8fafc";
        ctx.font = `700 ${Math.max(9, Math.round(r * 0.95))}px sans-serif`;
        ctx.textAlign = "center";
        ctx.fillText(node.label, sx, sy + r * 0.34);

        ctx.fillStyle = "#cbd5e1";
        ctx.font = "600 10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(`${(act * 100).toFixed(0)}%`, sx + r + 5, sy + 3);
      }
    }

    // 3. Draw animated forward / backward signal particles
    const now = performance.now();
    this.pulses = this.pulses.filter((p) => now <= p.start + p.dur);
    for (const pulse of this.pulses) {
      if (now < pulse.start) continue;
      const t = (now - pulse.start) / pulse.dur;
      const a = projMap.get(`${pulse.from.layer}:${pulse.from.index}`);
      const b = projMap.get(`${pulse.to.layer}:${pulse.to.index}`);
      if (!a || !b) continue;
      const px = a.sx + (b.sx - a.sx) * t;
      const py = a.sy + (b.sy - a.sy) * t;
      ctx.fillStyle = pulse.color;
      ctx.beginPath();
      ctx.arc(px, py, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _loop() {
    this._drawFrame();
    if (this.active) {
      this.rafId = requestAnimationFrame(() => this._loop());
    }
  }
}
