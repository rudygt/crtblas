import { CrtGpu } from "../crtblas-webgpu.js";
import { chooseParams, spheroidContour, solveTmatrix64, solveTmatrix128 } from "./tmatrix.js";

const $ = (id) => document.getElementById(id);

let gpu = null;
let gpuLabel = "CPU JS fallback (no WebGPU available in this browser)";
try {
  gpu = await CrtGpu.create("f128");
  const desc = gpu.info.description || [gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" ");
  gpuLabel = `WebGPU FP128${desc ? ` (${desc})` : ""}`;
} catch (err) {
  $("error").textContent = `WebGPU is unavailable (${err.message}). Running the FP128 matrix products on the CPU instead — results are identical, just slower.`;
  $("error").hidden = false;
}

function fmtNum(x) {
  if (!Number.isFinite(x)) return "NaN / ∞";
  const ax = Math.abs(x);
  if (ax === 0) return "0";
  if (ax >= 1e5 || ax < 1e-2) return x.toExponential(2);
  return x.toLocaleString("en-US", { maximumFractionDigits: ax >= 100 ? 1 : 2 });
}

function fmtErr(e) {
  if (!Number.isFinite(e)) return "failed (singular matrix)";
  if (e < 1e-12) return `conserved to ${Math.floor(-Math.log10(e))} digits`;
  if (e < 0.01) return `off by ${(100 * e).toPrecision(2)}%`;
  if (e < 10) return `off by ${(100 * e).toFixed(0)}%`;
  return `off by ${e >= 1e4 ? e.toExponential(1) : e.toFixed(0)}×`;
}

function drawCrystal(canvas, size, eps, intensity128, relErr64) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W * 0.5, cy = H * 0.5;

  // Subtle concentric rings showing angular distance
  ctx.strokeStyle = "rgba(163,173,154,0.12)";
  ctx.lineWidth = 1;
  for (const r of [60, 120, 175]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Scattered glow rays driven by actual log-scaled FP128 angular intensity!
  let logMin = Infinity, logMax = -Infinity;
  const logs = new Float64Array(intensity128.length);
  for (let i = 0; i < intensity128.length; ++i) {
    const v = Math.log10(Math.max(intensity128[i], 1e-12));
    logs[i] = v;
    if (v < logMin) logMin = v;
    if (v > logMax) logMax = v;
  }
  const span = Math.max(logMax - logMin, 1);
  for (let a = 0; a < intensity128.length; a += 3) {
    const norm = Math.max(0, (logs[a] - logMin) / span);
    const len = 36 + Math.pow(norm, 1.35) * 142;
    const th = (Math.PI * a) / 180;
    const alpha = 0.08 + 0.55 * norm * norm;
    ctx.strokeStyle = `rgba(168,214,114,${alpha.toFixed(3)})`;
    ctx.lineWidth = 1 + 1.8 * norm;
    for (const sgn of [1, -1]) {
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(th) * len, cy + sgn * Math.sin(th) * len);
      ctx.stroke();
    }
  }

  // Incoming laser beam from the left along the symmetry axis (face-on!)
  const grad = ctx.createLinearGradient(0, cy, cx, cy);
  grad.addColorStop(0, "rgba(217,236,255,0.08)");
  grad.addColorStop(1, "rgba(217,236,255,0.65)");
  ctx.strokeStyle = grad;
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(0, cy);
  ctx.lineTo(cx - 12, cy);
  ctx.stroke();
  ctx.strokeStyle = "rgba(217,236,255,0.9)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, cy);
  ctx.lineTo(cx - 12, cy);
  ctx.stroke();

  // Arrow head
  ctx.fillStyle = "#d9ecff";
  ctx.beginPath();
  ctx.moveTo(cx - 88, cy - 6);
  ctx.lineTo(cx - 74, cy);
  ctx.lineTo(cx - 88, cy + 6);
  ctx.fill();

  // Draw the exact oblate ice spheroid (vertical = equatorial a, horizontal = polar c, since beam hits face-on!)
  const { a, c } = spheroidContour(size, eps);
  const scale = Math.min(115 / a, 70 / Math.max(c, 1e-6)) * (0.62 + 0.38 * (size / 20));
  const rx = Math.max(4, c * scale);
  const ry = Math.max(12, a * scale);

  const ice = ctx.createRadialGradient(cx - rx * 0.2, cy - ry * 0.25, 2, cx, cy, ry);
  ice.addColorStop(0, "rgba(225,244,255,0.95)");
  ice.addColorStop(0.55, "rgba(155,205,220,0.65)");
  ice.addColorStop(1, "rgba(105,155,175,0.35)");
  ctx.fillStyle = ice;
  ctx.strokeStyle = relErr64 > 0.05 ? "#f08a6c" : "#d9ecff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Small angle labels
  ctx.fillStyle = "rgba(163,173,154,0.85)";
  ctx.font = "12px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("0° fwd", W - 14, cy - 8);
  ctx.textAlign = "left";
  ctx.fillText("180° back", 14, cy - 8);
}

function drawPolar(canvas, i64, i128) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W * 0.5, cy = H * 0.51;
  const maxR = Math.min(W, H) * 0.41;

  // Set log10 range strictly from the TRUE FP128 curve (with headroom so exploding FP64 shoots off cleanly!)
  let lo = Infinity, hi = -Infinity;
  for (let a = 0; a < i128.length; ++a) {
    const v = Math.log10(Math.max(i128[a], 1e-12));
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const minLog = Math.floor(lo);
  const maxLog = Math.ceil(hi + 0.3);
  const span = Math.max(maxLog - minLog, 2);
  const radius = (val) => {
    const lv = Math.log10(Math.max(val, 1e-30));
    const norm = (lv - minLog) / span;
    return Math.max(0, Math.min(1.08, norm)) * maxR;
  };

  // Concentric log grid rings
  ctx.strokeStyle = "rgba(163,173,154,0.18)";
  ctx.fillStyle = "rgba(163,173,154,0.7)";
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  const step = Math.max(1, Math.ceil(span / 5));
  for (let d = minLog; d <= maxLog; d += step) {
    const r = ((d - minLog) / span) * maxR;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillText(`10^${d}`, cx + r + 3, cy + 12);
  }
  // Spokes every 30 degrees
  for (let deg = 0; deg < 360; deg += 30) {
    const th = (deg * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(th) * maxR, cy + Math.sin(th) * maxR);
    ctx.stroke();
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "rgba(233,237,228,0.75)";
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillText("0° (forward)", cx + maxR + 40, cy + 4);
  ctx.fillText("180°", cx - maxR - 22, cy + 4);
  ctx.fillText("90°", cx, cy - maxR - 10);
  ctx.fillText("90°", cx, cy + maxR + 18);
  ctx.textAlign = "left";

  const plotCurve = (arr, color, width, dash) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let a = 0; a < arr.length; ++a) {
      const th = (a * Math.PI) / 180;
      const r = radius(arr[a]);
      const x = cx + Math.cos(th) * r;
      const y = cy - Math.sin(th) * r;
      if (a === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let a = arr.length - 1; a >= 0; --a) {
      const th = (a * Math.PI) / 180;
      const r = radius(arr[a]);
      ctx.lineTo(cx + Math.cos(th) * r, cy + Math.sin(th) * r);
    }
    ctx.stroke();
    ctx.restore();
  };

  // True FP128 curve (filled glow + crisp line)
  ctx.save();
  ctx.fillStyle = "rgba(168,214,114,0.12)";
  ctx.beginPath();
  for (let a = 0; a < i128.length; ++a) {
    const th = (a * Math.PI) / 180, r = radius(i128[a]);
    const x = cx + Math.cos(th) * r, y = cy - Math.sin(th) * r;
    if (a === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  for (let a = i128.length - 1; a >= 0; --a) {
    const th = (a * Math.PI) / 180, r = radius(i128[a]);
    ctx.lineTo(cx + Math.cos(th) * r, cy + Math.sin(th) * r);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  plotCurve(i128, "#a8d672", 2.4, []);

  // FP64 dashed curve (clamped at outer border if blown up)
  plotCurve(i64, "#f08a6c", 2.0, [6, 4]);
}

function updatePresetHighlight(size, eps) {
  for (const btn of document.querySelectorAll(".presets button")) {
    const match = Number(btn.dataset.size) === size && Number(btn.dataset.eps) === eps;
    btn.classList.toggle("active", match);
  }
}

async function update() {
  const size = Number($("size").value);
  const eps = Number($("eps").value);
  const { nmax, ng } = chooseParams(size, eps);
  $("epsText").textContent = `${eps.toFixed(2)} : 1`;
  $("sizeText").textContent = `x = ${size}`;
  $("geomMeta").textContent = `order N = ${nmax}, ${ng} nodes, matrix ${2 * nmax}×${2 * nmax}`;
  updatePresetHighlight(size, eps);

  $("status").textContent = `Solving m = 1 T-matrix (order N = ${nmax})…`;
  const r64 = solveTmatrix64(size, eps, nmax, ng);
  const r128 = await solveTmatrix128(size, eps, nmax, ng, gpu);

  drawCrystal($("crystal"), size, eps, r128.intensity, r64.relErr);
  drawPolar($("polar"), r64.intensity, r128.intensity);

  const bad64 = !(r64.relErr < 0.01);
  $("card64").className = bad64 ? "card bad-card" : "card";
  $("val64").className = bad64 ? "card-value bad" : "card-value good";
  $("val64").textContent = `C_sca = ${fmtNum(r64.csca)}`;
  $("sub64").textContent = `C_ext = ${fmtNum(r64.cext)} · ${fmtErr(r64.relErr)} · est. cond ≈ ${Number.isFinite(r64.condEst) ? r64.condEst.toExponential(1) : "∞"}`;

  const good128 = r128.relErr < 0.01;
  $("card128").className = good128 ? "card good-card" : "card bad-card";
  $("val128").className = good128 ? "card-value good" : "card-value bad";
  $("val128").textContent = `C_sca = ${fmtNum(r128.csca)}`;
  const solverTag = r128.stats.usedExactLu ? "exact FP128 LU" : `${r128.stats.refineSteps} refine steps`;
  const note128 = good128 ? solverTag : "past FP128's 34-digit limit — needs >128 bits";
  $("sub128").textContent = `C_ext = ${fmtNum(r128.cext)} · ${fmtErr(r128.relErr)} · ${note128}`;

  const gpuBit = gpu
    ? ` · 8 quadrature products on <strong>${gpuLabel}</strong> in <strong>${r128.stats.gpuMs.toFixed(1)} ms</strong>`
    : ` · ${gpuLabel}`;
  $("status").innerHTML = `Total FP128 solve: <strong>${r128.ms.toFixed(0)} ms</strong> (FP64: ${r64.ms.toFixed(1)} ms)${gpuBit}.`;
}

let running = false, wanted = false;
async function schedule() {
  wanted = true;
  if (running) return;
  running = true;
  while (wanted) {
    wanted = false;
    try {
      await update();
    } catch (err) {
      $("error").textContent = `Calculation failed: ${err.message}`;
      $("error").hidden = false;
    }
    await new Promise(requestAnimationFrame);
  }
  running = false;
}

$("eps").addEventListener("input", schedule);
$("size").addEventListener("input", schedule);
for (const btn of document.querySelectorAll(".presets button")) {
  btn.addEventListener("click", () => {
    $("size").value = btn.dataset.size;
    $("eps").value = btn.dataset.eps;
    schedule();
  });
}

schedule();
