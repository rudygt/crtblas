import { CrtGpu } from "../crtblas-webgpu.js";
import { chooseParams, spheroidContour, solveTmatrix64, solveTmatrix128 } from "./tmatrix.js";

const $ = (id) => document.getElementById(id);

let currentSize = 12;
let gpu = null;
let gpuLabel = "CPU fallback (no WebGPU)";
try {
  gpu = await CrtGpu.create("f128");
  const desc = gpu.info.description || [gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" ");
  gpuLabel = desc ? `your GPU (${desc})` : "your GPU";
} catch (err) {
  $("error").textContent = `WebGPU is unavailable (${err.message}). Running the 34-digit math on the CPU instead — same answer, just slower.`;
  $("error").hidden = false;
}

function fmtFactor(x) {
  if (!Number.isFinite(x)) return "∞";
  if (x >= 1e9) return `${(x / 1e9).toFixed(1)} billion`;
  if (x >= 1e6) return `${(x / 1e6).toFixed(1)} million`;
  if (x >= 1e4) return Math.round(x).toLocaleString("en-US");
  if (x >= 100) return x.toFixed(0);
  if (x >= 10) return x.toFixed(1);
  return x.toFixed(2);
}

function drawCrystalBase(ctx, W, H, cx, cy, size, eps, strokeColor) {
  // Incoming sunlight beam from the left (face-on)
  const grad = ctx.createLinearGradient(0, cy, cx, cy);
  grad.addColorStop(0, "rgba(217,236,255,0.06)");
  grad.addColorStop(1, "rgba(217,236,255,0.62)");
  ctx.strokeStyle = grad;
  ctx.lineWidth = 14;
  ctx.beginPath();
  ctx.moveTo(0, cy);
  ctx.lineTo(cx - 10, cy);
  ctx.stroke();

  ctx.strokeStyle = "rgba(233,245,255,0.85)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, cy);
  ctx.lineTo(cx - 10, cy);
  ctx.stroke();

  // Subtle arrow head
  ctx.fillStyle = "rgba(233,245,255,0.9)";
  ctx.beginPath();
  ctx.moveTo(cx - 110, cy - 6);
  ctx.lineTo(cx - 95, cy);
  ctx.lineTo(cx - 110, cy + 6);
  ctx.fill();

  const { a, c } = spheroidContour(size, eps);
  const scale = Math.min(110 / a, 68 / Math.max(c, 1e-6)) * (0.76 + 0.24 * (size / 20));
  const rx = Math.max(5, c * scale);
  const ry = Math.max(14, a * scale);

  const ice = ctx.createRadialGradient(cx - rx * 0.22, cy - ry * 0.25, 2, cx, cy, ry);
  ice.addColorStop(0, "rgba(230,246,255,0.95)");
  ice.addColorStop(0.55, "rgba(155,205,220,0.65)");
  ice.addColorStop(1, "rgba(105,155,175,0.38)");
  ctx.fillStyle = ice;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawInputCrystal(canvas, size, eps) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  drawCrystalBase(ctx, W, H, W * 0.54, H * 0.5, size, eps, "rgba(217,236,255,0.85)");
}

// Draw scattered light rays using the TRUE FP128 angular pattern as the reference brightness scale.
// When FP64 explodes, rays blast past the panel border in coral red so the failure reads instantaneously.
function drawScatteredPanel(canvas, size, eps, intensity, refIntensity, broken, isGood) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W * 0.5, cy = H * 0.5;

  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < refIntensity.length; ++i) {
    const v = Math.log10(Math.max(refIntensity[i], 1e-12));
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = Math.max(hi - lo, 1);
  const maxLen = Math.min(W, H) * 0.44;

  // Soft outer glow when FP64 is completely exploded
  if (broken) {
    const boom = ctx.createRadialGradient(cx, cy, 8, cx, cy, maxLen * 1.18);
    boom.addColorStop(0, "rgba(240,138,108,0.52)");
    boom.addColorStop(0.55, "rgba(240,138,108,0.16)");
    boom.addColorStop(1, "rgba(240,138,108,0)");
    ctx.fillStyle = boom;
    ctx.fillRect(0, 0, W, H);
  }

  // Smooth filled scattering halo
  ctx.save();
  ctx.beginPath();
  for (let a = 0; a < intensity.length; ++a) {
    const lv = Math.log10(Math.max(intensity[a], 1e-30));
    const norm = Math.max(0, (lv - lo) / span);
    const len = 18 + Math.pow(Math.min(norm, 1.55), 1.15) * maxLen;
    const th = (Math.PI * a) / 180;
    const x = cx + Math.cos(th) * len, y = cy - Math.sin(th) * len;
    if (a === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  for (let a = intensity.length - 1; a >= 0; --a) {
    const lv = Math.log10(Math.max(intensity[a], 1e-30));
    const norm = Math.max(0, (lv - lo) / span);
    const len = 18 + Math.pow(Math.min(norm, 1.55), 1.15) * maxLen;
    const th = (Math.PI * a) / 180;
    ctx.lineTo(cx + Math.cos(th) * len, cy + Math.sin(th) * len);
  }
  ctx.closePath();
  ctx.fillStyle = broken ? "rgba(240,138,108,0.18)" : isGood ? "rgba(168,214,114,0.14)" : "rgba(233,196,106,0.15)";
  ctx.fill();
  ctx.restore();

  // Crisp rays every 3 degrees
  for (let a = 0; a < intensity.length; a += 3) {
    const lv = Math.log10(Math.max(intensity[a], 1e-30));
    const norm = Math.max(0, (lv - lo) / span);
    const clipped = Math.min(norm, 1.55);
    const len = 24 + Math.pow(clipped, 1.15) * maxLen;
    const alpha = Math.min(0.95, 0.14 + 0.68 * Math.min(norm, 1.2));
    ctx.strokeStyle = broken
      ? `rgba(240,138,108,${alpha.toFixed(3)})`
      : isGood
        ? `rgba(168,214,114,${alpha.toFixed(3)})`
        : `rgba(233,196,106,${alpha.toFixed(3)})`;
    ctx.lineWidth = broken ? 2.4 : 1.3 + 1.5 * Math.min(norm, 1);
    const th = (Math.PI * a) / 180;
    for (const sgn of [1, -1]) {
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(th) * len, cy + sgn * Math.sin(th) * len);
      ctx.stroke();
    }
  }

  // Draw the ice crystal on top
  const stroke = broken ? "#f08a6c" : isGood ? "#a8d672" : "#e9c46a";
  drawCrystalBase(ctx, W, H, cx, cy, size, eps, stroke);
}

function drawPolar(canvas, i64, i128) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W * 0.5, cy = H * 0.51, maxR = Math.min(W, H) * 0.40;
  let lo = Infinity, hi = -Infinity;
  for (let a = 0; a < i128.length; ++a) {
    const v = Math.log10(Math.max(i128[a], 1e-12));
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const minLog = Math.floor(lo), maxLog = Math.ceil(hi + 0.3), span = Math.max(maxLog - minLog, 2);
  const rad = (val) => Math.max(0, Math.min(1.08, (Math.log10(Math.max(val, 1e-30)) - minLog) / span)) * maxR;

  ctx.strokeStyle = "rgba(163,173,154,0.18)";
  ctx.fillStyle = "rgba(163,173,154,0.75)";
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (let d = minLog; d <= maxLog; d += Math.max(1, Math.ceil(span / 5))) {
    const r = ((d - minLog) / span) * maxR;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.fillText(`10^${d}`, cx + r + 3, cy + 12);
  }
  for (let deg = 0; deg < 360; deg += 30) {
    const th = (deg * Math.PI) / 180;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(th) * maxR, cy + Math.sin(th) * maxR); ctx.stroke();
  }
  const plot = (arr, color, width, dash) => {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
    for (let a = 0; a < arr.length; ++a) {
      const th = (a * Math.PI) / 180, r = rad(arr[a]);
      const x = cx + Math.cos(th) * r, y = cy - Math.sin(th) * r;
      if (a === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let a = arr.length - 1; a >= 0; --a) {
      const th = (a * Math.PI) / 180, r = rad(arr[a]);
      ctx.lineTo(cx + Math.cos(th) * r, cy + Math.sin(th) * r);
    }
    ctx.stroke(); ctx.restore();
  };
  plot(i128, "#a8d672", 2.4, []);
  plot(i64, "#f08a6c", 2.0, [6, 4]);
}

function describeLightBalance(r) {
  if (!Number.isFinite(r.csca) || !Number.isFinite(r.cext)) {
    return { cls: "bad", big: "Math failed", sub: "Division by zero / infinity", broken: true };
  }
  if (r.cext <= 0 || r.relErr > 0.5) {
    const ratio = r.cext > 0 ? r.csca / r.cext : r.relErr;
    return {
      cls: "bad",
      big: `${fmtFactor(Math.abs(ratio))}× more light out`,
      sub: r.cext <= 0 ? "Negative energy removed — completely broken" : "than went in — completely broken",
      broken: true,
    };
  }
  if (r.relErr > 0.01) {
    return {
      cls: "warn",
      big: `${((100 * r.csca) / r.cext).toFixed(1)}% of sunlight`,
      sub: "Starting to lose accuracy",
      broken: false,
    };
  }
  const pct = (100 * r.csca) / r.cext;
  const digits = Math.max(2, Math.min(6, Math.floor(-Math.log10(Math.max(r.relErr, 1e-12)))));
  return {
    cls: "good",
    big: `${pct.toFixed(Math.min(3, Math.max(1, digits - 2)))}%`,
    sub: r.relErr < 1e-12 ? "exact match — all sunlight accounted for" : "all sunlight accounted for",
    broken: false,
  };
}

async function update() {
  const eps = Number($("eps").value);
  const size = currentSize;
  const { nmax, ng } = chooseParams(size, eps);

  $("epsText").textContent = eps === 1 ? "1:1 (round ball)" : `${eps.toFixed(eps % 1 === 0 ? 0 : 2)} : 1`;
  $("shapeLabel").textContent = eps === 1 ? "Round ice ball" : `${eps.toFixed(eps % 1 === 0 ? 0 : 2)}:1 flat plate${size === 20 ? " (x=20)" : ""}`;
  $("speed").textContent = "Computing…";

  drawInputCrystal($("crystal"), size, eps);
  const r64 = solveTmatrix64(size, eps, nmax, ng);
  const r128 = await solveTmatrix128(size, eps, nmax, ng, gpu);

  const b64 = describeLightBalance(r64);
  const b128 = describeLightBalance(r128);

  $("view64").className = b64.broken ? "bad-border" : b64.cls === "good" ? "good-border" : "";
  $("val64").className = `cap-big ${b64.cls}`;
  $("val64").textContent = b64.big;
  $("sub64").textContent = b64.sub;

  $("view128").className = b128.broken ? "bad-border" : "good-border";
  $("val128").className = `cap-big ${b128.cls}`;
  $("val128").textContent = b128.big;
  $("sub128").textContent = b128.broken ? "Past FP128's 34-digit limit too" : b128.sub;

  drawScatteredPanel($("view64"), size, eps, r64.intensity, r128.intensity, b64.broken, b64.cls === "good");
  drawScatteredPanel($("view128"), size, eps, r128.intensity, r128.intensity, b128.broken, !b128.broken);
  drawPolar($("polar"), r64.intensity, r128.intensity);

  const timing = gpu
    ? `<strong>${r128.stats.gpuMs.toFixed(1)} ms</strong> on ${gpuLabel} (${r128.ms.toFixed(0)} ms including setup; FP64: ${r64.ms.toFixed(1)} ms).`
    : `Solved in <strong>${r128.ms.toFixed(0)} ms</strong> on ${gpuLabel} (FP64: ${r64.ms.toFixed(1)} ms).`;
  $("speed").innerHTML = `Quad-precision solve: ${timing}`;

  $("techText").innerHTML =
    `<strong>Model:</strong> oblate spheroid, refractive index <code>m = 1.311</code>, face-on (<code>m = 1</code>), size parameter <code>x = ${size}</code>, axis ratio <code>${eps.toFixed(2)}:1</code>.<br>` +
    `<strong>Discretization:</strong> order <code>N = ${nmax}</code>, <code>${ng}</code> Gauss-Legendre nodes, matrix <code>${2 * nmax}×${2 * nmax}</code>.<br>` +
    `<strong>FP64:</strong> <code>C_sca = ${Number.isFinite(r64.csca) ? r64.csca.toExponential(3) : "NaN"}</code>, <code>C_ext = ${Number.isFinite(r64.cext) ? r64.cext.toExponential(3) : "NaN"}</code>, conservation err <code>${r64.relErr.toExponential(1)}</code>, est. cond <code>${Number.isFinite(r64.condEst) ? r64.condEst.toExponential(1) : "∞"}</code>.<br>` +
    `<strong>FP128:</strong> <code>C_sca = ${r128.csca.toExponential(4)}</code>, <code>C_ext = ${r128.cext.toExponential(4)}</code>, conservation err <code>${r128.relErr.toExponential(1)}</code>, ${r128.stats.usedExactLu ? "exact FP128 LU" : `${r128.stats.refineSteps} refine steps`}.<br>` +
    `<span style="color:var(--good)">Green solid</span> = FP128 · <span style="color:var(--bad)">Red dashed</span> = FP64 (log<sub>10</sub> scale, clamped at border).`;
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

$("eps").addEventListener("input", () => {
  currentSize = 12;
  schedule();
});
$("issueBtn").addEventListener("click", () => {
  currentSize = 20;
  $("eps").value = "3.0";
  schedule();
});
$("resetBtn").addEventListener("click", () => {
  currentSize = 12;
  $("eps").value = "5.0";
  schedule();
});

schedule();
