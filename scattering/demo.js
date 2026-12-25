import { CrtGpu } from "../crtblas-webgpu.js";
import { onGpu } from "./gpu.js";
import { INDEX, SIZE, difference, double, integrals, largestOrder, onCpu, pattern, quad, settles, tries } from "./tmatrix.js";

const $ = (id) => document.getElementById(id);

let gpu = null, gpuLabel = "";
try {
  gpu = await CrtGpu.create("f128");
  gpuLabel = gpu.info.description || [gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" ");
} catch (err) {
  $("error").textContent = `WebGPU is unavailable (${err.message}), so this runs on your CPU. The answer is the same, it only takes longer.`;
  $("error").hidden = false;
}

function drawCrystalBase(ctx, cx, cy, eps, strokeColor) {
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

  const a = Math.cbrt(eps), c = a / eps; // the volume stays the same
  const scale = Math.min(110 / a, 68 / c), rx = c * scale, ry = a * scale;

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

function drawInputCrystal(canvas, eps) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  drawCrystalBase(ctx, W * 0.54, H * 0.5, eps, "rgba(217,236,255,0.85)");
}

// The scattered light in each direction. The FP128 result gives the scale, and for FP64 also a green outline to compare.
function drawScatteredPanel(canvas, eps, intensity, refIntensity, state) {
  const broken = state === "bad", isGood = state === "good";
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

  // Soft outer glow when FP64 is wrong
  if (broken) {
    const boom = ctx.createRadialGradient(cx, cy, 8, cx, cy, maxLen * 1.18);
    boom.addColorStop(0, "rgba(240,138,108,0.52)");
    boom.addColorStop(0.55, "rgba(240,138,108,0.16)");
    boom.addColorStop(1, "rgba(240,138,108,0)");
    ctx.fillStyle = boom;
    ctx.fillRect(0, 0, W, H);
  }

  const trace = (values) => {
    ctx.beginPath();
    for (let i = 0; i < 2 * values.length; ++i) {
      const a = Math.min(i, 2 * values.length - 1 - i), side = i < values.length ? -1 : 1;
      const norm = Math.max(0, (Math.log10(Math.max(values[a], 1e-30)) - lo) / span);
      const len = 18 + Math.pow(Math.min(norm, 1.55), 1.15) * maxLen, th = (Math.PI * a) / 180;
      ctx.lineTo(cx + Math.cos(th) * len, cy + side * Math.sin(th) * len);
    }
    ctx.closePath();
  };
  trace(intensity);
  ctx.fillStyle = broken ? "rgba(240,138,108,0.18)" : isGood ? "rgba(168,214,114,0.14)" : "rgba(233,196,106,0.15)";
  ctx.fill();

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
  drawCrystalBase(ctx, cx, cy, eps, stroke);
  if (intensity !== refIntensity && !isGood) {
    trace(refIntensity);
    ctx.strokeStyle = "#a8d672";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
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

const LOW = -100, HIGH = 300; // percent

// Every try of both, compared with the final answer. `at` is the number of waves under the mouse pointer.
function drawTries({ f64, f128, end, best }, at = null) {
  const canvas = $("tries"), ctx = canvas.getContext("2d"), W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);
  ctx.font = "13px system-ui, sans-serif";
  const left = 56, right = 16, top = 14, bottom = 42, first = f128[0].order, last = end.order;
  const X = (order) => left + ((order - first) / (last - first)) * (W - left - right);
  const Y = (percent) => top + ((HIGH - percent) / (HIGH - LOW)) * (H - top - bottom);
  const percent = (x) => (100 * x.extinction) / end.extinction;

  ctx.fillStyle = "rgba(240,138,108,0.10)";
  ctx.fillRect(left, Y(0), W - left - right, Y(LOW) - Y(0));
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (let p = LOW; p <= HIGH; p += 100) {
    ctx.strokeStyle = p === 100 ? "rgba(163,173,154,0.55)" : "rgba(163,173,154,0.18)";
    ctx.beginPath(); ctx.moveTo(left, Y(p)); ctx.lineTo(W - right, Y(p)); ctx.stroke();
    ctx.fillStyle = "#a3ad9a";
    ctx.fillText(`${p}%`.replace("-", "\u2212"), left - 8, Y(p) + 4);
  }
  ctx.textAlign = "center";
  for (let n = 10; n <= last; n += 10) ctx.fillText(n, X(n), H - bottom + 18);
  ctx.fillText("Number of waves", (left + W - right) / 2, H - 6);
  ctx.textAlign = "left";
  ctx.fillText("Below 0%, the crystal creates light", left + 10, Y(LOW) - 10);

  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, W - left - right, H - top - bottom); ctx.clip();
  for (const [list, color, width] of [[f128, "rgba(168,214,114,0.6)", 7], [f64, "#f08a6c", 2]]) {
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (const x of list) ctx.lineTo(X(x.order), Y(Math.min(Math.max(percent(x), -1e5), 1e5)));
    ctx.stroke();
  }
  for (const x of f64) { ctx.beginPath(); ctx.arc(X(x.order), Y(percent(x)), 3, 0, 2 * Math.PI); ctx.fill(); }
  ctx.strokeStyle = "#e9ede4";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(X(best.order), Y(percent(best)), 7, 0, 2 * Math.PI); ctx.stroke();
  if (at !== null) { ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(at), top); ctx.lineTo(X(at), H - bottom); ctx.stroke(); }
  ctx.restore();

  const text = (x) => `${Number(percent(x).toPrecision(4)).toLocaleString("en-US")}%`;
  $("tryText").textContent = at === null
    ? `The circle marks the best FP64 try, with ${best.order} waves. Point at the chart to read each try.`
    : `${at} waves: FP64 ${text(f64[at - first])}, FP128 ${text(f128[at - first])}`;
  canvas.setAttribute("aria-label", `Tries with ${first} to ${last} waves. FP128 ends at 100%. The best FP64 try is at ${text(best)}, and its last one at ${text(f64.at(-1))}.`);
  canvas.onpointermove = (e) => {
    const n = Math.round(first + ((e.offsetX - left) / (W - left - right)) * (last - first));
    drawTries(shown, Math.min(Math.max(n, first), last));
  };
  canvas.onpointerleave = () => drawTries(shown);
}

// How far off an answer is, and how much of the light comes out again
const percent = (x) => `${(100 * x).toFixed(x < 0.01 ? 2 : x < 0.1 ? 1 : 0)}%`;
const lightOut = ({ scattering, extinction }) => {
  const out = scattering / extinction;
  return Math.abs(out - 1) < 5e-6 ? "100.000% of the light comes out, as it must" : `${(100 * out).toFixed(1)}% of the light comes out`;
};

const results = new Map(); // by flatness
let shown = null;

async function calculate(eps) {
  const last = largestOrder(eps), t0 = performance.now();
  const f64 = tries(await integrals(double, eps, onCpu(double)), last), t1 = performance.now();
  let gpuTime = 0;
  const multiply = gpu && (async (jobs) => {
    const start = performance.now(), products = await onGpu(gpu)(jobs);
    gpuTime = performance.now() - start;
    return products;
  });
  const f128 = tries(await integrals(quad, eps, multiply || onCpu(quad)), last), t2 = performance.now(), end = f128.at(-1);
  // FP64 may show the best of all its tries, although only FP128 can tell which one that is
  const best = f64.reduce((a, b) => (difference(b, end) < difference(a, end) ? b : a));
  return { eps, f64, f128, end, best, time64: t1 - t0, time128: t2 - t1, gpuTime };
}

async function update() {
  const eps = Number($("eps").value), name = `${eps} : 1`;
  $("epsText").textContent = eps === 1 ? "1 : 1 (round ball)" : name;
  $("shapeLabel").textContent = eps === 1 ? "Round ice ball" : `${eps}:1 flat plate`;
  drawInputCrystal($("crystal"), eps);
  if (!results.has(eps)) {
    $("speed").textContent = "Computing…";
    await new Promise((done) => setTimeout(done)); // show this before the calculation starts
    results.set(eps, await calculate(eps));
  }
  const { f64, f128, end, best, time64, time128, gpuTime } = (shown = results.get(eps));

  const off = difference(best, end), stops = settles(f64), good = stops && off < 0.002, state = good ? "good" : off < 0.01 ? "warn" : "bad";
  $("view64").className = good ? "good-border" : state === "bad" ? "bad-border" : "";
  $("val64").className = `cap-big ${state}`;
  $("val64").textContent = good ? "Settled" : `${percent(off)} off`;
  $("sub64").textContent = good ? lightOut(best) : `Best of ${f64.length} tries${stops ? "" : ", and it never settles"}. ${lightOut(best)}.`;
  const good128 = settles(f128, 1e-4);
  $("view128").className = good128 ? "good-border" : "bad-border";
  $("val128").className = `cap-big ${good128 ? "good" : "bad"}`;
  $("val128").textContent = good128 ? "Settled" : "Not settled";
  $("sub128").textContent = lightOut(end);

  const right = pattern(end), tried = pattern(best);
  drawScatteredPanel($("view64"), eps, tried, right, state);
  drawScatteredPanel($("view128"), eps, right, right, good128 ? "good" : "bad");
  drawPolar($("polar"), tried, right);
  drawTries(shown);

  const speed = $("speed");
  speed.innerHTML = `All ${f128.length} tries took <strong>${(time128 / 1000).toFixed(2)} s</strong> in FP128 and ${(time64 / 1000).toFixed(2)} s in FP64.`;
  if (gpu) speed.append(` ${gpuTime.toFixed(0)} ms of that went to the matrix products on your GPU${gpuLabel && ` (${gpuLabel})`}.`);

  const c = SIZE / Math.cbrt(eps * eps), micrometers = (x) => ((2 * x * 0.5) / (2 * Math.PI)).toFixed(1);
  const numbers = (x) => `<code>N = ${x.order}</code>, <code>C_ext = ${x.extinction.toPrecision(7)}</code>, <code>C_sca = ${x.scattering.toPrecision(7)}</code>`;
  $("techText").innerHTML =
    `<strong>Crystal:</strong> oblate spheroid, axis ratio <code>${eps}:1</code>, size parameter <code>x = ${SIZE}</code> (sphere with the same volume), refractive index <code>${INDEX}</code>, light along the axis. In green light (0.5 µm), it is ${micrometers(eps * c)} µm wide and ${micrometers(c)} µm thick.<br>` +
    `<strong>Method:</strong> T-matrix (EBCM) with the <a href="https://doi.org/10.1364/OL.36.003482">integrals of Somerville, Auguié and Le Ru</a>, which lose fewer digits than the usual ones. Orders ${f128[0].order} to ${end.order}, ${end.order + 14} points on half of the surface. Both sides solve the linear system in FP64, because only the integrals need more digits.<br>` +
    `<strong>Settled</strong> means that one more order changes both cross sections by less than 0.1%.<br>` +
    `<strong>FP64, best try:</strong> ${numbers(best)}.<br>` +
    `<strong>FP128:</strong> ${numbers(end)}, last change <code>${difference(end, f128.at(-2)).toExponential(0)}</code>.<br>` +
    `<span style="color:var(--good)">Green solid</span> = FP128 · <span style="color:var(--bad)">Red dashed</span> = FP64 (log<sub>10</sub> scale).`;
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
window.addEventListener("resize", () => shown && drawTries(shown));
schedule();
