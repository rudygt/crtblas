import { CrtGpu } from "./crtblas-webgpu.js";

const $ = (id) => document.getElementById(id);
const W = 512, H = 384, COLORS = 3, PIXELS = W * H * COLORS;

function fail(message) {
  $("error").textContent = message;
  $("error").hidden = false;
  $("speed").textContent = "";
}

const wasm = (await WebAssembly.instantiate(await (await fetch("quad.wasm")).arrayBuffer())).instance.exports;
const bytes = (at, size) => new Uint8Array(wasm.memory.buffer, at, size);

// The cosine transforms of the columns (H) and rows (W) of the picture
const sides = [H, W].map((n) => {
  const c = wasm.alloc(n * n * 16);
  wasm.make_dct(n, c);
  return { n, c, temp: wasm.alloc(n * n * 16) };
});
const pixelBytes = wasm.alloc(PIXELS), pixelQuads = wasm.alloc(PIXELS * 16), pixelDoubles = wasm.alloc(PIXELS * 8);

// CPU time per multiplication and addition in FP128, on one core
function timeCpu() {
  const { n, c, temp } = sides[1];
  let rows = 0;
  const start = performance.now();
  while (performance.now() - start < 60) wasm.row_product(c + (rows++ % n) * n * 16, c, n, n, temp);
  return (performance.now() - start) / (rows * n * n);
}

let gpu, buffers, cpuTime;

const upload = (buffer, at, count) => gpu.write(buffer, bytes(at, count * 16));

// Steps of the calculation. Every picture has 3 H rows of W numbers for products from the right, which are the
// same numbers as H rows of 3 W for products from the left.
const fromLeft = (m, transposed, x, out, bits) => gpu.matmul(
  { buffer: m, row: transposed ? 1 : H, col: transposed ? H : 1 }, { buffer: x, row: 3 * W, col: 1 }, H, 3 * W, H, out, bits);
const fromRight = (x, m, transposed, out, bits) => gpu.matmul(
  { buffer: x, row: W, col: 1 }, { buffer: m, row: transposed ? 1 : W, col: transposed ? W : 1 }, 3 * H, W, W, out, bits);

function setPhoto(source) {
  const context = $("photo").getContext("2d", { willReadFrequently: true });
  const width = source.naturalWidth ?? source.width, height = source.naturalHeight ?? source.height;
  const scale = Math.max(W / width, H / height);
  context.imageSmoothingQuality = "high";
  context.drawImage(source, (W - width * scale) / 2, (H - height * scale) / 2, width * scale, height * scale);
  const { data } = context.getImageData(0, 0, W, H);
  const original = bytes(pixelBytes, PIXELS); // rows of the picture, each as a red, a green and a blue row
  for (let y = 0; y < H; ++y)
    for (let c = 0; c < COLORS; ++c)
      for (let x = 0; x < W; ++x) original[(y * COLORS + c) * W + x] = data[(y * W + x) * 4 + c];
  wasm.from_bytes(pixelBytes, PIXELS, pixelQuads);
  upload(buffers.photo, pixelQuads, PIXELS);
  fromLeft(buffers.dct[0], false, buffers.photo, buffers.temp);
  fromRight(buffers.temp, buffers.dct[1], true, buffers.frequencies);
}

// The matrices of one side, rounded to `bits`: the transform, and the transform with the fog undone
function uploadUndo(side, strength, bits, target) {
  const { n, c, temp } = sides[side];
  wasm.scale_rows(n, c, strength, 1, temp);
  wasm.round_bits(temp, n * n, bits, temp);
  upload(target.undo[side], temp, n * n);
  wasm.round_bits(c, n * n, bits, temp);
  upload(target.dct[side], temp, n * n);
}

function undo(m, fogged, out, bits) {
  fromLeft(m.undo[0], false, fogged, buffers.temp, bits);
  fromRight(buffers.temp, m.undo[1], true, buffers.temp2, bits);
  fromLeft(m.dct[0], true, buffers.temp2, buffers.temp, bits);
  fromRight(buffers.temp, m.dct[1], false, out, bits);
}

// Draws a result and returns its largest error, as a fraction of white
async function show(buffer, canvas) {
  const result = await gpu.read(buffer, PIXELS);
  bytes(pixelQuads, PIXELS * 16).set(result);
  wasm.to_doubles(pixelQuads, PIXELS, pixelDoubles);
  const values = new Float64Array(wasm.memory.buffer, pixelDoubles, PIXELS);
  const image = new ImageData(W, H);
  for (let y = 0; y < H; ++y)
    for (let c = 0; c < COLORS; ++c)
      for (let x = 0; x < W; ++x) image.data[(y * W + x) * 4 + c] = values[(y * COLORS + c) * W + x];
  for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255;
  canvas.getContext("2d").putImageData(image, 0, 0);
  return wasm.max_error(pixelQuads, pixelBytes, PIXELS) / 255;
}

const superscript = (n) => String(n).replace(/./g, (d) => d === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const power = (x) => `10${superscript(Math.round(Math.log10(x)))}`;

function showError(element, error) {
  const good = error < 0.02;
  element.className = good ? "good" : "bad";
  element.textContent = error >= 1 ? `off by up to ${error < 100 ? error.toFixed(0) + "×" : power(error) + " ×"} white`
    : error >= 0.001 ? `off by up to ${(100 * error).toFixed(1)}%` : `correct to ${Math.floor(-Math.log10(error))} digits`;
}

function describe(bits) {
  const digits = Math.round(bits * Math.log10(2));
  const name = { 24: " (FP32)", 53: " (FP64)", 113: " (FP128)" }[bits] ?? "";
  $("bitsText").textContent = `${digits} digits${name}`;
  $("lowName").textContent = `Undone with ${digits} digits${name}`;
}

async function update() {
  const strength = +$("fog").value, bits = +$("bits").value;
  const factor = Math.exp(strength * (Math.sqrt((H - 1) / H) + Math.sqrt((W - 1) / W)));
  $("fogText").textContent = `detail up to ${power(factor)} × weaker`;
  $("factor").textContent = power(factor);
  describe(bits);

  for (const side of [0, 1]) {
    const { n, c, temp } = sides[side];
    wasm.scale_rows(n, c, strength, 0, temp);
    upload(buffers.fog[side], temp, n * n);
    uploadUndo(side, strength, 113, buffers.high);
    uploadUndo(side, strength, bits, buffers.low);
  }
  fromLeft(buffers.fog[0], true, buffers.frequencies, buffers.temp3);
  fromRight(buffers.temp3, buffers.fog[1], false, buffers.fogged);
  fromRight(buffers.temp3, buffers.fog[1], false, buffers.foggedLow, bits);
  await show(buffers.fogged, $("fogged"));

  undo(buffers.low, buffers.foggedLow, buffers.result, bits);
  showError($("lowError"), await show(buffers.result, $("low")));

  await gpu.device.queue.onSubmittedWorkDone();
  const start = performance.now();
  undo(buffers.high, buffers.fogged, buffers.result, 113);
  await gpu.device.queue.onSubmittedWorkDone();
  const time = performance.now() - start;
  showError($("highError"), await show(buffers.result, $("high")));

  const steps = 2 * (H * 3 * W * H + 3 * H * W * W);
  const cpu = steps * cpuTime / 1000;
  $("speed").innerHTML = `Your GPU undid the fog in quad precision in <strong>${time < 10 ? time.toFixed(1) : time.toFixed(0)} ms</strong>, with ${(steps / 1e9).toFixed(1)} billion multiplications. One core of your CPU would need about <strong>${cpu < 10 ? cpu.toFixed(1) : cpu.toFixed(0)} seconds</strong> in this browser (estimated from a small part). <span class="dim"></span>`;
  $("speed").lastElementChild.textContent = [gpu.info.description || [gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" ")].filter(Boolean).map((x) => `GPU: ${x}.`).join("");
  document.documentElement.dataset.ready = "1";
}

// Run one update at a time, and always finish with the latest settings.
let running = false, wanted = false;
async function schedule() {
  wanted = true;
  if (running) return;
  running = true;
  try {
    while (wanted) {
      wanted = false;
      await update();
      await new Promise(requestAnimationFrame);
    }
  } catch (e) {
    fail(`Something went wrong on your GPU: ${e.message}`);
  }
  running = false;
}

async function usePhoto(file) {
  if (!file?.type.startsWith("image/")) return;
  try {
    setPhoto(await createImageBitmap(file));
    schedule();
  } catch {
    fail("This file could not be opened as a picture.");
  }
}

async function main() {
  const picture = new Image();
  picture.src = "raccoon.jpg";
  await picture.decode();
  try {
    gpu = await CrtGpu.create("f128");
    if (!gpu.fits(3 * H, W, W) || !gpu.fits(H, 3 * W, H)) throw new Error("The GPU has too little memory per buffer");
  } catch (e) {
    $("photo").getContext("2d").drawImage(picture, 0, 0, W, H);
    return fail(`This demo needs WebGPU, which your browser or GPU does not offer (${e.message}). Current versions of Chrome, Edge and Safari have it.`);
  }
  gpu.device.lost.then((info) => fail(`The connection to your GPU was lost: ${info.message}. Reload the page to try again.`));
  gpu.device.addEventListener("uncapturederror", (e) => fail(`Your GPU reported an error: ${e.error.message}`));
  const both = () => [gpu.buffer(H * H), gpu.buffer(W * W)];
  const pictureBuffers = Object.fromEntries(["photo", "frequencies", "fogged", "foggedLow", "result", "temp", "temp2", "temp3"]
    .map((name) => [name, gpu.buffer(PIXELS)]));
  buffers = { ...pictureBuffers, dct: both(), fog: both(), high: { dct: both(), undo: both() }, low: { dct: both(), undo: both() } };
  sides.forEach(({ n, c }, i) => upload(buffers.dct[i], c, n * n));
  cpuTime = timeCpu();
  setPhoto(picture);

  for (const id of ["fog", "bits"]) $(id).addEventListener("input", schedule);
  $("pick").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (e) => usePhoto(e.target.files[0]));
  addEventListener("dragover", (e) => e.preventDefault());
  addEventListener("drop", (e) => { e.preventDefault(); usePhoto(e.dataTransfer.files[0]); });
  schedule();
}
main();
