const MAX_BYTES = 10 * 1024 * 1024;
const MAX_PIXELS = 8_000_000; // matches bridge.py
const TIME_LIMIT = 30_000; // milliseconds allowed for one translation
const TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];

// Refuse to run inside another site's frame, where clicks could be hijacked.
if (window.top !== window.self) {
  document.body.textContent = "Open the translator directly, not inside another page.";
  throw new Error("framed");
}

const $ = (id) => document.getElementById(id);
let worker;
let timer;

let picture = null; // { bytes, bitmap }
let symbols = [];
let latest = 0; // id of the newest request; older answers are ignored
let selection = 0; // counts chosen files, so a slow older one cannot win
let ready = false;

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function startWorker() {
  ready = false;
  $("status").hidden = false;
  worker = new Worker("worker.js", { type: "module" });
  worker.onerror = () => {
    clearTimeout(timer);
    $("status").hidden = true;
    showError("The translator could not start. Reload the page, or try a newer browser.");
  };
  worker.onmessage = receive;
}

// Stop a translation that runs too long, and start a fresh translator.
function startTimer() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    worker.terminate();
    latest += 1;
    showResult({ error: "That picture took too long to read. Crop it to the text and try again." });
    startWorker();
  }, TIME_LIMIT);
}

function receive({ data }) {
  if (data.type === "progress") {
    $("status-label").textContent = data.label;
    $("status-fill").style.width = `${data.value * 100}%`;
  } else if (data.type === "ready") {
    ready = true;
    $("status").hidden = true;
    document.body.dataset.ready = "true";
    drawAlphabet(data.keyBoxes);
    if (document.body.dataset.busy === "true") startTimer();
  } else if (data.type === "fatal") {
    $("status").hidden = true;
    $("result").hidden = true;
    showError(`The translator could not start (${data.message}). Check your connection and reload.`);
  } else if (data.type === "result" && data.id === latest) {
    clearTimeout(timer);
    showResult(data);
  }
}

function translate() {
  if (!picture) return;
  latest += 1;
  $("result").classList.add("busy");
  document.body.dataset.busy = "true";
  worker.postMessage({ id: latest, bytes: picture.bytes, space: Number($("space").value) });
  if (ready) startTimer(); // otherwise it starts once loading has finished
}

function showResult({ text, symbols: found, error }) {
  $("result").classList.remove("busy");
  document.body.dataset.busy = "false";
  if (error) {
    $("result").hidden = true;
    showError(error);
    return;
  }
  showError("");
  symbols = found;
  $("result").hidden = false;
  $("text").textContent = text || "No symbols found.";
  $("copy").hidden = !text;
  const unknown = symbols.filter((symbol) => symbol[4] === "?").length;
  $("note").hidden = !unknown;
  $("note").textContent = `? marks ${unknown} symbol${unknown === 1 ? "" : "s"} that did not match the alphabet.`;
  drawPreview();
}

function drawPreview() {
  if (!picture) return;
  const { bitmap } = picture;
  // Enlarge small screenshots by a whole number so pixels stay sharp.
  const scale = Math.max(1, Math.min(4, Math.floor(1200 / bitmap.width)));
  const labels = $("show-boxes").checked;
  const size = Math.max(11, Math.round(7 * scale));
  const margin = labels ? size + 4 : 0;
  const canvas = $("preview");
  canvas.width = bitmap.width * scale;
  canvas.height = bitmap.height * scale + margin;
  // On narrow screens, scroll sideways rather than shrink the labels away.
  canvas.style.minWidth = `${Math.min(canvas.width, Math.round(bitmap.width * 1.3))}px`;
  const context = canvas.getContext("2d");
  context.imageSmoothingEnabled = false;
  context.filter = $("brighten").checked ? "brightness(4) contrast(1.4)" : "none";
  context.drawImage(bitmap, 0, margin, canvas.width, bitmap.height * scale);
  context.filter = "none";
  if (!labels) return;
  context.font = `700 ${size}px ui-monospace, monospace`;
  context.textAlign = "center";
  context.lineWidth = Math.max(1, scale / 2);
  for (const [x, y, w, h, letter] of symbols) {
    const left = x * scale;
    const top = y * scale + margin;
    context.strokeStyle = "#f4f48f99";
    context.strokeRect(left, top, w * scale, h * scale);
    context.lineWidth = 3;
    context.strokeStyle = "#000";
    context.strokeText(letter, left + (w * scale) / 2, top - 3);
    context.fillStyle = letter === "?" ? "#ff8d85" : "#f4f48f";
    context.fillText(letter, left + (w * scale) / 2, top - 3);
    context.lineWidth = Math.max(1, scale / 2);
  }
}

async function drawAlphabet(boxes) {
  const image = await createImageBitmap(await (await fetch("characters.png")).blob());
  $("alphabet").replaceChildren(...boxes.map(([x, y, w, h], index) => {
    const canvas = document.createElement("canvas");
    const side = Math.max(w, h) + 12;
    canvas.width = canvas.height = side;
    const context = canvas.getContext("2d");
    // Use the key's own background color around the symbol.
    context.drawImage(image, 2, 2, 1, 1, 0, 0, side, side);
    context.drawImage(image, x, y, w, h, Math.floor((side - w) / 2), Math.floor((side - h) / 2), w, h);
    const item = document.createElement("li");
    item.append(canvas, String.fromCharCode(65 + index));
    return item;
  }));
}

// Show why a file was turned down, and forget any earlier picture.
function reject(message) {
  clearTimeout(timer);
  picture = null;
  latest += 1;
  document.body.dataset.busy = "false";
  $("result").hidden = true;
  showError(message);
}

async function open(file) {
  if (!file) return;
  const mine = ++selection;
  if (file.size > MAX_BYTES) return reject("That file is over 10 MB. Crop it to the text and try again.");
  if (!TYPES.includes(file.type)) return reject("Choose a PNG, JPEG, WebP or BMP picture.");
  let next;
  try {
    next = { bytes: await file.arrayBuffer(), bitmap: await createImageBitmap(file) };
  } catch {
    if (mine === selection) reject("That file could not be read as a picture. Try a PNG.");
    return;
  }
  if (mine !== selection) return;
  if (next.bitmap.width * next.bitmap.height > MAX_PIXELS) {
    return reject("That picture is too large. Crop it to the text and try again.");
  }
  picture = next;
  symbols = [];
  showError("");
  $("result").hidden = false;
  $("text").textContent = ready ? "Reading…" : "Waiting for the translator to load…";
  $("note").hidden = true;
  $("copy").hidden = true;
  drawPreview();
  translate();
}

const drop = $("drop");
$("file").addEventListener("change", (event) => {
  open(event.target.files[0]);
  event.target.value = ""; // allow choosing the same file again
});
drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    $("file").click();
  }
});
// Accept drops anywhere, so a near miss does not navigate away from the page.
addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) drop.classList.remove("over");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  open(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => {
  const item = [...event.clipboardData.items].find((entry) => entry.type.startsWith("image/"));
  if (item) open(item.getAsFile());
});

$("show-boxes").addEventListener("change", drawPreview);
$("brighten").addEventListener("change", drawPreview);
$("space").addEventListener("input", () => {
  $("space-value").textContent = Number($("space").value).toFixed(2);
});
$("space").addEventListener("change", translate);
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("text").textContent);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Select and copy";
  }
  setTimeout(() => { $("copy").textContent = "Copy"; }, 1500);
});

startWorker();
