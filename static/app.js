"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const stage = $("stage");

const MAX_SIDE = { camera: 640, image: 1280 };
const MIN_INTERVAL = Number(document.body.dataset.interval);
const PRESETS = {
  left: [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
  right: [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
};

let stream = null;      // active camera
let still = null;       // canvas holding the current image, if not using the camera
let shown = null;       // { frame, result } currently on screen
let zone = null;        // finished zone as [[x, y], ...], each 0-1
let corners = [];       // zone being drawn
let drawing = false;
let wasOccupied = false;
let runId = 0;          // changes when the source changes, so late replies are ignored
let stillTimer = 0;

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/* ---------- Talking to the server ---------- */

function toCanvas(source, width, height, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const copy = document.createElement("canvas");
  copy.width = Math.max(1, Math.round(width * scale));
  copy.height = Math.max(1, Math.round(height * scale));
  copy.getContext("2d").drawImage(source, 0, 0, copy.width, copy.height);
  return copy;
}

async function detect(frame) {
  const blob = await new Promise((done) => frame.toBlob(done, "image/jpeg", 0.85));
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  form.append("conf", $("conf").value);
  form.append("model", $("model").value);
  form.append("hide_faces", $("hideFaces").checked);
  form.append("emotion", Boolean($("emotion") && $("emotion").checked));
  if (zone) form.append("zone", JSON.stringify(zone));

  const res = await fetch("/api/detect", { method: "POST", body: form });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = new Error(body.error || `The server returned an error (${res.status}).`);
    error.status = res.status;
    throw error;
  }
  return body;
}

/* ---------- Drawing ---------- */

const pixels = ([x1, y1, x2, y2]) =>
  [x1 * canvas.width, y1 * canvas.height, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height];

function hide(box) {
  // Shrink the area to a few pixels and stretch it back, which discards detail.
  const [x, y, w, h] = pixels(box);
  if (w < 1 || h < 1) return;
  const small = document.createElement("canvas");
  small.width = small.height = 6;
  const s = small.getContext("2d");
  s.imageSmoothingQuality = "high";
  s.drawImage(shown.frame, x, y, w, h, 0, 0, 6, 6);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, 6, 6, x, y, w, h);
  ctx.imageSmoothingEnabled = true;
}

function drawBox(box, text, color) {
  const [x, y, w, h] = pixels(box);
  const size = Math.max(12, Math.round(canvas.width / 50));
  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.strokeStyle = color;
  ctx.strokeRect(x, y, w, h);
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const width = ctx.measureText(text).width + 8;
  const top = Math.max(0, y - size - 6);
  ctx.fillStyle = color;
  ctx.fillRect(x, top, width, size + 6);
  ctx.fillStyle = "#10201b";
  ctx.fillText(text, x + 4, top + size);
}

function drawZone(points, closed, occupied) {
  if (!points.length) return;
  const color = occupied ? "#ff6b60" : "#ffc247";
  ctx.beginPath();
  points.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x * canvas.width, y * canvas.height));
  if (closed) {
    ctx.closePath();
    ctx.fillStyle = color + "33";
    ctx.fill();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.stroke();
  ctx.fillStyle = color;
  if (!closed) {
    for (const [x, y] of points) {
      ctx.beginPath();
      ctx.arc(x * canvas.width, y * canvas.height, canvas.width / 120, 0, 7);
      ctx.fill();
    }
  }
}

function render() {
  if (!shown) return;
  const { frame, result } = shown;
  canvas.width = frame.width;
  canvas.height = frame.height;
  ctx.drawImage(frame, 0, 0);
  result.hide.forEach(hide);
  if (zone) drawZone(zone, true, result.people_in_zone > 0);
  for (const o of result.objects) {
    drawBox(o.box, `${o.label} ${Math.round(o.confidence * 100)}%`, o.in_zone ? "#ff8a80" : "#7be0c6");
  }
  for (const f of result.faces || []) {
    drawBox(f.box, `${f.emotion} ${Math.round(f.score * 100)}%`, "#a9c8ff");
  }
  if (drawing) drawZone(corners, false, false);
}

function show(frame, result) {
  shown = { frame, result };
  $("empty").hidden = true;
  $("save").disabled = false;
  $("people").textContent = result.people;
  $("inZone").textContent = result.people_in_zone;
  $("objects").textContent = result.objects.length;
  $("time").textContent = `${result.ms} ms`;
  render();

  const occupied = result.people_in_zone > 0;
  stage.classList.toggle("alert", occupied);
  if (occupied && !wasOccupied) addAlert(result.people_in_zone);
  wasOccupied = occupied;
}

function addAlert(count) {
  const item = document.createElement("li");
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString();
  item.append(time, ` ${count === 1 ? "1 person" : `${count} people`} in the zone`);
  $("alerts").prepend(item);
  while ($("alerts").children.length > 50) $("alerts").lastChild.remove();
  $("noAlerts").hidden = true;
}

/* ---------- Sources ---------- */

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("cameraBtn").textContent = "Start camera";
}

function newSource() {
  stopCamera();
  still = null;
  wasOccupied = false;
  return ++runId;
}

async function startCamera() {
  const id = newSource();
  if (!navigator.mediaDevices) {
    setStatus("Your browser only allows the camera on a secure (https) address.", true);
    return;
  }
  setStatus("Waiting for camera permission…");
  let opened;
  try {
    opened = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 } }, audio: false });
  } catch (e) {
    const reasons = {
      NotAllowedError: "Camera access was blocked. Allow it in your browser's address bar and try again.",
      NotFoundError: "No camera was found.",
      NotReadableError: "The camera is in use by another app. Close it and try again.",
    };
    setStatus(reasons[e.name] || `The camera could not be started (${e.name}).`, true);
    return;
  }
  if (id !== runId) {
    opened.getTracks().forEach((t) => t.stop());
    return;
  }
  stream = opened;
  $("cameraBtn").textContent = "Stop camera";
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  setStatus("Starting detection…");

  // One request at a time: the picture on screen is always the one that was
  // analysed, so a face is never shown before it has been hidden.
  while (id === runId) {
    const started = performance.now();
    if (!document.hidden && !drawing) {
      const frame = toCanvas(video, video.videoWidth, video.videoHeight, MAX_SIDE.camera);
      try {
        const result = await detect(frame);
        if (id !== runId) return;
        show(frame, result);
        setStatus("Watching the camera.");
      } catch (e) {
        if (id !== runId) return;
        setStatus(e.message, true);
        if (e.status && e.status < 500 && e.status !== 429) { newSource(); return; }
        await sleep(3000);
      }
    }
    await sleep(Math.max(50, MIN_INTERVAL - (performance.now() - started)));
  }
}

async function analyseStill() {
  if (!still) return;
  const id = ++runId;
  const frame = still;
  setStatus("Detecting…");
  try {
    const result = await detect(frame);
    if (id !== runId) return;
    show(frame, result);
    setStatus("");
  } catch (e) {
    if (id === runId) setStatus(e.message, true);
  }
}

async function openImage(blob) {
  const id = newSource();
  try {
    const image = await createImageBitmap(blob);
    if (id !== runId) return;
    still = toCanvas(image, image.width, image.height, MAX_SIDE.image);
  } catch {
    setStatus("That file could not be read as an image. Try a JPG or PNG.", true);
    return;
  }
  await analyseStill();
}

/* ---------- Controls ---------- */

function settingsChanged() {
  clearTimeout(stillTimer);
  if (still) stillTimer = setTimeout(analyseStill, 250);
}

function setDrawing(on) {
  drawing = on;
  corners = [];
  $("finishZone").disabled = true;
  stage.classList.toggle("drawing", on);
  if (on && !shown) setStatus("Open a picture or start the camera first, then click the corners.");
  render();
}

$("cameraBtn").addEventListener("click", () => {
  if (stream) {
    newSource();
    setStatus("Camera stopped.");
  } else {
    startCamera();
  }
});
$("fileBtn").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
  if ($("file").files[0]) openImage($("file").files[0]);
  $("file").value = "";
});
$("sampleBtn").addEventListener("click", async () => {
  try {
    const res = await fetch("/static/sample.webp");
    if (!res.ok) throw new Error();
    await openImage(await res.blob());
  } catch {
    setStatus("The sample could not be loaded.", true);
  }
});

stage.addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("dropping"); });
stage.addEventListener("dragleave", () => stage.classList.remove("dropping"));
stage.addEventListener("drop", (e) => {
  e.preventDefault();
  stage.classList.remove("dropping");
  if (e.dataTransfer.files[0]) openImage(e.dataTransfer.files[0]);
});

$("zone").addEventListener("change", () => {
  const choice = $("zone").value;
  zone = PRESETS[choice] || null;
  wasOccupied = false;
  $("drawHelp").hidden = choice !== "custom";
  setDrawing(choice === "custom");
  if (choice !== "custom") settingsChanged();
});
canvas.addEventListener("click", (e) => {
  if (!drawing || !shown || corners.length >= 20) return;
  const r = canvas.getBoundingClientRect();
  const clamp = (v) => Math.min(1, Math.max(0, v));
  corners.push([clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)]);
  $("finishZone").disabled = corners.length < 3;
  render();
});
$("finishZone").addEventListener("click", () => {
  zone = corners;
  setDrawing(false);
  settingsChanged();
});
$("clearZone").addEventListener("click", () => {
  zone = null;
  wasOccupied = false;
  setDrawing(true);
});

$("conf").addEventListener("input", () => {
  $("confOut").textContent = `${Math.round($("conf").value * 100)}%`;
  settingsChanged();
});
for (const id of ["hideFaces", "emotion", "model"]) {
  if ($(id)) $(id).addEventListener("change", settingsChanged);
}

$("save").addEventListener("click", () => {
  canvas.toBlob((blob) => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "detection.jpg";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, "image/jpeg", 0.92);
});
