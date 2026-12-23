// Detection inside the visitor's browser. Replaces static/detector.js in the
// GitHub Pages build and offers the same two functions. No picture is uploaded.
import { FaceDetector } from "./vision_bundle.mjs";
import { buildResult, decode, letterbox, toTensor } from "./postprocess.js";

const INPUT_SIZE = { live: 480, still: 640 }; // smaller is faster but misses more
const PADDING = "rgb(114, 114, 114)"; // the grey YOLO was trained with

const url = (name) => new URL(name, import.meta.url).href;
const input = document.createElement("canvas");
const inputContext = input.getContext("2d", { willReadFrequently: true });

let engine = null; // promise of { labels, faces, run }
let report = () => {};

async function download(files) {
  const total = Object.values(files).reduce((a, b) => a + b, 0);
  let done = 0;
  const stop = new AbortController();
  const get = async (name) => {
    const res = await fetch(url(name), { signal: stop.signal });
    if (!res.ok) throw new Error(`${name}: ${res.status}`);
    const chunks = [];
    const reader = res.body.getReader();
    for (;;) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      chunks.push(value);
      done += value.length;
      report(`Downloading models, first visit only: ${Math.min(99, Math.floor((100 * done) / total))}% of ${Math.round(total / 1e6)} MB`);
    }
    return [name, await new Blob(chunks).arrayBuffer()];
  };
  try {
    return Object.fromEntries(await Promise.all(Object.keys(files).map(get)));
  } catch (e) {
    stop.abort(); // otherwise the other downloads would keep reporting progress
    console.error(e);
    throw new Error("The models could not be downloaded. Check your connection and try again.");
  }
}

function startWorker() {
  const worker = new Worker(url("worker.js"), { type: "module" });
  const waiting = new Map();
  let nextId = 0;
  worker.onmessage = ({ data: { id, output, error } }) => {
    const { resolve, reject } = waiting.get(id);
    waiting.delete(id);
    if (error) reject(new Error(`Detection failed: ${error}`));
    else resolve(output);
  };
  worker.onerror = () => {
    for (const { reject } of waiting.values()) reject(new Error("The detection engine could not start in this browser."));
    waiting.clear();
  };
  return (message, transfer) => new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, ...message }, transfer);
  });
}

async function start() {
  const manifest = await (await fetch(url("manifest.json"))).json();
  const files = await download(manifest.files);
  report("Starting models…");

  const send = startWorker();
  const wasm = files["ort-wasm-simd-threaded.wasm"];
  const model = files["yolov8n.onnx"];
  await send({ type: "load", wasm, model }, [wasm, model]);

  // Already in the browser's cache from the download above
  const faces = await FaceDetector.createFromOptions(
    { wasmLoaderPath: url("vision_wasm_internal.js"), wasmBinaryPath: url("vision_wasm_internal.wasm") },
    {
      baseOptions: { modelAssetBuffer: new Uint8Array(files["blaze_face_short_range.tflite"]), delegate: "CPU" },
      minDetectionConfidence: 0.4,
      runningMode: "IMAGE",
    },
  ).catch((e) => {
    console.error(e);
    throw new Error("The face detector could not start, so nothing is shown. Try again.");
  });
  return {
    labels: manifest.labels,
    faces,
    run: (data, dims) => send({ type: "run", data, dims }, [data.buffer]),
  };
}

/** Download and start the models once. `onStatus` receives progress messages. */
export async function load(onStatus) {
  report = onStatus;
  engine ??= start();
  try {
    await engine;
  } catch (e) {
    engine = null; // allow another try
    throw e;
  }
}

/** Analyse a canvas. An error in any part rejects, so faces are never left visible. */
export async function detect(frame, { conf, hideFaces, zone, live }) {
  const { labels, faces, run } = await engine;
  const { width, height } = frame;
  const started = performance.now();

  const fit = letterbox(width, height, live ? INPUT_SIZE.live : INPUT_SIZE.still);
  input.width = fit.inputWidth;
  input.height = fit.inputHeight;
  inputContext.fillStyle = PADDING;
  inputContext.fillRect(0, 0, input.width, input.height);
  inputContext.drawImage(frame, fit.left, fit.top, fit.w, fit.h);
  const pixels = inputContext.getImageData(0, 0, input.width, input.height).data;

  const output = await run(toTensor(pixels), [1, 3, input.height, input.width]);
  const found = hideFaces
    ? faces.detect(frame).detections.map(({ boundingBox: b }) =>
      [b.originX, b.originY, b.originX + b.width, b.originY + b.height])
    : null;

  return buildResult({
    detections: decode(output, labels.length, conf, fit, width, height),
    faces: found, labels, zone, width, height,
    ms: performance.now() - started,
  });
}
