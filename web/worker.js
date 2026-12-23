// Runs YOLO off the main thread, so the page stays responsive during detection.
import * as ort from "./ort.wasm.min.mjs";

let session;
let queue = Promise.resolve(); // a session can only handle one run at a time

async function handle({ type, wasm, model, data, dims }) {
  if (type === "load") {
    ort.env.wasm.numThreads = 1; // threads need headers that GitHub Pages cannot send
    ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
    ort.env.wasm.wasmBinary = wasm;
    session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    return null;
  }
  const result = await session.run({ images: new ort.Tensor("float32", data, dims) });
  return result.output0.data;
}

self.onmessage = ({ data: message }) => {
  queue = queue.then(async () => {
    try {
      const output = await handle(message);
      self.postMessage({ id: message.id, output });
    } catch (e) {
      self.postMessage({ id: message.id, error: String(e.message || e) });
    }
  });
};
