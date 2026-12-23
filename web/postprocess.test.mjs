import assert from "node:assert/strict";
import test from "node:test";

import { buildResult, decode, insideZone, letterbox, privateRegions, toTensor } from "./postprocess.js";

const RIGHT = [[0.5, 0], [1, 0], [1, 1], [0.5, 1]];

test("letterbox pads only to a multiple of 32", () => {
  const fit = letterbox(768, 432, 640);
  assert.deepEqual([fit.w, fit.h, fit.inputWidth, fit.inputHeight, fit.left, fit.top], [640, 360, 640, 384, 0, 12]);
});

test("tensor is planar RGB without alpha", () => {
  assert.deepEqual([...toTensor(new Uint8ClampedArray([255, 0, 51, 9, 0, 255, 0, 9]))].map((v) => +v.toFixed(1)),
    [1, 0, 0, 1, 0.2, 0]);
});

/** rows: [cx, cy, w, h, score of class 0, score of class 1] */
function output(rows) {
  const data = new Float32Array(rows.length * 6);
  rows.forEach((r, i) => r.forEach((v, k) => { data[k * rows.length + i] = v; }));
  return data;
}

test("decode maps boxes back to the image and clips them", () => {
  const fit = letterbox(200, 100, 64); // scale 0.32, padded by 0 and 0
  const [d] = decode(output([[32, 16, 32, 64, 0.1, 0.9]]), 2, 0.4, fit, 200, 100);
  assert.equal(d.classId, 1);
  assert.deepEqual(d.box.map(Math.round), [50, 0, 150, 100]);
});

test("decode drops weak detections and duplicates, but not other classes", () => {
  const fit = letterbox(64, 64, 64);
  const found = decode(output([
    [32, 32, 20, 20, 0.8, 0], [33, 32, 20, 20, 0.9, 0], // the same person twice
    [32, 32, 20, 20, 0, 0.7], // another class in the same place
    [10, 10, 8, 8, 0.3, 0],
  ]), 2, 0.4, fit, 64, 64);
  assert.deepEqual(found.map((d) => [d.classId, +d.confidence.toFixed(1)]), [[0, 0.9], [1, 0.7]]);
});

test("zone includes its edges and supports concave shapes", () => {
  assert.equal(insideZone(RIGHT, 0.7, 0.5), true);
  assert.equal(insideZone(RIGHT, 0.3, 0.5), false);
  assert.equal(insideZone(RIGHT, 0.7, 1), true);
  const notch = [[0, 0], [1, 0], [1, 1], [0.5, 0.5], [0, 1]];
  assert.equal(insideZone(notch, 0.5, 0.9), false);
  assert.equal(insideZone(notch, 0.1, 0.8), true);
});

test("heads are covered without a face, and regions stay inside the image", () => {
  assert.deepEqual(privateRegions([], [[50, 0, 90, 100]], 200, 100), [[50, 0, 90, 22]]);
  assert.deepEqual(privateRegions([[-20, -20, 8, 8], [500, 500, 600, 600]], [], 200, 100), [[0, 0, 15, 15]]);
});

test("result has the same shape as the server's", () => {
  const detections = [
    { classId: 0, confidence: 0.9, box: [70, 0, 90, 50] },
    { classId: 1, confidence: 0.8, box: [60, 10, 95, 45] },
  ];
  const base = { detections, labels: ["person", "car"], width: 100, height: 50, ms: 12.4 };
  const r = buildResult({ ...base, faces: [], zone: RIGHT });
  assert.deepEqual(Object.keys(r), ["objects", "people", "people_in_zone", "hide", "faces", "ms"]);
  assert.deepEqual(r.objects.map((o) => o.in_zone), [true, false]); // only people count
  assert.deepEqual([r.people, r.people_in_zone, r.ms], [1, 1, 12]);
  assert.deepEqual(r.hide, [[0.7, 0, 0.9, 0.22]]);
  assert.deepEqual(buildResult({ ...base, faces: null, zone: null }).hide, []);
});
