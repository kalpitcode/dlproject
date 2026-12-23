// Pure functions that turn raw model output into the result the page shows.
// They mirror privacy.py and zones.py, so both versions behave the same.

const STRIDE = 32;
const PERSON = 0; // COCO class id
const NMS_IOU = 0.7;
const HEAD_FRACTION = 0.22;
const FACE_MARGIN = 0.25;

/** Fit an image into size x size, padding each side only up to a multiple of 32. */
export function letterbox(width, height, size) {
  const scale = Math.min(size / width, size / height);
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  const inputWidth = Math.ceil(w / STRIDE) * STRIDE;
  const inputHeight = Math.ceil(h / STRIDE) * STRIDE;
  return {
    scale, w, h, inputWidth, inputHeight,
    left: Math.floor((inputWidth - w) / 2),
    top: Math.floor((inputHeight - h) / 2),
  };
}

/** RGBA bytes to the planar RGB floats (0-1) that YOLO expects. */
export function toTensor(rgba) {
  const n = rgba.length / 4;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[i * 4] / 255;
    out[i + n] = rgba[i * 4 + 1] / 255;
    out[i + 2 * n] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return (w * h) / (area(a) + area(b) - w * h);
}

/**
 * Decode YOLOv8 output, laid out as [4 box values + one score per class][anchors],
 * into boxes in image pixels, removing duplicates of the same object.
 */
export function decode(data, classes, minConfidence, fit, width, height) {
  const n = data.length / (4 + classes);
  const found = [];
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (data[(4 + c) * n + i] > data[(4 + best) * n + i]) best = c;
    }
    const confidence = data[(4 + best) * n + i];
    if (confidence <= minConfidence) continue;
    const [cx, cy, w, h] = [data[i], data[n + i], data[2 * n + i], data[3 * n + i]];
    const x = (v) => Math.min(width, Math.max(0, (v - fit.left) / fit.scale));
    const y = (v) => Math.min(height, Math.max(0, (v - fit.top) / fit.scale));
    found.push({
      classId: best,
      confidence,
      box: [x(cx - w / 2), y(cy - h / 2), x(cx + w / 2), y(cy + h / 2)],
    });
  }
  found.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const d of found) {
    if (!kept.some((k) => k.classId === d.classId && iou(k.box, d.box) > NMS_IOU)) kept.push(d);
  }
  return kept;
}

/** True if the point is inside the polygon or on its edge. */
export function insideZone(points, x, y) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [ax, ay] = points[i];
    const [bx, by] = points[j];
    const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    if (Math.abs(cross) < 1e-9 && x >= Math.min(ax, bx) && x <= Math.max(ax, bx)
        && y >= Math.min(ay, by) && y <= Math.max(ay, by)) return true;
    if ((ay > y) !== (by > y) && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) inside = !inside;
  }
  return inside;
}

/** Areas to cover: every face with a margin, and every detected person's head. */
export function privateRegions(faces, people, width, height) {
  const regions = [
    ...faces.map(([x1, y1, x2, y2]) => {
      const mx = (x2 - x1) * FACE_MARGIN;
      const my = (y2 - y1) * FACE_MARGIN;
      return [x1 - mx, y1 - my, x2 + mx, y2 + my];
    }),
    ...people.map(([x1, y1, x2, y2]) => [x1, y1, x2, y1 + (y2 - y1) * HEAD_FRACTION]),
  ];
  return regions
    .map(([x1, y1, x2, y2]) => [
      Math.max(0, Math.floor(x1)), Math.max(0, Math.floor(y1)),
      Math.min(width, Math.ceil(x2)), Math.min(height, Math.ceil(y2))])
    .filter(([x1, y1, x2, y2]) => x2 > x1 && y2 > y1);
}

/** Build the same result object that the Flask server returns. `faces` is null if not hiding. */
export function buildResult({ detections, faces, labels, zone, width, height, ms }) {
  const scaled = ([x1, y1, x2, y2]) => [x1 / width, y1 / height, x2 / width, y2 / height];
  const isPerson = (d) => d.classId === PERSON;
  const objects = detections.map((d) => {
    const [x1, , x2, y2] = scaled(d.box);
    return {
      label: labels[d.classId],
      confidence: d.confidence,
      box: scaled(d.box),
      // A person is where their feet are: the bottom centre of their box
      in_zone: Boolean(isPerson(d) && zone && insideZone(zone, (x1 + x2) / 2, Math.min(y2, 1))),
    };
  });
  const people = detections.filter(isPerson).map((d) => d.box);
  return {
    objects,
    people: people.length,
    people_in_zone: objects.filter((o) => o.in_zone).length,
    hide: faces ? privateRegions(faces, people, width, height).map(scaled) : [],
    faces: null,
    ms: Math.round(ms),
  };
}
