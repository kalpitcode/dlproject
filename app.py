import io
import os
import time
from typing import Optional

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
)
from ultralytics import YOLO


APP_TITLE = "YOLOv8 AI Object Detection"


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def _safe_int(s: str, default: int) -> int:
    try:
        return int(s)
    except Exception:
        return default


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _jpg_bytes(bgr: np.ndarray, quality: int = 85) -> bytes:
    quality = int(_clamp(quality, 30, 95))
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return buf.tobytes()


class ModelStore:
    def __init__(self) -> None:
        self._model_path: Optional[str] = None
        self._model: Optional[YOLO] = None

    def get(self, model_path: str) -> YOLO:
        if self._model is None or self._model_path != model_path:
            self._model_path = model_path
            self._model = YOLO(model_path)
        return self._model


app = Flask(__name__)
models = ModelStore()

try:
    from fer import FER
    emotion_detector = FER(mtcnn=True)
except Exception as e:
    print(f"WARN: Emotion detector not loaded: {e}")
    emotion_detector = None

EMOTION_COLORS = {
    "happy":    (0, 220, 100),
    "sad":      (200, 80, 80),
    "angry":    (0, 60, 220),
    "surprise": (0, 200, 220),
    "fear":     (180, 0, 180),
    "disgust":  (50, 160, 50),
    "neutral":  (160, 160, 160),
}

def run_emotion_detection(frame, detector):
    results = []
    if detector is None: return results
    try:
        detected = detector.detect_emotions(frame)
        for face in detected:
            box = face["box"]
            emotions = face["emotions"]
            top_emotion = max(emotions, key=emotions.get)
            score = emotions[top_emotion]
            results.append((box[0], box[1], box[2], box[3], top_emotion, score))
    except Exception:
        pass
    return results

def draw_emotions(frame, emotion_results):
    for (x, y, w, h, emotion, score) in emotion_results:
        color = EMOTION_COLORS.get(emotion, (200, 200, 200))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{emotion} ({score:.0%})"
        cv2.rectangle(frame, (x, y - 26), (x + len(label) * 11, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


@app.get("/")
def index():
    return render_template("index.html", title=APP_TITLE)


@app.get("/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/detect-image")
def detect_image():
    if "image" not in request.files:
        return jsonify({"error": "Missing form file 'image'"}), 400

    f = request.files["image"]
    if not f or not f.filename:
        return jsonify({"error": "No file selected"}), 400

    conf = _clamp(float(request.form.get("conf", "0.4")), 0.0, 1.0)
    model_path = request.form.get("model", "yolov8n.pt")

    raw = f.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Could not decode image"}), 400

    model = models.get(model_path)
    results = model(img, conf=conf, verbose=False)
    annotated = results[0].plot()

    n_objects = int(len(results[0].boxes))

    use_emotion = request.form.get("emotion") == "true"
    n_faces = 0
    if use_emotion and emotion_detector is not None:
        emotion_results = run_emotion_detection(img, emotion_detector)
        annotated = draw_emotions(annotated, emotion_results)
        n_faces = len(emotion_results)

    title_text = f"Objects: {n_objects}  conf>={conf:.2f}"
    if use_emotion:
        title_text += f"  Faces: {n_faces}"

    cv2.putText(
        annotated,
        title_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 140),
        2,
    )

    return send_file(
        io.BytesIO(_jpg_bytes(annotated)),
        mimetype="image/jpeg",
        as_attachment=False,
        download_name="detected.jpg",
    )


def _mjpeg_stream(source: int, model_path: str, conf: float):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        yield b""
        return

    model = models.get(model_path)
    prev = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now

        results = model(frame, conf=conf, verbose=False)
        annotated = results[0].plot()
        n_objects = int(len(results[0].boxes))

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}   Objects: {n_objects}   conf>={conf:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 140),
            2,
        )

        frame_bytes = _jpg_bytes(annotated, quality=80)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    cap.release()


@app.get("/video-feed")
def video_feed():
    model_path = request.args.get("model", "yolov8n.pt")
    conf = _clamp(float(request.args.get("conf", "0.4")), 0.0, 1.0)
    source = _safe_int(request.args.get("source", "0"), 0)

    return Response(
        _mjpeg_stream(source=source, model_path=model_path, conf=conf),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


if __name__ == "__main__":
    # For evaluator demos: keep it simple and local.
    # If you want LAN access: set HOST=0.0.0.0
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = _env_bool("FLASK_DEBUG", False)
    app.run(host=host, port=port, debug=debug, threaded=True)

