import hmac
import io
import math
import os
import time
from typing import Optional

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
)
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from PIL import Image
from ultralytics import YOLO
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from emotion import create_emotion_detector, draw_emotions, run_emotion_detection


APP_TITLE = "YOLOv8 AI Object Detection"

# YOLO() unpickles the weights file it is given and can fetch it from a URL, so
# a client-supplied path could run arbitrary code. Only accept known models.
DEFAULT_MODEL = "yolov8n.pt"
ALLOWED_MODELS = frozenset({"yolov8n.pt", "yolov8s.pt", "yolov8m.pt"})

DEFAULT_CONF = "0.4"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000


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


def _parse_model(value: str) -> str:
    if value not in ALLOWED_MODELS:
        abort(400, description="Unknown model")
    return value


def _parse_conf(value: str) -> float:
    try:
        conf = float(value)
    except ValueError:
        conf = math.nan
    if not math.isfinite(conf):
        abort(400, description="Confidence must be a number between 0 and 1")
    return _clamp(conf, 0.0, 1.0)


def _decode_image(raw: bytes) -> np.ndarray:
    try:
        # Reads only the header, so a small file that would decode to an
        # enormous bitmap is rejected before memory is allocated for it.
        with Image.open(io.BytesIO(raw)) as header:
            width, height = header.size
    except Exception:
        abort(400, description="Could not decode image")
    if width * height > MAX_IMAGE_PIXELS:
        abort(400, description="Image has too many pixels")

    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        abort(400, description="Could not decode image")
    return img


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
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
models = ModelStore()
emotion_detector = create_emotion_detector()

# Access control, configured through environment variables (see README.md).
app.config["APP_PASSWORD"] = os.environ.get("APP_PASSWORD", "")
app.config["ENABLE_WEBCAM"] = _env_bool("ENABLE_WEBCAM", False)

# Behind a reverse proxy every visitor seems to share the proxy's address.
# Only trust X-Forwarded-For for the stated number of proxies, because clients
# can otherwise forge it to escape the rate limit.
_proxies = _safe_int(os.environ.get("TRUSTED_PROXY_COUNT", "0"), 0)
if _proxies > 0:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=_proxies)

# Created before the login check below, so password guesses are limited too.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["60 per minute"],
    storage_uri="memory://",
)


@app.before_request
def require_login():
    password = app.config["APP_PASSWORD"]
    # Unknown URLs, the stylesheet and /health are not rate limited, so they
    # must not reveal whether a password guess was right.
    if not password or request.endpoint in {None, "static", "health"}:
        return None
    auth = request.authorization
    given = (auth.password or "") if auth and auth.type == "basic" else ""
    if hmac.compare_digest(given.encode(), password.encode()):
        return None
    res = jsonify({"error": "Login required"})
    res.status_code = 401
    res.headers["WWW-Authenticate"] = 'Basic realm="Object detection demo"'
    return res


@app.errorhandler(HTTPException)
def handle_http_error(e: HTTPException):
    """Return errors as JSON, which is what the web page expects."""
    message = e.description
    if e.code == 413:
        message = f"Image is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"
    return jsonify({"error": message}), e.code


@app.get("/")
def index():
    return render_template(
        "index.html", title=APP_TITLE, webcam_enabled=app.config["ENABLE_WEBCAM"]
    )


@app.get("/health")
@limiter.exempt
def health():
    return jsonify({"ok": True})


@app.post("/api/detect-image")
@limiter.limit("10 per minute")
def detect_image():
    if "image" not in request.files:
        return jsonify({"error": "Missing form file 'image'"}), 400

    f = request.files["image"]
    if not f or not f.filename:
        return jsonify({"error": "No file selected"}), 400

    conf = _parse_conf(request.form.get("conf", DEFAULT_CONF))
    model_path = _parse_model(request.form.get("model", DEFAULT_MODEL))

    img = _decode_image(f.read())

    model = models.get(model_path)
    results = model(img, conf=conf, verbose=False)
    annotated = results[0].plot()

    n_objects = int(len(results[0].boxes))

    title_text = f"Objects: {n_objects}  conf>={conf:.2f}"
    if request.form.get("emotion") == "true":
        emotion_results = None
        if emotion_detector is not None:
            emotion_results = run_emotion_detection(img, emotion_detector)
        if emotion_results is None:
            title_text += "  Emotion: unavailable"
        else:
            annotated = draw_emotions(annotated, emotion_results)
            title_text += f"  Faces: {len(emotion_results)}"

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

    try:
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
    finally:
        # Also runs when the viewer disconnects, so the camera is freed
        cap.release()


@app.get("/video-feed")
@limiter.limit("10 per minute")
def video_feed():
    if not app.config["ENABLE_WEBCAM"]:
        abort(403, description="The live webcam is turned off on this server")
    model_path = _parse_model(request.args.get("model", DEFAULT_MODEL))
    conf = _parse_conf(request.args.get("conf", DEFAULT_CONF))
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
    # The webcam belongs to the server, so by default only offer it when the
    # app is reachable from this computer alone.
    local_only = host in {"127.0.0.1", "localhost", "::1"}
    app.config["ENABLE_WEBCAM"] = _env_bool("ENABLE_WEBCAM", local_only)
    app.run(host=host, port=port, debug=debug, threaded=True)
