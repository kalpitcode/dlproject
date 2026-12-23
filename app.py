"""Web app: detect people and objects in images sent by the visitor's browser."""

import hmac
import io
import json
import math
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from PIL import Image
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from emotion import create_emotion_detector, run_emotion_detection
from models import load_yolo
from privacy import FaceFinder, private_regions
from zones import Zone

APP_TITLE = "Restricted Zone Monitor"
SOURCE_URL = "https://github.com/kalpitcode/dlproject"

# Loading a weights file can run code inside it, and Ultralytics can fetch one
# from a URL, so a client must never choose the path. Only accept known models.
KNOWN_MODELS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
PERSON = 0  # COCO class id


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


def _env_models() -> tuple:
    wanted = os.environ.get("ALLOWED_MODELS")
    if not wanted:
        return KNOWN_MODELS
    names = tuple(n.strip() for n in wanted.split(",") if n.strip())
    if not names or not set(names) <= set(KNOWN_MODELS):
        raise ValueError(f"ALLOWED_MODELS must be chosen from {', '.join(KNOWN_MODELS)}")
    return names


app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    APP_PASSWORD=os.environ.get("APP_PASSWORD", ""),
    MODELS=_env_models(),
    ENABLE_EMOTION=_env_bool("ENABLE_EMOTION", True),
    YOLO_BACKEND=os.environ.get("YOLO_BACKEND", "pytorch"),
    DETECTIONS_PER_MINUTE=int(os.environ.get("DETECTIONS_PER_MINUTE", "120")),
)

# Behind a reverse proxy every visitor seems to share the proxy's address.
# Only trust X-Forwarded-For for the stated number of proxies, because clients
# can otherwise forge it to escape the rate limit.
_proxies = int(os.environ.get("TRUSTED_PROXY_COUNT", "0"))
if _proxies > 0:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=_proxies)

# Created before the login check below, so password guesses are limited too.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["60 per minute"],
    storage_uri="memory://",
)


class Models:
    """Loads each model on first use. Inference is serialised by `lock`."""

    def __init__(self):
        self.lock = threading.Lock()
        self._yolo = {}
        self._faces = None
        self._emotion = None
        self._emotion_tried = False

    def yolo(self, name):
        if name not in self._yolo:
            self._yolo.clear()  # keep one at a time to limit memory use
            self._yolo[name] = load_yolo(name, app.config["YOLO_BACKEND"])
        return self._yolo[name]

    def faces(self):
        if self._faces is None:
            self._faces = FaceFinder()
        return self._faces

    def emotion(self):
        if not self._emotion_tried:
            self._emotion_tried = True
            self._emotion = create_emotion_detector()
        return self._emotion

    def warm_up(self):
        """Load the default models early, so the first visitor does not wait."""
        with self.lock:
            blank = np.zeros((480, 640, 3), np.uint8)
            self.yolo(app.config["MODELS"][0])(blank, verbose=False)
            self.faces().find(blank)


models = Models()


@app.before_request
def require_login():
    password = app.config["APP_PASSWORD"]
    # Unknown URLs, static files and /health are not rate limited, so they must
    # not reveal whether a password guess was right.
    if not password or request.endpoint in {None, "static", "health"}:
        return None
    auth = request.authorization
    given = (auth.password or "") if auth and auth.type == "basic" else ""
    if hmac.compare_digest(given.encode(), password.encode()):
        return None
    res = jsonify({"error": "Login required"})
    res.status_code = 401
    res.headers["WWW-Authenticate"] = 'Basic realm="Restricted Zone Monitor"'
    return res


@app.after_request
def security_headers(res):
    res.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; "
        # Hugging Face shows a Space inside a frame on its own site
        "frame-ancestors 'self' https://huggingface.co"
    )
    res.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    res.headers["Referrer-Policy"] = "no-referrer"
    res.headers["X-Content-Type-Options"] = "nosniff"
    return res


@app.errorhandler(HTTPException)
def handle_http_error(e: HTTPException):
    """Return errors as JSON, which is what the web page expects."""
    message = e.description
    if e.code == 413:
        message = f"Image is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"
    elif e.code == 429:
        message = "Too many requests. Please wait a moment."
    return jsonify({"error": message}), e.code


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


def _parse_conf(value: str) -> float:
    try:
        conf = float(value)
    except ValueError:
        conf = math.nan
    if not 0 <= conf <= 1:  # also false for nan
        abort(400, description="Confidence must be a number between 0 and 1")
    return conf


def _parse_zone(value):
    if not value:
        return None
    try:
        return Zone(json.loads(value))
    except (ValueError, TypeError, RecursionError):
        abort(400, description="Zone must be a list of 3 to 20 points between 0 and 1")


@app.get("/")
def index():
    return render_template(
        "index.html",
        title=APP_TITLE,
        source_url=SOURCE_URL,
        models=app.config["MODELS"],
        emotion_enabled=app.config["ENABLE_EMOTION"],
        in_browser=False,
        # Pace the live camera a little below the rate limit
        interval_ms=math.ceil(60_000 / app.config["DETECTIONS_PER_MINUTE"] * 1.05),
    )


@app.get("/health")
@limiter.exempt
def health():
    return jsonify({"ok": True})


@app.post("/api/detect")
@limiter.limit(lambda: f"{app.config['DETECTIONS_PER_MINUTE']} per minute")
def detect():
    """
    Analyse one image. Boxes are [x1, y1, x2, y2] as fractions of its size.

    `hide` lists the areas the page must cover before showing the image.
    """
    upload = request.files.get("image")
    if upload is None:
        abort(400, description="Missing form file 'image'")
    name = request.form.get("model", app.config["MODELS"][0])
    if name not in app.config["MODELS"]:
        abort(400, description="Unknown model")
    conf = _parse_conf(request.form.get("conf", "0.4"))
    zone = _parse_zone(request.form.get("zone"))
    hide_faces = request.form.get("hide_faces", "true") != "false"
    want_emotion = request.form.get("emotion") == "true"
    if want_emotion and not app.config["ENABLE_EMOTION"]:
        abort(400, description="Facial expressions are turned off on this server")
    img = _decode_image(upload.read())
    height, width = img.shape[:2]

    def scaled(box):
        x1, y1, x2, y2 = box
        return [round(x1 / width, 4), round(y1 / height, 4), round(x2 / width, 4), round(y2 / height, 4)]

    faces = None
    with models.lock:
        started = time.perf_counter()
        result = models.yolo(name)(img, conf=conf, verbose=False)[0]
        objects, people = [], []
        for box in result.boxes:
            class_id, xyxy = int(box.cls[0]), box.xyxy[0].tolist()
            is_person = class_id == PERSON
            if is_person:
                people.append(xyxy)
            objects.append({
                "label": result.names[class_id],
                "confidence": round(float(box.conf[0]), 3),
                "box": scaled(xyxy),
                "in_zone": bool(is_person and zone and zone.contains_person(xyxy, width, height)),
            })
        # An error here fails the request, so the page never shows an image
        # whose faces should have been hidden but were not.
        hide = private_regions(img, people, models.faces()) if hide_faces else []
        if want_emotion:
            detector = models.emotion()
            found = run_emotion_detection(img, detector) if detector else None
            if found is None:
                abort(503, description="Facial expression detection is not available")
            faces = [{"box": scaled((x, y, x + w, y + h)), "emotion": label, "score": round(float(score), 3)}
                     for x, y, w, h, label, score in found]
        elapsed = time.perf_counter() - started

    return jsonify({
        "objects": objects,
        "people": len(people),
        "people_in_zone": sum(o["in_zone"] for o in objects),
        "hide": [scaled(r) for r in hide],
        "faces": faces,
        "ms": round(elapsed * 1000),
    })


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    if host in {"127.0.0.1", "localhost", "::1"} and "DETECTIONS_PER_MINUTE" not in os.environ:
        app.config["DETECTIONS_PER_MINUTE"] = 3000  # only this computer can connect
    threading.Thread(target=models.warm_up, daemon=True).start()
    app.run(host=host, port=port, debug=_env_bool("FLASK_DEBUG", False), threaded=True)
