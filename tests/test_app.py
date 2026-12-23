import io

import cv2
import numpy as np
import pytest

import app as webapp


class FakeResult:
    boxes = [1, 2]

    def __init__(self, img):
        self._img = img

    def plot(self):
        return self._img.copy()


@pytest.fixture
def loaded(monkeypatch):
    """Replace YOLO with a fake and record which model paths get loaded."""
    paths = []

    def fake_yolo(path):
        paths.append(path)
        return lambda img, **kwargs: [FakeResult(img)]

    monkeypatch.setattr(webapp, "YOLO", fake_yolo)
    monkeypatch.setattr(webapp, "models", webapp.ModelStore())
    return paths


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "")
    monkeypatch.setitem(webapp.app.config, "ENABLE_WEBCAM", True)
    monkeypatch.setattr(webapp.limiter, "enabled", False)
    return webapp.app.test_client()


def png(width=64, height=48):
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), np.uint8))
    assert ok
    return buf.tobytes()


def post(client, data=None, **fields):
    image = png() if data is None else data
    return client.post("/api/detect-image", data={"image": (io.BytesIO(image), "x.png"), **fields})


def test_valid_upload_returns_jpeg(client, loaded):
    res = post(client)
    assert res.status_code == 200
    assert res.mimetype == "image/jpeg"
    assert loaded == ["yolov8n.pt"]


@pytest.mark.parametrize("model", sorted(webapp.ALLOWED_MODELS))
def test_models_offered_by_the_page_are_accepted(client, loaded, model):
    assert post(client, model=model).status_code == 200
    assert loaded == [model]


BAD_MODELS = ["evil.pt", "../yolov8n.pt", "http://example.com/yolov8n.pt", "C:\\evil.pt", ""]


@pytest.mark.parametrize("model", BAD_MODELS)
def test_upload_never_loads_an_unknown_model(client, loaded, model):
    res = post(client, model=model)
    assert res.status_code == 400
    assert res.get_json() == {"error": "Unknown model"}
    assert loaded == []


@pytest.mark.parametrize("model", BAD_MODELS)
def test_video_feed_never_loads_an_unknown_model(client, loaded, monkeypatch, model):
    def no_camera(source):
        raise AssertionError("camera must not be opened")

    monkeypatch.setattr(webapp.cv2, "VideoCapture", no_camera)
    assert client.get("/video-feed", query_string={"model": model}).status_code == 400
    assert loaded == []


@pytest.mark.parametrize("conf", ["abc", "", "nan", "inf"])
def test_invalid_confidence_is_a_client_error(client, loaded, conf):
    assert post(client, conf=conf).status_code == 400
    assert client.get("/video-feed", query_string={"conf": conf}).status_code == 400


def test_oversized_upload_is_rejected(client, loaded):
    res = post(client, data=b"0" * (webapp.MAX_UPLOAD_BYTES + 1))
    assert res.status_code == 413
    assert "too large" in res.get_json()["error"]


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_undecodable_upload_is_rejected(client, loaded, data):
    assert post(client, data=data).status_code == 400


def test_image_with_too_many_pixels_is_rejected(client, loaded):
    bomb = png(10_000, 6_000)  # 60 megapixels
    assert len(bomb) < webapp.MAX_UPLOAD_BYTES
    res = post(client, data=bomb)
    assert res.status_code == 400
    assert "too many pixels" in res.get_json()["error"]
    assert loaded == []


class BrokenDetector:
    def detect_emotions(self, frame):
        raise RuntimeError("boom")


@pytest.mark.parametrize("detector", [None, BrokenDetector()])
def test_emotion_failure_is_shown_not_reported_as_zero_faces(client, loaded, monkeypatch, detector):
    drawn = []
    monkeypatch.setattr(webapp, "emotion_detector", detector)
    monkeypatch.setattr(webapp.cv2, "putText", lambda img, text, *a: drawn.append(text))
    assert post(client, emotion="true").status_code == 200
    assert "Emotion: unavailable" in drawn[0]
    assert "Faces" not in drawn[0]


def test_webcam_can_be_turned_off(client, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "ENABLE_WEBCAM", False)
    assert client.get("/video-feed").status_code == 403
    assert b"turned off" in client.get("/").data


def test_camera_is_released_when_the_viewer_disconnects(loaded, monkeypatch):
    released = []

    class Camera:
        def __init__(self, source):
            pass

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            released.append(True)

    monkeypatch.setattr(webapp.cv2, "VideoCapture", Camera)
    stream = webapp._mjpeg_stream(0, "yolov8n.pt", 0.4)
    assert next(stream).startswith(b"--frame")
    stream.close()
    assert released == [True]


def test_password_protects_the_app(client, loaded, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "s3cret")
    res = client.get("/")
    assert res.status_code == 401
    assert res.headers["WWW-Authenticate"].startswith("Basic")
    assert post(client).status_code == 401
    assert client.get("/video-feed").status_code == 401
    assert client.get("/", auth=("me", "wrong")).status_code == 401
    assert client.get("/", auth=("me", "s3cret")).status_code == 200


def test_unlimited_urls_do_not_reveal_a_correct_password(client, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "s3cret")
    for url in ("/health", "/static/styles.css", "/missing"):
        right = client.get(url, auth=("me", "s3cret")).status_code
        assert client.get(url, auth=("me", "wrong")).status_code == right


@pytest.fixture
def limited(client, monkeypatch):
    monkeypatch.setattr(webapp.limiter, "enabled", True)
    webapp.limiter.reset()
    yield client
    webapp.limiter.reset()


def test_detection_is_rate_limited(limited, loaded):
    codes = [post(limited).status_code for _ in range(11)]
    assert codes == [200] * 10 + [429]
    assert limited.get("/health").status_code == 200


def test_password_guesses_are_rate_limited(limited, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "s3cret")
    codes = [limited.get("/", auth=("me", "wrong")).status_code for _ in range(61)]
    assert codes == [401] * 60 + [429]
