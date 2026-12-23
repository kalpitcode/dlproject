import io
import json

import cv2
import numpy as np
import pytest

import app as webapp

RIGHT = json.dumps([[0.5, 0], [1, 0], [1, 1], [0.5, 1]])


@pytest.fixture
def loaded(monkeypatch, fakes):
    """Replace the models with fakes and record which YOLO weights get loaded."""
    names = []
    # In a 100x50 image: a person on the right, and a car also on the right
    boxes = [fakes.Box(0, (70, 0, 90, 50)), fakes.Box(2, (60, 10, 95, 45))]

    def load(name, backend):
        names.append(name)
        return lambda img, **kwargs: [fakes.Result(boxes)]

    monkeypatch.setattr(webapp, "load_yolo", load)
    monkeypatch.setattr(webapp, "FaceFinder", fakes.Faces)
    monkeypatch.setattr(webapp, "models", webapp.Models())
    return names


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "")
    monkeypatch.setitem(webapp.app.config, "ENABLE_EMOTION", True)
    monkeypatch.setitem(webapp.app.config, "MODELS", webapp.KNOWN_MODELS)
    monkeypatch.setattr(webapp.limiter, "enabled", False)
    return webapp.app.test_client()


def png(width=100, height=50):
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), np.uint8))
    assert ok
    return buf.tobytes()


def post(client, data=None, **fields):
    image = png() if data is None else data
    return client.post("/api/detect", data={"image": (io.BytesIO(image), "x.png"), **fields})


def test_detection_result(client, loaded):
    body = post(client).get_json()
    assert loaded == ["yolov8n.pt"]
    assert [o["label"] for o in body["objects"]] == ["person", "car"]
    assert body["objects"][0]["box"] == [0.7, 0, 0.9, 1]
    assert (body["people"], body["people_in_zone"], body["faces"]) == (1, 0, None)


def test_faces_and_heads_are_hidden_unless_turned_off(client, loaded):
    assert post(client).get_json()["hide"] == [[0, 0, 0.1, 0.2], [0.7, 0, 0.9, 0.22]]
    assert post(client, hide_faces="false").get_json()["hide"] == []


def test_failed_face_detection_never_returns_an_unhidden_image(client, loaded, monkeypatch):
    def broken():
        raise RuntimeError("model missing")

    monkeypatch.setattr(webapp, "FaceFinder", broken)
    assert post(client).status_code == 500


def test_only_people_count_as_being_in_the_zone(client, loaded):
    body = post(client, zone=RIGHT).get_json()
    assert [o["in_zone"] for o in body["objects"]] == [True, False]
    assert body["people_in_zone"] == 1


@pytest.mark.parametrize("zone", [
    "x", "[]", "5", "null", '{"a":1}', "[[0,0],[1,1]]", "[[0,0],[9,0],[1,1]]", "[" * 5000])
def test_invalid_zone_is_a_client_error(client, loaded, zone):
    assert post(client, zone=zone).status_code == 400


@pytest.mark.parametrize("model", webapp.KNOWN_MODELS)
def test_known_models_are_accepted(client, loaded, model):
    assert post(client, model=model).status_code == 200
    assert loaded == [model]


@pytest.mark.parametrize("model", [
    "evil.pt", "../yolov8n.pt", "http://example.com/yolov8n.pt", "C:\\evil.pt", ""])
def test_unknown_models_are_never_loaded(client, loaded, model):
    res = post(client, model=model)
    assert res.status_code == 400
    assert res.get_json() == {"error": "Unknown model"}
    assert loaded == []


def test_server_can_offer_fewer_models(client, loaded, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "MODELS", ("yolov8n.pt",))
    assert post(client, model="yolov8m.pt").status_code == 400
    assert b"yolov8m.pt" not in client.get("/").data


@pytest.mark.parametrize("conf", ["abc", "", "nan", "inf", "-1", "2"])
def test_invalid_confidence_is_a_client_error(client, loaded, conf):
    assert post(client, conf=conf).status_code == 400


def test_missing_image_is_a_client_error(client, loaded):
    assert client.post("/api/detect", data={}).status_code == 400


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


class Emotions:
    def __init__(self, fail=False):
        self.fail = fail

    def detect_emotions(self, frame):
        if self.fail:
            raise RuntimeError("boom")
        return [{"box": [10, 10, 20, 20], "emotions": {"happy": 0.9, "sad": 0.1}}]


def test_emotion_result(client, loaded, monkeypatch):
    monkeypatch.setattr(webapp, "create_emotion_detector", Emotions)
    assert post(client, emotion="true").get_json()["faces"] == [
        {"box": [0.1, 0.2, 0.3, 0.6], "emotion": "happy", "score": 0.9}]


@pytest.mark.parametrize("detector", [None, Emotions(fail=True)])
def test_emotion_failure_is_an_error_not_zero_faces(client, loaded, monkeypatch, detector):
    monkeypatch.setattr(webapp, "create_emotion_detector", lambda: detector)
    assert post(client, emotion="true").status_code == 503
    assert post(client).status_code == 200


def test_emotion_can_be_turned_off(client, loaded, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "ENABLE_EMOTION", False)
    assert post(client, emotion="true").status_code == 400
    assert b'id="emotion"' not in client.get("/").data


def test_password_protects_the_app(client, loaded, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "s3cret")
    res = client.get("/")
    assert res.status_code == 401
    assert res.headers["WWW-Authenticate"].startswith("Basic")
    assert post(client).status_code == 401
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


def test_detection_is_rate_limited(limited, loaded, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "DETECTIONS_PER_MINUTE", 5)
    codes = [post(limited).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]
    assert limited.get("/health").status_code == 200


def test_password_guesses_are_rate_limited(limited, monkeypatch):
    monkeypatch.setitem(webapp.app.config, "APP_PASSWORD", "s3cret")
    codes = [limited.get("/", auth=("me", "wrong")).status_code for _ in range(61)]
    assert codes == [401] * 60 + [429]


def test_page_works_under_its_own_content_security_policy(client):
    res = client.get("/")
    policy = res.headers["Content-Security-Policy"]
    assert "default-src 'self'" in policy and "unsafe-inline" not in policy
    html = res.get_data(as_text=True)
    assert "<style" not in html and " style=" not in html and "onclick" not in html
    assert html.count("<script") == 1 and 'src="/static/app.js"' in html
    for asset in ("app.js", "detector.js", "styles.css", "favicon.svg", "sample.webp"):
        assert client.get(f"/static/{asset}").status_code == 200
