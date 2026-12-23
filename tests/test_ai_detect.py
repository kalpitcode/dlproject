import json
import threading

import cv2
import numpy as np
import pytest

import ai_detect
from zones import Zone

N_FRAMES = 7
WHITE = 255


class FakeCapture:
    released = 0

    def __init__(self, source):
        self.left = N_FRAMES

    def isOpened(self):
        return True

    def get(self, prop):
        return 100

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[:10, :10:2] = WHITE  # fine stripes where FakeFaces finds a face
        return True, frame

    def release(self):
        FakeCapture.released += 1


class Emotion:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def detect_emotions(self, frame):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return [{"box": [1, 1, 5, 5], "emotions": {"happy": 0.9, "sad": 0.1}}]


class Pose:
    def __init__(self):
        self.calls = 0

    def process(self, rgb):
        self.calls += 1
        return None

    def close(self):
        pass


@pytest.fixture
def pipeline(monkeypatch, fakes):
    """Run the real loop with fake models; return call counts and faces per frame."""

    def run(emotion=None, boxes=(), face_finder=fakes.Faces, **kwargs):
        emotion = emotion or Emotion()
        pose = Pose()
        yolo_calls, faces = [], []

        class Yolo:
            def __call__(self, frame, **kw):
                yolo_calls.append(1)
                return [fakes.Result(boxes)]

            track = __call__

        def fake_hud(frame, fps, n_objects, n_faces, pose_active):
            faces.append(n_faces)
            return frame

        monkeypatch.setattr(ai_detect, "load_yolo", lambda path, backend: Yolo())
        monkeypatch.setattr(ai_detect, "FaceFinder", face_finder)
        monkeypatch.setattr(ai_detect.cv2, "VideoCapture", FakeCapture)
        monkeypatch.setattr(ai_detect, "create_emotion_detector", lambda: emotion)
        monkeypatch.setattr(ai_detect, "_try_create_pose_estimator", lambda: pose)
        monkeypatch.setattr(ai_detect, "draw_hud", fake_hud)
        ai_detect.run(use_scene=False, display=False, **{"background": False, **kwargs})
        return len(yolo_calls), emotion.calls, pose.calls, faces

    return run


def test_inline_runs_every_model_on_every_frame(pipeline):
    assert pipeline() == (7, 7, 7, [1] * 7)


def test_skipping_reuses_the_last_result(pipeline):
    # Slow models run on frames 1, 4 and 7; faces stay on screen in between.
    assert pipeline(every=3) == (7, 3, 3, [1] * 7)


def test_max_frames_stops_early_and_releases_the_camera(pipeline):
    before = FakeCapture.released
    assert pipeline(max_frames=2)[0] == 2
    assert FakeCapture.released == before + 1


def test_every_must_be_positive(pipeline):
    with pytest.raises(ValueError):
        pipeline(every=0)


def test_emotion_failure_is_reported_once_and_turned_off(pipeline, capsys):
    yolo, emotion, pose, faces = pipeline(emotion=Emotion(fail=True))
    assert (yolo, emotion, pose) == (7, 1, 7)
    assert faces == [0] * 7
    assert "Emotion detection failed" in capsys.readouterr().out


def test_background_threads_stop_with_the_pipeline(pipeline):
    before = threading.active_count()
    assert pipeline(background=True)[0] == 7
    assert threading.active_count() == before


def test_a_slow_stage_does_not_block_and_skips_to_the_newest_frame():
    started, finish, seen = threading.Event(), threading.Event(), []

    def slow(frame):
        seen.append(frame)
        started.set()
        finish.wait(5)
        return frame

    stage = ai_detect.Stage(slow)
    stage.submit(1)
    assert started.wait(5)
    stage.submit(2)  # returns although frame 1 is still being processed
    stage.submit(3)
    assert stage.result is None
    started.clear()
    finish.set()
    assert started.wait(5)
    stage.close()
    assert seen == [1, 3]
    assert stage.result == 3


RIGHT = Zone.parse("0.5,0 1,0 1,1 0.5,1")


def test_zone_alert_is_logged_once(pipeline, fakes, tmp_path):
    person = fakes.Box(0, (70, 40, 90, 95), track_id=4)
    pipeline(boxes=[person], zone=RIGHT, alert_dir=tmp_path)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["track_id"] for e in events] == [4]


def test_other_objects_do_not_raise_alerts(pipeline, fakes, tmp_path):
    pipeline(boxes=[fakes.Box(2, (70, 40, 90, 95), track_id=4)], zone=RIGHT, alert_dir=tmp_path)
    assert not (tmp_path / "events.jsonl").exists()


@pytest.mark.parametrize("blur", [True, False])
def test_alert_snapshots_have_faces_hidden_in_privacy_mode(pipeline, fakes, tmp_path, blur):
    person = fakes.Box(0, (70, 40, 90, 95), track_id=4)
    pipeline(boxes=[person], zone=RIGHT, alert_dir=tmp_path, blur_faces=blur,
             use_emotion=False, use_pose=False)
    snapshot = cv2.imread(str(next(tmp_path.glob("*.jpg"))))
    has_detail = snapshot[:10, :10].std() > 50
    assert has_detail != blur


def test_privacy_mode_refuses_to_run_without_a_face_detector(pipeline):
    def broken():
        raise RuntimeError("model missing")

    with pytest.raises(RuntimeError):
        pipeline(blur_faces=True, face_finder=broken)
