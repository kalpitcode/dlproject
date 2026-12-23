import numpy as np
import pytest

import ai_detect

N_FRAMES = 7


class FakeCapture:
    def __init__(self, source):
        self.left = N_FRAMES

    def isOpened(self):
        return True

    def get(self, prop):
        return 32

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((32, 32, 3), np.uint8)

    def release(self):
        pass


class FakeResult:
    boxes = []

    def plot(self):
        return np.zeros((32, 32, 3), np.uint8)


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
def pipeline(monkeypatch):
    """Run the real loop with fake models; return call counts and faces per frame."""

    def run(emotion=None, **kwargs):
        emotion = emotion or Emotion()
        pose = Pose()
        yolo_calls, faces = [], []

        def fake_yolo(path):
            def predict(frame, **kw):
                yolo_calls.append(1)
                return [FakeResult()]
            return predict

        def fake_hud(frame, fps, n_objects, n_faces, pose_active):
            faces.append(n_faces)
            return frame

        monkeypatch.setattr(ai_detect, "YOLO", fake_yolo)
        monkeypatch.setattr(ai_detect.cv2, "VideoCapture", FakeCapture)
        monkeypatch.setattr(ai_detect, "create_emotion_detector", lambda: emotion)
        monkeypatch.setattr(ai_detect, "_try_create_pose_estimator", lambda: pose)
        monkeypatch.setattr(ai_detect, "draw_hud", fake_hud)
        ai_detect.run(use_scene=False, display=False, **kwargs)
        return len(yolo_calls), emotion.calls, pose.calls, faces

    return run


def test_default_runs_every_model_on_every_frame(pipeline):
    assert pipeline() == (7, 7, 7, [1] * 7)


def test_skipping_reuses_the_last_result(pipeline):
    # Slow models run on frames 1, 4 and 7; faces stay on screen in between.
    assert pipeline(every=3) == (7, 3, 3, [1] * 7)


def test_max_frames_stops_early(pipeline):
    assert pipeline(max_frames=2)[0] == 2


def test_every_must_be_positive(pipeline):
    with pytest.raises(ValueError):
        pipeline(every=0)


def test_emotion_failure_is_reported_once_and_turned_off(pipeline, capsys):
    yolo, emotion, pose, faces = pipeline(emotion=Emotion(fail=True))
    assert (yolo, emotion, pose) == (7, 1, 7)
    assert faces == [0] * 7
    assert "Emotion detection failed" in capsys.readouterr().out
