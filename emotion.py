"""Face emotion detection shared by the web app and the live pipeline."""

import logging
import os
from contextlib import contextmanager

import cv2

logger = logging.getLogger(__name__)

EMOTION_COLORS = {
    "happy":    (0, 220, 100),
    "sad":      (200, 80, 80),
    "angry":    (0, 60, 220),
    "surprise": (0, 200, 220),
    "fear":     (180, 0, 180),
    "disgust":  (50, 160, 50),
    "neutral":  (160, 160, 160),
}


@contextmanager
def _allow_legacy_checkpoints():
    """
    Let torch.load read old-format checkpoints inside this block only.

    facenet-pytorch ships its face detector weights in a format that current
    PyTorch refuses by default. This is safe only because those files come with
    the installed package; never load user-supplied files inside this block.
    """
    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(name)
    os.environ[name] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[name]
        else:
            os.environ[name] = previous


def create_emotion_detector():
    """Return a FER detector, or None (with a logged reason) if it cannot load."""
    try:
        # fer 25+ no longer exports FER from the top-level package
        from fer.fer import FER

        with _allow_legacy_checkpoints():
            return FER(mtcnn=True)
    except Exception as e:
        logger.warning("Emotion detection is unavailable: %r", e)
        return None


def run_emotion_detection(frame, detector):
    """
    Return a list of (x, y, w, h, emotion_label, score), one per face.

    Returns None if detection failed, so that callers can tell a failure
    apart from a frame with no faces in it.
    """
    try:
        results = []
        for face in detector.detect_emotions(frame):
            x, y, w, h = face["box"]
            emotions = face["emotions"]
            top_emotion = max(emotions, key=emotions.get)
            results.append((x, y, w, h, top_emotion, emotions[top_emotion]))
        return results
    except Exception:
        logger.exception("Emotion detection failed")
        return None


def draw_emotions(frame, emotion_results):
    """Draw emotion labels and bounding boxes on frame."""
    for (x, y, w, h, emotion, score) in emotion_results:
        color = EMOTION_COLORS.get(emotion, (200, 200, 200))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{emotion} ({score:.0%})"
        cv2.rectangle(frame, (x, y - 26), (x + len(label) * 11, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame
