import numpy as np
import pytest


class FakeBox:
    def __init__(self, class_id, xyxy, track_id=None, conf=0.9):
        self.cls = np.array([class_id])
        self.conf = np.array([conf])
        self.xyxy = np.array([xyxy], dtype=float)
        self.id = None if track_id is None else np.array([track_id])


class FakeResult:
    names = {0: "person", 2: "car"}

    def __init__(self, boxes=()):
        self.boxes = list(boxes)

    def plot(self, img):
        return img


class FakeFaces:
    """Finds a face in the top-left corner of every frame."""

    def find(self, frame):
        return [(0, 0, 10, 10)]


@pytest.fixture
def fakes():
    class Fakes:
        Box, Result, Faces = FakeBox, FakeResult, FakeFaces

    return Fakes
