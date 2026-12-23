"""
Privacy mode: hide faces before a frame is shown, saved or logged.

A face detector alone misses people who are far away or turned sideways, so the
head area of every detected person is hidden as well. Hiding too much is the
safer mistake here.
"""

import threading

import cv2
import numpy as np

HEAD_FRACTION = 0.22  # top share of a standing person's box that holds the head
FACE_MARGIN = 0.25    # extra border around a detected face


class FaceFinder:
    """MediaPipe face detector. Raises if it cannot be loaded."""

    def __init__(self):
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import face_detector as fd

        from models import face_model_path

        # Passing the bytes avoids MediaPipe's path handling, which can fail on
        # Windows drives.
        options = fd.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=face_model_path().read_bytes()),
            min_detection_confidence=0.4,
        )
        self._detector = fd.FaceDetector.create_from_options(options)
        self._lock = threading.Lock()

    def find(self, frame):
        """Return face boxes as (x1, y1, x2, y2) pixels, with a safety margin."""
        from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        with self._lock:
            found = self._detector.detect(Image(image_format=ImageFormat.SRGB, data=rgb))
        boxes = []
        for d in found.detections:
            b = d.bounding_box
            mx, my = b.width * FACE_MARGIN, b.height * FACE_MARGIN
            boxes.append((b.origin_x - mx, b.origin_y - my,
                          b.origin_x + b.width + mx, b.origin_y + b.height + my))
        return boxes


def head_region(person_box):
    x1, y1, x2, y2 = person_box
    return (x1, y1, x2, y1 + (y2 - y1) * HEAD_FRACTION)


def private_regions(frame, person_boxes, face_finder):
    """Every area to hide, clipped to the frame, as integer pixel boxes."""
    h, w = frame.shape[:2]
    regions = []
    for x1, y1, x2, y2 in face_finder.find(frame) + [head_region(b) for b in person_boxes]:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if x2 > x1 and y2 > y1:
            regions.append((x1, y1, x2, y2))
    return regions


def hide_regions(frame, regions, blocks=6):
    """
    Return a copy of frame with each region reduced to a few flat blocks.

    Coarse blocks discard the detail, whereas a light blur can be partly undone.
    """
    out = frame.copy()
    for x1, y1, x2, y2 in regions:
        area = frame[y1:y2, x1:x2]
        small = cv2.resize(area, (min(blocks, x2 - x1), min(blocks, y2 - y1)),
                           interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1),
                                       interpolation=cv2.INTER_NEAREST)
    return out
