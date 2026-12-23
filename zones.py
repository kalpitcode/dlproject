"""Restricted zones: decide when a tracked person has entered a marked area."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

MAX_POINTS = 20


class Zone:
    """A polygon whose corners are fractions (0-1) of the frame size."""

    def __init__(self, points):
        try:
            points = [(float(x), float(y)) for x, y in points]
        except (TypeError, ValueError):
            raise ValueError("Zone must be a list of x,y points") from None
        if not 3 <= len(points) <= MAX_POINTS:
            raise ValueError(f"Zone needs 3 to {MAX_POINTS} points")
        if not all(math.isfinite(v) and 0 <= v <= 1 for p in points for v in p):
            raise ValueError("Zone points must be between 0 and 1")
        self.points = points
        self._polygon = np.array(points, dtype=np.float32)

    @classmethod
    def parse(cls, text):
        """Parse the command-line form: "0.5,0 1,0 1,1 0.5,1"."""
        return cls([p.split(",") for p in text.split()])

    def contains(self, x, y):
        return cv2.pointPolygonTest(self._polygon, (float(x), float(y)), False) >= 0

    def contains_person(self, box, width, height):
        """A person is where their feet are: the bottom centre of their box."""
        x1, _, x2, y2 = box
        return self.contains((x1 + x2) / 2 / width, min(y2 / height, 1.0))

    def draw(self, frame, alert):
        h, w = frame.shape[:2]
        corners = (self._polygon * (w - 1, h - 1)).astype(np.int32)
        color = (60, 60, 230) if alert else (0, 190, 255)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [corners], color)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.polylines(frame, [corners], True, color, 2)
        return frame


class ZoneMonitor:
    """
    Turns per-frame positions into one alert per visit.

    A person must be inside for `min_frames` frames in a row, so one bad
    detection does not raise an alert. They can only trigger another alert after
    being out of the zone, or out of sight, for `reset_seconds`.
    """

    def __init__(self, zone, min_frames=3, reset_seconds=2.0):
        self.zone = zone
        self.min_frames = min_frames
        self.reset_seconds = reset_seconds
        self._visits = {}  # track id -> [frames in a row, alerted, last time inside]

    def update(self, people, width, height, now):
        """`people` is a list of (track_id, box). Returns ids that just entered."""
        inside = {i for i, box in people if self.zone.contains_person(box, width, height)}
        entered = []
        for track_id in inside:
            visit = self._visits.setdefault(track_id, [0, False, now])
            visit[0] += 1
            visit[2] = now
            if visit[0] >= self.min_frames and not visit[1]:
                visit[1] = True
                entered.append(track_id)
        for track_id, visit in list(self._visits.items()):
            if track_id not in inside:
                visit[0] = 0
                if now - visit[2] >= self.reset_seconds:
                    del self._visits[track_id]
        return entered

    @property
    def occupied(self):
        """True while someone who raised an alert is still in the zone."""
        return any(alerted for _, alerted, _ in self._visits.values())


class AlertLog:
    """Appends one JSON object per line and saves a snapshot for each alert."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def write(self, track_id, frame):
        now = datetime.now(timezone.utc)
        snapshot = f"{now:%Y%m%dT%H%M%S_%f}_person{track_id}.jpg"
        if not cv2.imwrite(str(self.folder / snapshot), frame):
            snapshot = None
        event = {
            "time": now.isoformat(timespec="milliseconds"),
            "event": "zone_entered",
            "track_id": track_id,
            "snapshot": snapshot,
        }
        with open(self.folder / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event
