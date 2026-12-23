import json

import numpy as np
import pytest

from zones import AlertLog, Zone, ZoneMonitor

RIGHT = Zone.parse("0.5,0 1,0 1,1 0.5,1")
INSIDE = (70, 10, 90, 90)   # feet at (80, 90) in a 100x100 frame
OUTSIDE = (10, 10, 30, 90)


def test_position_is_taken_from_the_feet():
    bottom = Zone([[0, 0.5], [1, 0.5], [1, 1], [0, 1]])
    assert bottom.contains_person((40, 0, 60, 80), 100, 100)
    assert not bottom.contains_person((40, 0, 60, 40), 100, 100)


@pytest.mark.parametrize("points", [
    [], [[0, 0], [1, 1]], [[0, 0]] * 21, [[0, 0], [1, 0], [2, 1]],
    [[0, 0], [1, 0], [float("nan"), 1]], [[0, 0, 0]] * 3, "abc", 5, [1, 2, 3], {"a": 1}, None,
])
def test_invalid_zones_are_rejected(points):
    with pytest.raises(ValueError):
        Zone(points)


def test_alerts_once_per_visit_after_enough_frames():
    m = ZoneMonitor(RIGHT, min_frames=3)
    entered = [m.update([(7, INSIDE)], 100, 100, t / 10) for t in range(6)]
    assert entered == [[], [], [7], [], [], []]
    assert m.occupied


def test_a_flickering_detection_does_not_alert():
    m = ZoneMonitor(RIGHT, min_frames=3)
    for t in range(10):
        assert m.update([(7, INSIDE if t % 2 else OUTSIDE)], 100, 100, t / 10) == []


def test_brief_loss_does_not_alert_twice_but_a_new_visit_does():
    m = ZoneMonitor(RIGHT, min_frames=1, reset_seconds=2)
    assert m.update([(7, INSIDE)], 100, 100, 0) == [7]
    assert m.update([], 100, 100, 1) == []
    assert m.update([(7, INSIDE)], 100, 100, 1.5) == []
    assert m.update([(7, OUTSIDE)], 100, 100, 4) == []
    assert not m.occupied
    assert m.update([(7, INSIDE)], 100, 100, 5) == [7]


def test_people_are_tracked_separately():
    m = ZoneMonitor(RIGHT, min_frames=1)
    assert m.update([(1, INSIDE), (2, OUTSIDE)], 100, 100, 0) == [1]
    assert m.update([(1, INSIDE), (2, INSIDE)], 100, 100, 1) == [2]


def test_alert_log_writes_an_event_and_a_snapshot(tmp_path):
    log = AlertLog(tmp_path / "alerts")
    log.write(7, np.zeros((20, 20, 3), np.uint8))
    log.write(8, np.zeros((20, 20, 3), np.uint8))
    events = [json.loads(line) for line in (tmp_path / "alerts" / "events.jsonl").read_text().splitlines()]
    assert [e["track_id"] for e in events] == [7, 8]
    assert all((tmp_path / "alerts" / e["snapshot"]).is_file() for e in events)
