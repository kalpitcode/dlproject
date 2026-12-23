import numpy as np

from privacy import hide_regions, private_regions


class NoFaces:
    def find(self, frame):
        return []


class EdgeFace:
    def find(self, frame):
        return [(-20, -20, 15, 15), (500, 500, 600, 600)]


def noise():
    return np.random.default_rng(0).integers(0, 256, (100, 200, 3), dtype=np.uint8)


def test_head_is_hidden_even_when_no_face_is_found():
    regions = private_regions(noise(), [(50, 0, 90, 100)], NoFaces())
    assert regions == [(50, 0, 90, 22)]


def test_regions_are_clipped_to_the_frame():
    assert private_regions(noise(), [], EdgeFace()) == [(0, 0, 15, 15)]


def test_hiding_removes_detail_only_inside_the_region():
    frame = noise()
    before = frame.copy()
    out = hide_regions(frame, [(50, 0, 110, 60)])
    assert np.array_equal(frame, before)  # the original is untouched
    changed = np.ones(frame.shape[:2], bool)
    changed[0:60, 50:110] = False
    assert np.array_equal(out[changed], frame[changed])
    assert len(np.unique(out[0:60, 50:110].reshape(-1, 3), axis=0)) <= 36


def test_tiny_regions_do_not_crash():
    hide_regions(noise(), [(0, 0, 1, 1), (10, 10, 12, 40)])
