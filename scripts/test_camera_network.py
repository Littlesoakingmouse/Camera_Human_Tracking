"""Model-free tests of the v4.0 camera network on a synthetic two-room building.

    +-----------+-----------+
    |  room A   D  room B   |      D = 1 m door at x = 5, y in [2, 3]
    +-----------+-----------+      outer box 10 m x 5 m

Both cameras see the whole floor with 1 pixel = 0.1 m. Camera ``b`` starts
recording 10 s after ``a`` and runs at 1 FPS (``a``: 2 FPS).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.camera_network import CameraNetwork, NetworkConfig  # noqa: E402
from src.detector_tracker import TrackObservation  # noqa: E402
from src.floor_map.building import Building, Camera, Floor, Recording  # noqa: E402
from src.global_association import AgglomerativeGlobalTracker  # noqa: E402
from src.track_database import EmbeddingSample, LocalTrack  # noqa: E402
from src.utils.common import l2_normalize  # noqa: E402

OUTER = [[0, 0], [10, 0], [10, 5], [0, 5], [0, 0]]
WALL_WITH_DOOR = [[[5, 0], [5, 2]], [[5, 3], [5, 5]]]
CONFIG = NetworkConfig(min_points=1)


def building(cam_b_floor_scale: float = 0.1) -> Building:
    H = np.diag([0.1, 0.1, 1.0])
    H_b = np.diag([cam_b_floor_scale, cam_b_floor_scale, 1.0])
    return Building("test", {"1": Floor(walls=[OUTER, *WALL_WITH_DOOR])}, {
        "a": Camera("a", "1", [100, 100], H.tolist(), None,
                    Recording("2020-01-01T00:00:00", 2.0)),
        "b": Camera("b", "1", [100, 100], H_b.tolist(), None,
                    Recording("2020-01-01T00:00:10", 1.0)),
    })


def network(**kwargs) -> CameraNetwork:
    return CameraNetwork(building(**kwargs), {"a": (100, 100), "b": (100, 100)}, CONFIG)


def walk(camera: str, track_id: int, frames: range, start_xy, end_xy,
         vector: np.ndarray | None = None) -> LocalTrack:
    """A person walking in a straight line, one box per frame (time = video clock)."""
    frames = list(frames)
    path = np.linspace(start_xy, end_xy, len(frames))
    track = LocalTrack(camera, track_id, frames[0], frames[-1], 0.0, 0.0)
    for frame, (x, y) in zip(frames, path):
        u, v = 10 * x, 10 * y  # foot pixel
        track.observations[frame] = TrackObservation(
            camera, frame, 0.0, track_id, (int(u - 3), int(v - 15), int(u + 3), int(v)), 0.9)
    track.num_frames = len(frames)
    vector = np.ones(8, np.float32) if vector is None else vector
    track.embedding_samples = [EmbeddingSample(f, 0.0, (0, 0, 6, 15), 0.9, l2_normalize(vector))
                               for f in frames[:3]]
    track.finalize()
    return track


def judge(net: CameraNetwork, a: LocalTrack, b: LocalTrack) -> tuple[bool, float]:
    forbidden, bonus = net([a, b])
    return bool(forbidden[0, 1]), float(bonus[0, 1])


def test_common_clock() -> None:
    net = network()
    assert net.time("a", 4) == 2.0
    assert net.time("b", 4) == 14.0  # starts 10 s later, 1 FPS
    track = net.retime(walk("b", 1, range(4, 9), (6, 1), (7, 1)))
    assert (track.start_time, track.end_time) == (14.0, 18.0)


def test_impossible_transit_is_forbidden() -> None:
    # Leaves camera a at (1, 1) at t = 5 s, "appears" at (9, 4) one second later.
    a = walk("a", 1, range(0, 11), (1, 4), (1, 1))
    b = walk("b", 1, range(-4, 0), (9, 4), (9, 3))  # b frame -4 = t 6 s
    forbidden, bonus = judge(network(), a, b)
    assert forbidden and bonus == 0.0


def test_direct_transit_gets_bonus() -> None:
    # Walks to the door in camera a, appears just behind it in camera b.
    a = walk("a", 1, range(0, 11), (2, 2.5), (4.5, 2.5))  # until t = 5 s
    b = walk("b", 1, range(-3, 2), (5.5, 2.5), (8, 2.5))  # from t = 7 s
    forbidden, bonus = judge(network(), a, b)
    assert not forbidden and np.isclose(bonus, CONFIG.bonus_weight)


def test_long_gap_is_neutral_not_forbidden() -> None:
    a = walk("a", 1, range(0, 11), (2, 2.5), (4.5, 2.5))  # until t = 5 s
    b = walk("b", 1, range(100, 105), (5.5, 2.5), (8, 2.5))  # from t = 110 s
    forbidden, bonus = judge(network(), a, b)
    assert not forbidden and bonus < 1e-3


def test_seen_together_in_two_places_is_forbidden() -> None:
    a = walk("a", 1, range(20, 41), (1, 1), (1, 4))  # t 10..20 s, left room
    b = walk("b", 1, range(0, 11), (9, 1), (9, 4))  # t 10..20 s, right room
    forbidden, _ = judge(network(), a, b)
    assert forbidden


def test_seen_together_in_one_place_gets_bonus() -> None:
    a = walk("a", 1, range(20, 41), (1, 1), (4, 4))
    b = walk("b", 1, range(0, 11), (1, 1), (4, 4))
    forbidden, bonus = judge(network(), a, b)
    assert not forbidden and np.isclose(bonus, CONFIG.bonus_weight)


def test_broken_homography_gives_no_evidence() -> None:
    # Camera b's homography puts every foot outside the building: untrusted.
    net = network(cam_b_floor_scale=1.0)
    a = walk("a", 1, range(20, 41), (1, 1), (1, 4))
    b = walk("b", 1, range(0, 11), (9, 1), (9, 4))
    forbidden, bonus = judge(net, a, b)
    assert not forbidden and bonus == 0.0
    assert not net.reliable["b"]


def test_walking_distance_goes_through_the_door() -> None:
    net = network()
    d = net.walking_distance("1", np.array([[2.0, 1.0]]), np.array([[8.0, 1.0]]))[0, 0]
    assert d > 6.5, d  # straight line is 6 m; the door is at y = 2..3


def test_network_blocks_merge_in_clustering() -> None:
    # Identical appearance, but the network says the walk is impossible.
    net = network()
    a = net.retime(walk("a", 1, range(0, 11), (1, 4), (1, 1)))
    b = net.retime(walk("b", 1, range(-4, 0), (9, 4), (9, 3)))
    merged = AgglomerativeGlobalTracker(0.5, 30, False).assign([a, b])
    assert len(merged.global_tracks) == 1
    blocked = AgglomerativeGlobalTracker(0.5, 30, False, pair_prior=net).assign([a, b])
    assert len(blocked.global_tracks) == 2


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"PASS {name}")
