"""Model-free test for constrained agglomerative global association."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.global_association import AgglomerativeGlobalTracker, pairwise_similarity  # noqa: E402
from src.track_database import EmbeddingSample, LocalTrack  # noqa: E402
from src.utils.common import l2_normalize  # noqa: E402


def make_track(camera: str, track_id: int, vectors: list[np.ndarray],
               start: float = 0.0) -> LocalTrack:
    track = LocalTrack(camera, track_id, 0, 10, start, start + 1.0)
    track.embedding_samples = [
        EmbeddingSample(i, start, (0, 0, 10, 20), 0.9, l2_normalize(v))
        for i, v in enumerate(vectors)
    ]
    track.num_frames = 10
    track.finalize()
    return track


def basis(index: int, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = np.zeros(16, dtype=np.float32)
    vector[index] = 1.0
    return vector + noise * rng.standard_normal(16).astype(np.float32)


def test_clusters_same_person_across_cameras() -> None:
    tracks = [
        make_track("cam1", 1, [basis(0, 0.1, s) for s in range(3)]),
        make_track("cam2", 1, [basis(0, 0.1, s + 10) for s in range(3)]),
        make_track("cam3", 1, [basis(0, 0.1, s + 20) for s in range(3)]),
        make_track("cam1", 2, [basis(5, 0.1, s + 30) for s in range(3)]),
        make_track("cam2", 2, [basis(5, 0.1, s + 40) for s in range(3)]),
    ]
    result = AgglomerativeGlobalTracker(0.7, 30, False).assign(tracks)
    gid = result.key_to_global_id
    assert gid[("cam1", 1)] == gid[("cam2", 1)] == gid[("cam3", 1)]
    assert gid[("cam1", 2)] == gid[("cam2", 2)]
    assert gid[("cam1", 1)] != gid[("cam1", 2)]
    assert len(result.global_tracks) == 2


def test_same_camera_never_merged() -> None:
    tracks = [make_track("cam1", 1, [basis(0)]), make_track("cam1", 2, [basis(0)])]
    result = AgglomerativeGlobalTracker(0.5, 30, False).assign(tracks)
    assert len(result.global_tracks) == 2


def test_bridge_does_not_chain() -> None:
    # B sits between A and C; A and C are dissimilar. Average linkage must not
    # put all three together even though A~B and B~C pass the threshold.
    a = basis(0)
    c = basis(1)
    b = l2_normalize(a + c)
    tracks = [make_track("cam1", 1, [a]), make_track("cam2", 1, [b]),
              make_track("cam3", 1, [c])]
    result = AgglomerativeGlobalTracker(0.7, 30, False, "descriptor").assign(tracks)
    assert len(result.global_tracks) == 2, result.global_tracks


def test_time_constraint() -> None:
    tracks = [make_track("cam1", 1, [basis(0)], start=0.0),
              make_track("cam2", 1, [basis(0)], start=500.0)]
    assert len(AgglomerativeGlobalTracker(0.7, 30, True).assign(tracks).global_tracks) == 2
    assert len(AgglomerativeGlobalTracker(0.7, 30, False).assign(tracks).global_tracks) == 1


def test_set_similarity_prefers_closest_views() -> None:
    front, back = basis(0), basis(1)
    person_cam1 = make_track("cam1", 1, [front, back])
    person_cam2 = make_track("cam2", 1, [front])
    sims = pairwise_similarity([person_cam1, person_cam2], "set_topk", top_fraction=0.5)
    descriptor = pairwise_similarity([person_cam1, person_cam2], "descriptor")
    assert sims[0, 1] > descriptor[0, 1]


def test_reentry_through_other_camera() -> None:
    # v4.0: a person leaves cam1, is seen by cam2, comes back into cam1.
    def at(track: LocalTrack, frames: range) -> LocalTrack:
        track.start_frame, track.end_frame = frames[0], frames[-1]
        track.observations = {f: None for f in frames}
        return track

    first = at(make_track("cam1", 1, [basis(0, 0.1, 1)]), range(0, 10))
    middle = at(make_track("cam2", 1, [basis(0, 0.1, 2)]), range(0, 30))
    back = at(make_track("cam1", 2, [basis(0, 0.1, 3)]), range(20, 30))
    tracks = [first, middle, back]
    forbid = AgglomerativeGlobalTracker(0.7, 30, False).assign(tracks)
    assert len(forbid.global_tracks) == 2  # v3.0: the second cam1 visit is a new person
    disjoint = AgglomerativeGlobalTracker(0.7, 30, False, same_camera="disjoint").assign(tracks)
    assert len(disjoint.global_tracks) == 1


def test_same_camera_same_frame_never_merged() -> None:
    a = make_track("cam1", 1, [basis(0)])
    b = make_track("cam1", 2, [basis(0)])
    a.observations = {f: None for f in range(0, 10)}
    b.observations = {f: None for f in range(5, 15)}
    b.start_frame, b.end_frame = 5, 15
    result = AgglomerativeGlobalTracker(0.5, 30, False, same_camera="disjoint").assign([a, b])
    assert len(result.global_tracks) == 2


def test_camera_debias_removes_shared_camera_component() -> None:
    # Every crop of cam1 carries a strong shared component (colour cast). Two
    # different people in cam1 look alike; removing the camera mean separates them.
    cast1, cast2 = 2.0 * basis(10), 2.0 * basis(11)
    p, q = basis(0), basis(1)
    tracks = [make_track("cam1", 1, [p + cast1]), make_track("cam1", 2, [q + cast1]),
              make_track("cam2", 1, [p + cast2]), make_track("cam2", 2, [q + cast2])]
    raw = pairwise_similarity(tracks, "set_topk")
    fixed = pairwise_similarity(tracks, "set_topk", camera_debias=1.0)
    assert raw[0, 1] > raw[0, 2]  # raw: cam1 stranger looks closer than the same person
    assert fixed[0, 2] > fixed[0, 1]  # debiased: the same person in cam2 is closer


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"PASS {name}")
