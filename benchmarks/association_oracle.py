"""Diagnose cross-camera association against HDA ground truth.

Runs the pipeline on cached inference up to the global association, labels each
camera identity (CID) with the ground-truth person it mostly covers, and reports
how well a pairwise score separates same-person from different-person CID pairs
in different cameras. This isolates the association stage from detection and
tracking errors and shows *why* a matching change helps or hurts.

Usage:
    python -m benchmarks.association_oracle --run v3.0 [--set KEY=VALUE ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATASET = PROJECT_ROOT / "data" / "benchmark" / "hda"


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one xywh box against (N, 4) xywh boxes."""
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[0] + a[2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[1] + a[3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (a[2] * a[3] + b[:, 2] * b[:, 3] - inter)


def label_tracks(tracks: list, min_iou: float = 0.5) -> dict[tuple[str, int], int]:
    """Ground-truth person covering most frames of each track (-1 = none)."""
    gt_by_camera = {}
    labels: dict[tuple[str, int], int] = {}
    for track in tracks:
        if track.camera_id not in gt_by_camera:
            gt = pd.read_csv(DATASET / track.camera_id / "gt.csv")
            gt_by_camera[track.camera_id] = {f: g for f, g in gt[~gt["ignore"]].groupby("frame")}
        frames = gt_by_camera[track.camera_id]
        votes: dict[int, int] = {}
        for frame, observation in track.observations.items():
            boxes = frames.get(frame)
            if boxes is None:
                continue
            x1, y1, x2, y2 = observation.bbox
            overlaps = iou(np.array([x1, y1, x2 - x1, y2 - y1], float),
                           boxes[["x", "y", "w", "h"]].to_numpy(float))
            best = int(np.argmax(overlaps))
            if overlaps[best] >= min_iou:
                person = int(boxes.iloc[best]["person_id"])
                votes[person] = votes.get(person, 0) + 1
        labels[track.key] = max(votes, key=votes.get) if votes else -1
    return labels


def capture_candidates(config: dict[str, Any]) -> tuple[Any, list]:
    """Run the pipeline (cached inference) and capture the association input."""
    from src.pipeline import MultiCameraTrackingPipeline

    captured: dict[str, Any] = {}
    original = MultiCameraTrackingPipeline._associate

    def spy(self, tracks, matching_cfg, *args, **kwargs):
        captured["tracks"] = tracks
        captured["pipeline"] = self
        captured["args"] = args
        return original(self, tracks, matching_cfg, *args, **kwargs)

    MultiCameraTrackingPipeline._associate = spy
    try:
        MultiCameraTrackingPipeline(config).run()
    finally:
        MultiCameraTrackingPipeline._associate = original
    return captured["pipeline"], sorted(captured["tracks"], key=lambda t: t.key)


def separation(score: np.ndarray, same: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    pos, neg = score[valid & same], score[valid & ~same]
    if not len(pos) or not len(neg):
        return {}
    # AUC: probability that a same-person pair outranks a different-person pair.
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    auc = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    thresholds = np.linspace(0.3, 0.95, 66)
    f1 = [2 * (pos >= t).sum() / ((pos >= t).sum() + (neg >= t).sum() + len(pos)) for t in thresholds]
    best = int(np.argmax(f1))
    return {"pairs_same": len(pos), "pairs_diff": len(neg), "auc": auc,
            "same_median": float(np.median(pos)), "diff_p95": float(np.quantile(neg, 0.95)),
            "best_threshold": float(thresholds[best]), "best_pair_f1": float(f1[best])}


def oracle_scores(config: dict[str, Any], tracks: list, labels: dict) -> list[dict[str, Any]]:
    """MTMC score when the association stage is replaced by ground truth.

    ``one CID per camera``: perfect cross-camera grouping that still obeys the
    cannot-link rule (a person's other CIDs in a camera stay separate). This is
    the ceiling of any change to the cross-camera stage alone.
    ``all CIDs``: also merges same-camera fragments: the ceiling once
    intra-camera stitching is perfect too.
    """
    from benchmarks.run_benchmark import score
    from src.global_tracker import GlobalAssignment
    from src.pipeline import MultiCameraTrackingPipeline

    def assignment(groups: dict[Any, list]) -> GlobalAssignment:
        ordered = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])
        global_tracks = {gid: g for gid, g in enumerate(ordered, start=1)}
        return GlobalAssignment({k: gid for gid, g in global_tracks.items() for k in g},
                                global_tracks, {}, [])

    by_key = {t.key: t for t in tracks}
    variants = {}
    groups: dict[Any, list] = {}
    for key, person in labels.items():
        groups.setdefault(person if person >= 0 else ("none", key), []).append(key)
    variants["all CIDs"] = groups
    strict: dict[Any, list] = {}
    for person, keys in groups.items():
        best: dict[str, Any] = {}
        for key in keys:
            if key[0] not in best or by_key[key].num_frames > by_key[best[key[0]]].num_frames:
                best[key[0]] = key
        strict[person] = list(best.values())
        for key in keys:
            if key not in best.values():
                strict[("extra", key)] = [key]
    variants["one CID per camera"] = strict

    rows = []
    original = MultiCameraTrackingPipeline._associate
    out = Path(config["output"]["output_directory"])
    try:
        for name, grouping in variants.items():
            MultiCameraTrackingPipeline._associate = (
                lambda self, tracks, cfg, *a, _g=grouping, **k: assignment(_g))
            MultiCameraTrackingPipeline(config).run()
            pred = pd.read_csv(out / "frame_tracks.csv").rename(columns={
                "camera_id": "camera", "frame_index": "frame", "global_id": "id",
                "confidence": "conf"})[["camera", "frame", "id", "x", "y", "w", "h", "conf"]]
            mtmc = score(pred, sorted(pred.camera.unique()))["mtmc"]
            rows.append({"oracle": name, "MTMC IDF1": mtmc["IDF1"], "HOTA": mtmc["HOTA"]})
    finally:
        MultiCameraTrackingPipeline._associate = original
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="v3.0", help="benchmark run whose config.yaml to use")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--ceiling", action="store_true",
                        help="also score ground-truth association (upper bound)")
    args = parser.parse_args()
    run_dir = PROJECT_ROOT / "benchmarks" / "runs" / args.run
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    config["_project_root"] = PROJECT_ROOT
    config["cache"] = {"enabled": True,
                       "directory": str(PROJECT_ROOT / "benchmarks" / "runs" / "_cache")}
    config["output"]["output_directory"] = str(PROJECT_ROOT / "benchmarks" / "runs" / "_oracle")
    for item in args.set:
        dotted, value = item.split("=", 1)
        node = config
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = yaml.safe_load(value)

    from src.global_association import pairwise_similarity

    pipeline, tracks = capture_candidates(config)
    labels = label_tracks(tracks)
    person = np.array([labels[t.key] for t in tracks])
    cameras = np.array([t.camera_id for t in tracks])
    same = (person[:, None] == person[None, :]) & (person[:, None] >= 0)
    upper = np.triu(np.ones((len(tracks),) * 2, bool), 1)
    valid = upper & (cameras[:, None] != cameras[None, :]) & (person[:, None] >= 0) & (person[None, :] >= 0)
    print(f"{len(tracks)} CIDs, {np.mean(person >= 0):.0%} labelled, "
          f"{len(set(person[person >= 0]))} people")
    matching = config["matching"]
    rows = []
    for debias in sorted({0.0, float(matching.get("camera_debias", 0.0)), 0.5, 1.0}):
        sim = pairwise_similarity(tracks, matching.get("similarity_mode", "set_topk"),
                                  float(matching.get("top_fraction", 0.25)), camera_debias=debias)
        rows.append({"score": f"appearance debias={debias}", **separation(sim, same, valid & np.isfinite(sim))})
    prior = pipeline.__dict__.get("last_pair_prior")
    if prior is not None:
        forbidden, bonus = prior
        sim = pairwise_similarity(tracks, matching.get("similarity_mode", "set_topk"),
                                  float(matching.get("top_fraction", 0.25)),
                                  camera_debias=float(matching.get("camera_debias", 0.0)))
        rows.append({"score": "appearance + network bonus",
                     **separation(sim + bonus, same, valid & np.isfinite(sim) & ~forbidden)})
        print(f"network forbids {int((forbidden & valid & same).sum())} same-person pairs (wrong) "
              f"and {int((forbidden & valid & ~same).sum())} different-person pairs (right)")
        print(f"bonus > 0 on {int((bonus > 0)[valid & same].sum())} same / "
              f"{int((bonus > 0)[valid & ~same].sum())} different pairs")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.ceiling:
        print(pd.DataFrame(oracle_scores(config, tracks, labels)).to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
