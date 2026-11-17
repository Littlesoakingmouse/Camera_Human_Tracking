"""Building-wide trajectories from pipeline tracks.

Usage (HDA benchmark run of v3.0):
    python -m src.floor_map.hda                      # once: data/maps/hda_building.json
    python -m src.floor_map.run \\
        --tracks benchmarks/runs/v3.0/pipeline/frame_tracks.csv \\
        --hda-dataset data/benchmark/hda/dataset.json --out outputs_floor_map --video

Outputs in ``--out``:
    trajectories.csv           one row per person per time: observed / predicted / lost
    camera_quality.csv         per camera: share of foot points on the floor, reliable, coverage
    floor_<id>_trajectories.png
    floor_map.mp4              (with --video)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .building import Building
from .localize import LocalizerConfig, add_times, localize
from .render import summary_images, timeline_video
from .tracker import BuildingTracker, TrackerConfig
from .world import build_world


def load_tracks(path: Path) -> pd.DataFrame:
    tracks = pd.read_csv(path)
    tracks = tracks[tracks.global_id > 0]  # 0 = filtered as noise by the pipeline
    return tracks[["camera_id", "frame_index", "global_id", "x", "y", "w", "h"]]


def processed_cameras(building: Building, sizes: dict[str, tuple[int, int]]):
    """Cameras rescaled to the resolution the pipeline actually processed."""
    return {cid: (cam.rescaled(*sizes[cid]) if cid in sizes else cam)
            for cid, cam in building.cameras.items()}


def run(building: Building, tracks: pd.DataFrame, sizes: dict[str, tuple[int, int]],
        frame_counts: dict[str, int], tracker_config: TrackerConfig = TrackerConfig(),
        localizer_config: LocalizerConfig = LocalizerConfig()):
    cameras = processed_cameras(building, sizes)
    located = localize(add_times(tracks, building), cameras, localizer_config)
    world, quality = build_world(building, cameras, located, frame_counts)
    end = max(times[-1] for times in world.camera_frames.values())
    table, clouds = BuildingTracker(world, tracker_config).run(located, end_time=end)
    return located, world, quality, table, clouds


def _overrides(cls, items: list[str]):
    known = {f.name: f.type for f in fields(cls)}
    values = {}
    for item in items:
        key, value = item.split("=", 1)
        if key in known:
            values[key] = type(getattr(cls(), key))(json.loads(value))
    return cls(**values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--building", default="data/maps/hda_building.json")
    parser.add_argument("--tracks", required=True, help="frame_tracks.csv from the pipeline")
    parser.add_argument("--hda-dataset", help="dataset.json of the HDA benchmark (sizes, frames)")
    parser.add_argument("--out", default="outputs_floor_map")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="TrackerConfig / LocalizerConfig fields, e.g. use_negative=false")
    args = parser.parse_args()

    building = Building.load(Path(args.building))
    tracks = load_tracks(Path(args.tracks))
    sizes, frames = {}, {}
    if args.hda_dataset:
        info = json.loads(Path(args.hda_dataset).read_text())["cameras"]
        sizes = {c: (v["width"], v["height"]) for c, v in info.items()}
        frames = {c: v["frames"] for c, v in info.items() if c in set(tracks.camera_id)}
    else:
        frames = (tracks.groupby("camera_id").frame_index.max() + 1).to_dict()
    tracker_config = _overrides(TrackerConfig, args.set)
    localizer_config = _overrides(LocalizerConfig, args.set)
    located, world, quality, table, clouds = run(
        building, tracks, sizes, frames, tracker_config, localizer_config)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "trajectories.csv", index=False)
    quality.to_csv(out / "camera_quality.csv", index=False)
    np.savez_compressed(out / "prediction_clouds.npz",
                        **{str(k): v for k, v in clouds.items()})
    images = summary_images(building, world, table, out)
    print(quality.to_string(index=False))
    counts = table.state.value_counts().to_dict() if not table.empty else {}
    print(f"\n{table.global_id.nunique()} people, rows by state: {counts}")
    print("images:", *images, sep="\n  ")
    if args.video:
        starts = [building.cameras[c].recording.start_seconds() for c in frames]
        video = timeline_video(building, world, table, clouds, out / "floor_map.mp4",
                               start_clock=min(starts))
        print("video:", video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
