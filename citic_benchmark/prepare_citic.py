"""Prepare CITIC-MTMC dataset metadata, building map and per-camera floor GT.

Creates:
    citic_benchmark/citic_building.json       Building map (src/floor_map format) for v4.0
    citic_benchmark/gt/<capture>/<cam>.csv    Per-camera visible floor GT (0-based frame)
    citic_benchmark/gt/<capture>/summary.json Dataset summary stats
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.floor_map.building import Building, Camera, Floor, Portal, Recording, Zone
from src.floor_map.grid import build_grid

DEFAULT_CITIC_ROOT = Path(
    r"E:\computerVision\citic-mtmc-dataset-v2025-11-03_lfs\GTEC-UDC-citic-mtmc-dataset-7b2f3a6"
)
CAMERAS = ["HallSeg", "HallWide", "PC", "PF", "Showroom"]


def _split_segment_by_doors(
    p1: tuple[float, float],
    p2: tuple[float, float],
    doors: list[tuple[float, float]],
    door_width: float = 0.9,
) -> list[list[list[float]]]:
    """Split a wall segment p1->p2 around any door points lying on it."""
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return []
    unit = vec / length
    gaps: list[tuple[float, float]] = []
    half = door_width / 2.0
    for dx, dy in doors:
        d = np.array([dx, dy], dtype=float)
        proj = float(np.dot(d - a, unit))
        if -0.2 <= proj <= length + 0.2:
            closest = a + np.clip(proj, 0.0, length) * unit
            if float(np.linalg.norm(d - closest)) < 0.25:
                gaps.append((max(0.0, proj - half), min(length, proj + half)))
    if not gaps:
        return [[[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]]]
    gaps.sort()
    merged: list[tuple[float, float]] = []
    for s, e in gaps:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    segs: list[list[list[float]]] = []
    cur = 0.0
    for s, e in merged:
        if s - cur > 0.05:
            q1 = a + cur * unit
            q2 = a + s * unit
            segs.append([[round(float(q1[0]), 4), round(float(q1[1]), 4)],
                         [round(float(q2[0]), 4), round(float(q2[1]), 4)]])
        cur = e
    if length - cur > 0.05:
        q1 = a + cur * unit
        q2 = b
        segs.append([[round(float(q1[0]), 4), round(float(q1[1]), 4)],
                     [round(float(q2[0]), 4), round(float(q2[1]), 4)]])
    return segs


def build_citic_building(citic_root: Path, target_fps: float = 5.0) -> tuple[Building, dict[str, MplPath]]:
    room_cfg = json.loads((citic_root / "map_config" / "room_map.json").read_text(encoding="utf-8"))
    rooms = [r for r in room_cfg["room_map"] if "rect" in r]
    all_doors: list[tuple[float, float]] = []
    for r in rooms:
        for d in r.get("doors", []):
            all_doors.append((float(d[0]), float(d[1])))
    # Open connection between HA and HA2 at y=5.40, x in [27.33, 30.35]
    # Keep only interior rooms that people can walk in (exclude SG and OUT).
    walkable_rooms = {"PF", "PC", "SH", "HA", "HA2", "HA3", "ESC"}
    walls: list[list[list[float]]] = []
    zones: list[Zone] = []
    for r in rooms:
        name = r["name"]
        if name not in walkable_rooms:
            continue
        (x1, y1), (x2, y2) = r["rect"]
        zones.append(Zone(name=name, polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
        edges = [
            ((x1, y1), (x2, y1)),
            ((x2, y1), (x2, y2)),
            ((x2, y2), (x1, y2)),
            ((x1, y2), (x1, y1)),
        ]
        for p1, p2 in edges:
            # Skip shared open boundary between HA and HA2
            if {name} <= {"HA", "HA2"} and abs(p1[1] - 5.4) < 1e-3 and abs(p2[1] - 5.4) < 1e-3:
                if min(p1[0], p2[0]) >= 27.3 and max(p1[0], p2[0]) <= 30.4:
                    continue
            walls.extend(_split_segment_by_doors(p1, p2, all_doors, door_width=0.9))

    portals: list[Portal] = []
    for item in room_cfg["room_map"]:
        for idx, pt in enumerate(item.get("entry_points", [])):
            portals.append(Portal(name=f"entry_{idx}", kind="exit", at=[float(pt[0]), float(pt[1])]))

    cameras: dict[str, Camera] = {}
    polys: dict[str, MplPath] = {}
    for node_path in sorted(glob.glob(str(citic_root / "map_config" / "Node*.json"))):
        d = json.loads(Path(node_path).read_text(encoding="utf-8"))
        name = d["name"]
        cal = d["calibration"]
        if "homography" in cal:
            H_i2f = np.asarray(cal["homography"], dtype=float)
        else:
            P = np.asarray(cal["intr_mtx"], dtype=float) @ np.asarray(cal["R_t_mat"], dtype=float)
            H_i2f = np.linalg.inv(P[:, [0, 1, 3]])
        H_i2f = H_i2f / H_i2f[2, 2]
        cameras[name] = Camera(
            id=name,
            floor="0",
            image_size=[int(d["image"]["width"]), int(d["image"]["height"])],
            image_to_floor=H_i2f.tolist(),
            position=[float(d["position"][0]), float(d["position"][1])],
            recording=Recording(start_time="2022-01-01T00:00:00", fps=target_fps),
        )
        polys[name] = MplPath(np.asarray(d["visibility_polygon"], dtype=float))

    building = Building(
        name="CITIC",
        floors={"0": Floor(walls=walls, zones=zones, portals=portals)},
        cameras=cameras,
    )
    return building, polys


def extract_subsampled_videos(
    citic_root: Path,
    capture: str,
    out_dir: Path,
    stride: int = 5,
    target_fps: float = 5.0,
) -> dict[str, int]:
    """Subsample 25 FPS CITIC videos to 5 FPS (removes duplicated frames from 10/12.5 FPS cams)."""
    vid_out = out_dir / "videos_5fps" / capture
    vid_out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for cam_name in CAMERAS:
        dst = vid_out / f"{cam_name}.mp4"
        if dst.exists() and dst.stat().st_size > 1024:
            cap = cv2.VideoCapture(str(dst))
            counts[cam_name] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            continue
        src = citic_root / capture / f"{cam_name}.mp4"
        cap = cv2.VideoCapture(str(src))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (w, h))
        idx = 0
        written = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                writer.write(frame)
                written += 1
            idx += 1
        cap.release()
        writer.release()
        counts[cam_name] = written
        print(f"  wrote {dst.name}: {written} frames @ {target_fps} FPS", flush=True)
    return counts


def prepare_capture_gt(
    citic_root: Path,
    capture: str,
    building: Building,
    polys: dict[str, MplPath],
    out_dir: Path,
    stride: int = 5,
) -> dict:
    gt_file = citic_root / f"{capture}_gt.mot.txt"
    gt = pd.read_csv(
        gt_file,
        header=None,
        names=["frame_1b", "id", "x1", "y1", "w", "h", "conf", "gx", "gy", "gz"],
    )
    # MOT file is 1-based; OpenCV / pipeline frame_index is 0-based.
    gt["frame_25"] = gt["frame_1b"].astype(int) - 1
    gt = gt[gt["frame_25"] % stride == 0].copy()
    gt["frame"] = gt["frame_25"] // stride
    cap_out = out_dir / "gt" / capture
    cap_out.mkdir(parents=True, exist_ok=True)

    summary = {"capture": capture, "stride": stride, "fps": 25.0 / stride,
               "total_gt_rows": int(len(gt)), "cameras": {}}
    pts = gt[["gx", "gy"]].to_numpy(float)
    for cam_name in CAMERAS:
        cam = building.cameras[cam_name]
        w, h = cam.image_size
        in_poly = polys[cam_name].contains_points(pts)
        uv = cam.to_image(pts)
        in_img = (
            (~np.isnan(uv[:, 0]))
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
        mask = in_poly & in_img
        cam_gt = gt.loc[mask, ["frame", "id", "gx", "gy"]].copy()
        cam_gt["u"] = uv[mask, 0]
        cam_gt["v"] = uv[mask, 1]
        cam_gt = cam_gt.sort_values(["frame", "id"]).reset_index(drop=True)
        cam_gt.to_csv(cap_out / f"{cam_name}.csv", index=False)
        summary["cameras"][cam_name] = {
            "gt_rows": int(len(cam_gt)),
            "unique_frames": int(cam_gt["frame"].nunique()),
            "ids": [int(x) for x in sorted(cam_gt["id"].unique())],
        }
    (cap_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--citic-root", type=Path, default=DEFAULT_CITIC_ROOT)
    parser.add_argument("--captures", nargs="+", default=["capture1"])
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    target_fps = 25.0 / args.stride
    building, polys = build_citic_building(args.citic_root, target_fps=target_fps)
    building_path = OUT_ROOT / "citic_building.json"
    building.save(building_path)
    print(f"Saved building map: {building_path} (fps={target_fps})")

    grid = build_grid(building.floors["0"])
    print(f"Floor grid shape={grid.shape}, walkable cells={int(grid.walkable.sum())}")
    for cam_name, cam in building.cameras.items():
        print(f"  {cam_name:10s}: sane={cam.homography_sane()}, size={cam.image_size}")

    for cap in args.captures:
        if not (args.citic_root / cap).is_dir() or not list((args.citic_root / cap).glob("*.mp4")):
            print(f"Skipping {cap}: no videos found")
            continue
        print(f"Extracting {target_fps:.1f} FPS videos for {cap}...", flush=True)
        extract_subsampled_videos(args.citic_root, cap, OUT_ROOT, stride=args.stride, target_fps=target_fps)
        summary = prepare_capture_gt(args.citic_root, cap, building, polys, OUT_ROOT, stride=args.stride)
        print(f"{cap}: total_gt_rows={summary['total_gt_rows']}")
        for cam_name, info in summary["cameras"].items():
            print(f"  {cam_name:10s}: {info['gt_rows']:5d} GT rows, {info['unique_frames']:4d} frames, ids={info['ids']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
