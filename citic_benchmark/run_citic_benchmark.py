"""Run one pipeline version on the CITIC-MTMC benchmark and score it.

Usage:
    python citic_benchmark/run_citic_benchmark.py --name v4.0 --capture capture1
    python citic_benchmark/run_citic_benchmark.py --name v2.1 --code-dir .versions/v2.1 --capture capture1
    python citic_benchmark/run_citic_benchmark.py --name v4-refined --capture capture1 \
        --set reid.model_path=models/reid/osnet_ain_hda_finetuned.pth
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

OUT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(OUT_ROOT))

from metrics_floor import evaluate  # noqa: E402
from src.floor_map.building import Building  # noqa: E402

DEFAULT_CITIC_ROOT = Path(
    r"E:\computerVision\citic-mtmc-dataset-v2025-11-03_lfs\GTEC-UDC-citic-mtmc-dataset-7b2f3a6"
)
CAMERAS = ["HallSeg", "HallWide", "PC", "PF", "Showroom"]
CAMERA_KEY_STRIDE = 10 ** 7


class PeakMemory:
    def __init__(self, interval: float = 0.5) -> None:
        import psutil
        self._process = psutil.Process()
        self._interval = interval
        self._stop = threading.Event()
        self.peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._process.memory_info().rss)
            self._stop.wait(self._interval)

    def __enter__(self) -> "PeakMemory":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join()


def build_config(
    code_dir: Path,
    run_dir: Path,
    citic_root: Path,
    capture: str,
    cameras: list[str],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    with (code_dir / "configs" / "config.yaml").open(encoding="utf-8") as stream:
        config = copy.deepcopy(yaml.safe_load(stream))

    config["detector"]["model_path"] = str(PROJECT_ROOT / config["detector"]["model_path"])
    config["reid"]["model_path"] = str(PROJECT_ROOT / config["reid"]["model_path"])
    config["tracker"]["config_path"] = str(code_dir / config["tracker"]["config_path"])

    video_root = OUT_ROOT / "videos_5fps" / capture
    config["video"] = {
        camera: {
            "id": camera,
            "path": str(video_root / f"{camera}.mp4"),
            "time_offset_seconds": 0,
        }
        for camera in cameras
    }
    # Keep batch_size modest (4) to avoid RAM OOM on 1080p frames
    if "batch_size" in config.get("detector", {}):
        config["detector"]["batch_size"] = min(int(config["detector"]["batch_size"]), 4)
    output = config.setdefault("output", {})
    output.update({
        "output_directory": str(run_dir / "pipeline"),
        "save_crops": False,
        "save_local_tracking_video": False,
        "save_global_tracking_video": False,
    })

    building_path = OUT_ROOT / "citic_building.json"
    if "camera_network" in config and building_path.is_file():
        config["camera_network"]["building_path"] = str(building_path)
        # Per config.yaml guidance: leave time_constraint off when camera_network is active
        if config["camera_network"].get("enabled", False):
            config["matching"]["use_time_constraint"] = False
    else:
        # Synchronized 25 FPS cameras: keep time constraint enabled for v1.0-v3.0
        config["matching"]["use_time_constraint"] = True

    for dotted, value in overrides.items():
        node = config
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value

    # Resolve relative paths in overrides
    for section, key in [("detector", "model_path"), ("reid", "model_path")]:
        p = Path(config[section][key])
        if not p.is_absolute():
            config[section][key] = str(PROJECT_ROOT / p)
    tracker_path = Path(config["tracker"]["config_path"])
    if not tracker_path.is_absolute():
        config["tracker"]["config_path"] = str(code_dir / tracker_path)
    return config


def per_frame_predictions(pipeline: Any, output_dir: Path) -> pd.DataFrame:
    frame_tracks = output_dir / "frame_tracks.csv"
    if frame_tracks.exists():
        pred = pd.read_csv(frame_tracks).rename(columns={
            "camera_id": "camera", "frame_index": "frame", "global_id": "id",
            "confidence": "conf",
        })
        return pred[["camera", "frame", "id", "x", "y", "w", "h", "conf"]]

    global_tracks = pd.read_csv(output_dir / "global_tracks.csv")
    by_segment = "start_frame" in global_tracks.columns
    lookup: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for row in global_tracks.itertuples(index=False):
        start = int(row.start_frame) if by_segment else -1
        end = int(row.end_frame) if by_segment else 1 << 40
        lookup.setdefault((row.camera_id, int(row.local_track_id)), []).append(
            (start, end, int(row.global_id))
        )
    rows = []
    for camera_id, frames in pipeline.observations.items():
        for frame_index, observations in frames.items():
            for obs in observations:
                spans = lookup.get((camera_id, obs.local_track_id))
                if not spans:
                    continue
                gid = next((g for s, e, g in spans if s <= frame_index <= e), None)
                if gid is None:
                    gid = min(spans, key=lambda span: min(abs(span[0] - frame_index),
                                                           abs(span[1] - frame_index)))[2]
                if gid == 0:
                    continue
                x1, y1, x2, y2 = obs.bbox
                rows.append((camera_id, frame_index, gid, x1, y1, x2 - x1, y2 - y1,
                             obs.confidence))
    pred = pd.DataFrame(rows, columns=["camera", "frame", "id", "x", "y", "w", "h", "conf"])
    return (pred.sort_values("conf", ascending=False)
            .drop_duplicates(["camera", "frame", "id"])
            .sort_values(["camera", "frame", "id"]).reset_index(drop=True))


def project_predictions_to_floor(pred: pd.DataFrame, building: Building) -> pd.DataFrame:
    """Project each predicted 2D box foot point onto the CITIC floor (px, py)."""
    out_parts = []
    for cam_name, group in pred.groupby("camera", sort=False):
        cam = building.cameras[cam_name]
        w_img, h_img = cam.image_size
        x = group["x"].to_numpy(float)
        y = group["y"].to_numpy(float)
        bw = group["w"].to_numpy(float)
        bh = group["h"].to_numpy(float)
        u = x + bw / 2.0
        v = y + bh
        # Compensate bottom-truncated boxes using aspect ratio 0.41
        trunc = v >= (h_img - 2.0)
        if np.any(trunc):
            est_h = np.maximum(bh[trunc], bw[trunc] / 0.41)
            v[trunc] = y[trunc] + est_h
        xy = cam.to_floor(np.c_[u, v])
        g = group.copy()
        g["px"] = xy[:, 0]
        g["py"] = xy[:, 1]
        out_parts.append(g)
    if not out_parts:
        return pred.assign(px=np.nan, py=np.nan)
    return pd.concat(out_parts, ignore_index=True)


def score(pred: pd.DataFrame, capture: str, cameras: list[str], building: Building) -> dict[str, Any]:
    pred_floor = project_predictions_to_floor(pred, building)
    gt_dir = OUT_ROOT / "gt" / capture
    per_camera: dict[str, dict[str, float]] = {}
    gt_parts, pred_parts = [], []
    for index, camera in enumerate(cameras):
        gt = pd.read_csv(gt_dir / f"{camera}.csv")
        cam_pred = pred_floor[pred_floor["camera"] == camera]
        per_camera[camera] = evaluate(gt, cam_pred)
        offset = index * CAMERA_KEY_STRIDE
        gt_parts.append(gt.assign(frame=gt["frame"] + offset))
        pred_parts.append(cam_pred.assign(frame=cam_pred["frame"] + offset))

    mtmc = evaluate(pd.concat(gt_parts, ignore_index=True),
                    pd.concat(pred_parts, ignore_index=True))
    keys = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "Precision", "Recall", "LocErr_m"]
    mean = {key: float(np.mean([m[key] for m in per_camera.values()])) for key in keys}
    for key in ["TP", "FP", "FN", "IDSW", "Frag", "GT_IDs", "Pred_IDs"]:
        mean[key] = int(sum(m[key] for m in per_camera.values()))
    return {"per_camera": per_camera, "per_camera_mean": mean, "mtmc": mtmc}


def git_describe(code_dir: Path) -> str:
    try:
        return subprocess.run(["git", "describe", "--tags", "--always", "--dirty"],
                              cwd=code_dir, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--capture", default="capture1", choices=["capture1", "capture2"])
    parser.add_argument("--code-dir", default=str(PROJECT_ROOT))
    parser.add_argument("--citic-root", type=Path, default=DEFAULT_CITIC_ROOT)
    parser.add_argument("--cameras", nargs="+", default=CAMERAS)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    code_dir = Path(args.code_dir).resolve()
    run_dir = OUT_ROOT / "runs" / args.capture / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    overrides = {k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in args.set)}
    building = Building.load(OUT_ROOT / "citic_building.json")

    if args.score_only:
        pred = pd.read_csv(run_dir / "predictions.csv")
        performance = json.loads((run_dir / "result.json").read_text())["performance"]
    else:
        config = build_config(code_dir, run_dir, args.citic_root, args.capture, args.cameras, overrides)
        config["cache"] = {"enabled": False, "directory": str(run_dir / "_cache")}
        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        sys.path.insert(0, str(code_dir))
        for module in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
            del sys.modules[module]
        common = importlib.import_module("src.utils.common")
        pipeline_module = importlib.import_module("src.pipeline")
        import torch

        loaded = common.load_config(config_path)
        stage = {"detect_track_reid": 0.0}
        original = pipeline_module.MultiCameraTrackingPipeline._process_camera

        def timed(self: Any, camera: dict[str, Any]) -> None:
            import gc
            clock = time.perf_counter()
            original(self, camera)
            stage["detect_track_reid"] += time.perf_counter() - clock
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pipeline_module.MultiCameraTrackingPipeline._process_camera = timed
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with PeakMemory() as memory:
            clock = time.perf_counter()
            pipeline = pipeline_module.MultiCameraTrackingPipeline(loaded)
            setup = time.perf_counter() - clock
            clock = time.perf_counter()
            pipeline.run()
            total = time.perf_counter() - clock

        frames = 0
        video_root = OUT_ROOT / "videos_5fps" / args.capture
        for c in args.cameras:
            cap = cv2.VideoCapture(str(video_root / f"{c}.mp4"))
            frames += int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

        pred = per_frame_predictions(pipeline, Path(loaded["output"]["output_directory"]))
        pred.to_csv(run_dir / "predictions.csv", index=False)
        performance = {
            "frames": frames,
            "model_load_seconds": setup,
            "total_seconds": total,
            "detect_track_reid_seconds": stage["detect_track_reid"],
            "association_seconds": total - stage["detect_track_reid"],
            "fps_end_to_end": frames / max(total, 1e-9),
            "fps_detect_track_reid": frames / max(stage["detect_track_reid"], 1e-9),
            "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated() / 2 ** 20
                                   if torch.cuda.is_available() else 0.0),
            "peak_ram_mb": memory.peak / 2 ** 20,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
        }

    metrics = score(pred, args.capture, args.cameras, building)
    result = {
        "name": args.name,
        "dataset": f"CITIC-MTMC/{args.capture}",
        "git": git_describe(code_dir),
        "cameras": args.cameras,
        "overrides": overrides,
        "metrics": metrics,
        "performance": performance,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    res_dir = OUT_ROOT / "results" / args.capture
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"{args.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    m = metrics["mtmc"]
    pc = metrics["per_camera_mean"]
    print(
        f"\n[{args.capture} | {args.name}] MTMC IDF1={m['IDF1']*100:.1f}  "
        f"IDP={m['IDP']*100:.1f}  IDR={m['IDR']*100:.1f}  HOTA={m['HOTA']*100:.1f}  "
        f"AssA={m['AssA']*100:.1f}  Pred_IDs={m['Pred_IDs']}/{m['GT_IDs']} | "
        f"PerCam MOTA={pc['MOTA']*100:.1f}  IDSW={pc['IDSW']}  LocErr={pc['LocErr_m']:.2f}m | "
        f"Time={performance['total_seconds']:.1f}s ({performance['fps_end_to_end']:.1f} FPS)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
