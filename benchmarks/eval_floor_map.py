"""Evaluate the floor-map module on HDA ground truth.

Ground-truth boxes and identities are used as input, so the numbers measure the
map module itself, not the person tracker's identity errors.

A. Foot estimation for bottom-truncated boxes: full-body boxes are cut by 20 /
   35 / 50 % from the bottom; the foot found by each method is projected and
   compared with the true foot, in metres.
B. Prediction outside the cameras (leave-one-camera-out): one camera is hidden.
   Whenever a person is in the hidden camera's view, the module only knows the
   other cameras, so it must predict. The error is the distance between the
   predicted and the true floor position, and "hit" means the true position lies
   within 2 standard deviations of the prediction.

Usage:
    python -m benchmarks.eval_floor_map            # prints tables, writes docs/FLOOR_MAP_EVAL.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.floor_map.building import Building
from src.floor_map.localize import LocalizerConfig, add_times, localize
from src.floor_map.run import processed_cameras, run
from src.floor_map.tracker import TrackerConfig

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "benchmark" / "hda"
CAMERAS = ["cam56", "cam57", "cam58", "cam59", "cam60"]


def ground_truth_tracks() -> pd.DataFrame:
    parts = []
    for camera in CAMERAS:
        gt = pd.read_csv(DATASET / camera / "gt.csv")
        gt = gt[~gt.ignore]
        parts.append(pd.DataFrame({
            "camera_id": camera, "frame_index": gt.frame, "global_id": gt.person_id,
            "x": gt.x, "y": gt.y, "w": gt.w, "h": gt.h,
        }))
    return pd.concat(parts, ignore_index=True)


def foot_experiment(building: Building, sizes: dict) -> pd.DataFrame:
    cameras = processed_cameras(building, sizes)
    tracks = ground_truth_tracks()
    tracks = tracks[tracks.camera_id.isin(["cam57", "cam58", "cam60"])]  # good calibration
    truth = localize(tracks, cameras, LocalizerConfig(estimate_truncated_feet=False))
    full = truth[~truth.bottom_cut & ~truth.side_cut & truth.fx.notna()]
    rows = []
    for cut in (0.2, 0.35, 0.5):
        cropped = full.assign(h=full.h * (1 - cut))
        for name, estimate in (("đáy box (cũ)", False), ("ước lượng từ bề rộng", True)):
            cfg = LocalizerConfig(estimate_truncated_feet=estimate)
            # Mark every cropped box as bottom-truncated, as the camera would.
            cam_rows = []
            for camera_id, group in cropped.groupby("camera_id"):
                cam = cameras[camera_id]
                x, y, w, h = (group[c].to_numpy(float) for c in "xywh")
                full_h = np.maximum(h, w / cfg.person_aspect) if estimate else h
                cam_rows.append(cam.to_floor(np.c_[x + w / 2, y + full_h]))
            xy = np.vstack(cam_rows)
            ref = np.vstack([g[["fx", "fy"]].to_numpy() for _, g in full.groupby("camera_id")])
            error = np.linalg.norm(xy - ref, axis=1)
            rows.append({"phần bị cắt": f"{int(cut * 100)} %", "cách tìm chân": name,
                         "sai số trung vị (m)": round(float(np.nanmedian(error)), 2),
                         "sai số p90 (m)": round(float(np.nanpercentile(error, 90)), 2),
                         "số box": int(len(error))})
    return pd.DataFrame(rows)


def prediction_experiment(building: Building, sizes: dict, frames: dict) -> pd.DataFrame:
    tracks = ground_truth_tracks()
    cameras = processed_cameras(building, sizes)
    truth_all = localize(add_times(tracks, building), cameras)
    variants = {
        "đi ngẫu nhiên, không tường, không thông tin âm": TrackerConfig(
            motion="random", use_walls=False, use_negative=False),
        "đi ngẫu nhiên + tường, không thông tin âm": TrackerConfig(
            motion="random", use_negative=False),
        "đi ngẫu nhiên + tường + thông tin âm, không lan tỏa": TrackerConfig(
            motion="random", diffuse_rate=0.0),
        "**mặc định**: đi ngẫu nhiên + tường + thông tin âm + lan tỏa": TrackerConfig(
            motion="random"),
        "đi có đích + tường + thông tin âm + lan tỏa": TrackerConfig(motion="goal"),
    }
    rows = []
    for hidden in ("cam57", "cam58", "cam60"):
        keep = tracks[tracks.camera_id != hidden]
        keep_frames = {c: n for c, n in frames.items() if c != hidden}
        # Ground truth while the person is in the hidden camera (clean feet only).
        target = truth_all[(truth_all.camera_id == hidden) & ~truth_all.bottom_cut
                           & truth_all.fx.notna()]
        for name, config in [("giữ vị trí cuối cùng", None), *variants.items()]:
            _, _, _, table, _ = run(building, keep, sizes, keep_frames,
                                    config or TrackerConfig())
            errors, hits, count, other_floor, lost = [], [], 0, 0, 0
            for gid, group in target.groupby("global_id"):
                person = table[table.global_id == gid]
                if person.empty:
                    continue
                times = person.time.to_numpy()
                for obs in group.itertuples():
                    i = np.searchsorted(times, obs.time, side="right") - 1
                    if i < 0 or obs.time - times[i] > 0.6:
                        continue
                    row = person.iloc[i]
                    if row.state == "lost":
                        lost += 1
                        continue
                    if row.state != "predicted":
                        continue
                    if row.floor != obs.floor:
                        # Went to another floor: HDA has no stairs on its plans, so
                        # this transition cannot be predicted and is reported apart.
                        other_floor += 1
                        continue
                    count += 1
                    if config is None:  # baseline: where the person was last seen
                        seen = person[(person.state == "observed") & (person.time <= obs.time)]
                        if seen.empty:
                            continue
                        guess, spread = seen[["x", "y"]].to_numpy()[-1], np.nan
                    else:
                        guess, spread = np.array([row.x, row.y]), max(row.sx, row.sy)
                    error = float(np.hypot(*(guess - np.array([obs.fx, obs.fy]))))
                    errors.append(error)
                    hits.append(np.nan if np.isnan(spread) else error <= 2 * spread)
            errors = np.array(errors)
            rows.append({
                "camera bị che": hidden, "phương pháp": name, "số lần đo": len(errors),
                "đã sang tầng khác": other_floor, "quá 90 s (lost)": lost,
                "sai số trung vị (m)": round(float(np.median(errors)), 2) if len(errors) else np.nan,
                "trong 2 m": f"{100 * np.mean(errors <= 2):.0f} %" if len(errors) else "-",
                "trong 2σ": (f"{100 * np.nanmean(hits):.0f} %"
                             if len(hits) and not np.all(np.isnan(hits)) else "-"),
            })
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def to_markdown(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |"
    sep = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> int:
    building = Building.load(ROOT / "data" / "maps" / "hda_building.json")
    info = json.loads((DATASET / "dataset.json").read_text())["cameras"]
    sizes = {c: (v["width"], v["height"]) for c, v in info.items()}
    frames = {c: v["frames"] for c, v in info.items()}
    foot = foot_experiment(building, sizes)
    print(foot.to_string(index=False))
    prediction = prediction_experiment(building, sizes, frames)
    print(prediction.to_string(index=False))
    out = ROOT / "docs" / "FLOOR_MAP_EVAL.md"
    out.write_text("\n".join([
        "# Đánh giá module bản đồ (HDA, ground truth)",
        "",
        "> Sinh bởi `python -m benchmarks.eval_floor_map`. Đầu vào là box và danh tính "
        "ground truth của HDA cam56–60, nên số liệu đo riêng module bản đồ, không lẫn lỗi "
        "ghép ID của tracker. Phương pháp ở [FLOOR_MAP.md](FLOOR_MAP.md).",
        "",
        "## A. Tìm điểm chân khi box bị cắt mép dưới",
        "",
        to_markdown(foot),
        "",
        "## B. Dự đoán vị trí khi người ở ngoài mọi camera còn lại",
        "",
        "Chỉ chấm các lần dự đoán cùng tầng với vị trí thật. *Đã sang tầng khác*: người "
        "được thấy lần cuối ở tầng 8 (cam59) rồi xuất hiện ở tầng 7; bản đồ HDA không có "
        "cầu thang nên không dự đoán được, và không được tính vào sai số. *Quá 90 s*: đã "
        "chuyển sang trạng thái `lost`.",
        "",
        to_markdown(prediction),
        "",
    ]), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
