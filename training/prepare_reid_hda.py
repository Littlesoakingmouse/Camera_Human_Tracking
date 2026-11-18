"""Build the HDA re-identification dataset used for fine-tuning OSNet.

Runs on your own machine (it needs the original HDA files). Output:

    data/reid_hda/
        images/<pid>_<camera>_<frame>.jpg   person crops, at most 256 px tall
        meta.csv                            file, pid, label, camera, frame, height, truncated, occluded
        folds.json                          2 identity-disjoint folds + validation ids
    data/kaggle/hda-reid-data.zip           the same folder, ready to upload as a PRIVATE Kaggle dataset

Choices (see the plan in the project report):
- every ``person`` box of all 13 cameras; ``crowd`` / ``personUnk`` are skipped;
- at most one crop per person, per camera, per second (consecutive frames are near duplicates);
- crops shorter than 32 px are dropped (under 1 % of the data); truncated and
  occluded crops are kept and flagged, because they are what the model must learn;
- people are split into 2 folds in a "snake" order over (in benchmark, cameras,
  crops), so both folds have the same number of people, crops, multi-camera people
  and benchmark people. 20 % of each fold's training people are held out for
  early stopping (never the evaluation fold).

Usage:
    python training/prepare_reid_hda.py --hda-root ../HDA_Dataset_V1.3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.hda import iter_seq_jpegs, read_vbb  # noqa: E402

# Frame rate of each camera, read from the clock burnt into the frames
# (cam17/18/40/53/54 assumed equal to the measured cameras of the same system).
FPS = {"cam02": 5, "cam17": 5, "cam18": 5, "cam19": 5, "cam40": 5,
       "cam50": 2, "cam53": 2, "cam54": 2, "cam56": 2, "cam57": 2, "cam58": 2, "cam59": 2,
       "cam60": 1}
BENCHMARK_CAMERAS = {"cam56", "cam57", "cam58", "cam59", "cam60"}


def select_boxes(hda_root: Path, min_height: float) -> pd.DataFrame:
    rows = []
    for path in sorted((hda_root / "hda_annotations").glob("cam*.txt")):
        camera = path.stem
        _, objects = read_vbb(path)
        for obj in objects:
            if not obj.is_person:
                continue
            for k, (box, occluded) in enumerate(zip(obj.boxes, obj.occluded)):
                rows.append((camera, obj.label, obj.start + k, *box, bool(occluded)))
    boxes = pd.DataFrame(rows, columns=["camera", "label", "frame", "x", "y", "w", "h", "occluded"])
    boxes = boxes[boxes.h >= min_height]
    boxes["second"] = (boxes.frame / boxes.camera.map(FPS)).astype(int)
    # One crop per person, camera and second: keep the tallest (most detail).
    boxes = (boxes.sort_values("h", ascending=False)
             .drop_duplicates(["camera", "label", "second"])
             .sort_values(["camera", "frame"]).reset_index(drop=True))
    return boxes


def make_folds(meta: pd.DataFrame, val_share: float, seed: int) -> dict:
    per = meta.groupby("pid").agg(crops=("file", "size"), cameras=("camera", "nunique"),
                                  bench=("camera", lambda s: bool(set(s) & BENCHMARK_CAMERAS)))
    per = per.sort_values(["bench", "cameras", "crops"], ascending=False)
    # Snake order A B B A A B B A ... keeps both folds balanced on every key.
    assign = [(0, 1, 1, 0)[i % 4] for i in range(len(per))]
    folds = {"A": [], "B": []}
    for pid, fold in zip(per.index, assign):
        folds["AB"[fold]].append(int(pid))
    rng = np.random.default_rng(seed)
    out = {"note": "Train on one fold, evaluate on the other. 'val' = held-out part of the "
                   "training fold for early stopping.", "folds": {}}
    for name, other in (("A", "B"), ("B", "A")):
        train = list(folds[name])
        multi = [p for p in train if per.loc[p, "cameras"] >= 2]
        val = sorted(rng.choice(multi, size=max(2, int(round(val_share * len(train)))),
                                replace=False).tolist())
        out["folds"][f"train_{name}_eval_{other}"] = {
            "train": sorted(p for p in train if p not in val),
            "val": val,
            "eval": sorted(folds[other]),
        }
    out["summary"] = {
        name: {"people": len(ids), "crops": int(per.loc[ids, "crops"].sum()),
               "multi_camera": int((per.loc[ids, "cameras"] >= 2).sum()),
               "in_benchmark": int(per.loc[ids, "bench"].sum())}
        for name, ids in folds.items()
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hda-root", default="../HDA_Dataset_V1.3")
    parser.add_argument("--out", default="data/reid_hda")
    parser.add_argument("--min-height", type=float, default=32)
    parser.add_argument("--max-height", type=int, default=256, help="resize taller crops")
    parser.add_argument("--val-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    hda_root, out = Path(args.hda_root).resolve(), (ROOT / args.out).resolve()
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    boxes = select_boxes(hda_root, args.min_height)
    labels = sorted(boxes.label.unique())
    pid_of = {label: int(label.replace("person", "")) for label in labels}
    records = []
    for camera, group in boxes.groupby("camera"):
        wanted = {f: g for f, g in group.groupby("frame")}
        seq = hda_root / "hda_image_sequences_matlab" / f"camera{camera[3:]}.seq"
        for frame, payload in enumerate(iter_seq_jpegs(seq)):
            if frame not in wanted:
                continue
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            for box in wanted[frame].itertuples():
                x1, y1 = max(0, int(box.x)), max(0, int(box.y))
                x2, y2 = min(width, int(box.x + box.w)), min(height, int(box.y + box.h))
                if x2 - x1 < 8 or y2 - y1 < args.min_height:
                    continue
                crop = image[y1:y2, x1:x2]
                truncated = x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
                if crop.shape[0] > args.max_height:
                    scale = args.max_height / crop.shape[0]
                    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), args.max_height),
                                      interpolation=cv2.INTER_AREA)
                pid = pid_of[box.label]
                name = f"{pid:04d}_{camera}_{frame:06d}.jpg"
                cv2.imwrite(str(images / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                records.append((name, pid, box.label, camera, frame, y2 - y1, truncated,
                                bool(box.occluded)))
        print(f"{camera}: {sum(r[3] == camera for r in records)} crops", flush=True)
    meta = pd.DataFrame(records, columns=["file", "pid", "label", "camera", "frame", "height",
                                          "truncated", "occluded"])
    meta.to_csv(out / "meta.csv", index=False)
    folds = make_folds(meta, args.val_share, args.seed)
    (out / "folds.json").write_text(json.dumps(folds, indent=1), encoding="utf-8")
    print(f"\n{len(meta)} crops, {meta.pid.nunique()} people")
    print(json.dumps(folds["summary"], indent=1))
    if not args.no_zip:
        zip_base = ROOT / "data" / "kaggle" / "hda-reid-data"
        zip_base.parent.mkdir(parents=True, exist_ok=True)
        archive = shutil.make_archive(str(zip_base), "zip", root_dir=out)
        print("upload as a PRIVATE Kaggle dataset:", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
