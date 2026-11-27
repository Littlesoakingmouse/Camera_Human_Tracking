"""Ablation studies of each version's changes on the HDA benchmark.

Each variant removes one change from the released config of that version.
Variants that only change later stages (matching, filtering, motion link) reuse
the cached detection/Re-ID results, so a study takes minutes, not hours.

The v3.0 study must be run from a v3.0 checkout (its overrides are relative to
the v3.0 config); its results stay in ``benchmarks/runs/ablation-*``.

Usage:
    python -m benchmarks.ablation --version v4.0   # run the v4.0 study, write docs/ABLATION.md
    python -m benchmarks.ablation --report         # only rebuild the tables
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS = PROJECT_ROOT / "benchmarks" / "runs"
OUTPUT = PROJECT_ROOT / "docs" / "ABLATION.md"

Variant = tuple[str, str, list[str], bool]  # run name, description, overrides, fresh inference

V3_VARIANTS: list[Variant] = [
    ("ablation-full", "v3.0 đầy đủ", [], True),
    ("ablation-bytetrack", "ByteTrack thay BoT-SORT + OSNet",
     ["tracker.config_path=configs/bytetrack.yaml"], True),
    ("ablation-no-backfill", "Không ghi bù frame đầu của track",
     ["tracker.backfill_first_frame=false"], True),
    ("ablation-frame-sampling", "Lấy mẫu ReID mỗi 5 frame (như v2.x)",
     ["reid.samples_per_second=null"], True),
    ("ablation-no-motion", "Không motion link trong camera",
     ["intra_camera.motion_link_enabled=false"], False),
    ("ablation-no-filter", "Không lọc tracklet ngắn",
     ["postprocess.min_camera_track_frames=0"], False),
    ("ablation-filter10", "Lọc tracklet < 10 frame (thay vì 5)",
     ["postprocess.min_camera_track_frames=10"], False),
    ("ablation-hungarian", "Hungarian từng cặp camera thay phân cụm",
     ["matching.method=hungarian"], False),
    ("ablation-descriptor", "Descriptor trung bình thay so khớp tập-với-tập",
     ["matching.similarity_mode=descriptor"], False),
]

V4_VARIANTS: list[Variant] = [
    ("ablation4-full", "v4.0 đầy đủ", [], False),
    ("ablation4-v3-matching", "Bỏ cả ba thay đổi (= ghép của v3.0)",
     ["matching.camera_debias=0", "matching.similarity_threshold=0.7",
      "matching.same_camera=forbid", "camera_network.enabled=false"], False),
    ("ablation4-no-debias", "Không khử độ lệch camera (ngưỡng 0.70 như v3.0)",
     ["matching.camera_debias=0", "matching.similarity_threshold=0.7"], False),
    ("ablation4-forbid-same-camera", "Mỗi camera tối đa 1 CID trong một GID (như v3.0)",
     ["matching.same_camera=forbid"], False),
    ("ablation4-no-network", "Không dùng mạng camera",
     ["camera_network.enabled=false"], False),
    ("ablation4-clock-only", "Mạng camera chỉ đồng bộ đồng hồ (không cấm, không bonus)",
     ["camera_network.use_prior=false"], False),
    ("ablation4-no-bonus", "Mạng camera chỉ cấm cặp không thể (không bonus)",
     ["camera_network.bonus_weight=0"], False),
]

STUDIES: dict[str, tuple[list[Variant], str]] = {
    "v4.0": (V4_VARIANTS, "CHANGELOG.md#v40-nhánh-versionv40"),
    "v3.0": (V3_VARIANTS, "CHANGELOG.md#v30-nhánh-versionv30"),
}


def run_variants(variants: list[Variant]) -> None:
    for name, _, overrides, _ in variants:
        command = [sys.executable, "-m", "benchmarks.run_benchmark", "--name", name,
                   "--use-cache"]
        if overrides:
            command += ["--set", *overrides]
        print("$", " ".join(command[1:]), flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def render_study(version: str, variants: list[Variant], analysis: str) -> list[str]:
    lines = [
        f"## Ablation {version}",
        "",
        f"Mỗi dòng bỏ **một** thay đổi của {version} khỏi config phát hành; mọi thứ khác "
        "giữ nguyên. Dữ liệu: HDA cam56–cam60.",
        "",
        "| Biến thể | MTMC IDF1 | MTMC HOTA | HOTA/camera | MOTA/camera | IDF1/camera | IDSW "
        "| GID dự đoán | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = None
    for name, label, _, fresh in variants:
        path = RUNS / name / "result.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        m, c = r["accuracy"]["mtmc"], r["accuracy"]["per_camera_mean"]
        if base is None:
            base = m["IDF1"]
        delta = f" ({100 * (m['IDF1'] - base):+.1f})" if name != variants[0][0] else ""
        fps = f"{r['performance']['fps_end_to_end']:.1f}" if fresh else "cache"
        lines.append(
            f"| {label} | {100 * m['IDF1']:.1f}{delta} | {100 * m['HOTA']:.1f} | "
            f"{100 * c['HOTA']:.1f} | {100 * c['MOTA']:.1f} | {100 * c['IDF1']:.1f} | "
            f"{c['IDSW']} | {m['Pred_IDs']} | {fps} |"
        )
    lines += [
        "",
        f"Số trong ngoặc là chênh lệch MTMC IDF1 so với {version} đầy đủ: âm nghĩa là thay đổi "
        f"bị bỏ có ích. Phân tích từng dòng nằm ở [CHANGELOG.md]({analysis}).",
        "",
    ]
    return lines


def render() -> str:
    lines = [
        "# Ablation",
        "",
        "> Sinh bởi `python -m benchmarks.ablation`. Cột FPS chỉ có ý nghĩa với biến thể "
        "phải chạy lại model; biến thể ghi `cache` dùng lại kết quả detection/ReID nên "
        "thời gian không so sánh được.",
        "",
    ]
    for version, (variants, analysis) in STUDIES.items():
        lines += render_study(version, variants, analysis)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", choices=sorted(STUDIES), default="v4.0")
    parser.add_argument("--report", action="store_true", help="Only rebuild the tables")
    args = parser.parse_args()
    if not args.report:
        run_variants(STUDIES[args.version][0])
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(render(), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
