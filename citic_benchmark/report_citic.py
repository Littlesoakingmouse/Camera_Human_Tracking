"""Generate Markdown benchmark report for CITIC-MTMC results.

Reads ``citic_benchmark/results/<capture>/*.json`` and writes
``citic_benchmark/CITIC_BENCHMARK_RESULTS.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_ROOT = Path(__file__).resolve().parent
VERSION_ORDER = ["v1.0", "v2.0", "v2.1", "v3.0", "v4.0", "v4-refined"]
CAMERAS = ["HallSeg", "HallWide", "PC", "PF", "Showroom"]


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}"


def render_capture_section(capture: str, results: dict[str, dict]) -> list[str]:
    names = [v for v in VERSION_ORDER if v in results] + [
        v for v in sorted(results) if v not in VERSION_ORDER
    ]
    lines: list[str] = [f"## {capture}", ""]
    lines.append("### Đa camera (MTMC — Floor-plane distance ≤ 2.0 m)")
    lines.append("")
    lines.append("| Phiên bản | IDF1 | IDP | IDR | HOTA | DetA | AssA | Pred GIDs | GT GIDs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in names:
        m = results[name]["metrics"]["mtmc"]
        lines.append(
            f"| {name} | {_fmt_pct(m['IDF1'])} | {_fmt_pct(m['IDP'])} | {_fmt_pct(m['IDR'])} | "
            f"{_fmt_pct(m['HOTA'])} | {_fmt_pct(m['DetA'])} | {_fmt_pct(m['AssA'])} | "
            f"{int(m['Pred_IDs'])} | {int(m['GT_IDs'])} |"
        )
    lines.append("")

    lines.append("### Trong từng camera (trung bình 5 camera; FP/FN/IDSW/Frag là tổng)")
    lines.append("")
    lines.append("| Phiên bản | HOTA | DetA | AssA | MOTA | IDF1 | Prec | Rec | FP | FN | IDSW | Frag | LocErr (m) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in names:
        pc = results[name]["metrics"]["per_camera_mean"]
        lines.append(
            f"| {name} | {_fmt_pct(pc['HOTA'])} | {_fmt_pct(pc['DetA'])} | {_fmt_pct(pc['AssA'])} | "
            f"{_fmt_pct(pc['MOTA'])} | {_fmt_pct(pc['IDF1'])} | {_fmt_pct(pc['Precision'])} | "
            f"{_fmt_pct(pc['Recall'])} | {int(pc['FP'])} | {int(pc['FN'])} | {int(pc['IDSW'])} | "
            f"{int(pc['Frag'])} | {pc['LocErr_m']:.2f} |"
        )
    lines.append("")

    lines.append("### Chi tiết từng camera: IDF1 / HOTA (%)")
    lines.append("")
    lines.append("| Phiên bản | " + " | ".join(CAMERAS) + " |")
    lines.append("|---|" + "---:|" * len(CAMERAS))
    for name in names:
        cams = results[name]["metrics"]["per_camera"]
        vals = [f"{_fmt_pct(cams[c]['IDF1'])} / {_fmt_pct(cams[c]['HOTA'])}" for c in CAMERAS]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("### Hiệu năng")
    lines.append("")
    lines.append("| Phiên bản | Tổng (s) | Detect+Track+ReID (s) | Ghép ID (s) | FPS | GPU peak (MB) | RAM peak (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in names:
        p = results[name]["performance"]
        lines.append(
            f"| {name} | {p['total_seconds']:.1f} | {p['detect_track_reid_seconds']:.1f} | "
            f"{p['association_seconds']:.2f} | {p['fps_end_to_end']:.1f} | "
            f"{p['peak_gpu_memory_mb']:.0f} | {p['peak_ram_mb']:.0f} |"
        )
    lines.append("")
    return lines


def render_summary_section(all_results: dict[str, dict[str, dict]]) -> list[str]:
    captures = sorted(all_results)
    if len(captures) < 2:
        return []
    common = [v for v in VERSION_ORDER if all(v in all_results[c] for c in captures)]
    if not common:
        return []
    lines = [
        "## Tổng hợp trung bình (capture1 + capture2)",
        "",
        "| Phiên bản | MTMC IDF1 | MTMC HOTA | MTMC AssA | PerCam IDF1 | PerCam Recall | Tổng IDSW | Tổng Frag | TB Pred GIDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in common:
        ms = [all_results[c][name]["metrics"]["mtmc"] for c in captures]
        pcs = [all_results[c][name]["metrics"]["per_camera_mean"] for c in captures]
        idf1 = sum(m["IDF1"] for m in ms) / len(ms)
        hota = sum(m["HOTA"] for m in ms) / len(ms)
        assa = sum(m["AssA"] for m in ms) / len(ms)
        pc_idf1 = sum(p["IDF1"] for p in pcs) / len(pcs)
        pc_rec = sum(p["Recall"] for p in pcs) / len(pcs)
        idsw = sum(int(p["IDSW"]) for p in pcs)
        frag = sum(int(p["Frag"]) for p in pcs)
        pred_ids = sum(int(m["Pred_IDs"]) for m in ms) / len(ms)
        lines.append(
            f"| {name} | {_fmt_pct(idf1)} | {_fmt_pct(hota)} | {_fmt_pct(assa)} | "
            f"{_fmt_pct(pc_idf1)} | {_fmt_pct(pc_rec)} | {idsw} | {frag} | {pred_ids:.1f} |"
        )
    lines.append("")
    return lines


def main() -> int:
    res_root = OUT_ROOT / "results"
    captures = sorted(p.name for p in res_root.iterdir() if p.is_dir()) if res_root.exists() else []
    lines = [
        "# Kết quả Benchmark trên CITIC-MTMC",
        "",
        "- **Dataset:** `CITIC-MTMC` (`capture1` 4 320 frame + `capture2` 4 945 frame, 5 camera đồng bộ lấy mẫu sạch 5 FPS từ nguồn 25 FPS gốc để loại frame trùng lặp của camera 10/12.5 FPS: `HallSeg`, `HallWide`, `PC`, `PF`, `Showroom`; `capture3` không có video).",
        "- **Cách chấm:** Chiếu điểm chân của box dự đoán lên mặt sàn qua homography từng camera và so khớp với tọa độ sàn ground truth (`dist ≤ 2.0 m` cho CLEAR MOT & IDF1; HOTA quét `sim = max(0, 1 - d / 2.5 m)`).",
        "- **Lưu ý về MOTA âm / Precision thấp (~55%):** Trong CITIC-MTMC chỉ có 2 người cầm điện thoại được gán nhãn GT, còn người qua lại / khách đứng chờ trong sảnh không có nhãn nên các phát hiện đúng người đó bị tính là FP.",
        "- **v4-refined:** Dùng code `v4.0` kết hợp weight ReID đã fine-tune trên HDA (`models/reid/osnet_ain_hda_finetuned.pth`).",
        "",
    ]
    all_results: dict[str, dict[str, dict]] = {}
    for cap in captures:
        cap_results = {}
        for jf in sorted((res_root / cap).glob("*.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            cap_results[data["name"]] = data
        if cap_results:
            all_results[cap] = cap_results

    lines.extend(render_summary_section(all_results))
    for cap, cap_results in all_results.items():
        lines.extend(render_capture_section(cap, cap_results))

    out_md = OUT_ROOT / "CITIC_BENCHMARK_RESULTS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
