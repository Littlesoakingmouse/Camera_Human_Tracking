"""Package MSMT17 + CUHK03-NP (detected) data, training code and Kaggle notebook.

Creates three files in ``data/kaggle/``:
    data/kaggle/msmt17-cuhk03-data.zip          upload as Kaggle dataset #1 (PRIVATE)
    data/kaggle/reid-mixed-code.zip             upload as Kaggle dataset #2 (PRIVATE)
    data/kaggle/kaggle_train_msmt17_cuhk03.ipynb import into a Kaggle notebook

Usage:
    python training/make_kaggle_mixed_bundle.py \
        --msmt17 ../MSMT17_V1 \
        --cuhk03 ../cuhk03-np/cuhk03-np/detected
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kaggle"

CODE_FILES = [
    "src/__init__.py",
    "src/osnet.py",
    "src/osnet_ain.py",
    "training/__init__.py",
    "training/reid_train/__init__.py",
    "training/reid_train/data.py",
    "training/reid_train/model.py",
    "training/reid_train/losses.py",
    "training/reid_train/evaluate.py",
    "training/reid_train/train.py",
    "training/reid_train/train_msmt17.py",
    "training/reid_train/train_mixed.py",
    "models/reid/osnet_ain_x1_0.pth",
]


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells = [
        md_cell("""
# Train OSNet-AIN (Mixed MSMT17 + CUHK03-NP detected)

**Cấu hình Kaggle (bảng bên phải):**
- **Accelerator:** GPU `T4 x2` hoặc `P100`
- **Internet:** Không cần (tắt được)
- **Inputs:** Thêm 2 private dataset:
  1. `msmt17-cuhk03-data` (từ `msmt17-cuhk03-data.zip`)
  2. `reid-mixed-code` (từ `reid-mixed-code.zip`)
  3. *(Tùy chọn)* `hda-reid-data` — chỉ dùng để đo zero-shot HDA trước & sau train (tuyệt đối không đưa vào train hay chọn epoch).

Chạy lần lượt tất cả các cell từ trên xuống dưới (~35–50 phút trên GPU T4/P100).
"""),
        code_cell("""
import glob, os, shutil, subprocess, json

def find_shallow(rel_pattern):
    # Chỉ tìm ở độ sâu 1–3 trong /kaggle/input (tránh duyệt đệ quy 65k file ảnh!)
    for prefix in ('/kaggle/input/*', '/kaggle/input/*/*', '/kaggle/input/*/*/*'):
        hits = glob.glob(f'{prefix}/{rel_pattern}')
        if hits:
            return hits[0]
    return None

msmt_list = find_shallow('msmt17/list_train.txt')
assert msmt_list, 'Không tìm thấy msmt17/list_train.txt trong /kaggle/input'
MSMT17 = os.path.dirname(msmt_list)

cuhk_train = find_shallow('cuhk03_detected/bounding_box_train')
assert cuhk_train, 'Không tìm thấy cuhk03_detected/bounding_box_train trong /kaggle/input'
CUHK03 = os.path.dirname(cuhk_train)

code_script = find_shallow('training/reid_train/train_mixed.py')
assert code_script, 'Không tìm thấy training/reid_train/train_mixed.py trong /kaggle/input'
CODE_SRC = os.path.dirname(os.path.dirname(os.path.dirname(code_script)))
CODE = '/kaggle/working/code'
shutil.copytree(CODE_SRC, CODE, dirs_exist_ok=True)
WEIGHTS = f'{CODE}/models/reid/osnet_ain_x1_0.pth'

# Tùy chọn: nếu có gắn thêm hda-reid-data thì đo zero-shot trước & sau train
hda_fold = find_shallow('folds.json')
HDA = os.path.dirname(hda_fold) if hda_fold else None

print('MSMT17 :', MSMT17)
print('CUHK03 :', CUHK03)
print('CODE   :', CODE)
print('HDA    :', HDA or '(không gắn — bỏ qua zero-shot HDA)')
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
        md_cell("""
## Bắt đầu huấn luyện (Multi-head MSMT17 + CUHK03-NP detected + WiSE-FT)

- **Batch:** MSMT17 `12×4 = 48` ảnh + CUHK03-NP `8×4 = 32` ảnh (tổng 80 ảnh/step, 1.708 người train).
- **Chống overfit / collapse:** Differential LR (`lr_backbone=5e-5`, `lr_head=5e-4`), giữ `30%` ảnh sạch (`clean_p=0.30`), chọn `best.pth` trên trung bình mAP của cả MSMT17 val & CUHK03-NP detected (`original` + `<=64px`), và tự sinh thêm trọng số nội suy **WiSE-FT** (`alpha = 0.3, 0.5, 0.7`).
"""),
        code_cell("""
OUT = '/kaggle/working/runs/msmt17_cuhk03'
cmd = (
    f'cd {CODE} && python -u -m training.reid_train.train_mixed '
    f'--msmt17 "{MSMT17}" '
    f'--cuhk03 "{CUHK03}" '
    f'--weights "{WEIGHTS}" '
    f'--out "{OUT}" '
    f'--epochs 30 --freeze-epochs 3 --warmup-epochs 3 '
    f'--lr-backbone 5e-5 --lr-head 5e-4 '
    f'--p-msmt 12 --p-cuhk 8 --k 4 '
    f'--clean-p 0.30 --eval-every 3 --patience 5 '
    f'--wise-alphas 0.3 0.5 0.7 --workers 4'
)
if HDA:
    cmd += f' --hda "{HDA}"'
print(cmd)
rc = subprocess.run(cmd, shell=True).returncode
assert rc == 0, f'Training failed with exit code {rc}'
"""),
        md_cell("""
## Tổng hợp kết quả: Baseline vs Fine-tuned vs WiSE-FT

Kiểm tra 3 tiêu chí trước khi chọn trọng số đưa vào `v4.0`:
1. `CUHK orig` và `CUHK <=64px` / `<=32px` đều **tăng** so với Baseline.
2. `MSMT val` **không bị tụt** (giữ độ tổng quát).
3. `cos_gap = same_mean - diff_mean` **tăng hoặc giữ nguyên**, `diff_mean` không bị đẩy lên cao (không collapse).
"""),
        code_cell("""
r = json.load(open(f'{OUT}/results.json'))
rows = [('baseline', r['baseline']), (f"best (ep {r['best_epoch']})", r['best'])]
for tag, res in r.get('wise_ft', {}).items():
    rows.append((tag, res))

has_hda = 'hda_zeroshot' in r['baseline']
header = f"{'Model':14} {'Comb':>6} {'MSMT_mAP':>8} {'CUHK_R1':>8} {'CUHK_mAP':>8} {'CUHK64':>7} {'CUHK32':>7} {'diff_cos':>8} {'cos_gap':>8}"
if has_hda:
    header += f" {'HDA_R1':>7} {'HDA_mAP':>8}"
print(header)
print('-' * len(header))
for label, res in rows:
    c0 = res['cuhk03_detected']['original']
    c64 = res['cuhk03_detected']['<= 64px']
    c32 = res['cuhk03_detected']['<= 32px']
    cos = res['cuhk03_cosine']
    line = (f"{label:14} {res['combined_mAP']:6.2f} {res['msmt17_val']['mAP']:8.1f} "
            f"{c0['rank1']:8.1f} {c0['mAP']:8.1f} {c64['mAP']:7.1f} {c32['mAP']:7.1f} "
            f"{cos['diff_mean']:8.3f} {cos['gap']:8.3f}")
    if has_hda:
        h0 = res['hda_zeroshot']['original']
        line += f" {h0['rank1']:7.1f} {h0['mAP']:8.1f}"
    print(line)
"""),
        code_cell("""
# Đóng gói các file trọng số tốt nhất ra /kaggle/working/ để tải về ở tab Output
shutil.copy(f'{OUT}/best.pth', '/kaggle/working/osnet_ain_msmt17_cuhk03_best.pth')
for a in ['0.3', '0.5', '0.7']:
    src = f'{OUT}/best_wise_{a}.pth'
    if os.path.exists(src):
        shutil.copy(src, f'/kaggle/working/osnet_ain_msmt17_cuhk03_wise{a.replace(".", "")}.pth')
shutil.copy(f'{OUT}/results.json', '/kaggle/working/results_msmt17_cuhk03.json')
shutil.make_archive('/kaggle/working/reid_mixed_runs', 'zip', OUT)
print('Xong! Hãy tải các file .pth và results_msmt17_cuhk03.json từ tab Output bên phải.')
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _add_dir(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str) -> int:
    count = 0
    for path in sorted(src_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(src_dir).as_posix()
            zf.write(path, f"{arc_prefix}/{rel}")
            count += 1
    return count


def build_data_zip(msmt17: Path, cuhk03: Path, dst: Path) -> None:
    print(f"Building data zip (ZIP_STORED for speed on JPEG/PNG): {dst}", flush=True)
    # Use ZIP_STORED because JPEG/PNG files are already compressed (~10x faster to pack)
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
        for txt in ("list_train.txt", "list_val.txt"):
            p = msmt17 / txt
            if not p.exists():
                raise FileNotFoundError(p)
            zf.write(p, f"msmt17/{txt}")
        n_msmt = _add_dir(zf, msmt17 / "train", "msmt17/train")
        print(f"  packed msmt17/train: {n_msmt} files", flush=True)
        for sub in ("bounding_box_train", "bounding_box_test", "query"):
            sub_dir = cuhk03 / sub
            if not sub_dir.exists():
                raise FileNotFoundError(sub_dir)
            n = _add_dir(zf, sub_dir, f"cuhk03_detected/{sub}")
            print(f"  packed cuhk03_detected/{sub}: {n} files", flush=True)
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Data zip ready: {dst} ({size_mb:.1f} MB)", flush=True)


def build_code_zip(dst: Path) -> None:
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in CODE_FILES:
            path = ROOT / rel
            if not path.exists():
                raise FileNotFoundError(path)
            zf.write(path, rel)
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Code zip ready: {dst} ({size_mb:.1f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--msmt17", type=Path, default=ROOT.parent / "MSMT17_V1")
    parser.add_argument("--cuhk03", type=Path, default=ROOT.parent / "cuhk03-np" / "cuhk03-np" / "detected")
    parser.add_argument("--skip-data-zip", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    build_code_zip(OUT / "reid-mixed-code.zip")
    nb_path = OUT / "kaggle_train_msmt17_cuhk03.ipynb"
    nb_path.write_text(json.dumps(build_notebook(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook ready: {nb_path}", flush=True)
    if not args.skip_data_zip:
        build_data_zip(args.msmt17.resolve(), args.cuhk03.resolve(), OUT / "msmt17-cuhk03-data.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
