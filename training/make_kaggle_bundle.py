"""Package the training code + starting weights + notebook for Kaggle.

    python training/make_kaggle_bundle.py
    -> data/kaggle/hda-reid-code.zip   upload as a second PRIVATE Kaggle dataset
    -> data/kaggle/kaggle_train_reid.ipynb   import into a Kaggle notebook

The data zip is made by training/prepare_reid_hda.py (data/kaggle/hda-reid-data.zip).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kaggle"
FILES = [
    "src/__init__.py", "src/osnet.py", "src/osnet_ain.py",
    "training/__init__.py", "training/reid_train/__init__.py",
    "training/reid_train/data.py", "training/reid_train/model.py",
    "training/reid_train/losses.py", "training/reid_train/evaluate.py",
    "training/reid_train/train.py", "training/reid_train/train_msmt17.py",
    "models/reid/osnet_ain_x1_0.pth",
]


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.strip("\n").splitlines(keepends=True)}


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}


def notebook() -> dict:
    cells = [
        md_cell("""
# Fine-tune OSNet-AIN on HDA (2 identity-disjoint folds)

Settings (right panel): **Accelerator = GPU T4 x2 or P100**, Persistence off, Internet not needed.
Inputs: the two private datasets `hda-reid-data` and `hda-reid-code`.
Run all cells top to bottom; each fold takes roughly 30-60 minutes (estimate).
"""),
        code_cell("""
import glob, os, shutil, subprocess, json, sys
# Find the two inputs wherever Kaggle mounted them.
DATA = os.path.dirname(glob.glob('/kaggle/input/**/folds.json', recursive=True)[0])
CODE_SRC = os.path.dirname(os.path.dirname(os.path.dirname(
    glob.glob('/kaggle/input/**/reid_train/train.py', recursive=True)[0])))
CODE = '/kaggle/working/code'
shutil.copytree(CODE_SRC, CODE, dirs_exist_ok=True)
WEIGHTS = f'{CODE}/models/reid/osnet_ain_x1_0.pth'
print('data :', DATA, len(os.listdir(f'{DATA}/images')), 'images')
print('code :', CODE)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
        md_cell("""
Optional: a large public re-ID dataset mixed into half of every batch (recommended in the plan).
Add it as another input (for example a Market-1501 dataset on Kaggle) and set `EXTRA`, e.g.
`EXTRA = 'market:/kaggle/input/market-1501/Market-1501-v15.09.15/bounding_box_train'`.
Leave it `None` for HDA only.
"""),
        code_cell("""
EXTRA = None
EPOCHS = 60
def train(fold, out, extra=EXTRA, epochs=EPOCHS, more=''):
    cmd = (f'cd {CODE} && python -m training.reid_train.train --data {DATA} --fold {fold} '
           f'--weights {WEIGHTS} --out {out} --epochs {epochs} --workers 4 {more}')
    if extra:
        cmd += f' --extra {extra}'
    print(cmd)
    return subprocess.run(cmd, shell=True).returncode
"""),
        code_cell("""
# Fold A: train on fold A people, report on fold B people (never seen in training).
train('train_A_eval_B', '/kaggle/working/runs/A')
"""),
        code_cell("""
# Fold B: the other way round.
train('train_B_eval_A', '/kaggle/working/runs/B')
"""),
        code_cell("""
# Summary: baseline (current OSNet-AIN) vs fine-tuned, on the people of the evaluation fold.
rows = []
for fold in ['A', 'B']:
    r = json.load(open(f'/kaggle/working/runs/{fold}/results.json'))
    for key in r['baseline_eval']:
        b, f = r['baseline_eval'][key], r['finetuned_eval'][key]
        rows.append((fold, key, b['rank1'], f['rank1'], b['mAP'], f['mAP'], r['best_epoch']))
print(f"{'fold':4} {'resolution':>10} {'R1 before':>9} {'R1 after':>8} {'mAP before':>10} {'mAP after':>9} {'epoch':>5}")
for fold, key, b1, f1, bm, fm, ep in rows:
    print(f'{fold:4} {key:>10} {b1:9.1f} {f1:8.1f} {bm:10.1f} {fm:9.1f} {ep:5d}')
"""),
        md_cell("""
Accept the recipe only if mAP improves on **both** folds. Then train the final model on all
83 people with the number of epochs the folds chose (around their `best_epoch`), and download it.
"""),
        code_cell("""
best = [json.load(open(f'/kaggle/working/runs/{f}/results.json'))['best_epoch'] for f in 'AB']
final_epochs = max(10, int(sum(best) / len(best)))
train('all', '/kaggle/working/runs/final', epochs=final_epochs)
shutil.copy('/kaggle/working/runs/final/best.pth', '/kaggle/working/osnet_ain_hda_finetuned.pth')
shutil.make_archive('/kaggle/working/reid_runs', 'zip', '/kaggle/working/runs')
print('Download from the Output tab: osnet_ain_hda_finetuned.pth and reid_runs.zip')
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "hda-reid-code.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in FILES:
            path = ROOT / rel
            if not path.exists():
                raise FileNotFoundError(path)
            zf.write(path, rel)
    nb = OUT / "kaggle_train_reid.ipynb"
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print("code bundle:", archive)
    print("notebook   :", nb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
