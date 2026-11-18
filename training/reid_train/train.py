"""Fine-tune OSNet-AIN for re-identification on HDA (optionally mixed with a large dataset).

Examples:
    # one fold: train on fold A people, choose the epoch on A's held-out people,
    # report on fold B people (never seen in training)
    python -m training.reid_train.train --data data/reid_hda --fold train_A_eval_B \\
        --weights models/reid/osnet_ain_x1_0.pth --out runs/reid/A

    # + a large public dataset in half of every batch (recommended)
    python -m training.reid_train.train ... --extra market:/path/Market-1501/bounding_box_train

    # final model on all 83 people (after the recipe was chosen with both folds)
    python -m training.reid_train.train --data data/reid_hda --fold all --epochs 40 ...

Outputs in --out: best.pth (state dict loadable by src/reid.py), last.pth,
log.jsonl (one line per evaluation), results.json (baseline vs fine-tuned).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Augment, PKSampler, TrainSet, eval_subset, load_extra, load_hda
from .evaluate import evaluate
from .losses import LabelSmoothCE, TripletHard
from .model import ReIDNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="folder made by training/prepare_reid_hda.py")
    p.add_argument("--fold", default="train_A_eval_B",
                   help="train_A_eval_B | train_B_eval_A | all (final model, no evaluation)")
    p.add_argument("--weights", required=True, help="starting weights (osnet_ain_x1_0.pth)")
    p.add_argument("--extra", default=None, help="market:<folder> or msmt17:<root>")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--freeze-epochs", type=int, default=5)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--p", type=int, default=16, help="people per batch (per dataset)")
    p.add_argument("--k", type=int, default=4, help="images per person")
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=4, help="evaluations without improvement")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-augment", action="store_true", help="ablation: plain resize + flip")
    p.add_argument("--max-iters", type=int, default=0, help="debug: stop after N iterations")
    return p.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_at(epoch: float, args: argparse.Namespace) -> float:
    if epoch < args.warmup_epochs:
        return args.lr * (0.1 + 0.9 * epoch / args.warmup_epochs)
    progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def main() -> int:
    args = parse_args()
    seed_all(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data)
    final = args.fold == "all"

    train_items = load_hda(root, None if final else args.fold, "train")
    val_items = [] if final else eval_subset(load_hda(root, args.fold, "val"))
    eval_items = [] if final else eval_subset(load_hda(root, args.fold, "eval"))
    datasets = [train_items]
    if args.extra:
        datasets.append(load_extra(args.extra))
    classes = [max(i.pid for i in d) + 1 for d in datasets]
    print(f"device {device}; HDA train {len(train_items)} images / {classes[0]} people; "
          f"val {len(val_items)}; eval {len(eval_items)}"
          + (f"; extra {len(datasets[1])} images / {classes[1]} people" if args.extra else ""))

    augment = Augment(truncate_p=0, downscale_p=0, jpeg_p=0, blur_p=0, color_p=0, erase_p=0) \
        if args.no_augment else Augment()
    iters_per_epoch = max(1, len(train_items) // (args.p * args.k))
    loaders = [
        iter(DataLoader(TrainSet(d, augment, args.seed + i),
                        batch_sampler=PKSampler(d, args.p, args.k,
                                                iters_per_epoch * args.epochs, args.seed + i),
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0))
        for i, d in enumerate(datasets)
    ]

    model = ReIDNet(classes, Path(args.weights)).to(device)
    ce, triplet = LabelSmoothCE(0.1), TripletHard(args.margin)
    optimizer = torch.optim.Adam([p for p in model.parameters()], lr=args.lr,
                                 weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    heights = (None, 64, 32)

    results = {"args": vars(args)}
    if not final:
        results["baseline_eval"] = evaluate(model, eval_items, device, heights, args.workers)
        results["baseline_val"] = evaluate(model, val_items, device, (None,), args.workers)["original"]
        print("baseline eval:", json.dumps(results["baseline_eval"]))
    best_map, best_epoch, stale = -1.0, 0, 0
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    start = time.time()
    iteration = 0
    for epoch in range(args.epochs):
        model.train()
        model.freeze_backbone(epoch < args.freeze_epochs)
        totals = {"id": 0.0, "triplet": 0.0}
        steps = 0
        for step in range(iters_per_epoch):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(epoch + step / iters_per_epoch, args)
            loss = 0.0
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                for index, loader in enumerate(loaders):
                    images, target = next(loader)
                    images, target = images.to(device, non_blocking=True), target.to(device)
                    features, logits = model(images, index)
                    id_loss, tri_loss = ce(logits, target), triplet(features, target)
                    loss = loss + id_loss + tri_loss
                    totals["id"] += float(id_loss) / len(loaders)
                    totals["triplet"] += float(tri_loss) / len(loaders)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            iteration += 1
            steps += 1
            if args.max_iters and iteration >= args.max_iters:
                break
        record = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                  "loss_id": totals["id"] / max(1, steps),
                  "loss_triplet": totals["triplet"] / max(1, steps),
                  "minutes": round((time.time() - start) / 60, 1)}
        last_epoch = epoch + 1 == args.epochs or (args.max_iters and iteration >= args.max_iters)
        if not final and ((epoch + 1) % args.eval_every == 0 or last_epoch):
            val = evaluate(model, val_items, device, (None,), args.workers)["original"]
            record["val"] = val
            if val["mAP"] > best_map:
                best_map, best_epoch, stale = val["mAP"], epoch + 1, 0
                torch.save(model.export_state(), out / "best.pth")
            else:
                stale += 1
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if last_epoch or (not final and stale >= args.patience):
            break
    torch.save(model.export_state(), out / "last.pth")
    if final:
        torch.save(model.export_state(), out / "best.pth")
    else:
        model.backbone.load_state_dict(torch.load(out / "best.pth"), strict=False)
        results["best_epoch"] = best_epoch
        results["finetuned_eval"] = evaluate(model, eval_items, device, heights, args.workers)
        print("fine-tuned eval:", json.dumps(results["finetuned_eval"]))
        for key in results["baseline_eval"]:
            before, after = results["baseline_eval"][key], results["finetuned_eval"][key]
            print(f"{key:>10}: rank-1 {before['rank1']:.1f} -> {after['rank1']:.1f} | "
                  f"mAP {before['mAP']:.1f} -> {after['mAP']:.1f}")
    results["minutes"] = round((time.time() - start) / 60, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
