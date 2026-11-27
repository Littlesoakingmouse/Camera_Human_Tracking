"""Train OSNet-AIN on MSMT17 only, and test on HDA as an unseen domain.

No HDA image is used for training or for choosing the epoch, so the HDA
benchmark stays a fair test. The epoch is chosen on MSMT17 people held out of
the training set; HDA is only measured before and after training.

Starting weights (``--weights``):
    models/reid/osnet_ain_x1_0.pth   the pipeline's current model. It was trained by
                                     torchreid on ALL 4 101 MSMT17 people (its
                                     classifier has 4 101 outputs), test people
                                     included: MSMT17 test scores are then optimistic,
                                     HDA scores are still fair.
    <osnet_ain_x1_0_imagenet.pth>    ImageNet-pretrained backbone (torchreid model
                                     zoo, download it yourself): the clean protocol,
                                     MSMT17 test scores are fair too.
    none                             random initialisation (much weaker with 32k images).

Examples:
    # quick check that everything runs (a few minutes)
    python -m training.reid_train.train_msmt17 --msmt17 ../MSMT17_V1 \\
        --weights models/reid/osnet_ain_x1_0.pth --hda data/reid_hda \\
        --out runs/reid/msmt17_smoke --epochs 1 --max-iters 50

    # full run from ImageNet weights, with the official MSMT17 test at the end
    python -m training.reid_train.train_msmt17 --msmt17 ../MSMT17_V1 \\
        --weights models/reid/osnet_ain_x1_0_imagenet.pth --hda data/reid_hda \\
        --out runs/reid/msmt17_imagenet --epochs 120 --freeze-epochs 0 --test

Outputs in --out: best.pth (loadable by src/reid.py), last.pth, log.jsonl,
results.json (before / after on MSMT17 held-out people, HDA and MSMT17 test).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import (Augment, PKSampler, TrainSet, eval_subset, load_hda, load_msmt17_test,
                   split_msmt17)
from .evaluate import evaluate, extract, query_gallery
from .losses import LabelSmoothCE, TripletHard
from .model import ReIDNet
from .train import lr_at, seed_all


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--msmt17", required=True, help="MSMT17_V1 (or V2) root folder")
    p.add_argument("--weights", required=True, help="starting weights, or 'none'")
    p.add_argument("--out", required=True)
    p.add_argument("--hda", default=None,
                   help="data/reid_hda: report HDA (all 83 people) before and after; never trained on")
    p.add_argument("--test", action="store_true",
                   help="also run the official MSMT17 query/gallery test (slow: 94k images)")
    p.add_argument("--val-people", type=int, default=100,
                   help="MSMT17 training people held out to choose the epoch")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--freeze-epochs", type=int, default=5,
                   help="epochs training only the embedding layer + head (use 0 from ImageNet/none)")
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--p", type=int, default=16, help="people per batch")
    p.add_argument("--k", type=int, default=4, help="images per person")
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=4, help="evaluations without improvement")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-augment", action="store_true", help="plain resize + flip")
    p.add_argument("--max-iters", type=int, default=0, help="debug: stop after N iterations")
    return p.parse_args()


def checkpoint_classes(path: Path) -> int | None:
    """Output size of the checkpoint's classifier, to warn about MSMT17 test leakage."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    for key, value in state.items():
        if str(key).endswith("classifier.weight"):
            return int(value.shape[0])
    return None


def measure(model, device, args, val_items, hda_items, test_sets, heights) -> dict:
    report = {"msmt17_val": evaluate(model, val_items, device, (None,), args.workers)["original"]}
    if hda_items:
        report["hda"] = evaluate(model, hda_items, device, heights, args.workers)
    if test_sets:
        query, gallery = test_sets
        report["msmt17_test"] = query_gallery(
            extract(model, query, device, workers=args.workers), query,
            extract(model, gallery, device, workers=args.workers), gallery)
    return report


def main() -> int:
    args = parse_args()
    seed_all(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.msmt17)

    weights = None if args.weights.lower() == "none" else Path(args.weights)
    contaminated = False
    if weights is not None:
        classes_in_checkpoint = checkpoint_classes(weights)
        contaminated = classes_in_checkpoint == 4101
        if contaminated:
            print("WARNING: the starting weights were trained on all 4 101 MSMT17 people "
                  "(test people included). MSMT17 test scores will be optimistic; "
                  "HDA scores are unaffected.")

    train_items, val_people = split_msmt17(root, args.val_people, args.seed)
    val_items = eval_subset(val_people)
    hda_items = eval_subset(load_hda(Path(args.hda), None, "all")) if args.hda else []
    test_sets = load_msmt17_test(root) if args.test else None
    classes = max(i.pid for i in train_items) + 1
    print(f"device {device}; MSMT17 train {len(train_items)} images / {classes} people; "
          f"held-out val {len(val_items)} images / {len({i.pid for i in val_items})} people; "
          f"HDA test {len(hda_items)} images"
          + (f"; MSMT17 test {len(test_sets[0])} query / {len(test_sets[1])} gallery"
             if test_sets else ""))

    augment = Augment(truncate_p=0, downscale_p=0, jpeg_p=0, blur_p=0, color_p=0, erase_p=0) \
        if args.no_augment else Augment()
    iters_per_epoch = max(1, len(train_items) // (args.p * args.k))
    loader = iter(DataLoader(
        TrainSet(train_items, augment, args.seed),
        batch_sampler=PKSampler(train_items, args.p, args.k, iters_per_epoch * args.epochs,
                                args.seed),
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0))

    model = ReIDNet([classes], weights).to(device)
    ce, triplet = LabelSmoothCE(0.1), TripletHard(args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    heights = (None, 64, 32)

    results = {"args": vars(args), "msmt17_test_contaminated": contaminated}
    results["before"] = measure(model, device, args, val_items, hda_items, test_sets, heights)
    print("before:", json.dumps(results["before"]))

    best_map, best_epoch, stale = -1.0, 0, 0
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    start, iteration = time.time(), 0
    for epoch in range(args.epochs):
        model.train()
        model.freeze_backbone(epoch < args.freeze_epochs)
        totals, steps = {"id": 0.0, "triplet": 0.0}, 0
        for step in range(iters_per_epoch):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(epoch + step / iters_per_epoch, args)
            images, target = next(loader)
            images, target = images.to(device, non_blocking=True), target.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                features, logits = model(images, 0)
                id_loss, tri_loss = ce(logits, target), triplet(features, target)
                loss = id_loss + tri_loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals["id"] += float(id_loss)
            totals["triplet"] += float(tri_loss)
            iteration += 1
            steps += 1
            if args.max_iters and iteration >= args.max_iters:
                break
        record = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                  "loss_id": totals["id"] / max(1, steps),
                  "loss_triplet": totals["triplet"] / max(1, steps),
                  "minutes": round((time.time() - start) / 60, 1)}
        last_epoch = epoch + 1 == args.epochs or bool(args.max_iters and iteration >= args.max_iters)
        if (epoch + 1) % args.eval_every == 0 or last_epoch:
            # The epoch is chosen on held-out MSMT17 people only, never on HDA.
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
        if last_epoch or stale >= args.patience:
            break
    torch.save(model.export_state(), out / "last.pth")
    model.backbone.load_state_dict(torch.load(out / "best.pth"), strict=False)
    results["best_epoch"] = best_epoch
    results["after"] = measure(model, device, args, val_items, hda_items, test_sets, heights)
    results["minutes"] = round((time.time() - start) / 60, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"\nbest epoch {best_epoch} (chosen on MSMT17 held-out people)")
    rows = [("MSMT17 held-out", results["before"]["msmt17_val"], results["after"]["msmt17_val"])]
    for key in results["before"].get("hda", {}):
        rows.append((f"HDA {key}", results["before"]["hda"][key], results["after"]["hda"][key]))
    if test_sets:
        label = "MSMT17 test" + (" (contaminated)" if contaminated else "")
        rows.append((label, results["before"]["msmt17_test"], results["after"]["msmt17_test"]))
    for name, before, after in rows:
        print(f"{name:>28}: rank-1 {before['rank1']:5.1f} -> {after['rank1']:5.1f} | "
              f"mAP {before['mAP']:5.1f} -> {after['mAP']:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
