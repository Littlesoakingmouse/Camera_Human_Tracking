"""Multi-domain Re-ID training on MSMT17 + CUHK03-NP (detected) for generalisable tracking.

Neither HDA nor CITIC-MTMC is ever used for training or model selection, so both
benchmarks stay 100 % unbiased zero-shot tests.

Key anti-collapse safeguards (fixing the HDA-only overfitting seen in v4-refined):
- Large multi-domain training pool: MSMT17 (941 train people, 15 cameras) +
  CUHK03-NP detected (767 train people, indoor campus hallways + detector crop jitter);
- Multi-head architecture: separate ID classifiers and batch-hard triplet losses per
  dataset sharing one OSNet-AIN backbone;
- Differential learning rates: gentle backbone LR (5e-5) vs head LR (5e-4);
- Balanced augmentation: ``clean_p=0.30`` preserves sharp high-res cues (CITIC 1080p)
  while 70 % get low-quality indoor degradations (HDA low-res / truncation / occlusion);
- Dual-domain validation: selects ``best.pth`` by average mAP across MSMT17 held-out
  people and CUHK03-NP detected test (original + <=64px);
- Automatic WiSE-FT weight interpolation between pretrained weights and ``best.pth``
  (zero inference overhead) + cross-camera cosine separation diagnostics.

Example:
    python -m training.reid_train.train_mixed \
        --msmt17 ../MSMT17_V1 \
        --cuhk03 ../cuhk03-np/cuhk03-np/detected \
        --weights models/reid/osnet_ain_x1_0.pth \
        --out runs/reid/msmt17_cuhk03
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (
    Augment,
    Item,
    PKSampler,
    TrainSet,
    eval_subset,
    load_cuhk03,
    load_cuhk03_test,
    load_hda,
    split_msmt17,
)
from .evaluate import evaluate, extract, query_gallery
from .losses import LabelSmoothCE, TripletHard
from .model import BACKBONE, ReIDNet
from .train import seed_all


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--msmt17", required=True, help="MSMT17 root containing train/ and list_train.txt")
    p.add_argument("--cuhk03", required=True, help="CUHK03-NP detected/ folder")
    p.add_argument("--weights", required=True, help="Starting checkpoint (osnet_ain_x1_0.pth)")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--hda", default=None,
                   help="Optional data/reid_hda for zero-shot reporting only (never trained on)")
    p.add_argument("--val-people", type=int, default=100,
                   help="MSMT17 training people held out for validation")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="Initial epochs training only fc + heads")
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--lr-backbone", type=float, default=5e-5,
                   help="Gentle LR for pretrained OSNet-AIN backbone")
    p.add_argument("--lr-head", type=float, default=5e-4,
                   help="LR for embedding fc layer and dataset classification heads")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--p-msmt", type=int, default=12, help="MSMT17 people per batch")
    p.add_argument("--p-cuhk", type=int, default=8, help="CUHK03 people per batch")
    p.add_argument("--k", type=int, default=4, help="Images per person per batch")
    p.add_argument("--cuhk-weight", type=float, default=1.0, help="Loss weight for CUHK03 branch")
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--clean-p", type=float, default=0.30,
                   help="Fraction of crops skipping destructive quality degradations")
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--iters-per-epoch", type=int, default=0,
                   help="Override steps per epoch (0 = auto from MSMT17 size)")
    p.add_argument("--wise-alphas", type=float, nargs="*", default=[0.3, 0.5, 0.7],
                   help="WiSE-FT interpolation factors with pretrained weights")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-iters", type=int, default=0, help="Debug: stop after N iterations")
    return p.parse_args()


def lr_scale(epoch: float, warmup: int, total: int) -> float:
    if warmup > 0 and epoch < warmup:
        return 0.1 + 0.9 * (epoch / warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def cosine_separation(
    q_feats: np.ndarray, query: list[Item],
    g_feats: np.ndarray, gallery: list[Item],
) -> dict[str, float]:
    """Measure cross-camera same-person vs diff-person cosine distribution (detects collapse)."""
    q_pids = np.array([i.pid for i in query])
    q_cams = np.array([i.camera for i in query])
    g_pids = np.array([i.pid for i in gallery])
    g_cams = np.array([i.camera for i in gallery])
    sim = q_feats @ g_feats.T
    same_vals, diff_vals = [], []
    rng = np.random.default_rng(0)
    for qi in range(len(query)):
        other_cam = g_cams != q_cams[qi]
        pos = other_cam & (g_pids == q_pids[qi])
        neg = other_cam & (g_pids != q_pids[qi])
        if pos.any():
            same_vals.append(sim[qi, pos])
        neg_idx = np.flatnonzero(neg)
        if len(neg_idx):
            pick = rng.choice(neg_idx, size=min(20, len(neg_idx)), replace=False)
            diff_vals.append(sim[qi, pick])
    same = np.concatenate(same_vals) if same_vals else np.zeros(0)
    diff = np.concatenate(diff_vals) if diff_vals else np.zeros(0)
    gap = float(same.mean() - diff.mean()) if len(same) and len(diff) else 0.0
    return {
        "same_mean": round(float(same.mean()), 4) if len(same) else 0.0,
        "diff_mean": round(float(diff.mean()), 4) if len(diff) else 0.0,
        "diff_p95": round(float(np.percentile(diff, 95)), 4) if len(diff) else 0.0,
        "gap": round(gap, 4),
    }


def eval_cuhk03(
    model: ReIDNet,
    query: list[Item],
    gallery: list[Item],
    device: torch.device,
    heights: tuple[int | None, ...],
    workers: int,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    sep: dict[str, float] = {}
    for h in heights:
        key = "original" if h is None else f"<= {h}px"
        qf = extract(model, query, device, h, workers=workers)
        gf = extract(model, gallery, device, h, workers=workers)
        out[key] = query_gallery(qf, query, gf, gallery)
        if h is None:
            sep = cosine_separation(qf, query, gf, gallery)
    return out, sep


def measure_all(
    model: ReIDNet,
    device: torch.device,
    msmt_val: list[Item],
    cuhk_test: tuple[list[Item], list[Item]],
    hda_items: list[Item],
    workers: int,
    full_heights: bool = False,
) -> dict:
    heights = (None, 64, 32) if full_heights else (None, 64)
    msmt_res = evaluate(model, msmt_val, device, (None,), workers)["original"]
    cuhk_res, sep = eval_cuhk03(model, cuhk_test[0], cuhk_test[1], device, heights, workers)
    # Balanced selection metric: 50 % MSMT17 val mAP + 50 % CUHK03 (orig + <=64px) mAP
    cuhk_map = 0.5 * (cuhk_res["original"]["mAP"] + cuhk_res["<= 64px"]["mAP"])
    combined = 0.5 * msmt_res["mAP"] + 0.5 * cuhk_map
    report = {
        "combined_mAP": combined,
        "msmt17_val": msmt_res,
        "cuhk03_detected": cuhk_res,
        "cuhk03_cosine": sep,
    }
    if hda_items and full_heights:
        report["hda_zeroshot"] = evaluate(model, hda_items, device, (None, 64, 32), workers)
    return report


def wise_interpolate(base_state: dict, ft_state: dict, alpha: float) -> dict:
    """Linear weight-space interpolation W(a) = (1 - a) * W0 + a * W1 (WiSE-FT)."""
    out = {}
    for k, v1 in ft_state.items():
        v0 = base_state.get(k)
        if v0 is not None and v0.shape == v1.shape and v1.is_floating_point():
            out[k] = ((1.0 - alpha) * v0.float() + alpha * v1.float()).to(v1.dtype)
        else:
            out[k] = v1.clone()
    return out


def make_param_groups(model: ReIDNet, lr_backbone: float, lr_head: float) -> list[dict]:
    backbone_ids = set()
    for name in BACKBONE:
        for p in getattr(model.backbone, name).parameters():
            backbone_ids.add(id(p))
    bb_params = [p for p in model.parameters() if id(p) in backbone_ids]
    hd_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    return [
        {"params": bb_params, "lr": lr_backbone, "base_lr": lr_backbone},
        {"params": hd_params, "lr": lr_head, "base_lr": lr_head},
    ]


def main() -> int:
    args = parse_args()
    seed_all(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load datasets (zero leakage vs HDA & CITIC)
    msmt_train, msmt_val_full = split_msmt17(Path(args.msmt17), args.val_people, args.seed)
    msmt_val = eval_subset(msmt_val_full, per_person_camera=8)
    cuhk_root = Path(args.cuhk03)
    cuhk_train = load_cuhk03(cuhk_root / "bounding_box_train")
    cuhk_test = load_cuhk03_test(cuhk_root)
    hda_items = eval_subset(load_hda(Path(args.hda), None, "eval")) if args.hda else []

    datasets = [msmt_train, cuhk_train]
    classes = [max(i.pid for i in d) + 1 for d in datasets]
    p_list = [args.p_msmt, args.p_cuhk]
    weights_loss = [1.0, args.cuhk_weight]

    print(
        f"device={device} | MSMT17 train={len(msmt_train)} ({classes[0]} pids), val={len(msmt_val)} | "
        f"CUHK03-det train={len(cuhk_train)} ({classes[1]} pids), test={len(cuhk_test[0])}q/{len(cuhk_test[1])}g"
        + (f" | HDA zero-shot={len(hda_items)}" if hda_items else ""),
        flush=True,
    )

    augment = Augment(clean_p=args.clean_p)
    iters_per_epoch = (
        args.iters_per_epoch
        if args.iters_per_epoch > 0
        else max(1, len(msmt_train) // (args.p_msmt * args.k))
    )
    print(
        f"batch: MSMT17 {args.p_msmt}x{args.k} + CUHK03 {args.p_cuhk}x{args.k} = "
        f"{(args.p_msmt + args.p_cuhk) * args.k} imgs/step | "
        f"{iters_per_epoch} iters/epoch x {args.epochs} epochs | clean_p={args.clean_p}",
        flush=True,
    )

    loaders = [
        iter(
            DataLoader(
                TrainSet(d, augment, args.seed + i),
                batch_sampler=PKSampler(
                    d, p_list[i], args.k, iters_per_epoch * args.epochs, args.seed + i
                ),
                num_workers=args.workers,
                pin_memory=True,
                persistent_workers=args.workers > 0,
            )
        )
        for i, d in enumerate(datasets)
    ]

    # 2. Model, differential LR optimizer, losses
    model = ReIDNet(classes, Path(args.weights)).to(device)
    base_state = model.export_state()
    ce, triplet = LabelSmoothCE(0.1), TripletHard(args.margin)
    optimizer = torch.optim.Adam(
        make_param_groups(model, args.lr_backbone, args.lr_head),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # 3. Baseline evaluation
    results: dict = {"args": vars(args)}
    results["baseline"] = measure_all(
        model, device, msmt_val, cuhk_test, hda_items, args.workers, full_heights=True
    )
    print(
        f"baseline | comb_mAP={results['baseline']['combined_mAP']:.2f} | "
        f"MSMT_val mAP={results['baseline']['msmt17_val']['mAP']:.1f} R1={results['baseline']['msmt17_val']['rank1']:.1f} | "
        f"CUHK_orig mAP={results['baseline']['cuhk03_detected']['original']['mAP']:.1f} R1={results['baseline']['cuhk03_detected']['original']['rank1']:.1f} | "
        f"CUHK_64 mAP={results['baseline']['cuhk03_detected']['<= 64px']['mAP']:.1f} | "
        f"cos={results['baseline']['cuhk03_cosine']}",
        flush=True,
    )

    best_score, best_epoch, stale = -1.0, 0, 0
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    start = time.time()
    iteration = 0

    for epoch in range(args.epochs):
        model.train()
        model.freeze_backbone(epoch < args.freeze_epochs)
        totals = {"id_msmt": 0.0, "tri_msmt": 0.0, "id_cuhk": 0.0, "tri_cuhk": 0.0}
        steps = 0
        for step in range(iters_per_epoch):
            scale = lr_scale(epoch + step / iters_per_epoch, args.warmup_epochs, args.epochs)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale

            loss = 0.0
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                for idx, loader in enumerate(loaders):
                    images, target = next(loader)
                    images = images.to(device, non_blocking=True)
                    target = target.to(device)
                    features, logits = model(images, idx)
                    id_l = ce(logits, target)
                    tri_l = triplet(features, target)
                    loss = loss + weights_loss[idx] * (id_l + tri_l)
                    tag = "msmt" if idx == 0 else "cuhk"
                    totals[f"id_{tag}"] += float(id_l)
                    totals[f"tri_{tag}"] += float(tri_l)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            iteration += 1
            steps += 1
            if args.max_iters and iteration >= args.max_iters:
                break

        record: dict = {
            "epoch": epoch + 1,
            "lr_bb": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "loss": {k: round(v / max(1, steps), 4) for k, v in totals.items()},
            "minutes": round((time.time() - start) / 60, 1),
        }
        last_epoch = (epoch + 1 == args.epochs) or (args.max_iters and iteration >= args.max_iters)
        if (epoch + 1) % args.eval_every == 0 or last_epoch:
            val = measure_all(
                model, device, msmt_val, cuhk_test, [], args.workers, full_heights=False
            )
            record["val"] = val
            score = val["combined_mAP"]
            if score > best_score:
                best_score, best_epoch, stale = score, epoch + 1, 0
                torch.save(model.export_state(), out / "best.pth")
            else:
                stale += 1
            print(
                f"epoch {epoch + 1:2d} ({record['minutes']:4.1f}m) | "
                f"comb={score:.2f} (best={best_score:.2f}@{best_epoch}) | "
                f"MSMT={val['msmt17_val']['mAP']:.1f} | "
                f"CUHK_orig={val['cuhk03_detected']['original']['mAP']:.1f} "
                f"CUHK_64={val['cuhk03_detected']['<= 64px']['mAP']:.1f} | "
                f"cos_gap={val['cuhk03_cosine']['gap']:.3f} (diff={val['cuhk03_cosine']['diff_mean']:.3f})",
                flush=True,
            )
        else:
            print(
                f"epoch {epoch + 1:2d} ({record['minutes']:4.1f}m) | loss={record['loss']}",
                flush=True,
            )
        log.write(json.dumps(record) + "\n")
        log.flush()
        if (args.max_iters and iteration >= args.max_iters) or stale >= args.patience:
            break

    log.close()
    torch.save(model.export_state(), out / "last.pth")
    if not (out / "best.pth").exists():
        torch.save(model.export_state(), out / "best.pth")
        best_epoch = epoch + 1

    # 4. Full evaluation of best.pth + WiSE-FT interpolations
    best_state = torch.load(out / "best.pth", map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(best_state, strict=False)
    results["best_epoch"] = best_epoch
    results["best"] = measure_all(
        model, device, msmt_val, cuhk_test, hda_items, args.workers, full_heights=True
    )
    results["wise_ft"] = {}
    for alpha in args.wise_alphas:
        ws = wise_interpolate(base_state, best_state, float(alpha))
        tag = f"wise_{alpha:.1f}"
        torch.save(ws, out / f"best_{tag}.pth")
        model.backbone.load_state_dict(ws, strict=False)
        res = measure_all(
            model, device, msmt_val, cuhk_test, hda_items, args.workers, full_heights=True
        )
        results["wise_ft"][tag] = res
        print(
            f"WiSE-FT a={alpha:.1f} | comb={res['combined_mAP']:.2f} | "
            f"MSMT={res['msmt17_val']['mAP']:.1f} | "
            f"CUHK_orig={res['cuhk03_detected']['original']['mAP']:.1f} | "
            f"CUHK_64={res['cuhk03_detected']['<= 64px']['mAP']:.1f} | "
            f"CUHK_32={res['cuhk03_detected']['<= 32px']['mAP']:.1f} | "
            f"cos={res['cuhk03_cosine']}"
            + (f" | HDA_orig={res['hda_zeroshot']['original']['mAP']:.1f}" if hda_items else ""),
            flush=True,
        )

    results["minutes"] = round((time.time() - start) / 60, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Done in {results['minutes']} min. Saved to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
