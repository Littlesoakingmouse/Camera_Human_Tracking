"""Cross-camera retrieval metrics: rank-1, rank-5 and mAP."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EvalSet, Item


@torch.no_grad()
def extract(model, items: list[Item], device: torch.device, max_height: int | None = None,
            batch_size: int = 128, workers: int = 2, flip: bool = True) -> np.ndarray:
    """L2-normalised embeddings, averaged with the mirrored image like the pipeline."""
    was_training = model.training
    model.eval()
    loader = DataLoader(EvalSet(items, max_height), batch_size=batch_size, num_workers=workers)
    out = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            f = model.embed(images)
            if flip:
                f = f + model.embed(torch.flip(images, dims=[3]))
        out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


def retrieval(features: np.ndarray, items: list[Item]) -> dict[str, float]:
    """Every image queries the images of the same split taken by OTHER cameras."""
    pids = np.array([i.pid for i in items])
    cams = np.array([i.camera for i in items])
    sim = features @ features.T
    r1, r5, aps = [], [], []
    for q in range(len(items)):
        gallery = cams != cams[q]
        matches = gallery & (pids == pids[q])
        if not matches.any():
            continue
        order = np.argsort(-sim[q, gallery])
        hits = (pids[gallery] == pids[q])[order]
        r1.append(hits[0])
        r5.append(hits[:5].any())
        ranks = np.flatnonzero(hits) + 1
        aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
    return {"rank1": 100 * float(np.mean(r1)), "rank5": 100 * float(np.mean(r5)),
            "mAP": 100 * float(np.mean(aps)), "queries": len(aps)}


def evaluate(model, items: list[Item], device: torch.device, heights=(None,),
             workers: int = 2) -> dict[str, dict[str, float]]:
    """Metrics at the stored resolution and at simulated lower ones (e.g. 64, 32 px)."""
    return {("original" if h is None else f"<= {h}px"):
            retrieval(extract(model, items, device, h, workers=workers), items)
            for h in heights}
