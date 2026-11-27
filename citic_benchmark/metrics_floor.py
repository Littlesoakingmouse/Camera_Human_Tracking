"""Floor-plane tracking metrics (CLEAR MOT, IDF1, HOTA) for CITIC-MTMC.

Mirrors ``benchmarks/metrics.py`` exactly, replacing 2D IoU with 2D floor
Euclidean distance similarity:

    sim(g, p) = max(0, 1 - dist(g, p) / MAX_DIST_M)

where ``MAX_DIST_M = 2.5`` m and the match threshold for CLEAR MOT / IDF1 is
``DIST_THRESHOLD_M = 2.0`` m (sim >= 0.20).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MAX_DIST_M = 2.5
DIST_THRESHOLD_M = 2.0
EPS = np.finfo(float).eps


def dist_sim_matrix(a: np.ndarray, b: np.ndarray,
                    max_dist: float = MAX_DIST_M) -> tuple[np.ndarray, np.ndarray]:
    """Return (dist_m, sim) matrices between (N, 2) and (M, 2) floor points."""
    if len(a) == 0 or len(b) == 0:
        z = np.zeros((len(a), len(b)), dtype=float)
        return z, z
    diff = a[:, None, :] - b[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    # NaN floor points (above horizon) get infinite distance and zero similarity
    dist = np.where(np.isfinite(dist), dist, 1e9)
    sim = np.clip(1.0 - dist / max_dist, 0.0, 1.0)
    return dist, sim


@dataclass
class _Frames:
    keys: list
    gt_ids: list[np.ndarray]
    gt_pts: list[np.ndarray]
    pr_ids: list[np.ndarray]
    pr_pts: list[np.ndarray]
    num_gt_ids: int
    num_pr_ids: int


def _group(gt: pd.DataFrame, pred: pd.DataFrame) -> _Frames:
    gt_codes, gt_uniques = pd.factorize(gt["id"])
    pr_codes, pr_uniques = pd.factorize(pred["id"])
    gt = gt.assign(_id=gt_codes)
    pred = pred.assign(_id=pr_codes)
    gt_groups = {k: g for k, g in gt.groupby("frame", sort=False)}
    pr_groups = {k: g for k, g in pred.groupby("frame", sort=False)}
    keys = sorted(set(gt_groups) | set(pr_groups))
    empty_ids, empty_pts = np.zeros(0, int), np.zeros((0, 2), float)
    frames = _Frames(keys, [], [], [], [], len(gt_uniques), len(pr_uniques))
    for key in keys:
        g, p = gt_groups.get(key), pr_groups.get(key)
        frames.gt_ids.append(g["_id"].to_numpy() if g is not None else empty_ids)
        frames.gt_pts.append(g[["gx", "gy"]].to_numpy(float) if g is not None else empty_pts)
        frames.pr_ids.append(p["_id"].to_numpy() if p is not None else empty_ids)
        frames.pr_pts.append(p[["px", "py"]].to_numpy(float) if p is not None else empty_pts)
    return frames


def clear_mot(gt: pd.DataFrame, pred: pd.DataFrame,
              dist_thresh: float = DIST_THRESHOLD_M) -> dict[str, float]:
    f = _group(gt, pred)
    tp = fp = fn = idsw = 0
    dist_sum = 0.0
    last_match = np.full(f.num_gt_ids, -1)
    tracked_prev = np.zeros(f.num_gt_ids, dtype=bool)
    frag = np.zeros(f.num_gt_ids, dtype=int)
    ever_tracked = np.zeros(f.num_gt_ids, dtype=bool)
    gt_frames = np.zeros(f.num_gt_ids, dtype=int)
    gt_tracked_frames = np.zeros(f.num_gt_ids, dtype=int)
    prev_pairs: dict[int, int] = {}

    for g_ids, g_pts, p_ids, p_pts in zip(f.gt_ids, f.gt_pts, f.pr_ids, f.pr_pts):
        dist, sim = dist_sim_matrix(g_pts, p_pts)
        score = np.where(dist <= dist_thresh + EPS, sim + 1e-6, 0.0)
        for gi, gid in enumerate(g_ids):
            if gid in prev_pairs:
                matches = np.where(p_ids == prev_pairs[gid])[0]
                if len(matches) and score[gi, matches[0]] > 0:
                    score[gi, matches[0]] += 1000.0
        rows, cols = linear_sum_assignment(-score)
        valid = score[rows, cols] > 0
        rows, cols = rows[valid], cols[valid]
        current_pairs = {}
        matched_gt = np.zeros(len(g_ids), dtype=bool)
        for r, c in zip(rows, cols):
            gid, pid = int(g_ids[r]), int(p_ids[c])
            if last_match[gid] != -1 and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            current_pairs[gid] = pid
            dist_sum += float(dist[r, c])
            matched_gt[r] = True
        tp += len(rows)
        fn += len(g_ids) - len(rows)
        fp += len(p_ids) - len(rows)
        gt_frames[g_ids] += 1
        gt_tracked_frames[g_ids[matched_gt]] += 1
        now_tracked = np.zeros(f.num_gt_ids, dtype=bool)
        now_tracked[g_ids[matched_gt]] = True
        present = np.zeros(f.num_gt_ids, dtype=bool)
        present[g_ids] = True
        resumed = now_tracked & ~tracked_prev & ever_tracked
        frag += resumed
        ever_tracked |= now_tracked
        tracked_prev = np.where(present, now_tracked, tracked_prev)
        prev_pairs = current_pairs

    num_gt = tp + fn
    ratio = np.divide(gt_tracked_frames, np.maximum(gt_frames, 1))
    return {
        "MOTA": 1.0 - (fn + fp + idsw) / max(num_gt, 1),
        "LocErr_m": dist_sum / max(tp, 1),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(num_gt, 1),
        "TP": tp, "FP": fp, "FN": fn, "IDSW": idsw, "Frag": int(frag.sum()),
        "MT": int((ratio >= 0.8).sum()), "ML": int((ratio < 0.2).sum()),
        "GT_IDs": f.num_gt_ids, "Pred_IDs": f.num_pr_ids,
    }


def identity_metrics(gt: pd.DataFrame, pred: pd.DataFrame,
                     dist_thresh: float = DIST_THRESHOLD_M) -> dict[str, float]:
    f = _group(gt, pred)
    counts = np.zeros((f.num_gt_ids, f.num_pr_ids))
    for g_ids, g_pts, p_ids, p_pts in zip(f.gt_ids, f.gt_pts, f.pr_ids, f.pr_pts):
        if len(g_ids) and len(p_ids):
            dist, _ = dist_sim_matrix(g_pts, p_pts)
            hit = dist <= dist_thresh + EPS
            gi, pi = np.nonzero(hit)
            np.add.at(counts, (g_ids[gi], p_ids[pi]), 1)
    num_gt, num_pr = len(gt), len(pred)
    idtp = 0.0
    if counts.size:
        rows, cols = linear_sum_assignment(-counts)
        idtp = float(counts[rows, cols].sum())
    idfn, idfp = num_gt - idtp, num_pr - idtp
    return {
        "IDF1": 2 * idtp / max(2 * idtp + idfp + idfn, 1),
        "IDP": idtp / max(num_pr, 1),
        "IDR": idtp / max(num_gt, 1),
        "IDTP": idtp, "IDFP": idfp, "IDFN": idfn,
    }


def hota(gt: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    f = _group(gt, pred)
    alphas = np.arange(0.05, 0.99, 0.05)
    potential = np.zeros((f.num_gt_ids, f.num_pr_ids))
    gt_count = np.zeros((f.num_gt_ids, 1))
    pr_count = np.zeros((1, f.num_pr_ids))
    sims = []
    for g_ids, g_pts, p_ids, p_pts in zip(f.gt_ids, f.gt_pts, f.pr_ids, f.pr_pts):
        _, sim = dist_sim_matrix(g_pts, p_pts)
        sims.append(sim)
        if sim.size:
            denom = sim.sum(0)[None] + sim.sum(1)[:, None] - sim
            sim_iou = np.where(denom > EPS, sim / np.maximum(denom, EPS), 0.0)
            potential[g_ids[:, None], p_ids[None]] += sim_iou
        gt_count[g_ids] += 1
        pr_count[0, p_ids] += 1
    global_score = potential / np.maximum(gt_count + pr_count - potential, EPS)
    tp, fn, fp, loc = (np.zeros(len(alphas)) for _ in range(4))
    match_counts = np.zeros((len(alphas), f.num_gt_ids, f.num_pr_ids))
    for g_ids, p_ids, sim in zip(f.gt_ids, f.pr_ids, sims):
        if len(g_ids) == 0 or len(p_ids) == 0:
            fn += len(g_ids)
            fp += len(p_ids)
            continue
        score = global_score[g_ids[:, None], p_ids[None]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(alphas):
            ok = sim[rows, cols] >= alpha - EPS
            r, c = rows[ok], cols[ok]
            tp[a] += len(r)
            fn[a] += len(g_ids) - len(r)
            fp[a] += len(p_ids) - len(r)
            loc[a] += sim[r, c].sum()
            match_counts[a, g_ids[r], p_ids[c]] += 1
    ass_a = np.zeros(len(alphas))
    for a in range(len(alphas)):
        mc = match_counts[a]
        ass = mc / np.maximum(gt_count + pr_count - mc, 1)
        ass_a[a] = (mc * ass).sum() / max(tp[a], 1)
    det_a = tp / np.maximum(tp + fn + fp, 1)
    hota_alpha = np.sqrt(det_a * ass_a)
    return {
        "HOTA": float(hota_alpha.mean()),
        "DetA": float(det_a.mean()),
        "AssA": float(ass_a.mean()),
        "LocA": float((loc / np.maximum(tp, 1)).mean()),
    }


def evaluate(gt: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    gt = gt[["frame", "id", "gx", "gy"]]
    pred = pred[["frame", "id", "px", "py"]]
    result: dict[str, float] = {}
    result.update(hota(gt, pred))
    result.update(clear_mot(gt, pred))
    result.update(identity_metrics(gt, pred))
    return result
