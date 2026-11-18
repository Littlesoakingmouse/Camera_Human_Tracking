"""Datasets, low-quality augmentation and the P x K cross-camera sampler."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = (128, 256)  # width, height: the input of the project's ReIDModel


@dataclass
class Item:
    path: str
    pid: int  # contiguous label inside its dataset
    camera: str
    height: float = 0.0  # person height in the original frame (HDA only)


def load_hda(root: Path, fold: str | None, split: str) -> list[Item]:
    """HDA crops for one split of one fold ('train', 'val', 'eval') or all people."""
    meta = pd.read_csv(root / "meta.csv")
    if fold is not None:
        folds = json.loads((root / "folds.json").read_text())["folds"]
        meta = meta[meta.pid.isin(folds[fold][split])]
    labels = {pid: i for i, pid in enumerate(sorted(meta.pid.unique()))}
    return [Item(str(root / "images" / r.file), labels[r.pid], r.camera, float(r.height))
            for r in meta.itertuples()]


def load_market(folder: Path) -> list[Item]:
    """Market-1501 style folder: 0002_c1s1_000451_03.jpg (junk pid -1 / 0 skipped)."""
    items, labels = [], {}
    for path in sorted(folder.glob("*.jpg")):
        match = re.match(r"(-?\d+)_c(\d+)", path.name)
        if not match or int(match.group(1)) <= 0:
            continue
        pid = labels.setdefault(int(match.group(1)), len(labels))
        items.append(Item(str(path), pid, f"c{match.group(2)}"))
    return items


def load_msmt17(root: Path) -> list[Item]:
    """MSMT17 V1/V2: <root>/list_train.txt + <root>/train/... ('path pid' per line)."""
    listing = root / "list_train.txt"
    image_dir = root / ("train" if (root / "train").exists() else "mask_train_v2")
    items, labels = [], {}
    for line in listing.read_text().splitlines():
        rel, pid = line.split()[:2]
        camera = re.search(r"_(\d+)_", Path(rel).name)
        label = labels.setdefault(int(pid), len(labels))
        items.append(Item(str(image_dir / rel), label, camera.group(1) if camera else "0"))
    return items


def load_extra(spec: str) -> list[Item]:
    """'market:/path/bounding_box_train' or 'msmt17:/path/MSMT17_V1'."""
    kind, path = spec.split(":", 1)
    path = Path(path)
    if kind == "market":
        return load_market(path)
    if kind == "msmt17":
        return load_msmt17(path)
    raise ValueError(f"Unknown extra dataset kind: {kind}")


# ------------------------------------------------------------------ augmentation
@dataclass
class Augment:
    """Simulates what breaks re-identification in close-range, low-quality video."""

    truncate_p: float = 0.3  # cut 0-50 % of the body off the bottom (or top)
    downscale_p: float = 0.5  # shrink to 32-128 px tall, then back: low resolution
    jpeg_p: float = 0.3  # JPEG quality 30-90: compression blocks
    blur_p: float = 0.2  # motion blur
    color_p: float = 0.8  # brightness / contrast / saturation: camera differences
    flip_p: float = 0.5
    erase_p: float = 0.5  # random erasing: occlusion

    def __call__(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = image.shape[:2]
        if rng.random() < self.truncate_p and h > 48:
            cut = int(h * rng.uniform(0.1, 0.5))
            image = image[: h - cut] if rng.random() < 0.8 else image[cut:]
        if rng.random() < self.downscale_p:
            target = rng.randint(32, 128)
            if image.shape[0] > target:
                scale = target / image.shape[0]
                small = cv2.resize(image, (max(4, int(image.shape[1] * scale)), target),
                                   interpolation=cv2.INTER_AREA)
                image = cv2.resize(small, (image.shape[1], image.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
        if rng.random() < self.jpeg_p:
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
            if ok:
                image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if rng.random() < self.blur_p:
            k = rng.choice([5, 7, 9])
            kernel = np.zeros((k, k), np.float32)
            if rng.random() < 0.5:
                kernel[k // 2, :] = 1.0 / k
            else:
                kernel[:, k // 2] = 1.0 / k
            image = cv2.filter2D(image, -1, kernel)
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_LINEAR)
        if rng.random() < self.flip_p:
            image = image[:, ::-1]
        image = image.astype(np.float32) / 255.0
        if rng.random() < self.color_p:
            image = image * rng.uniform(0.8, 1.2)  # brightness
            mean = image.mean()
            image = (image - mean) * rng.uniform(0.8, 1.2) + mean  # contrast
            gray = image.mean(axis=2, keepdims=True)
            image = (image - gray) * rng.uniform(0.8, 1.2) + gray  # saturation
            image = np.clip(image, 0.0, 1.0)
        if rng.random() < self.erase_p:
            area = SIZE[0] * SIZE[1] * rng.uniform(0.02, 0.3)
            ratio = rng.uniform(0.3, 3.3)
            eh, ew = int(np.sqrt(area * ratio)), int(np.sqrt(area / ratio))
            if 0 < eh < SIZE[1] and 0 < ew < SIZE[0]:
                y, x = rng.randint(0, SIZE[1] - eh), rng.randint(0, SIZE[0] - ew)
                image[y:y + eh, x:x + ew] = MEAN
        return image


def to_tensor(rgb01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((rgb01 - MEAN) / STD).transpose(2, 0, 1).copy())


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class TrainSet(Dataset):
    def __init__(self, items: list[Item], augment: Augment, seed: int = 0) -> None:
        self.items, self.augment, self.seed = items, augment, seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        rng = random.Random((self.seed, index, random.random()).__hash__())
        item = self.items[index]
        return to_tensor(self.augment(read_rgb(item.path), rng)), item.pid


class EvalSet(Dataset):
    """Test-time images; ``max_height`` simulates a lower resolution (None = as stored)."""

    def __init__(self, items: list[Item], max_height: int | None = None) -> None:
        self.items, self.max_height = items, max_height

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        image = read_rgb(self.items[index].path)
        if self.max_height and image.shape[0] > self.max_height:
            scale = self.max_height / image.shape[0]
            small = cv2.resize(image, (max(4, int(image.shape[1] * scale)), self.max_height),
                               interpolation=cv2.INTER_AREA)
            image = cv2.resize(small, (image.shape[1], image.shape[0]))
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return to_tensor(image), index


class PKSampler(Sampler[list[int]]):
    """Batches of P people x K images, each person's K images spread over cameras.

    Re-identification is about matching the same person across cameras, so each
    batch must contain such pairs; sampling cameras round-robin makes sure it does.
    People with fewer than K images are repeated.
    """

    def __init__(self, items: list[Item], p: int, k: int, batches: int, seed: int = 0) -> None:
        self.p, self.k, self.batches = p, k, batches
        self.rng = random.Random(seed)
        self.by_pid: dict[int, dict[str, list[int]]] = {}
        for index, item in enumerate(items):
            self.by_pid.setdefault(item.pid, {}).setdefault(item.camera, []).append(index)
        self.pids = sorted(self.by_pid)

    def _pick(self, pid: int) -> list[int]:
        cameras = list(self.by_pid[pid].values())
        self.rng.shuffle(cameras)
        picks = []
        while len(picks) < self.k:
            for indices in cameras:
                picks.append(self.rng.choice(indices))
                if len(picks) == self.k:
                    break
        return picks

    def __iter__(self):
        for _ in range(self.batches):
            pids = self.rng.sample(self.pids, min(self.p, len(self.pids)))
            yield [i for pid in pids for i in self._pick(pid)]

    def __len__(self) -> int:
        return self.batches


def eval_subset(items: list[Item], per_person_camera: int = 8) -> list[Item]:
    """Evenly spaced images per (person, camera): same protocol as the project's analysis."""
    groups: dict[tuple[int, str], list[Item]] = {}
    for item in items:
        groups.setdefault((item.pid, item.camera), []).append(item)
    out = []
    for group in groups.values():
        picks = np.linspace(0, len(group) - 1, min(per_person_camera, len(group))).round().astype(int)
        out.extend(group[i] for i in sorted(set(picks.tolist())))
    return out
