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


def msmt17_camera(name: str) -> str:
    """Camera of an MSMT17 file: <pid>_<index>_<camera>_<date+time>_..., e.g. 0000_045_12_...

    The second field is the image index inside the person's folder, not the camera.
    """
    parts = Path(name).name.split("_")
    return parts[2] if len(parts) > 2 else "0"


def read_msmt17_list(root: Path, listing: str) -> list[tuple[str, int, str]]:
    """(absolute path, raw pid, camera) for one MSMT17 list file."""
    split_dir = "test" if listing in ("list_query.txt", "list_gallery.txt") else "train"
    image_dir = root / split_dir
    if not image_dir.exists():  # MSMT17 V2 folder names
        image_dir = root / f"mask_{split_dir}_v2"
    rows = []
    for line in (root / listing).read_text().splitlines():
        if not line.strip():
            continue
        rel, pid = line.split()[:2]
        rows.append((str(image_dir / rel), int(pid), msmt17_camera(rel)))
    return rows


def _relabel(rows: list[tuple[str, int, str]]) -> list[Item]:
    labels: dict[int, int] = {}
    return [Item(path, labels.setdefault(pid, len(labels)), camera) for path, pid, camera in rows]


def load_msmt17(root: Path) -> list[Item]:
    """MSMT17 V1/V2 training set (list_train.txt + list_val.txt: 1 041 people)."""
    rows = read_msmt17_list(root, "list_train.txt")
    if (root / "list_val.txt").exists():
        rows += read_msmt17_list(root, "list_val.txt")
    return _relabel(rows)


def split_msmt17(root: Path, val_people: int, seed: int = 0) -> tuple[list[Item], list[Item]]:
    """Training people and held-out validation people of the MSMT17 training set.

    list_val.txt holds other images of the *training* people, so it cannot tell
    whether the model generalises to new people. Whole people are held out instead,
    and only people seen by at least two cameras (otherwise there is nothing to match).
    """
    rows = read_msmt17_list(root, "list_train.txt")
    if (root / "list_val.txt").exists():
        rows += read_msmt17_list(root, "list_val.txt")
    cameras: dict[int, set[str]] = {}
    for _, pid, camera in rows:
        cameras.setdefault(pid, set()).add(camera)
    eligible = sorted(pid for pid, cams in cameras.items() if len(cams) >= 2)
    held = set(random.Random(seed).sample(eligible, min(val_people, len(eligible))))
    return (_relabel([r for r in rows if r[1] not in held]),
            _relabel([r for r in rows if r[1] in held]))


def load_msmt17_test(root: Path) -> tuple[list[Item], list[Item]]:
    """Official query and gallery (3 060 people never in the training set).

    Labels keep the raw pid so query and gallery share one numbering.
    """
    query = [Item(p, pid, c) for p, pid, c in read_msmt17_list(root, "list_query.txt")]
    gallery = [Item(p, pid, c) for p, pid, c in read_msmt17_list(root, "list_gallery.txt")]
    return query, gallery


def load_cuhk03(folder: Path) -> list[Item]:
    """CUHK03-NP folder (detected/ or labeled/): 0001_c1_1.png (supports .png and .jpg)."""
    items, labels = [], {}
    paths = sorted(list(folder.glob("*.png")) + list(folder.glob("*.jpg")))
    for path in paths:
        match = re.match(r"(-?\d+)_c(\d+)", path.name)
        if not match or int(match.group(1)) <= 0:
            continue
        pid = labels.setdefault(int(match.group(1)), len(labels))
        items.append(Item(str(path), pid, f"c{match.group(2)}"))
    return items


def load_cuhk03_test(root: Path) -> tuple[list[Item], list[Item]]:
    """CUHK03-NP query and gallery (700 unseen people; keeps raw pid for query_gallery)."""
    def _read(folder: Path) -> list[Item]:
        out = []
        for path in sorted(list(folder.glob("*.png")) + list(folder.glob("*.jpg"))):
            match = re.match(r"(-?\d+)_c(\d+)", path.name)
            if not match or int(match.group(1)) <= 0:
                continue
            out.append(Item(str(path), int(match.group(1)), f"c{match.group(2)}"))
        return out
    return _read(root / "query"), _read(root / "bounding_box_test")


def load_extra(spec: str) -> list[Item]:
    """'market:/path/bounding_box_train', 'cuhk03:/path/bounding_box_train' or 'msmt17:/path/MSMT17_V1'."""
    kind, path = spec.split(":", 1)
    path = Path(path)
    if kind == "market":
        return load_market(path)
    if kind == "cuhk03":
        return load_cuhk03(path)
    if kind == "msmt17":
        return load_msmt17(path)
    raise ValueError(f"Unknown extra dataset kind: {kind}")


# ------------------------------------------------------------------ augmentation
@dataclass
class Augment:
    """Simulates what breaks re-identification in close-range, low-quality video.

    ``clean_p`` keeps that fraction of samples free of destructive degradations
    (truncate/downscale/jpeg/blur) so the model stays sharp on 1080p video too.
    """

    truncate_p: float = 0.3  # cut 0-50 % of the body off the bottom (or top)
    downscale_p: float = 0.5  # shrink to 32-128 px tall, then back: low resolution
    jpeg_p: float = 0.3  # JPEG quality 30-90: compression blocks
    blur_p: float = 0.2  # motion blur
    color_p: float = 0.8  # brightness / contrast / saturation: camera differences
    flip_p: float = 0.5
    erase_p: float = 0.5  # random erasing: occlusion
    clean_p: float = 0.0  # fraction skipping destructive degradations

    def __call__(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = image.shape[:2]
        degrade = rng.random() >= self.clean_p
        if degrade and rng.random() < self.truncate_p and h > 48:
            cut = int(h * rng.uniform(0.1, 0.5))
            image = image[: h - cut] if rng.random() < 0.8 else image[cut:]
        if degrade and rng.random() < self.downscale_p:
            target = rng.randint(32, 128)
            if image.shape[0] > target:
                scale = target / image.shape[0]
                small = cv2.resize(image, (max(4, int(image.shape[1] * scale)), target),
                                   interpolation=cv2.INTER_AREA)
                image = cv2.resize(small, (image.shape[1], image.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
        if degrade and rng.random() < self.jpeg_p:
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
            if ok:
                image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if degrade and rng.random() < self.blur_p:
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
