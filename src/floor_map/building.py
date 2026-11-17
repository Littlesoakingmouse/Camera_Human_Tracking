"""Standard building description: floors, walls, cameras, calibration, timing.

Every data source (HDA, CITIC, a customer building) is converted into this one
format, so the localisation and prediction code never depends on the source.

Conventions
- Floor coordinates are metres, X to the right, Y up, one frame per floor.
- ``image_to_floor`` maps pixel ``(u, v, 1)`` of the image *as processed by the
  pipeline* to homogeneous floor coordinates. Use :meth:`Camera.rescaled` when
  the processed resolution differs from the calibration resolution.
- Times are seconds on one common clock (``recording.start_time`` + frame / fps).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

Polyline = list[list[float]]


@dataclass
class Zone:
    name: str
    polygon: Polyline


@dataclass
class Portal:
    """A place where people appear or disappear: exit, stairs, lift."""

    name: str
    kind: str  # "exit" | "stairs" | "lift"
    at: list[float]
    connects: str | None = None  # floor id reached through it


@dataclass
class Floor:
    walls: list[Polyline]
    zones: list[Zone] = field(default_factory=list)
    portals: list[Portal] = field(default_factory=list)

    def bounds(self, margin: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        points = np.vstack([np.asarray(w, float) for w in self.walls])
        return points.min(0) - margin, points.max(0) + margin


@dataclass
class Recording:
    """When and how fast a camera recorded, on the common clock."""

    start_time: str  # ISO 8601, e.g. "2012-01-17T11:59:31"
    fps: float

    def start_seconds(self) -> float:
        return datetime.fromisoformat(self.start_time).timestamp()


@dataclass
class Camera:
    id: str
    floor: str
    image_size: list[int]  # [width, height] of the calibrated image
    image_to_floor: list[list[float]]
    position: list[float] | None = None  # camera location on the floor plan
    recording: Recording | None = None

    @property
    def H(self) -> np.ndarray:
        return np.asarray(self.image_to_floor, dtype=float)

    def rescaled(self, width: int, height: int) -> "Camera":
        """Same camera for images resized to ``width x height``."""
        sx, sy = self.image_size[0] / width, self.image_size[1] / height
        H = self.H @ np.diag([sx, sy, 1.0])
        return Camera(self.id, self.floor, [width, height], (H / H[2, 2]).tolist(),
                      self.position, self.recording)

    def _front_sign(self) -> float:
        """Sign of the homogeneous scale on the floor side of the horizon.

        The bottom-centre pixel always looks at the floor, so pixels whose scale
        has the same sign are below the horizon (valid) and the others are not.
        """
        bottom = np.array([self.image_size[0] / 2.0, self.image_size[1] - 1.0, 1.0])
        return float(np.sign(self.H[2] @ bottom))

    def to_floor(self, uv: np.ndarray) -> np.ndarray:
        """Project ``(N, 2)`` pixels to ``(N, 2)`` floor metres (NaN above the horizon)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        p = np.c_[uv, np.ones(len(uv))] @ self.H.T
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = p[:, :2] / p[:, 2:3]
        xy[np.sign(p[:, 2]) != self._front_sign()] = np.nan
        return xy

    def to_image(self, xy: np.ndarray) -> np.ndarray:
        """Project ``(N, 2)`` floor points to pixels (NaN when the camera cannot see them)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        p = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(self.H).T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = p[:, :2] / p[:, 2:3]
        scale = np.c_[uv, np.ones(len(uv))] @ self.H[2]
        uv[np.sign(scale) != self._front_sign()] = np.nan
        return uv

    def homography_sane(self, max_range: float = 60.0) -> bool:
        """Physically plausible floor homography.

        For a camera looking down at the floor, every pixel of the lower quarter of
        the image sees the floor at a finite, nearby distance, and the four
        corners of that part keep their left/right order. A degenerate or
        wrong-direction matrix (e.g. HDA cam56) breaks one of these.
        """
        w, h = self.image_size
        corners = np.array([[0, h - 1], [w - 1, h - 1], [w - 1, 0.75 * h], [0, 0.75 * h]], float)
        xy = self.to_floor(corners)
        if np.isnan(xy).any():
            return False
        if self.position is not None:
            if np.linalg.norm(xy - np.asarray(self.position), axis=1).max() > max_range:
                return False
        quad = xy - xy.mean(0)
        area = 0.5 * abs(np.dot(quad[:, 0], np.roll(quad[:, 1], 1)) -
                         np.dot(quad[:, 1], np.roll(quad[:, 0], 1)))
        return area > 0.5  # square metres seen by the lower quarter of the image

    def jacobian(self, u: float, v: float) -> np.ndarray:
        """d(x, y)/d(u, v) at one pixel: turns pixel noise into floor noise."""
        H = self.H
        p = H @ np.array([u, v, 1.0])
        w = p[2]
        return np.array([
            [(H[0, 0] * w - p[0] * H[2, 0]) / w ** 2, (H[0, 1] * w - p[0] * H[2, 1]) / w ** 2],
            [(H[1, 0] * w - p[1] * H[2, 0]) / w ** 2, (H[1, 1] * w - p[1] * H[2, 1]) / w ** 2],
        ])


@dataclass
class Building:
    name: str
    floors: dict[str, Floor]
    cameras: dict[str, Camera]
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Building":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        floors = {
            key: Floor(
                walls=value["walls"],
                zones=[Zone(**z) for z in value.get("zones", [])],
                portals=[Portal(**p) for p in value.get("portals", [])],
            )
            for key, value in raw["floors"].items()
        }
        cameras = {}
        for key, value in raw["cameras"].items():
            recording = value.get("recording")
            cameras[key] = Camera(
                id=value["id"], floor=value["floor"], image_size=value["image_size"],
                image_to_floor=value["image_to_floor"], position=value.get("position"),
                recording=Recording(**recording) if recording else None,
            )
        return Building(raw["name"], floors, cameras, raw.get("notes", []))
