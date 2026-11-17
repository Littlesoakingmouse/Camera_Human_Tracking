"""Draw trajectories on the floor plans: summary images and a timeline video.

Static layers (walls, camera coverage, labels) are drawn once per floor and
reused; each video frame only draws what changes (recent trails, current
positions, prediction clouds). Colours match the GID colours of the camera
videos (``src.visualizer.stable_color``).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..visualizer import stable_color
from .building import Building
from .tracker import World

GREY = (150, 150, 150)


class FloorCanvas:
    def __init__(self, building: Building, floor_id: str, world: World,
                 px_per_m: float = 30.0, margin: float = 1.5) -> None:
        self.floor_id = floor_id
        floor = building.floors[floor_id]
        self.lo, self.hi = floor.bounds(margin)
        self.scale = px_per_m
        self.width = int((self.hi[0] - self.lo[0]) * px_per_m)
        self.height = int((self.hi[1] - self.lo[1]) * px_per_m) + 30
        self.background = self._draw_background(building, floor, world)

    def px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return np.c_[(xy[:, 0] - self.lo[0]) * self.scale,
                     30 + (self.hi[1] - xy[:, 1]) * self.scale].astype(np.int32)

    def _draw_background(self, building: Building, floor, world: World) -> np.ndarray:
        img = np.full((self.height, self.width, 3), 255, np.uint8)
        grid = world.grids[self.floor_id]
        # Camera coverage as a light tint (resampled from the grid).
        tint = np.zeros(grid.shape, bool)
        for camera, mask in world.visibility.items():
            if world.camera_floor[camera] == self.floor_id and world.reliable.get(camera, True):
                tint |= mask
        centers = grid.cell_centers()[tint]
        if len(centers):
            for x, y in self.px(centers):
                cv2.circle(img, (int(x), int(y)), max(1, int(self.scale * grid.resolution / 2)),
                           (245, 232, 214), -1)
        for line in floor.walls:
            cv2.polylines(img, [self.px(np.asarray(line, float))], False, (40, 40, 40), 2,
                          cv2.LINE_AA)
        for camera in building.cameras.values():
            if camera.floor != self.floor_id or camera.position is None:
                continue
            x, y = self.px(np.asarray(camera.position))[0]
            ok = world.reliable.get(camera.id, True)
            active = camera.id in world.camera_floor
            color = (0, 0, 220) if ok and active else GREY
            cv2.drawMarker(img, (int(x), int(y)), color, cv2.MARKER_TRIANGLE_UP, 12, 2)
            label = camera.id + ("" if ok else " (calib?)") + ("" if active else " (off)")
            cv2.putText(img, label, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, cv2.LINE_AA)
        cv2.putText(img, f"Floor {self.floor_id}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 2, cv2.LINE_AA)
        return img


def _dashed(img: np.ndarray, points: np.ndarray, color, gap: int = 2) -> None:
    for i in range(0, len(points) - 1, gap):
        cv2.line(img, tuple(map(int, points[i])), tuple(map(int, points[i + 1])), color, 1,
                 cv2.LINE_AA)


def _path(canvas: "FloorCanvas", part: pd.DataFrame) -> np.ndarray:
    """Pixel path of a run; predicted runs are smoothed (the representative
    particle can switch between neighbouring hypotheses from step to step)."""
    xy = part[["x", "y"]].to_numpy()
    if part.state.iloc[0] != "observed" and len(xy) >= 3:
        xy = pd.DataFrame(xy).rolling(5, center=True, min_periods=1).mean().to_numpy()
    return canvas.px(xy)


def _segments(rows: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a person's rows into runs with the same state and floor."""
    key = ((rows.state != rows.state.shift()) | (rows.floor != rows.floor.shift())
           | (rows.segment != rows.segment.shift()))
    return [part for _, part in rows.groupby(key.cumsum())]


def summary_images(building: Building, world: World, table: pd.DataFrame,
                   out_dir: Path) -> list[Path]:
    """One image per floor with every trajectory: solid = seen, dashed = predicted."""
    paths = []
    for floor_id in building.floors:
        canvas = FloorCanvas(building, floor_id, world)
        img = canvas.background.copy()
        rows = table[(table.floor == floor_id) & table.x.notna()]
        for gid, person in rows.groupby("global_id"):
            color = stable_color(int(gid))
            for part in _segments(person):
                pts = _path(canvas, part)
                if part.state.iloc[0] == "observed":
                    cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
                else:
                    _dashed(img, pts, color)
            start = canvas.px(person[["x", "y"]].to_numpy()[:1])[0]
            cv2.putText(img, str(gid), (int(start[0]) + 3, int(start[1]) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        path = out_dir / f"floor_{floor_id}_trajectories.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def timeline_video(building: Building, world: World, table: pd.DataFrame, clouds: dict,
                   path: Path, step: float = 0.5, fps: int = 10, trail: float = 30.0,
                   start_clock: float | None = None, detail_seconds: float = 20.0,
                   max_circle_m: float = 6.0) -> Path:
    """Video of all floors side by side; one frame per ``step`` seconds of time."""
    floors = [f for f in building.floors if (table.floor == f).any()]
    canvases = [FloorCanvas(building, f, world) for f in floors]
    height = max(c.height for c in canvases)
    width = sum(c.width for c in canvases)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {path}")
    t_min, t_max = float(table.time.min()), float(table.time.max())
    by_gid = {gid: rows.reset_index(drop=True) for gid, rows in table.groupby("global_id")}
    try:
        for t in np.arange(t_min, t_max + step, step):
            panels = []
            for canvas in canvases:
                img = canvas.background.copy()
                for gid, rows in by_gid.items():
                    color = stable_color(int(gid))
                    recent = rows[(rows.time > t - trail) & (rows.time <= t)
                                  & (rows.floor == canvas.floor_id) & rows.x.notna()]
                    if recent.empty:
                        continue
                    trail_rows = recent[(recent.state == "observed")
                                        | (recent.since_seen <= detail_seconds)]
                    for part in (_segments(trail_rows) if len(trail_rows) else []):
                        pts = _path(canvas, part)
                        if part.state.iloc[0] == "observed":
                            cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
                        else:
                            _dashed(img, pts, color)
                    now = recent.iloc[-1]
                    if t - now.time > step * 1.01:
                        continue  # not current any more (lost, other floor, or ended)
                    centre = canvas.px(np.array([now.x, now.y]))[0]
                    if now.state == "observed":
                        cv2.circle(img, tuple(map(int, centre)), 6, color, -1, cv2.LINE_AA)
                    else:
                        # Recently lost people get full detail; long-lost ones only a
                        # faint hint, so dozens of old predictions do not hide the map.
                        recent_loss = now.since_seen <= detail_seconds
                        cloud = clouds.get(int(now.row_id))
                        if cloud is not None:
                            shown = cloud if recent_loss else cloud[:12]
                            for x, y in canvas.px(shown):
                                cv2.circle(img, (int(x), int(y)), 1, color, -1)
                        if not recent_loss:
                            continue
                        radius_m = 2 * max(now.sx, now.sy)
                        if radius_m <= max_circle_m:
                            cv2.circle(img, tuple(map(int, centre)),
                                       max(int(radius_m * canvas.scale), 4), color, 1, cv2.LINE_AA)
                    cv2.putText(img, str(gid), (int(centre[0]) + 7, int(centre[1]) - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)
                panel = np.full((height, canvas.width, 3), 255, np.uint8)
                panel[:canvas.height] = img
                panels.append(panel)
            frame = np.hstack(panels)
            # start_clock is a local-time POSIX value (datetime.timestamp of a naive time).
            label = (datetime.fromtimestamp(start_clock + t).strftime("%H:%M:%S")
                     if start_clock is not None else f"t = {t:7.1f} s")
            cv2.putText(frame, label, (width - 120, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return path
