"""Assemble the shared world model: grids, camera coverage, reliability, timelines."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .building import Building, Camera
from .grid import FloorGrid, build_destinations, build_grid, camera_visibility, infer_doors
from .localize import calibration_quality
from .tracker import World


def observed_coverage(grid: FloorGrid, points: np.ndarray, radius: float = 0.75) -> np.ndarray:
    """Cells within ``radius`` of floor points where this camera detected people.

    Floor plans mix real walls with railings and glass, so pure line-of-sight
    can miss areas a camera does see. Where a camera has actually found people
    is direct evidence that it covers that area.
    """
    mask = np.zeros(grid.shape, np.uint8)
    if len(points):
        row, col = grid.to_cell(points)
        inside = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
        mask[row[inside], col[inside]] = 1
    r = max(1, int(round(radius / grid.resolution)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask, kernel).astype(bool)


def build_world(building: Building, cameras: dict[str, Camera], located: pd.DataFrame,
                frame_counts: dict[str, int], min_on_floor: float = 0.6,
                min_points: int = 20, infer_missing_doors: bool = True,
                destination_count: int = 16) -> tuple[World, pd.DataFrame]:
    """World model for the cameras present in ``located``.

    A camera is *unreliable* when fewer than ``min_on_floor`` of its full-body
    foot points land on walkable floor: its homography is broken, so its
    positions are ignored and it gives no negative information.
    """
    grids = {floor_id: build_grid(floor) for floor_id, floor in building.floors.items()}
    quality = calibration_quality(located, lambda f, xy: grids[f].is_walkable(xy))
    sane = {row.camera_id: cameras[row.camera_id].homography_sane()
            for row in quality.itertuples()}
    reliable = {
        row.camera_id: bool(sane[row.camera_id] and
                            (row.clean_points < min_points or row.on_floor >= min_on_floor))
        for row in quality.itertuples()
    }
    quality = quality.assign(homography_ok=quality.camera_id.map(sane),
                             reliable=quality.camera_id.map(reliable))
    # Doors missing from the plan, learnt from people walking through walls.
    inferred_doors: dict[str, list[list[float]]] = {}
    if infer_missing_doors:
        usable = located[located.fx.notna() & ~located.bottom_cut
                         & located.camera_id.map(lambda c: reliable.get(c, False))]
        for floor_id, grid in grids.items():
            on_floor = usable[usable.floor == floor_id].sort_values("time")
            tracks = [g[["fx", "fy"]].to_numpy()
                      for _, g in on_floor.groupby(["global_id", "camera_id"])]
            doors = infer_doors(grid, tracks)
            inferred_doors[floor_id] = [np.round(d, 2).tolist() for d in doors]
    visibility, frames, period, floor_of = {}, {}, {}, {}
    starts = {c: cameras[c].recording.start_seconds() for c in frame_counts}
    t0 = min(starts[c] for c in located.camera_id.unique())
    for camera_id, count in frame_counts.items():
        camera = cameras[camera_id]
        grid = grids[camera.floor]
        geometric = camera_visibility(grid, camera)
        clean = located[(located.camera_id == camera_id) & ~located.bottom_cut & located.fx.notna()]
        seen = observed_coverage(grid, clean[["fx", "fy"]].to_numpy())
        in_image = camera_visibility(grid, Camera(camera.id, camera.floor, camera.image_size,
                                                  camera.image_to_floor, None, None))
        visibility[camera_id] = (geometric | (seen & in_image)) & grid.walkable
        fps = camera.recording.fps
        frames[camera_id] = starts[camera_id] - t0 + np.arange(count) / fps
        period[camera_id] = 1.0 / fps
        floor_of[camera_id] = camera.floor
    world = World(grids, visibility, floor_of, frames, period, reliable)
    world.inferred_doors = inferred_doors
    # Destinations: where cameras see people (centres of their views) first,
    # then points spread over the rest of the floor.
    for floor_id, grid in grids.items():
        seeds = [grid.cell_centers()[visibility[c]].mean(0) for c in visibility
                 if floor_of[c] == floor_id and reliable.get(c, True) and visibility[c].any()]
        world.destinations[floor_id] = build_destinations(
            grid, count=destination_count, seeds=np.asarray(seeds) if seeds else None)
    quality["coverage_m2"] = quality.camera_id.map(
        lambda c: float(visibility[c].sum() * grids[floor_of[c]].resolution ** 2)
        if c in visibility else np.nan)
    return world, quality
