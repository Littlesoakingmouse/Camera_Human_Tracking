"""Raster views of a floor: where people can walk and what each camera sees.

Both are computed once from the vector walls and cached in memory:
- walkable: inside the building and not on a wall;
- visibility of a camera: floor cells that project inside its image *and* that
  it can see along a straight line not blocked by a wall.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .building import Camera, Floor


@dataclass
class FloorGrid:
    origin: np.ndarray  # floor coordinates (metres) of cell (0, 0)'s lower-left corner
    resolution: float  # metres per cell
    walls: np.ndarray  # bool (rows, cols): wall cells
    walkable: np.ndarray  # bool (rows, cols)
    interior: np.ndarray | None = None  # bool: inside the building (walls included)

    @property
    def shape(self) -> tuple[int, int]:
        return self.walls.shape

    def to_cell(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row/column indices (row 0 = top = largest Y)."""
        xy = np.nan_to_num(np.atleast_2d(xy), nan=-1e9)  # NaN -> far outside the grid
        col = np.floor((xy[:, 0] - self.origin[0]) / self.resolution).astype(np.int64)
        row = self.shape[0] - 1 - np.floor((xy[:, 1] - self.origin[1]) / self.resolution).astype(np.int64)
        return row, col

    def cell_centers(self) -> np.ndarray:
        rows, cols = self.shape
        x = self.origin[0] + (np.arange(cols) + 0.5) * self.resolution
        y = self.origin[1] + (rows - 1 - np.arange(rows) + 0.5) * self.resolution
        return np.stack(np.meshgrid(x, y), axis=-1)  # (rows, cols, 2)

    def lookup(self, mask: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Value of ``mask`` at points; points outside the grid are False."""
        row, col = self.to_cell(xy)
        inside = (row >= 0) & (row < self.shape[0]) & (col >= 0) & (col < self.shape[1])
        out = np.zeros(len(row), dtype=bool)
        out[inside] = mask[row[inside], col[inside]]
        return out

    def is_walkable(self, xy: np.ndarray) -> np.ndarray:
        return self.lookup(self.walkable, xy)

    def segment_clear(self, start: np.ndarray, end: np.ndarray, samples: int = 6) -> np.ndarray:
        """True where the straight move start -> end stays on walkable cells."""
        ok = np.ones(len(start), dtype=bool)
        for t in np.linspace(0.0, 1.0, samples)[1:]:
            ok &= self.is_walkable(start + (end - start) * t)
        return ok


def build_grid(floor: Floor, resolution: float = 0.1, close_gap: float = 1.2,
               margin: float = 2.0) -> FloorGrid:
    """Rasterise walls and find the building interior.

    Floor plans have small gaps (doors, windows drawn as dashes). The outside is
    found by flood-filling from the border after closing gaps up to
    ``close_gap`` metres, then the closing is undone so the interior keeps its
    true extent; interior doors stay open because only the original walls block
    movement.
    """
    lo, hi = floor.bounds(margin)
    cols = int(np.ceil((hi[0] - lo[0]) / resolution))
    rows = int(np.ceil((hi[1] - lo[1]) / resolution))
    walls = np.zeros((rows, cols), np.uint8)
    for line in floor.walls:
        pts = np.asarray(line, float)
        px = np.c_[(pts[:, 0] - lo[0]) / resolution, rows - 1 - (pts[:, 1] - lo[1]) / resolution]
        cv2.polylines(walls, [np.round(px).astype(np.int32)], False, 1, 1)
    radius = max(1, int(round(close_gap / 2 / resolution)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.dilate(walls, kernel)
    reach = np.zeros((rows + 2, cols + 2), np.uint8)
    fill = closed.copy()
    cv2.floodFill(fill, reach, (0, 0), 2)
    outside = (fill == 2).astype(np.uint8)
    outside = cv2.dilate(outside, kernel)  # give back the band added by the closing
    walkable = (outside == 0) & (walls == 0)
    return FloorGrid(np.asarray(lo, float), resolution, walls.astype(bool), walkable,
                     outside == 0)


def open_door(grid: FloorGrid, at: np.ndarray, width: float = 1.0) -> None:
    """Remove wall cells within ``width / 2`` of ``at`` (inside the building only)."""
    centers = grid.cell_centers()
    near = np.linalg.norm(centers - np.asarray(at, float), axis=-1) <= width / 2
    inside = grid.interior if grid.interior is not None else np.ones(grid.shape, bool)
    grid.walls[near & inside] = False
    grid.walkable[near & inside] = True


def infer_doors(grid: FloorGrid, tracks: list[np.ndarray], max_step: float = 2.5,
                min_crossings: int = 5) -> list[np.ndarray]:
    """Openings the floor plan is missing, found from people walking through them.

    ``tracks`` are ``(N, 2)`` floor positions of one person in one camera at
    consecutive frames. A step of at most ``max_step`` metres that goes from one
    walkable region into another, disconnected one crosses a wall that cannot
    be there. ``min_crossings`` such steps between the same two regions open a
    door at the wall point closest to their median crossing.
    """
    count, labels = cv2.connectedComponents(grid.walkable.astype(np.uint8), connectivity=8)
    crossings: dict[tuple[int, int], list[np.ndarray]] = {}
    for points in tracks:
        if len(points) < 2:
            continue
        row, col = grid.to_cell(points)
        ok = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
        region = np.zeros(len(points), int)
        region[ok] = labels[row[ok], col[ok]]
        step = np.linalg.norm(np.diff(points, axis=0), axis=1)
        for i in np.flatnonzero((region[:-1] > 0) & (region[1:] > 0)
                                & (region[:-1] != region[1:]) & (step <= max_step)):
            pair = tuple(sorted((int(region[i]), int(region[i + 1]))))
            crossings.setdefault(pair, []).append((points[i] + points[i + 1]) / 2)
    doors = []
    wall_cells = grid.cell_centers()[grid.walls]
    for pair, mids in crossings.items():
        if len(mids) < min_crossings:
            continue
        centre = np.median(np.asarray(mids), axis=0)
        door = wall_cells[int(np.argmin(np.linalg.norm(wall_cells - centre, axis=1)))]
        open_door(grid, door)
        doors.append(door)
    return doors


def camera_visibility(grid: FloorGrid, camera: Camera, max_range: float = 25.0,
                      image_margin: float = 0.02, min_clearance: float = 0.4) -> np.ndarray:
    """Floor cells the camera can see: inside its image and not hidden by a wall."""
    centers = grid.cell_centers().reshape(-1, 2)
    candidates = np.flatnonzero(grid.walkable.reshape(-1))
    uv = camera.to_image(centers[candidates])
    width, height = camera.image_size
    mu, mv = image_margin * width, image_margin * height
    in_image = ((uv[:, 0] >= mu) & (uv[:, 0] <= width - mu) &
                (uv[:, 1] >= mv) & (uv[:, 1] <= height - mv))
    candidates = candidates[in_image]
    visible = np.zeros(grid.walkable.size, dtype=bool)
    if camera.position is None or len(candidates) == 0:
        visible[candidates] = True
        return visible.reshape(grid.shape)
    origin = np.asarray(camera.position, float)
    targets = centers[candidates]
    distance = np.linalg.norm(targets - origin, axis=1)
    keep = distance <= max_range
    targets, candidates, distance = targets[keep], candidates[keep], distance[keep]
    clear = np.ones(len(targets), dtype=bool)
    steps = int(np.ceil(max_range / (grid.resolution / 2)))
    for t in np.linspace(0.0, 1.0, steps):
        point = origin + (targets - origin) * t[None]
        # Cameras are mounted on walls: ignore the first metres next to the camera.
        near_camera = distance * t < min_clearance
        hit = grid.lookup(grid.walls, point) & ~near_camera & (t < 0.999)
        clear &= ~hit
    visible[candidates[clear]] = True
    return visible.reshape(grid.shape)


_NEIGHBOURS = [(-1, -1, np.sqrt(2)), (-1, 0, 1.0), (-1, 1, np.sqrt(2)), (0, -1, 1.0),
               (0, 1, 1.0), (1, -1, np.sqrt(2)), (1, 0, 1.0), (1, 1, np.sqrt(2))]


def geodesic_distance(grid: FloorGrid, sources: np.ndarray, limit: float = np.inf) -> np.ndarray:
    """Walking distance (metres) from ``sources`` to every cell, around walls.

    Iterative 8-neighbour relaxation on the walkable grid; unreachable cells are
    ``inf``. ``sources`` is ``(N, 2)`` floor points. Stops early past ``limit``.
    """
    walkable = grid.walkable
    distance = np.full(grid.shape, np.inf, np.float32)
    row, col = grid.to_cell(np.atleast_2d(sources))
    inside = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
    row, col = row[inside], col[inside]
    if not len(row):
        return distance
    distance[row, col] = 0.0
    padded = np.full((grid.shape[0] + 2, grid.shape[1] + 2), np.inf, np.float32)
    rows, cols = grid.shape
    for _ in range(rows * cols):
        padded[1:-1, 1:-1] = distance
        best = distance.copy()
        for dr, dc, w in _NEIGHBOURS:
            shifted = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols] + w * grid.resolution
            np.minimum(best, shifted, out=best)
        best[~walkable] = np.inf
        best[row, col] = 0.0
        changed = best < distance
        distance = best
        if not changed.any() or distance[changed].min() > limit:
            break
    return distance


def farthest_points(grid: FloorGrid, count: int, seeds: np.ndarray | None = None,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """Spread ``count`` walkable points over the floor (farthest-point sampling).

    They serve as destinations people may walk to. ``seeds`` (for example the
    centres of camera views, where people are known to go) are kept first.
    """
    rng = rng or np.random.default_rng(0)
    cells = grid.cell_centers()[grid.walkable]
    chosen = [] if seeds is None else [np.asarray(s, float) for s in np.atleast_2d(seeds)]
    if not chosen:
        chosen.append(cells[rng.integers(len(cells))])
    nearest = np.min(np.linalg.norm(cells[:, None] - np.asarray(chosen)[None], axis=2), axis=1)
    while len(chosen) < count:
        pick = cells[int(np.argmax(nearest))]
        chosen.append(pick)
        nearest = np.minimum(nearest, np.linalg.norm(cells - pick, axis=1))
    return np.asarray(chosen)


@dataclass
class Destinations:
    """Places people walk to and the walking distance to each from every cell.

    ``steps`` caches, for every destination and cell, the unit direction of the
    first step along the shortest path, so moving thousands of particles is a
    single table lookup.
    """

    points: np.ndarray  # (K, 2)
    distance: np.ndarray  # (K, rows, cols) metres, inf where unreachable
    steps: np.ndarray  # (K, rows, cols, 2) unit step direction in floor axes

    def _cells(self, grid: FloorGrid, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row, col = grid.to_cell(xy)
        return np.clip(row, 0, grid.shape[0] - 1), np.clip(col, 0, grid.shape[1] - 1)

    def direction(self, grid: FloorGrid, goal: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Unit step direction from ``xy`` towards destination ``goal`` along the floor."""
        row, col = self._cells(grid, xy)
        return self.steps[goal, row, col].astype(float)

    def remaining(self, grid: FloorGrid, goal: np.ndarray, xy: np.ndarray) -> np.ndarray:
        row, col = self._cells(grid, xy)
        return self.distance[goal, row, col]


def descent_steps(distance: np.ndarray) -> np.ndarray:
    """Direction to the neighbour with the smallest walking distance, per cell."""
    rows, cols = distance.shape
    padded = np.full((rows + 2, cols + 2), np.inf, np.float32)
    padded[1:-1, 1:-1] = distance
    best = distance.copy()
    steps = np.zeros((rows, cols, 2), np.float32)
    for dr, dc, w in _NEIGHBOURS:
        value = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        better = value < best
        best = np.where(better, value, best)
        # Row index grows downwards, i.e. towards smaller Y.
        steps[better] = np.array([dc, -dr], np.float32) / np.float32(w)
    norm = np.linalg.norm(steps, axis=-1, keepdims=True)
    return np.where(norm > 0, steps / np.maximum(norm, 1e-9), 0).astype(np.float32)


def build_destinations(grid: FloorGrid, count: int = 16,
                       seeds: np.ndarray | None = None) -> Destinations:
    points = farthest_points(grid, count, seeds)
    fields = np.stack([geodesic_distance(grid, p[None]) for p in points])
    steps = np.stack([descent_steps(field) for field in fields])
    return Destinations(points, fields, steps)
