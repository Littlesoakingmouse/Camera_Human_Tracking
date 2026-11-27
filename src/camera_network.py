"""v4.0: cameras share one clock and one floor plan to help each other match people.

Appearance alone cannot tell whether a person seen by camera A could be the one
seen by camera B. The building can:

- **common clock**: each camera's frames are placed on one timeline from its
  recording start and true frame rate (``Building.cameras[*].recording``), so a
  time gap between two cameras means the same thing everywhere;
- **feasibility** (hard): where camera A last saw a person and where camera B
  first saw the candidate are floor points. If covering that distance in the
  available time needs a speed no one walks indoors, or both cameras see the two
  identities at the same moment in different places, they are different people.
  The straight-line distance is used, a lower bound of the walking distance, so
  a door missing from the plan can never forbid a true match;
- **plausibility** (soft): a gap that matches the walking time along the floor
  plan (around walls, through doors) is evidence for the match; a much longer
  gap is neutral. The bonus is added to the appearance similarity.

Pairs the network cannot judge (camera with a broken homography, different
floors, no clock) get neither a constraint nor a bonus.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .floor_map.building import Building, Camera
from .floor_map.grid import FloorGrid, build_grid
from .floor_map.localize import LocalizerConfig, localize
from .track_database import LocalTrack


@dataclass
class NetworkConfig:
    max_speed: float = 2.5  # m/s: faster than anyone walks indoors
    position_slack: float = 2.0  # m: localisation error of two floor points together
    walk_speed: float = 1.2  # m/s: typical walking speed for the expected transit time
    transit_grace: float = 5.0  # s: extra time before a transit stops being "direct"
    # s: how fast the bonus fades for longer gaps. Short on purpose: with a long
    # tail most different-person pairs got some bonus (HDA: 27 % of them vs 22 %
    # of same-person pairs), so only direct transits should count.
    transit_tau: float = 10.0
    bonus_weight: float = 0.05  # added to appearance similarity for a direct transit
    endpoint_frames: int = 3  # boxes averaged for where a person enters/leaves a camera
    simultaneous_window: float = 0.6  # s: two cameras' boxes this close in time are "now"
    min_simultaneous: int = 2  # simultaneous box pairs needed to judge co-location
    min_on_floor: float = 0.6  # share of foot points on walkable floor to trust a camera
    min_points: int = 20


@dataclass
class TrackPlace:
    """Where and when one identity was on the floor, on the common clock."""

    floor: str | None
    times: np.ndarray  # (N,) common-clock seconds of the boxes with a floor position
    xy: np.ndarray  # (N, 2) metres
    entry: np.ndarray | None
    exit: np.ndarray | None


def _graph(grid: FloorGrid) -> tuple[coo_matrix, np.ndarray]:
    """8-neighbour graph of walkable cells; returns (graph, cell -> node index)."""
    rows, cols = grid.shape
    index = np.full(grid.shape, -1, np.int64)
    walk = grid.walkable
    index[walk] = np.arange(int(walk.sum()))
    src, dst, weight = [], [], []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = index[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
        b = index[max(0, dr):rows - max(0, -dr) or None, max(0, dc):cols - max(0, -dc) or None]
        ok = (a >= 0) & (b >= 0)
        src.append(a[ok])
        dst.append(b[ok])
        weight.append(np.full(int(ok.sum()), np.hypot(dr, dc) * grid.resolution))
    n = int(walk.sum())
    graph = coo_matrix((np.concatenate(weight), (np.concatenate(src), np.concatenate(dst))),
                       shape=(n, n))
    return graph, index


class CameraNetwork:
    """Clock and floor plan shared by all cameras; produces the pair prior."""

    def __init__(self, building: Building, sizes: dict[str, tuple[int, int]],
                 config: NetworkConfig = NetworkConfig()) -> None:
        self.config = config
        self.cameras: dict[str, Camera] = {
            cid: (cam.rescaled(*sizes[cid]) if cid in sizes else cam)
            for cid, cam in building.cameras.items() if cid in sizes
        }
        starts = {cid: cam.recording.start_seconds() for cid, cam in self.cameras.items()
                  if cam.recording is not None}
        self.t0 = min(starts.values()) if starts else 0.0
        self.offset = {cid: start - self.t0 for cid, start in starts.items()}
        self.fps = {cid: self.cameras[cid].recording.fps for cid in starts}
        self.building = building
        self._grids: dict[str, FloorGrid] = {}
        self._graphs: dict[str, tuple[coo_matrix, np.ndarray, np.ndarray]] = {}
        self.reliable: dict[str, bool] = {}
        self.quality: pd.DataFrame | None = None
        self.places: dict[tuple[str, int], TrackPlace] = {}

    # ----------------------------------------------------------------- clock
    def has_clock(self, camera_id: str) -> bool:
        return camera_id in self.offset

    def time(self, camera_id: str, frame: np.ndarray | int) -> np.ndarray | float:
        return self.offset[camera_id] + np.asarray(frame) / self.fps[camera_id]

    def retime(self, track: LocalTrack) -> LocalTrack:
        """Copy of ``track`` with start/end times on the common clock."""
        if not self.has_clock(track.camera_id):
            return track
        return replace(track, start_time=float(self.time(track.camera_id, track.start_frame)),
                       end_time=float(self.time(track.camera_id, track.end_frame)))

    # ----------------------------------------------------------------- floor
    def grid(self, floor: str) -> FloorGrid:
        if floor not in self._grids:
            self._grids[floor] = build_grid(self.building.floors[floor])
        return self._grids[floor]

    def _locate(self, tracks: list[LocalTrack]) -> pd.DataFrame:
        rows = []
        for track in tracks:
            if track.camera_id not in self.cameras or not self.has_clock(track.camera_id):
                continue
            for frame, obs in track.observations.items():
                x1, y1, x2, y2 = obs.bbox
                rows.append((track.camera_id, track.local_track_id, frame,
                             x1, y1, x2 - x1, y2 - y1))
        table = pd.DataFrame(rows, columns=["camera_id", "track_id", "frame_index",
                                            "x", "y", "w", "h"])
        if table.empty:
            return table.assign(floor=[], fx=[], fy=[], bottom_cut=[], time=[])
        located = localize(table, self.cameras, LocalizerConfig())
        located["time"] = [self.time(c, f) for c, f in
                           zip(located.camera_id, located.frame_index)]
        return located

    def _assess(self, located: pd.DataFrame) -> None:
        """Trust a camera's positions only if its homography puts feet on the floor."""
        rows = []
        for camera_id, camera in self.cameras.items():
            group = located[located.camera_id == camera_id]
            clean = group[~group.bottom_cut & group.fx.notna()]
            on_floor = (float(np.mean(self.grid(camera.floor).is_walkable(
                clean[["fx", "fy"]].to_numpy()))) if len(clean) else float("nan"))
            sane = camera.homography_sane()
            ok = bool(sane and len(clean) >= self.config.min_points
                      and on_floor >= self.config.min_on_floor)
            self.reliable[camera_id] = ok
            rows.append({"camera_id": camera_id, "floor": camera.floor,
                         "clock_offset_s": self.offset.get(camera_id, np.nan),
                         "fps": self.fps.get(camera_id, np.nan), "homography_ok": sane,
                         "clean_points": len(clean), "on_floor": on_floor, "reliable": ok})
        self.quality = pd.DataFrame(rows)

    def prepare(self, tracks: list[LocalTrack]) -> None:
        located = self._locate(tracks)
        self._assess(located)
        k = self.config.endpoint_frames
        self.places = {}
        for (camera_id, track_id), group in located.groupby(["camera_id", "track_id"]):
            camera = self.cameras[camera_id]
            if not self.reliable.get(camera_id, False):
                continue
            group = group[group.fx.notna()].sort_values("time")
            xy = group[["fx", "fy"]].to_numpy(float)
            on_floor = self.grid(camera.floor).is_walkable(xy)
            group, xy = group[on_floor], xy[on_floor]
            if not len(xy):
                continue
            # Prefer full-body boxes for where a person enters and leaves.
            clean = ~group.bottom_cut.to_numpy()
            ends = xy[clean] if clean.sum() >= min(k, len(xy)) else xy
            self.places[(camera_id, int(track_id))] = TrackPlace(
                camera.floor, group.time.to_numpy(float), xy,
                np.median(ends[:k], axis=0), np.median(ends[-k:], axis=0))

    def walking_distance(self, floor: str, sources: np.ndarray,
                         targets: np.ndarray) -> np.ndarray:
        """(S, T) walking distance in metres around walls; inf where unreachable."""
        grid = self.grid(floor)
        if floor not in self._graphs:
            graph, index = _graph(grid)
            # Points just off the walkable area (feet on a wall line) snap to the nearest cell.
            _, nearest = distance_transform_edt(~grid.walkable, return_indices=True)
            self._graphs[floor] = (graph.tocsr(), index, nearest)
        graph, index, nearest = self._graphs[floor]

        def nodes(points: np.ndarray) -> np.ndarray:
            row, col = grid.to_cell(points)
            row = np.clip(row, 0, grid.shape[0] - 1)
            col = np.clip(col, 0, grid.shape[1] - 1)
            return index[nearest[0][row, col], nearest[1][row, col]]

        src, dst = nodes(sources), nodes(targets)
        return dijkstra(graph, directed=False, indices=src)[:, dst]

    # ----------------------------------------------------------------- prior
    def __call__(self, tracks: list[LocalTrack]) -> tuple[np.ndarray, np.ndarray]:
        """(forbidden, bonus) for every pair of ``tracks`` (in the given order)."""
        cfg = self.config
        if not self.places:
            self.prepare(tracks)
        count = len(tracks)
        forbidden = np.zeros((count, count), dtype=bool)
        bonus = np.zeros((count, count))
        places = [self.places.get(track.key) for track in tracks]
        walk: dict[tuple[int, int], float] = {}
        by_floor: dict[str, list[int]] = {}
        for i, place in enumerate(places):
            if place is not None:
                by_floor.setdefault(place.floor, []).append(i)
        for floor, members in by_floor.items():
            exits = np.array([places[i].exit for i in members])
            entries = np.array([places[i].entry for i in members])
            distance = self.walking_distance(floor, exits, entries)
            for a, i in enumerate(members):
                for b, j in enumerate(members):
                    walk[(i, j)] = float(distance[a, b])

        for i in range(count):
            for j in range(i + 1, count):
                a, b = places[i], places[j]
                if a is None or b is None or a.floor != b.floor:
                    continue
                verdict, plausible = self._judge(a, b, i, j, walk)
                forbidden[i, j] = forbidden[j, i] = verdict
                if not verdict and tracks[i].camera_id != tracks[j].camera_id:
                    bonus[i, j] = bonus[j, i] = cfg.bonus_weight * plausible
        self.last = (forbidden, bonus)
        return forbidden, bonus

    def _judge(self, a: TrackPlace, b: TrackPlace, i: int, j: int,
               walk: dict[tuple[int, int], float]) -> tuple[bool, float]:
        """(impossible, plausibility in [0, 1]) for one identity pair."""
        cfg = self.config
        overlap = min(a.times[-1], b.times[-1]) - max(a.times[0], b.times[0])
        if overlap >= -cfg.simultaneous_window:
            # Seen at the same time: compare where they are at those moments.
            idx = np.searchsorted(b.times, a.times)
            lo = np.clip(idx - 1, 0, len(b.times) - 1)
            hi = np.clip(idx, 0, len(b.times) - 1)
            pick = np.where(np.abs(b.times[lo] - a.times) <= np.abs(b.times[hi] - a.times), lo, hi)
            dt = np.abs(b.times[pick] - a.times)
            close = dt <= cfg.simultaneous_window
            if close.sum() >= cfg.min_simultaneous:
                gap = np.linalg.norm(a.xy[close] - b.xy[pick[close]], axis=1)
                reach = cfg.position_slack + cfg.max_speed * dt[close]
                if np.median(gap - reach) > 0:
                    return True, 0.0
                return False, float(np.median(gap) <= cfg.position_slack / 2)
            if overlap > 0:
                return False, 0.0  # overlapping but never seen together: no evidence
            # Back to back within the window: judge as a transit.
        first, second, (fi, si) = (a, b, (i, j)) if a.times[-1] <= b.times[-1] else (b, a, (j, i))
        gap = max(0.0, second.times[0] - first.times[-1])
        straight = float(np.linalg.norm(second.entry - first.exit))
        if straight > cfg.position_slack + cfg.max_speed * gap:
            return True, 0.0
        distance = walk.get((fi, si), np.inf)
        if not np.isfinite(distance):
            distance = straight
        expected = max(0.0, distance - cfg.position_slack) / cfg.walk_speed
        excess = max(0.0, gap - expected - cfg.transit_grace)
        return False, float(np.exp(-excess / cfg.transit_tau))


def network_config(values: dict) -> NetworkConfig:
    known = {f for f in NetworkConfig.__dataclass_fields__}
    return NetworkConfig(**{k: v for k, v in values.items() if k in known})


def load_network(building_path: Path, sizes: dict[str, tuple[int, int]],
                 values: dict) -> CameraNetwork:
    return CameraNetwork(Building.load(building_path), sizes, network_config(values))
