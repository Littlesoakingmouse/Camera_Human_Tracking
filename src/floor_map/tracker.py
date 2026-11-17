"""Building-wide position of every global ID, seen or not.

All cameras report into one shared state per person (global ID):

- **seen**: a Kalman filter (position + velocity on the floor plan) fuses every
  camera that observes the person at that moment;
- **not seen**: a particle filter continues from the last Kalman state. Particles
  walk at human speeds, cannot cross walls, and are removed from areas a
  working camera currently sees without detecting the person (negative
  information: "camera X looks at this corridor and the person is not there").

When any camera sees the person again, the Kalman filter restarts from that
measurement. The output is one row per person per time step with the state,
the estimate, its uncertainty, and (for prediction) a particle sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .grid import FloorGrid


@dataclass
class TrackerConfig:
    step: float = 0.5  # seconds between output rows while predicting
    accel_sigma: float = 1.0  # m/s^2, Kalman process noise
    init_speed_sigma: float = 1.0  # m/s, velocity uncertainty of a new track
    gate: float = 13.8  # Mahalanobis^2 (99.9 % for 2 dof): reject absurd jumps
    max_rejects: int = 3  # consecutive rejected measurements before a restart
    lost_after: float = 2.0  # seconds without measurement before predicting
    max_predict: float = 90.0  # seconds of prediction before declaring "lost"
    particles: int = 400
    walk_speed_sigma: float = 0.6  # m/s, random change of velocity per second
    max_speed: float = 2.0  # m/s
    detect_prob: float = 0.6  # chance a camera detects a person in its view
    use_walls: bool = True
    use_negative: bool = True
    # "random": velocity random walk, blocked by walls (default: best on HDA).
    # "goal": each particle walks the shortest path to a destination (through
    # doors, along corridors); on HDA it was less accurate and over-confident.
    motion: str = "random"
    walk_speed: float = 1.1  # m/s, mean walking speed in the goal model
    walk_speed_spread: float = 0.3
    stay_fraction: float = 0.15  # share of hypotheses where the person stands still
    goal_bias: float = 3.0  # how strongly the last velocity selects destinations
    # Share of particles re-drawn each step from everywhere the person could have
    # walked to since last seen. Keeps the uncertainty honest on long gaps, when
    # no camera narrows down where the person went.
    diffuse_rate: float = 0.08
    off_floor_tolerance: float = 0.5  # metres
    seed: int = 0


@dataclass
class Prediction:
    """Particle cloud of one person between two sightings."""

    floor: str
    pos: np.ndarray  # (N, 2)
    vel: np.ndarray  # (N, 2)
    weight: np.ndarray  # (N,)
    started: float
    goal: np.ndarray | None = None  # (N,) destination index (goal model)
    speed: np.ndarray | None = None  # (N,) walking speed (goal model)
    origin: np.ndarray | None = None  # last seen position
    reach: np.ndarray | None = None  # walking distance from origin (lazy)

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        """Representative position and covariance of the cloud.

        The weighted mean of a cloud split between two corridors can fall inside
        a wall; the particle closest to it is always a place a person can be.
        """
        w = self.weight / self.weight.sum()
        mean = w @ self.pos
        diff = self.pos - mean
        cov = (diff * w[:, None]).T @ diff
        nearest = self.pos[int(np.argmin(np.einsum("ij,ij->i", diff, diff)))]
        return nearest, cov


@dataclass
class _Kalman:
    floor: str
    x: np.ndarray  # (4,) x, y, vx, vy
    P: np.ndarray  # (4, 4)
    t: float
    rejects: int = 0


@dataclass
class World:
    """Static knowledge shared by all cameras: grids, visibility, timelines."""

    grids: dict[str, FloorGrid]
    visibility: dict[str, np.ndarray]  # camera -> bool grid on its floor
    camera_floor: dict[str, str]
    camera_frames: dict[str, np.ndarray]  # camera -> sorted frame times it processed
    frame_period: dict[str, float]
    reliable: dict[str, bool] = field(default_factory=dict)
    destinations: dict = field(default_factory=dict)  # floor -> grid.Destinations

    def cameras_active(self, floor: str, t: float) -> list[str]:
        """Working cameras on ``floor`` that produced a frame close to ``t``."""
        active = []
        for camera, times in self.camera_frames.items():
            if self.camera_floor[camera] != floor or not self.reliable.get(camera, True):
                continue
            i = np.searchsorted(times, t)
            near = [times[j] for j in (i - 1, i) if 0 <= j < len(times)]
            if near and min(abs(n - t) for n in near) <= self.frame_period[camera] / 2 + 1e-6:
                active.append(camera)
        return active


class BuildingTracker:
    def __init__(self, world: World, config: TrackerConfig = TrackerConfig()) -> None:
        self.world = world
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        # Measurements may land a little off the drawn floor (calibration error);
        # farther than ``off_floor_tolerance`` they are projection failures.
        import cv2

        self._near_floor = {}
        for floor, grid in world.grids.items():
            r = max(1, int(round(config.off_floor_tolerance / grid.resolution)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            self._near_floor[floor] = cv2.dilate(grid.walkable.astype(np.uint8), kernel).astype(bool)

    # ---------------------------------------------------------------- Kalman
    def _kf_start(self, floor: str, z: np.ndarray, R: np.ndarray, t: float) -> _Kalman:
        P = np.zeros((4, 4))
        P[:2, :2] = R
        P[2:, 2:] = np.eye(2) * self.cfg.init_speed_sigma ** 2
        return _Kalman(floor, np.r_[z, 0.0, 0.0], P, t)

    def _kf_predict(self, kf: _Kalman, t: float) -> None:
        dt = max(0.0, t - kf.t)
        if dt == 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.cfg.accel_sigma ** 2
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        kf.x = F @ kf.x
        kf.P = F @ kf.P @ F.T + G @ G.T * q
        kf.t = t

    def _kf_update(self, kf: _Kalman, z: np.ndarray, R: np.ndarray) -> bool:
        Hm = np.eye(2, 4)
        S = Hm @ kf.P @ Hm.T + R
        innovation = z - Hm @ kf.x
        if innovation @ np.linalg.solve(S, innovation) > self.cfg.gate:
            kf.rejects += 1
            return False
        K = kf.P @ Hm.T @ np.linalg.inv(S)
        kf.x = kf.x + K @ innovation
        kf.P = (np.eye(4) - K @ Hm) @ kf.P
        speed = float(np.hypot(kf.x[2], kf.x[3]))
        if speed > self.cfg.max_speed:  # people walk; faster means a bad measurement
            kf.x[2:] *= self.cfg.max_speed / speed
        kf.rejects = 0
        return True

    # ------------------------------------------------------------ particles
    def _pf_start(self, kf: _Kalman) -> Prediction:
        n = self.cfg.particles
        sample = self.rng.multivariate_normal(kf.x, kf.P + np.eye(4) * 1e-6, size=n)
        pos, vel = sample[:, :2], sample[:, 2:]
        grid = self.world.grids[kf.floor]
        if self.cfg.use_walls:
            bad = ~grid.is_walkable(pos)
            pos[bad] = kf.x[:2]  # start invalid samples at the estimate itself
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(speed > self.cfg.max_speed, vel / speed * self.cfg.max_speed, vel)
        pred = Prediction(kf.floor, pos, vel, np.full(n, 1.0 / n), kf.t, origin=kf.x[:2].copy())
        dest = self.world.destinations.get(kf.floor)
        if self.cfg.motion == "goal" and dest is not None:
            pred.goal, pred.speed = self._choose_goals(dest, grid, kf.x[:2], kf.x[2:], n)
        return pred

    def _choose_goals(self, dest, grid, position, velocity, n):
        """Destinations reachable from here, preferring those ahead of the person."""
        k = len(dest.points)
        reachable = np.isfinite(dest.remaining(grid, np.arange(k), np.repeat(position[None], k, 0)))
        if not reachable.any():
            reachable[:] = True
        score = np.zeros(k)
        speed = float(np.linalg.norm(velocity))
        if speed > 0.3:
            directions = dest.direction(grid, np.arange(k), np.repeat(position[None], k, 0))
            score = self.cfg.goal_bias * (directions @ (velocity / speed))
        p = np.where(reachable, np.exp(score), 0.0)
        goals = self.rng.choice(k, size=n, p=p / p.sum())
        speeds = np.clip(self.rng.normal(self.cfg.walk_speed, self.cfg.walk_speed_spread, n),
                         0.3, self.cfg.max_speed)
        speeds[self.rng.random(n) < self.cfg.stay_fraction] = 0.0
        return goals, speeds

    def _move_goal(self, pred: Prediction, dt: float) -> np.ndarray:
        grid = self.world.grids[pred.floor]
        dest = self.world.destinations[pred.floor]
        arrived = dest.remaining(grid, pred.goal, pred.pos) < 1.0
        if arrived.any():  # pick a new destination, as people do after arriving
            pred.goal[arrived] = self.rng.integers(len(dest.points), size=int(arrived.sum()))
        direction = dest.direction(grid, pred.goal, pred.pos)
        step = direction * (pred.speed * dt)[:, None]
        step += self.rng.normal(0, 0.1 * np.sqrt(dt), step.shape)
        pred.vel = step / max(dt, 1e-9)
        return pred.pos + step

    def _reachable_cells(self, pred: Prediction, t: float) -> np.ndarray:
        from .grid import geodesic_distance

        grid = self.world.grids[pred.floor]
        if pred.reach is None:
            pred.reach = geodesic_distance(grid, pred.origin[None])
        return pred.reach <= self.cfg.max_speed * (t - pred.started)

    def _diffuse(self, pred: Prediction, t: float) -> None:
        picked = np.flatnonzero(self.rng.random(len(pred.pos)) < self.cfg.diffuse_rate)
        if not len(picked):
            return
        cells = self.world.grids[pred.floor].cell_centers()[self._reachable_cells(pred, t)]
        if not len(cells):
            return
        pred.pos[picked] = cells[self.rng.integers(len(cells), size=len(picked))]
        pred.vel[picked] = 0.0
        if pred.goal is not None:
            dest = self.world.destinations[pred.floor]
            pred.goal[picked] = self.rng.integers(len(dest.points), size=len(picked))

    def _respread(self, pred: Prediction, t: float, seen: np.ndarray | None) -> None:
        """Every hypothesis was ruled out: restart from all places the person
        could have walked to since last seen that no camera is looking at."""
        grid = self.world.grids[pred.floor]
        possible = self._reachable_cells(pred, t)
        if seen is not None:
            possible &= ~seen
        cells = grid.cell_centers()[possible]
        if len(cells) == 0:
            pred.weight[:] = 1.0 / len(pred.weight)
            return
        pick = self.rng.integers(len(cells), size=len(pred.pos))
        pred.pos = cells[pick] + self.rng.uniform(-0.05, 0.05, (len(pick), 2))
        pred.vel = np.zeros_like(pred.pos)
        if pred.goal is not None:
            dest = self.world.destinations[pred.floor]
            pred.goal = self.rng.integers(len(dest.points), size=len(pick))
        pred.weight = np.full(len(pick), 1.0 / len(pick))

    def _pf_step(self, pred: Prediction, dt: float, t: float, seen_by: set[str]) -> None:
        cfg = self.cfg
        grid = self.world.grids[pred.floor]
        if pred.goal is not None:
            target = self._move_goal(pred, dt)
        else:
            pred.vel = pred.vel + self.rng.normal(0, cfg.walk_speed_sigma * np.sqrt(dt),
                                                  pred.vel.shape)
            speed = np.linalg.norm(pred.vel, axis=1, keepdims=True)
            pred.vel = np.where(speed > cfg.max_speed,
                                pred.vel / np.maximum(speed, 1e-9) * cfg.max_speed, pred.vel)
            target = pred.pos + pred.vel * dt
        if cfg.use_walls:
            ok = grid.segment_clear(pred.pos, target)
            # Blocked particles stop and turn around, like someone at a dead end.
            pred.vel[~ok] *= -0.5
            target[~ok] = pred.pos[~ok]
        pred.pos = target
        if cfg.diffuse_rate > 0:
            self._diffuse(pred, t)
        seen_now = None
        if cfg.use_negative:
            for camera in self.world.cameras_active(pred.floor, t):
                if camera in seen_by:
                    continue
                view = self.world.visibility[camera]
                seen_now = view if seen_now is None else seen_now | view
                inside = grid.lookup(view, pred.pos)
                pred.weight[inside] *= 1.0 - cfg.detect_prob
        total = pred.weight.sum()
        if total <= 1e-9:
            self._respread(pred, t, seen_now)
        else:
            pred.weight /= total
        if 1.0 / np.sum(pred.weight ** 2) < len(pred.weight) / 2:
            self._resample(pred)

    def _resample(self, pred: Prediction) -> None:
        n = len(pred.weight)
        positions = (self.rng.random() + np.arange(n)) / n
        index = np.minimum(np.searchsorted(np.cumsum(pred.weight), positions), n - 1)
        pred.pos, pred.vel = pred.pos[index].copy(), pred.vel[index].copy()
        pred.weight = np.full(n, 1.0 / n)

    # ----------------------------------------------------------------- run
    def run(self, located: pd.DataFrame, end_time: float | None = None,
            keep_particles: int = 60) -> tuple[pd.DataFrame, dict]:
        """Track every global ID.

        ``located`` needs time, global_id, camera_id, floor, fx, fy, cxx, cxy, cyy.
        Returns the trajectory table and ``{row_id: particles}`` for drawing.
        """
        data = located.dropna(subset=["fx"])
        data = data[data.camera_id.map(lambda c: self.world.reliable.get(c, True))]
        on_floor = np.zeros(len(data), dtype=bool)
        for floor, index in data.groupby("floor").indices.items():
            grid = self.world.grids[floor]
            on_floor[index] = grid.lookup(self._near_floor[floor],
                                          data.iloc[index][["fx", "fy"]].to_numpy())
        data = data[on_floor]
        self.dropped_off_floor = int((~on_floor).sum())
        end_time = float(end_time if end_time is not None else located.time.max())
        rows: list[dict] = []
        clouds: dict[int, np.ndarray] = {}
        for gid, group in data.sort_values("time").groupby("global_id"):
            # Measurements of one moment from several cameras are fused together.
            moments = group.groupby(group.time.round(2), sort=True)
            kf: _Kalman | None = None
            last_seen = None
            self._segment = 0
            times = list(moments.groups)
            for index, moment in enumerate(times):
                obs = moments.get_group(moment)
                t = float(obs.time.iloc[0])
                if kf is not None and last_seen is not None and t - last_seen > self.cfg.lost_after:
                    self._predict_gap(gid, kf, last_seen, t, set(), rows, clouds, keep_particles)
                    kf = None
                accepted = False
                for floor, part in obs.groupby("floor"):
                    for _, o in part.iterrows():
                        z = np.array([o.fx, o.fy])
                        R = np.array([[o.cxx, o.cxy], [o.cxy, o.cyy]])
                        if kf is None or kf.floor != floor:
                            kf = self._kf_start(floor, z, R, t)
                            self._segment += 1
                            accepted = True
                            continue
                        self._kf_predict(kf, t)
                        if self._kf_update(kf, z, R):
                            accepted = True
                        elif kf.rejects >= self.cfg.max_rejects:
                            kf = self._kf_start(floor, z, R, t)
                            self._segment += 1  # a jump: do not draw a line across it
                            accepted = True
                if kf is None or not accepted:
                    continue
                last_seen = t
                rows.append(self._row(gid, t, kf.floor, kf.x[:2], kf.P[:2, :2], "observed",
                                      ",".join(sorted(obs.camera_id.unique())), len(rows)))
            if kf is not None and last_seen is not None and end_time > last_seen + self.cfg.lost_after:
                self._predict_gap(gid, kf, last_seen, end_time, set(), rows, clouds, keep_particles)
        table = pd.DataFrame(rows)
        if not table.empty:
            table = table.sort_values(["global_id", "time"]).reset_index(drop=True)
        return table, clouds

    def _predict_gap(self, gid: int, kf: _Kalman, start: float, stop: float, seen_by: set[str],
                     rows: list[dict], clouds: dict, keep: int) -> None:
        """Particles from ``start`` (last sighting) until ``stop`` (next one or end)."""
        cfg = self.cfg
        pred = self._pf_start(kf)
        self._segment += 1
        t = start
        while t + cfg.step < stop - 1e-9:
            t_next = t + cfg.step
            self._pf_step(pred, t_next - t, t_next, seen_by)
            t = t_next
            if t - start > cfg.max_predict:
                rows.append(self._row(gid, t, pred.floor, np.full(2, np.nan),
                                      np.full((2, 2), np.nan), "lost", "", len(rows), t - start))
                return
            mean, cov = pred.estimate()
            row = self._row(gid, t, pred.floor, mean, cov, "predicted", "", len(rows), t - start)
            rows.append(row)
            pick = self.rng.choice(len(pred.pos), size=min(keep, len(pred.pos)), replace=True,
                                   p=pred.weight / pred.weight.sum())
            clouds[row["row_id"]] = pred.pos[pick].astype(np.float32)

    def _row(self, gid, t, floor, xy, cov, state, cameras, row_id, since_seen=0.0) -> dict:
        return {"row_id": int(row_id), "global_id": int(gid), "segment": self._segment,
                "since_seen": round(float(since_seen), 2), "time": round(float(t), 3), "floor": floor,
                "x": float(xy[0]), "y": float(xy[1]),
                "sx": float(np.sqrt(max(cov[0, 0], 0))) if np.isfinite(cov[0, 0]) else np.nan,
                "sy": float(np.sqrt(max(cov[1, 1], 0))) if np.isfinite(cov[1, 1]) else np.nan,
                "state": state, "cameras": cameras}
