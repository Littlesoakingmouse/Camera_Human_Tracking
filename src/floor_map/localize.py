"""Turn tracked boxes into floor positions with an uncertainty.

The foot point (bottom centre of the box) is the only image point that lies on
the floor, so it is the only one a floor homography maps correctly. Two cases
need care in close-range indoor cameras:

- bottom-truncated boxes (the feet are below the image): the visible box only
  covers the upper body. The full height is estimated from the box width and the
  typical person aspect ratio, and the foot is placed that far below the top;
- side-truncated boxes: the horizontal centre is unreliable.

Pixel uncertainty is propagated to metres with the homography Jacobian, so far
away people (where one pixel is many centimetres) get a larger covariance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .building import Building, Camera


@dataclass
class LocalizerConfig:
    border_margin: float = 3.0  # pixels: a box this close to the border is truncated
    person_aspect: float = 0.41  # median width / height of a full person box (HDA)
    sigma_u: float = 0.10  # horizontal foot noise, fraction of box width
    sigma_v: float = 0.05  # vertical foot noise, fraction of (estimated) height
    truncated_sigma_v: float = 0.25  # same for bottom-truncated boxes
    side_truncated_sigma_u: float = 0.50
    floor_sigma: float = 0.15  # metres: calibration error floor
    estimate_truncated_feet: bool = True


def add_times(tracks: pd.DataFrame, building: Building) -> pd.DataFrame:
    """Common-clock time in seconds (0 = earliest camera start)."""
    starts = {cid: cam.recording.start_seconds() for cid, cam in building.cameras.items()
              if cam.recording is not None}
    missing = set(tracks.camera_id) - set(starts)
    if missing:
        raise ValueError(f"No recording start/fps for cameras: {sorted(missing)}")
    t0 = min(starts[c] for c in tracks.camera_id.unique())
    fps = tracks.camera_id.map(lambda c: building.cameras[c].recording.fps)
    start = tracks.camera_id.map(starts)
    return tracks.assign(time=start - t0 + tracks.frame_index / fps)


def localize(tracks: pd.DataFrame, cameras: dict[str, Camera],
             config: LocalizerConfig = LocalizerConfig()) -> pd.DataFrame:
    """Add floor, fx, fy (metres), covariance (cxx, cxy, cyy) and truncation flags.

    ``tracks`` needs camera_id, x, y, w, h in the pixel space of ``cameras``.
    """
    rows = []
    for camera_id, group in tracks.groupby("camera_id", sort=False):
        camera = cameras[camera_id]
        width, height = camera.image_size
        x, y, w, h = (group[c].to_numpy(float) for c in ("x", "y", "w", "h"))
        bottom_cut = y + h >= height - config.border_margin
        side_cut = (x <= config.border_margin) | (x + w >= width - config.border_margin)
        full_h = h.copy()
        if config.estimate_truncated_feet:
            full_h = np.where(bottom_cut, np.maximum(h, w / config.person_aspect), h)
        foot_u, foot_v = x + w / 2, y + full_h
        su = np.where(side_cut, config.side_truncated_sigma_u, config.sigma_u) * w
        sv = np.where(bottom_cut, config.truncated_sigma_v, config.sigma_v) * full_h
        xy = camera.to_floor(np.c_[foot_u, foot_v])
        cov = np.full((len(group), 3), np.nan)
        for i in range(len(group)):
            if np.isnan(xy[i, 0]):
                continue
            J = camera.jacobian(foot_u[i], foot_v[i])
            C = J @ np.diag([su[i] ** 2, sv[i] ** 2]) @ J.T + np.eye(2) * config.floor_sigma ** 2
            cov[i] = (C[0, 0], C[0, 1], C[1, 1])
        rows.append(group.assign(
            floor=camera.floor, fx=xy[:, 0], fy=xy[:, 1], cxx=cov[:, 0], cxy=cov[:, 1],
            cyy=cov[:, 2], bottom_cut=bottom_cut, side_cut=side_cut,
        ))
    return pd.concat(rows).sort_index()


def calibration_quality(located: pd.DataFrame, walkable_lookup) -> pd.DataFrame:
    """Share of each camera's full-body foot points that land on walkable floor.

    A good homography puts nearly all feet on the floor plan; a broken one
    scatters them through walls. ``walkable_lookup(floor, xy)`` returns bools.
    """
    rows = []
    for camera_id, group in located.groupby("camera_id"):
        clean = group[~group.bottom_cut & group.fx.notna()]
        if clean.empty:
            rows.append((camera_id, 0, float("nan")))
            continue
        ok = walkable_lookup(group.floor.iloc[0], clean[["fx", "fy"]].to_numpy())
        rows.append((camera_id, len(clean), float(np.mean(ok))))
    return pd.DataFrame(rows, columns=["camera_id", "clean_points", "on_floor"])
