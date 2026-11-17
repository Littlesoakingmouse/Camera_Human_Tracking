"""Model-free tests of the floor-map module on a synthetic two-room building.

    +-----------+-----------+
    |  room A   D  room B   |      D = 1 m door at x = 5, y in [2, 3]
    +-----------+-----------+      outer box 10 m x 5 m
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.floor_map.building import Building, Camera, Floor, Recording  # noqa: E402
from src.floor_map.grid import build_grid, geodesic_distance, infer_doors  # noqa: E402
from src.floor_map.localize import LocalizerConfig, localize  # noqa: E402
from src.floor_map.tracker import BuildingTracker, TrackerConfig, World  # noqa: E402
from src.floor_map.grid import build_destinations  # noqa: E402

OUTER = [[0, 0], [10, 0], [10, 5], [0, 5], [0, 0]]
WALL_WITH_DOOR = [[[5, 0], [5, 2]], [[5, 3], [5, 5]]]
WALL_CLOSED = [[[5, 0], [5, 5]]]


def floor(walls) -> Floor:
    return Floor(walls=[OUTER, *walls])


def camera(cid: str, H: np.ndarray, size=(100, 100)) -> Camera:
    return Camera(cid, "1", list(size), H.tolist(), None, Recording("2020-01-01T00:00:00", 2.0))


def test_projection() -> None:
    # 1 pixel = 0.1 m, image origin at floor (0, 0); image v grows with floor y.
    H = np.diag([0.1, 0.1, 1.0])
    cam = camera("c", H)
    xy = cam.to_floor([[50, 20]])[0]
    assert np.allclose(xy, [5.0, 2.0])
    assert np.allclose(cam.to_image([[5.0, 2.0]])[0], [50, 20])
    half = cam.rescaled(50, 50)  # same view, half-size frames
    assert np.allclose(half.to_floor([[25, 10]])[0], [5.0, 2.0])
    print("PASS projection, inverse projection, rescaling")


def test_grid_and_doors() -> None:
    grid = build_grid(floor(WALL_WITH_DOOR))
    d = geodesic_distance(grid, np.array([[2.0, 4.5]]))
    row, col = grid.to_cell(np.array([[8.0, 4.5]]))
    walked = float(d[row[0], col[0]])
    assert np.isfinite(walked) and walked > 6.0 + 1.0, walked  # detour via the door
    closed = build_grid(floor(WALL_CLOSED))
    d2 = geodesic_distance(closed, np.array([[2.0, 4.5]]))
    assert not np.isfinite(d2[row[0], col[0]])
    # People repeatedly walking straight through x = 5 near y = 2.5 reveal a door.
    tracks = [np.array([[4.2, 2.5 + 0.01 * i], [5.6, 2.5 + 0.01 * i]]) for i in range(6)]
    doors = infer_doors(closed, tracks)
    assert len(doors) == 1 and abs(doors[0][1] - 2.5) < 0.6, doors
    d3 = geodesic_distance(closed, np.array([[2.0, 4.5]]))
    assert np.isfinite(d3[row[0], col[0]])
    print("PASS walkable grid, geodesic detour through a door, inferred missing door")


def test_truncated_feet() -> None:
    cam = camera("c", np.diag([0.1, 0.1, 1.0]), size=(100, 100))
    # Full person 40 px tall, 16 px wide (aspect 0.4), feet at v = 120: below the image.
    boxes = pd.DataFrame({"camera_id": ["c"], "x": [42.0], "y": [80.0], "w": [16.0],
                          "h": [20.0]})  # only the top half is inside the 100 px image
    naive = localize(boxes, {"c": cam}, LocalizerConfig(estimate_truncated_feet=False))
    smart = localize(boxes, {"c": cam}, LocalizerConfig(person_aspect=0.4))
    assert bool(smart.bottom_cut.iloc[0])
    assert abs(naive.fy.iloc[0] - 10.0) < 1e-6  # image bottom
    assert abs(smart.fy.iloc[0] - 12.0) < 1e-6  # true feet
    print("PASS foot of a bottom-truncated box estimated from its width")


def make_world(grid, views: dict[str, np.ndarray], duration: float) -> World:
    frames = {c: np.arange(0, duration, 0.5) for c in views}
    world = World({"1": grid}, views, {c: "1" for c in views}, frames, {c: 0.5 for c in views},
                  {c: True for c in views})
    world.destinations["1"] = build_destinations(grid, count=6)
    return world


def test_prediction_through_door() -> None:
    grid = build_grid(floor(WALL_WITH_DOOR))
    centres = grid.cell_centers()
    view_a = grid.walkable & (centres[..., 0] < 3.0)  # camera A sees the left 3 m
    view_b = grid.walkable & (centres[..., 0] > 8.0)  # camera B sees the right 2 m
    world = make_world(grid, {"camA": view_a, "camB": view_b}, 40.0)
    # Seen walking right in room A, then nothing for 6 s, then seen in room B.
    rows = [{"time": 0.5 * i, "global_id": 1, "camera_id": "camA", "floor": "1",
             "fx": 1.0 + 0.5 * i, "fy": 2.5, "cxx": 0.02, "cxy": 0.0, "cyy": 0.02}
            for i in range(4)]
    rows.append({"time": 8.0, "global_id": 1, "camera_id": "camB", "floor": "1",
                 "fx": 8.5, "fy": 2.5, "cxx": 0.02, "cxy": 0.0, "cyy": 0.02})
    table, clouds = BuildingTracker(world, TrackerConfig(lost_after=1.0)).run(
        pd.DataFrame(rows), end_time=10.0)
    predicted = table[table.state == "predicted"]
    assert len(predicted) > 5
    # Every predicted particle is on walkable floor (never inside a wall).
    for row_id in predicted.row_id:
        assert grid.is_walkable(clouds[row_id]).all()
    # The person cannot still be in camera A's view, which shows nobody.
    late = predicted[predicted.time > 4.0]
    assert (late.x > 3.0).all(), late[["time", "x", "y"]]
    # Prediction moves towards / through the door at x = 5.
    assert late.x.iloc[-1] > 4.0, late[["time", "x", "y"]]
    assert table.state.iloc[-1] in ("observed", "predicted")
    print("PASS prediction stays on the floor, leaves the empty camera view, heads to the door")


if __name__ == "__main__":
    test_projection()
    test_grid_and_doors()
    test_truncated_feet()
    test_prediction_through_door()
