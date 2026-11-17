"""Convert the HDA dataset's floor plans and homographies to a :class:`Building`.

Sources inside ``HDA_Dataset_V1.3/hda_homographies``:
- ``*_floor_ground_plane_reference_frame_map.fig``: MATLAB figures whose line
  objects are the walls in metres and whose red ``*`` markers and ``IPxx``
  labels are the camera positions.
- ``camXXhomography.txt``: 3x3 image -> floor homography at native resolution.

Facts that are not in the dataset files and were measured for this project:
- Native image sizes (decoded from the ``.seq`` JPEGs; the ``.seq`` header of
  cam56-59 wrongly claims 2560x1600).
- Start time and frame rate of the benchmark cameras, read from the clock
  burnt into the first and last frames (all cameras recorded on 2012-01-17).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from .building import Building, Camera, Floor, Portal, Recording

FLOOR_FILES = {
    "7": "7th_floor_ground_plane_reference_frame_map.fig",
    "8": "8th_floor_ground_plane_reference_frame_map.fig",
}
# Native resolution of each camera's JPEG frames.
IMAGE_SIZE = {
    "cam17": (640, 480), "cam18": (640, 480), "cam19": (640, 480), "cam40": (640, 480),
    "cam50": (1280, 800), "cam53": (1280, 800), "cam54": (1280, 800), "cam56": (1280, 800),
    "cam57": (1280, 800), "cam58": (1280, 800), "cam59": (1280, 800), "cam60": (2560, 1600),
}
# (first frame clock, last frame clock, frame count), from the on-frame clock.
CLOCK = {
    "cam56": ("2012-01-17T11:59:31", "2012-01-17T12:31:09", 3798),
    "cam57": ("2012-01-17T11:59:36", "2012-01-17T12:31:06", 3780),
    "cam58": ("2012-01-17T12:00:40", "2012-01-17T12:31:42", 3721),
    "cam59": ("2012-01-17T12:01:06", "2012-01-17T12:31:40", 3670),
    "cam60": ("2012-01-17T12:02:06", "2012-01-17T12:30:53", 1728),
}


def is_wall_color(color: tuple[float, ...]) -> bool:
    """HDA plans draw structure in blue and dark grey; furniture differently.

    Light grey (0.8) is the floor grid of the lab, red and dark red are desks
    and benches. Those do not block walking or the camera view at body height
    reliably, so they are not walls.
    """
    if len(color) < 3:
        return True
    r, g, b = color[:3]
    if r > 0.4 and g < 0.2 and b < 0.2:  # red / dark red furniture
        return False
    if r == g == b and r >= 0.75:  # light grey floor grid
        return False
    return True


def is_door(color: tuple[float, ...], style: str) -> bool:
    """Blue dashed lines are openings in the HDA plans (e.g. the 2.5 m entrance of
    the lab between cam57 and cam58); they connect rooms instead of separating them."""
    return len(color) >= 3 and color[2] > 0.9 and color[0] < 0.1 and style == "--"


def read_fig(path: Path) -> tuple[list[list[list[float]]], dict[str, list[float]], list[Portal]]:
    """Walls, camera positions and doors from a MATLAB ``.fig`` floor plan."""
    import scipy.io as sio

    root = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["hgS_070000"]
    walls: list[list[list[float]]] = []
    doors: list[np.ndarray] = []
    markers: list[np.ndarray] = []
    labels: dict[str, np.ndarray] = {}

    def walk(node) -> None:
        props = getattr(node, "properties", None)
        kind = getattr(node, "type", None)
        if kind in ("line", "graph2d.lineseries"):
            x = np.atleast_1d(props.XData).astype(float)
            y = np.atleast_1d(props.YData).astype(float)
            marker = getattr(props, "Marker", "none")
            color = tuple(np.round(np.atleast_1d(getattr(props, "Color", [0, 0, 0])).astype(float), 2))
            style = getattr(props, "LineStyle", "-")
            if marker in ("none", None) and len(x) > 1:
                if is_door(color, style):
                    doors.append(np.c_[x, y].round(4))
                elif is_wall_color(color):
                    walls.append(np.c_[x, y].round(4).tolist())
            elif marker == "*":
                markers.extend(np.c_[x, y])
        elif kind == "text":
            text = str(getattr(props, "String", ""))
            if re.fullmatch(r"IP\d+", text):
                labels[f"cam{int(text[2:]):02d}"] = np.asarray(props.Position, float)[:2]
        for child in np.atleast_1d(getattr(node, "children", [])):
            walk(child)

    walk(root)
    positions = {}
    for camera, label_xy in labels.items():
        # The red star next to the label is the camera itself.
        nearest = min(markers, key=lambda m: float(np.linalg.norm(m - label_xy)))
        positions[camera] = nearest.round(3).tolist()
    portals = [Portal(name=f"door_{i + 1}", kind="door", at=d.mean(0).round(3).tolist())
               for i, d in enumerate(doors)
               if np.linalg.norm(d[-1] - d[0]) > 0.1]  # skip the tiny connector pieces
    return walls, positions, portals


def recording(camera: str) -> Recording | None:
    if camera not in CLOCK:
        return None
    from datetime import datetime

    first, last, frames = CLOCK[camera]
    duration = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
    return Recording(start_time=first, fps=round((frames - 1) / duration, 4))


def convert(hda_root: Path) -> Building:
    folder = hda_root / "hda_homographies"
    floors, cameras = {}, {}
    for floor_id, filename in FLOOR_FILES.items():
        walls, positions, doors = read_fig(folder / filename)
        floors[floor_id] = Floor(walls=walls, portals=doors)
        for camera, position in sorted(positions.items()):
            homography = folder / f"{camera}homography.txt"
            if not homography.exists():
                continue
            H = np.loadtxt(homography, delimiter=",")
            cameras[camera] = Camera(
                id=camera, floor=floor_id, image_size=list(IMAGE_SIZE[camera]),
                image_to_floor=(H / H[2, 2]).tolist(), position=position,
                recording=recording(camera),
            )
    notes = [
        "Walls, camera positions and homographies: HDA hda_homographies/ (metres).",
        "Benchmark cameras' start time and fps: read from the on-frame clock.",
        "Blue dashed lines of the plans are doors (openings), not walls.",
        "HDA does not mark exits, stairs or lifts.",
    ]
    return Building("HDA", floors, cameras, notes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert HDA floor plans to building JSON")
    parser.add_argument("--hda-root", default="../HDA_Dataset_V1.3")
    parser.add_argument("--out", default="data/maps/hda_building.json")
    args = parser.parse_args()
    building = convert(Path(args.hda_root))
    building.save(Path(args.out))
    for camera in building.cameras.values():
        print(camera.id, "floor", camera.floor, "at", camera.position,
              "fps", camera.recording.fps if camera.recording else "-")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
