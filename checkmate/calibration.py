"""Board calibration: one file format, used by calibration AND gesture tracking.

The calibration stores the 81 grid intersections (9 x 9) found in the camera
image. Everything else is derived from them:

* a homography fitted to all 81 points (least squares) for the straightened
  board view, and
* the 64 square outlines, used to decide which square a fingertip is on.
  Using the real outlines follows hand-drawn lines exactly, even where they
  are not perfectly straight.

Grid convention: grid[row][col] with row 0 at the TOP of the processed camera
frame and col 0 at the LEFT. Which chess square sits where is decided by
``board.a8_corner`` / ``board.h8_corner`` in settings (see board.py).

Older files are converted automatically on load:
* "CHECKMATE_AUTO_GRID_V3"  - board_calibration_auto.json from the V4 launcher
* legacy board_calibration.json from the manual four-corner tool
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import write_json_atomic
from .grid_detector import BOARD_SQUARES, GRID_LINES

FORMAT_NAME = "CHECKMATE_CALIBRATION"
FORMAT_VERSION = 1


class CalibrationError(ValueError):
    pass


def ideal_lattice() -> np.ndarray:
    """9 x 9 x 2 board coordinates in square units: (col, row)."""
    columns, rows = np.meshgrid(np.arange(GRID_LINES, dtype=np.float64), np.arange(GRID_LINES, dtype=np.float64))
    return np.stack([columns, rows], axis=2)


def _signed_area(polygon: np.ndarray) -> float:
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def validate_grid(points: np.ndarray, frame_size: tuple[int, int]) -> None:
    """Raise CalibrationError unless ``points`` is an ordered, non-crossing 9x9 grid."""
    width, height = frame_size
    if points.shape != (GRID_LINES, GRID_LINES, 2):
        raise CalibrationError(f"grid must be 9 x 9 points, found shape {points.shape}")
    if not np.all(np.isfinite(points)):
        raise CalibrationError("grid contains invalid numbers")
    margin = 0.25 * max(width, height)
    if (points[..., 0].min() < -margin or points[..., 0].max() > width + margin
            or points[..., 1].min() < -margin or points[..., 1].max() > height + margin):
        raise CalibrationError("grid lies far outside the camera image")
    if np.any(np.diff(points[:, :, 0], axis=1) <= 0):
        raise CalibrationError("grid columns are not ordered left to right")
    if np.any(np.diff(points[:, :, 1], axis=0) <= 0):
        raise CalibrationError("grid rows are not ordered top to bottom")
    sign = None
    for row in range(BOARD_SQUARES):
        for col in range(BOARD_SQUARES):
            cell = cell_polygon(points, row, col)
            area = _signed_area(cell)
            if abs(area) < 1.0:
                raise CalibrationError(f"square at row {row}, column {col} has no area")
            if not cv2.isContourConvex(cell.astype(np.float32)):
                raise CalibrationError(f"square at row {row}, column {col} is not convex (lines cross)")
            this_sign = area > 0
            if sign is None:
                sign = this_sign
            elif this_sign != sign:
                raise CalibrationError("grid folds over itself (squares flip orientation)")


def cell_polygon(points: np.ndarray, row: int, col: int) -> np.ndarray:
    return np.asarray([points[row, col], points[row, col + 1],
                       points[row + 1, col + 1], points[row + 1, col]], dtype=np.float64)


@dataclass
class Calibration:
    points: np.ndarray                       # 9 x 9 x 2, camera pixels
    frame_size: tuple[int, int]              # (width, height) of the frames it was made from
    mirror_horizontal: bool = False
    source: str = "automatic"
    created_at: str = ""
    camera_url: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        self.frame_size = (int(self.frame_size[0]), int(self.frame_size[1]))
        validate_grid(self.points, self.frame_size)
        lattice = ideal_lattice().reshape(-1, 2)
        homography, _ = cv2.findHomography(self.points.reshape(-1, 2), lattice, 0)
        if homography is None or not np.all(np.isfinite(homography)):
            raise CalibrationError("could not compute a board transform from the grid")
        self.image_to_board = homography
        mapped = cv2.perspectiveTransform(self.points.reshape(-1, 1, 2), homography).reshape(GRID_LINES, GRID_LINES, 2)
        self.fit_error = float(np.mean(np.linalg.norm(mapped - ideal_lattice(), axis=2)))
        self._cells = [[cell_polygon(self.points, r, c).astype(np.float32) for c in range(BOARD_SQUARES)]
                       for r in range(BOARD_SQUARES)]

    # -- geometry ------------------------------------------------------------

    def to_board(self, x: float, y: float) -> tuple[float, float]:
        point = np.asarray([[[x, y]]], dtype=np.float64)
        bx, by = cv2.perspectiveTransform(point, self.image_to_board)[0, 0]
        return float(bx), float(by)

    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        """(row, col) of the square containing camera pixel (x, y), or None if off the board."""
        bx, by = self.to_board(x, y)
        if not (np.isfinite(bx) and np.isfinite(by)):
            return None
        if bx < -1.0 or by < -1.0 or bx > BOARD_SQUARES + 1.0 or by > BOARD_SQUARES + 1.0:
            return None
        row0 = min(max(int(np.floor(by)), 0), BOARD_SQUARES - 1)
        col0 = min(max(int(np.floor(bx)), 0), BOARD_SQUARES - 1)
        point = (float(x), float(y))
        for dr in (0, -1, 1):
            for dc in (0, -1, 1):
                r, c = row0 + dr, col0 + dc
                if 0 <= r < BOARD_SQUARES and 0 <= c < BOARD_SQUARES:
                    if cv2.pointPolygonTest(self._cells[r][c], point, False) >= 0:
                        return r, c
        return None

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        cell = cell_polygon(self.points, row, col)
        return float(cell[:, 0].mean()), float(cell[:, 1].mean())

    def view_homography(self, view_size: int) -> np.ndarray:
        """Homography from camera pixels to a straightened view_size x view_size board image."""
        scale = view_size / float(BOARD_SQUARES)
        return np.diag([scale, scale, 1.0]) @ self.image_to_board

    def rectify(self, frame: np.ndarray, view_size: int) -> np.ndarray:
        return cv2.warpPerspective(frame, self.view_homography(view_size), (view_size, view_size))

    # -- resolution handling -------------------------------------------------

    def for_frame_size(self, width: int, height: int) -> "Calibration":
        """Return a calibration for frames of a different resolution with the same shape.

        Works because every resolution of this camera shows the same field of
        view. A different aspect ratio (for example HD 1280x720) is refused.
        """
        if (width, height) == self.frame_size:
            return self
        cw, ch = self.frame_size
        if abs(width / height - cw / ch) > 0.01:
            raise CalibrationError(
                f"camera now sends {width}x{height} but the board was calibrated at {cw}x{ch} "
                "(different image shape). Run CALIBRATE.bat again at the current resolution.")
        scaled = self.points * np.asarray([width / cw, height / ch])
        return Calibration(scaled, (width, height), self.mirror_horizontal, self.source,
                           self.created_at, self.camera_url, dict(self.metrics))

    # -- persistence ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "created_at": self.created_at or datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": self.source,
            "camera_url": self.camera_url,
            "frame_size": list(self.frame_size),
            "mirror_horizontal": bool(self.mirror_horizontal),
            "board_squares": [BOARD_SQUARES, BOARD_SQUARES],
            "grid_lines_per_direction": GRID_LINES,
            "grid_intersections": [[[round(float(v), 3) for v in p] for p in row] for row in self.points],
            "image_to_board_homography": self.image_to_board.tolist(),
            "homography_fit_error_squares": round(self.fit_error, 5),
            "metrics": {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in self.metrics.items()},
        }

    def save(self, path: Path, keep_previous: bool = True) -> Path:
        path = Path(path)
        if keep_previous and path.exists():
            backup = path.with_name(path.stem + ".previous" + path.suffix)
            backup.write_bytes(path.read_bytes())
        write_json_atomic(path, self.to_dict())
        return path


def calibration_from_dict(data: dict[str, Any]) -> Calibration:
    if not isinstance(data, dict):
        raise CalibrationError("calibration file does not contain a JSON object")
    fmt = data.get("format")
    try:
        if fmt == FORMAT_NAME:
            version = data.get("format_version")
            if version != FORMAT_VERSION:
                raise CalibrationError(f"calibration format version {version} is not supported")
            return Calibration(
                points=np.asarray(data["grid_intersections"], dtype=np.float64),
                frame_size=tuple(data["frame_size"]),
                mirror_horizontal=bool(data["mirror_horizontal"]),
                source=str(data.get("source", "automatic")),
                created_at=str(data.get("created_at", "")),
                camera_url=str(data.get("camera_url", "")),
                metrics=dict(data.get("metrics", {})),
            )
        if fmt == "CHECKMATE_AUTO_GRID_V3":
            # V4 launcher output: unmirrored frames, same grid convention.
            return Calibration(
                points=np.asarray(data["grid_intersections"], dtype=np.float64),
                frame_size=tuple(data["camera_resolution"]),
                mirror_horizontal=False,
                source="imported from V4 board_calibration_auto.json",
                created_at=str(data.get("created_at", "")),
                camera_url=str(data.get("camera_stream_url", "")),
                metrics={k: v for k, v in dict(data.get("detection_metrics", {})).items()
                         if isinstance(v, (int, float))},
            )
        if fmt is None and "homography" in data and "board_size" in data:
            # Legacy manual four-corner calibration (board_calibration.json).
            board_px = float(data["board_size"])
            square_px = float(data.get("square_size", board_px / BOARD_SQUARES))
            homography = np.asarray(data["homography"], dtype=np.float64)
            lattice_px = (ideal_lattice() * square_px).reshape(-1, 1, 2)
            inverse = np.linalg.inv(homography)
            points = cv2.perspectiveTransform(lattice_px, inverse).reshape(GRID_LINES, GRID_LINES, 2)
            return Calibration(
                points=points,
                frame_size=tuple(data["source_resolution"]),
                mirror_horizontal=bool(data.get("image_is_flipped", False)),
                source="imported from legacy board_calibration.json (manual corners)",
            )
    except CalibrationError:
        raise
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        raise CalibrationError(f"calibration file is incomplete or damaged ({type(error).__name__}: {error})") from None
    raise CalibrationError("unrecognised calibration file format")


def load_calibration(path: Path) -> Calibration:
    path = Path(path)
    if not path.exists():
        raise CalibrationError(f"no calibration found at {path}. Run CALIBRATE.bat first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise CalibrationError(f"{path.name} is not valid JSON ({error.msg} at line {error.lineno})") from None
    return calibration_from_dict(data)
