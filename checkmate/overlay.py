"""Drawing helpers for the on-screen windows (no window management here)."""

from __future__ import annotations

import cv2
import numpy as np

from .board import BoardOrientation
from .calibration import Calibration
from .grid_detector import BOARD_SQUARES, GRID_LINES
from .hands import HAND_CONNECTIONS

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
MAGENTA = (255, 0, 255)
CYAN = (255, 255, 0)
WHITE = (255, 255, 255)
ORANGE = (0, 165, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(image: np.ndarray, message: str, origin: tuple[int, int], scale: float = 0.55,
         color: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
    """Text with a dark outline so it stays readable on any background."""
    x, y = int(origin[0]), int(origin[1])
    cv2.putText(image, message, (x, y), FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, message, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_grid(image: np.ndarray, points: np.ndarray, color=GREEN, thickness: int = 2,
              dots: bool = True) -> None:
    pts = np.round(points).astype(np.int32)
    for row in range(GRID_LINES):
        cv2.polylines(image, [np.ascontiguousarray(pts[row, :, :])], False, color, thickness, cv2.LINE_AA)
    for col in range(GRID_LINES):
        cv2.polylines(image, [np.ascontiguousarray(pts[:, col, :])], False, color, thickness, cv2.LINE_AA)
    if dots:
        for row in range(GRID_LINES):
            for col in range(GRID_LINES):
                cv2.circle(image, tuple(int(v) for v in pts[row, col]), 3, RED, -1, cv2.LINE_AA)


def draw_square_outline(image: np.ndarray, calibration: Calibration, row: int, col: int,
                        color, thickness: int = 3) -> None:
    from .calibration import cell_polygon
    poly = np.round(cell_polygon(calibration.points, row, col)).astype(np.int32)
    cv2.polylines(image, [poly], True, color, thickness, cv2.LINE_AA)


def draw_hand(image: np.ndarray, points: list[tuple[float, float]], fingertip: tuple[float, float],
              pinching: bool) -> None:
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
    for point in pts:
        cv2.circle(image, point, 3, (255, 150, 0), -1, cv2.LINE_AA)
    cv2.circle(image, (int(round(fingertip[0])), int(round(fingertip[1]))), 9,
               MAGENTA if pinching else RED, -1, cv2.LINE_AA)


def board_view_base(rectified: np.ndarray, orientation: BoardOrientation, show_labels: bool) -> np.ndarray:
    view = rectified.copy()
    size = view.shape[0]
    cell = size / BOARD_SQUARES
    for i in range(1, BOARD_SQUARES):
        position = int(round(i * cell))
        cv2.line(view, (position, 0), (position, size - 1), GREEN, 2)
        cv2.line(view, (0, position), (size - 1, position), GREEN, 2)
    if show_labels:
        for row in range(BOARD_SQUARES):
            for col in range(BOARD_SQUARES):
                name = orientation.square_name(row, col)
                text(view, name, (col * cell + 5, (row + 1) * cell - 6), 0.4, (200, 200, 200), 1)
    return view


def highlight_board_square(view: np.ndarray, orientation: BoardOrientation, square: str | None,
                           color, label: str = "") -> None:
    if not square:
        return
    row, col = orientation.cell_of(square)
    cell = view.shape[0] / BOARD_SQUARES
    x1, y1 = int(round(col * cell)), int(round(row * cell))
    x2, y2 = int(round((col + 1) * cell)), int(round((row + 1) * cell))
    cv2.rectangle(view, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), color, 4)
    text(view, f"{square.upper()} {label}".strip(), (x1 + 8, y1 + 26), 0.6, color, 2)
