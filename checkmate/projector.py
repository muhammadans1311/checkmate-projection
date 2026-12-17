"""Projector output: black full-screen canvas with a square 8x8 board in the centre.

The board is never stretched to fill the projector's rectangle. It is drawn in
standard orientation as seen on the projector image: a8 top-left, h1
bottom-right (White at the bottom). After projecting it, run CALIBRATE.bat on
the projected board, then set board.a8_corner / board.h8_corner in settings so
the camera's square names match what is projected (the board window shows the
names it uses; press R/M there to rotate/mirror and save).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import ProjectorConfig

LIGHT = (181, 217, 240)
DARK = (99, 136, 181)
FILES = "abcdefgh"


def board_geometry(width: int, height: int, board_fraction: float) -> tuple[int, int, int]:
    """(left, top, side) of the centred square board in pixels."""
    side = int(min(width, height) * board_fraction) // 8 * 8
    side = max(side, 8)
    return (width - side) // 2, (height - side) // 2, side


def square_rect(left: int, top: int, side: int, square: str) -> tuple[int, int, int, int]:
    file_index = FILES.index(square[0])
    rank = int(square[1])
    cell = side // 8
    x = left + file_index * cell
    y = top + (8 - rank) * cell
    return x, y, cell, cell


def render(config: ProjectorConfig, highlights: dict[str, tuple[int, int, int]] | None = None,
           message: str = "") -> np.ndarray:
    canvas = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    left, top, side = board_geometry(config.width, config.height, config.board_fraction)
    cell = side // 8
    for rank in range(1, 9):
        for file_index in range(8):
            square = f"{FILES[file_index]}{rank}"
            x, y, w, h = square_rect(left, top, side, square)
            light = (file_index + rank) % 2 == 1
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), LIGHT if light else DARK, -1)
            if config.show_labels:
                cv2.putText(canvas, square, (x + 4, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.3, cell / 160), (60, 60, 60), 1, cv2.LINE_AA)
    for square, color in (highlights or {}).items():
        if square and len(square) == 2 and square[0] in FILES and square[1] in "12345678":
            x, y, w, h = square_rect(left, top, side, square)
            thickness = max(3, cell // 14)
            cv2.rectangle(canvas, (x + thickness // 2, y + thickness // 2),
                          (x + w - 1 - thickness // 2, y + h - 1 - thickness // 2), color, thickness)
    if message:
        cv2.putText(canvas, message, (20, config.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (200, 200, 200), 2, cv2.LINE_AA)
    return canvas


def render_calibration_pattern(config: ProjectorConfig) -> np.ndarray:
    """White 8x8 board with dark grid lines on black: what the automatic detector looks for.

    Shown on the projector while CALIBRATE runs (when projector.enabled is true),
    so the camera can be calibrated against the projected board itself.
    """
    canvas = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    left, top, side = board_geometry(config.width, config.height, config.board_fraction)
    cell = side // 8
    thickness = max(2, cell // 14)
    pad = cell // 2  # white border: the outer lines must be dark LINES with white on both sides
    cv2.rectangle(canvas, (left - pad, top - pad), (left + side + pad, top + side + pad), (255, 255, 255), -1)
    for i in range(9):
        offset = i * cell
        cv2.line(canvas, (left + offset, top), (left + offset, top + side), (0, 0, 0), thickness)
        cv2.line(canvas, (left, top + offset), (left + side, top + offset), (0, 0, 0), thickness)
    return canvas


class ProjectorWindow:
    NAME = "CHECKMATE - Projector"

    def __init__(self, config: ProjectorConfig) -> None:
        self.config = config
        self.open = False

    def show(self, image: np.ndarray) -> None:
        if not self.open:
            cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
            cv2.moveWindow(self.NAME, self.config.window_x, self.config.window_y)
            if self.config.fullscreen:
                cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.resizeWindow(self.NAME, self.config.width, self.config.height)
            self.open = True
        cv2.imshow(self.NAME, image)

    def close(self) -> None:
        if self.open:
            cv2.destroyWindow(self.NAME)
            self.open = False
