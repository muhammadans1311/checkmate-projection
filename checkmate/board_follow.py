"""Keeps the calibration on the board while CHECKMATE runs.

A saved calibration is only right while the board and the camera stay exactly where they
were. A few millimetres of movement (a bumped table, a camera re-seated on its stand)
puts every square off by part of a square. BoardFollower re-finds the board with the same
line detector the calibration uses and re-aligns the grid when the board has moved.

Safety rules:
* It only looks while no hand is in the picture and no move is in progress (a hand
  over the board hides lines, and the grid must never change in the middle of a move).
* A new position is used only after `auto_align_confirmations` checks in a row agree
  (GridStabilizer), so one bad frame can never move the grid.
* Detection runs in a background thread, so the camera view never stutters.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from .calibration import Calibration, CalibrationError
from .config import Settings
from .grid_detector import GridStabilizer, detect_grid_scaled

log = logging.getLogger(__name__)


@dataclass
class AlignedGrid:
    points: np.ndarray            # 9 x 9 x 2, same corner order as the current calibration
    frame_size: tuple[int, int]
    shift_px: float               # median movement of the 81 intersections
    metrics: dict


def match_corner_order(reference: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return `points` turned (0/90/180/270 degrees as an index grid) to best match `reference`.

    The detector always lists the grid in the same picture order, so this is normally the
    identity; it is a guard so square names can never swap after a re-alignment."""
    reference = np.asarray(reference, dtype=np.float64)
    best, best_error = None, float("inf")
    for k in range(4):
        candidate = np.rot90(np.asarray(points, dtype=np.float64), k, axes=(0, 1))
        error = float(np.mean(np.linalg.norm(candidate - reference, axis=2)))
        if error < best_error:
            best, best_error = candidate, error
    return np.ascontiguousarray(best)


class BoardFollower:
    def __init__(self, settings: Settings, synchronous: bool = False) -> None:
        self.settings = settings
        cfg = settings.calibration
        self.interval = cfg.auto_align_interval_s
        self.min_shift = cfg.auto_align_min_shift_px
        self.stabilizer = GridStabilizer(replace(cfg, stable_detections_required=cfg.auto_align_confirmations))
        self.synchronous = synchronous
        self._lock = threading.Lock()
        self._busy = False
        self._pending: tuple[np.ndarray, tuple[int, int], dict] | None = None
        self._last_start = -float("inf")
        self.checks = 0
        self.last_reason = ""
        self.last_detection_ms = 0.0

    # -- called from the main loop -------------------------------------------

    def offer(self, frame: np.ndarray, now: float | None = None) -> None:
        """Hand over a frame to check, if a check is due. Never blocks (unless synchronous)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._busy or now - self._last_start < self.interval:
                return
            self._busy = True
            self._last_start = now
        frame = frame.copy()
        if self.synchronous:
            self._work(frame)
        else:
            threading.Thread(target=self._work, args=(frame,), name="board-follow", daemon=True).start()

    def interrupt(self) -> None:
        """A hand appeared or a move started: the next agreement must come from fresh checks."""
        with self._lock:
            self.stabilizer.reset()
            self._pending = None

    def take(self, current: Calibration) -> AlignedGrid | None:
        """A confirmed new board position, if the board has moved since `current`."""
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            return None
        points, frame_size, metrics = pending
        if frame_size != current.frame_size:
            return None  # resolution changed meanwhile; the next checks will use the new size
        points = match_corner_order(current.points, points)
        shift = float(np.median(np.linalg.norm(points - current.points, axis=2)))
        if shift < self.min_shift:
            return None
        return AlignedGrid(points, frame_size, shift, metrics)

    # -- background ----------------------------------------------------------

    def _work(self, frame: np.ndarray) -> None:
        try:
            started = time.perf_counter()
            try:
                result, diagnostics = detect_grid_scaled(frame, self.settings.detector,
                                                         self.settings.calibration.max_detection_width)
            except Exception as error:  # one bad frame must never stop the program
                result, diagnostics = None, {"reason": f"detector error: {error}"}
            self.last_detection_ms = (time.perf_counter() - started) * 1000
            with self._lock:
                self.checks += 1
                if result is None:
                    self.stabilizer.add_miss()
                    self.last_reason = diagnostics.get("reason", "")
                    return
                self.stabilizer.add_detection(result["points"], result["metrics"])
                self.last_reason = ""
                if self.stabilizer.locked:
                    height, width = frame.shape[:2]
                    self._pending = (self.stabilizer.points.astype(np.float64).copy(), (width, height),
                                     dict(self.stabilizer.metrics))
        finally:
            with self._lock:
                self._busy = False


def realigned_calibration(current: Calibration, grid: AlignedGrid) -> Calibration:
    """Raises CalibrationError if the new grid is not a valid board (then keep the old one)."""
    return Calibration(points=grid.points, frame_size=grid.frame_size,
                       mirror_horizontal=current.mirror_horizontal,
                       source="automatic (re-aligned while running)",
                       camera_url=current.camera_url, metrics=dict(grid.metrics))
