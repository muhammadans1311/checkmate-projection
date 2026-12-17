"""CALIBRATE: find the 8x8 board automatically and save data/calibration.json.

No mouse clicks, no manual region: the whole camera image is searched.
Keys (camera window OR this console window):
  S = save (once locked)   R = reset search   D = diagnostics   Q / Esc = quit
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .. import keys, paths
from ..board import BoardOrientation
from ..calibration import Calibration, CalibrationError, load_calibration
from ..config import Settings
from ..grid_detector import GridStabilizer, detect_grid_scaled
from ..overlay import GREEN, ORANGE, WHITE, YELLOW, draw_grid, text
from ..projector import ProjectorWindow, render_calibration_pattern
from ..stream import CameraStream
from .common import apply_startup_resolution, banner, fit_size, place_window, waiting_screen

log = logging.getLogger("checkmate.calibrate")
WINDOW = "CHECKMATE - Calibration"


class CalibrationSession:
    """Frame-by-frame calibration logic, independent of windows and cameras."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.stabilizer = GridStabilizer(settings.calibration)
        self.frame_count = 0
        self.frame_size: tuple[int, int] | None = None
        self.last_reason = "Waiting for camera frames"
        self.last_detection_ms = 0.0
        self.diagnostics = False

    @property
    def locked(self) -> bool:
        return self.stabilizer.locked

    def reset(self) -> None:
        self.stabilizer.reset()
        self.last_reason = "Search reset"

    def process(self, frame: np.ndarray) -> None:
        size = (frame.shape[1], frame.shape[0])
        if size != self.frame_size:
            if self.frame_size is not None:
                log.info("Camera resolution changed to %dx%d - restarting the search.", *size)
            self.frame_size = size
            self.stabilizer.reset()
        self.frame_count += 1
        if (self.frame_count - 1) % self.settings.calibration.detect_every_n_frames != 0:
            return
        started = time.perf_counter()
        try:
            result, diagnostics = detect_grid_scaled(frame, self.settings.detector,
                                                     self.settings.calibration.max_detection_width)
        except cv2.error as error:  # never let one bad frame stop the program
            result, diagnostics = None, {"reason": f"OpenCV error on this frame: {error.err}"}
        self.last_detection_ms = (time.perf_counter() - started) * 1000
        if result is not None:
            self.stabilizer.add_detection(result["points"], result["metrics"])
            self.last_reason = ""
        else:
            self.stabilizer.add_miss()
            self.last_reason = diagnostics.get("reason", "No valid board candidate")

    def build_calibration(self) -> Calibration:
        if not self.locked or self.frame_size is None:
            raise CalibrationError("the board is not locked yet")
        return Calibration(
            points=self.stabilizer.points,
            frame_size=self.frame_size,
            mirror_horizontal=self.settings.camera.mirror_horizontal,
            source="automatic (full-frame line detector)",
            camera_url=self.settings.camera.stream_url,
            metrics=self.stabilizer.metrics,
        )

    def render(self, frame: np.ndarray) -> np.ndarray:
        view = frame.copy()
        stab = self.stabilizer
        required = self.settings.calibration.stable_detections_required
        bottom = view.shape[0] - 18
        if stab.points is not None:
            color = GREEN if stab.locked else YELLOW
            draw_grid(view, stab.points, color)
            title = ("BOARD LOCKED: 8x8 = 64 SQUARES - press S to save" if stab.locked
                     else "BOARD FOUND - keep camera and board still")
            text(view, title, (18, 32), 0.62, color, 2)
            m = stab.metrics
            text(view, f"81 intersections | quality {m.get('quality_score', 0):.2f} (lower is better) | "
                       f"line contrast {m.get('line_contrast', 0):.1f}", (18, 60), 0.48)
            text(view, f"Stable detections: {stab.count}/{required}", (18, 86), 0.55, color, 2)
            hint = "S = SAVE   R = RESET   D = DIAGNOSTICS   Q = QUIT" if stab.locked else \
                   "R = RESET   D = DIAGNOSTICS   Q = QUIT"
        else:
            text(view, "SEARCHING THE WHOLE IMAGE FOR THE 8x8 BOARD...", (18, 32), 0.6, ORANGE, 2)
            text(view, "Keep all four board edges visible, hands away, light on.", (18, 60), 0.48)
            if self.last_reason:
                text(view, self.last_reason[:90], (18, 86), 0.45, YELLOW)
            hint = "R = RESET   D = DIAGNOSTICS   Q = QUIT"
        text(view, hint, (18, bottom), 0.5, WHITE, 1)
        if self.diagnostics:
            m = stab.metrics
            lines = [f"detector time: {self.last_detection_ms:.0f} ms",
                     f"H coverage: {m.get('horizontal_line_coverage', 0):.2f}",
                     f"V coverage: {m.get('vertical_line_coverage', 0):.2f}",
                     f"grid error: {m.get('projective_grid_error_mean', 0):.3f}",
                     f"H spacing cv: {m.get('horizontal_spacing_cv', 0):.2f}",
                     f"V spacing cv: {m.get('vertical_spacing_cv', 0):.2f}"]
            for i, line in enumerate(lines):
                text(view, line, (18, 122 + 22 * i), 0.45)
        return view


def save_and_verify(session: CalibrationSession, frame: np.ndarray, target: Path) -> Calibration:
    calibration = session.build_calibration()
    calibration.save(target)
    reloaded = load_calibration(target)          # independent re-read and validation
    if not np.allclose(reloaded.points, calibration.points, atol=0.01):
        raise CalibrationError("saved file does not match the detected grid")
    preview = frame.copy()
    draw_grid(preview, reloaded.points, GREEN)
    orientation = BoardOrientation.from_config(session.settings.board)
    for row in range(8):
        for col in range(8):
            x, y = reloaded.cell_center(row, col)
            text(preview, orientation.square_name(row, col), (x - 9, y + 5), 0.4, WHITE, 1)
    cv2.imwrite(str(target.with_name(target.stem + "_preview.png")), preview)
    return reloaded


def run(settings: Settings, auto_save: bool = False) -> int:
    banner("CHECKMATE - AUTOMATIC BOARD CALIBRATION")
    target = paths.resolve(settings.calibration.file)
    log.info("Camera:      %s", settings.camera.stream_url)
    log.info("Saves to:    %s", target)
    log.info("Board:       8 x 8 = 64 squares, 9 lines each way, 81 intersections")
    log.info("Keys work in the camera window AND in this console: S save, R reset, D diagnostics, Q quit.")
    if auto_save:
        log.info("Auto-save is ON: the calibration is saved as soon as the board is locked.")
    log.info("")

    apply_startup_resolution(settings)
    session = CalibrationSession(settings)
    stream = CameraStream(settings.camera.stream_url, settings.camera.timeout_s,
                          settings.camera.mirror_horizontal).start()
    projector = ProjectorWindow(settings.projector)
    if settings.projector.enabled:
        log.info("Projector: showing the calibration pattern (white board, dark lines).")
        projector.show(render_calibration_pattern(settings.projector))
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    closer = keys.CloseWatcher(WINDOW)
    last_frame: np.ndarray | None = None
    last_status_log = 0.0
    exit_code = 1
    try:
        while True:
            frame, _info = stream.read(timeout=0.25)
            if frame is not None:
                first = last_frame is None
                last_frame = frame
                session.process(frame)
                cv2.imshow(WINDOW, session.render(frame))
                if first:
                    place_window(WINDOW, 10, 30, *fit_size(frame.shape[1], frame.shape[0]))
            elif last_frame is not None and not stream.connected:
                view = session.render(last_frame)
                text(view, "CAMERA DISCONNECTED - reconnecting...", (18, 116), 0.7, ORANGE, 2)
                cv2.imshow(WINDOW, view)
            elif last_frame is None:
                cv2.imshow(WINDOW, waiting_screen("Connecting to the camera...",
                                                  f"{settings.camera.stream_url} - {stream.status_text()}"))
                if time.monotonic() - last_status_log > 5:
                    log.info("Camera: %s", stream.status_text())
                    last_status_log = time.monotonic()

            key = keys.poll(1)
            if key in ("q", "esc") or closer.closed():
                log.info("Calibration closed without saving.")
                exit_code = 0
                break
            if key == "r":
                session.reset()
                log.info("Search reset.")
            elif key == "d":
                session.diagnostics = not session.diagnostics
            elif key == "s" and not session.locked:
                log.info("Not saved yet: the board must be locked first (%d/%d stable detections).",
                         session.stabilizer.count, settings.calibration.stable_detections_required)
            if (key == "s" or auto_save) and session.locked and last_frame is not None:
                calibration = save_and_verify(session, last_frame, target)
                log.info("")
                log.info("CALIBRATION SAVED AND VERIFIED")
                log.info("  File:        %s", target)
                log.info("  Preview:     %s", target.with_name(target.stem + "_preview.png"))
                log.info("  Resolution:  %dx%d", *calibration.frame_size)
                log.info("  Fit error:   %.3f squares (0 = perfect)", calibration.fit_error)
                log.info("  Quality:     %.3f (lower is better)", calibration.metrics.get("quality_score", 0))
                log.info("Next: run RUN_CHECKMATE.bat")
                exit_code = 0
                break
    except KeyboardInterrupt:
        log.info("Stopped.")
        exit_code = 0
    finally:
        stream.stop()
        projector.close()
        cv2.destroyAllWindows()
    return exit_code
