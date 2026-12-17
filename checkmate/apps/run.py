"""RUN: live hand tracking on the calibrated board; publishes captured moves.

Windows: "CHECKMATE - Camera" (hands, fingertip, grid) and "CHECKMATE - Board"
(straightened board with square names). Optional projector window.

Keys (window OR console):
  Q / Esc  quit                 G  grid overlay on/off
  L        square names on/off  S  save a snapshot
  R        rotate square names 90 degrees (saved to settings)
  M        mirror square names a<->h (saved to settings)
  P        projector window on/off
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import keys, paths
from ..board import BoardOrientation
from ..board_follow import BoardFollower, realigned_calibration
from ..calibration import Calibration, CalibrationError, load_calibration
from ..config import Settings, update_settings
from ..events import MovePublisher
from ..gestures import GestureEngine, GestureEvent
from ..hands import HandObservation, HandTracker
from ..overlay import (CYAN, GREEN, MAGENTA, ORANGE, RED, WHITE, YELLOW, board_view_base, draw_grid,
                       draw_hand, draw_square_outline, highlight_board_square, text)
from ..projector import ProjectorWindow, render as render_projector
from ..stream import CameraStream
from .common import apply_startup_resolution, banner, fit_size, place_window, save_snapshot, waiting_screen

log = logging.getLogger("checkmate.run")
CAMERA_WINDOW = "CHECKMATE - Camera"
BOARD_WINDOW = "CHECKMATE - Board"


def check_calibration_matches(settings: Settings, calibration: Calibration) -> None:
    if calibration.mirror_horizontal != settings.camera.mirror_horizontal:
        raise CalibrationError(
            f"the calibration was made with camera.mirror_horizontal = "
            f"{str(calibration.mirror_horizontal).lower()}, but settings.json now says "
            f"{str(settings.camera.mirror_horizontal).lower()}. Change it back, or run CALIBRATE.bat again.")


@dataclass
class FrameResult:
    events: list[GestureEvent]
    camera_view: np.ndarray
    board_view: np.ndarray
    highlights: dict[str, tuple[int, int, int]]
    notices: list[str] = field(default_factory=list)


class RunSession:
    """Per-frame processing: hands -> squares -> gestures -> drawings. No windows, no network."""

    def __init__(self, settings: Settings, calibration: Calibration, hand_source,
                 follower: BoardFollower | None = None, calibration_path: Path | None = None) -> None:
        check_calibration_matches(settings, calibration)
        self.settings = settings
        self.base_calibration = calibration
        self.calibration = calibration
        self.follower = follower
        self.calibration_path = calibration_path
        self._board_clear = False
        self._realigned_until = 0.0
        self._realigned_text = ""
        self.hands = hand_source
        self.engine = GestureEngine(settings.gestures)
        self.orientation = BoardOrientation.from_config(settings.board)
        self.show_grid = settings.ui.show_grid_overlay
        self.show_labels = settings.ui.show_square_labels

    def _calibration_for(self, width: int, height: int) -> Calibration:
        if (width, height) != self.calibration.frame_size:
            self.calibration = self.base_calibration.for_frame_size(width, height)
            if (width, height) != self.base_calibration.frame_size:
                log.info("Camera is %dx%d; calibration (made at %dx%d) was scaled to match.",
                         width, height, *self.base_calibration.frame_size)
        return self.calibration

    def square_at(self, x: float, y: float) -> str | None:
        cell = self.calibration.cell_at(x, y)
        return None if cell is None else self.orientation.square_name(*cell)

    def process(self, frame: np.ndarray, timestamp: float, status_line: str = "") -> FrameResult:
        height, width = frame.shape[:2]
        calibration = self._calibration_for(width, height)
        observations: list[HandObservation] = self.hands.detect(frame, timestamp)
        events = self.engine.update(observations, timestamp, width, height, self.square_at)
        notices = self._follow_board(frame, timestamp, bool(observations))
        calibration = self.calibration

        camera_view = frame.copy()
        if self.show_grid:
            draw_grid(camera_view, calibration.points, (0, 160, 0), 1, dots=False)
        board_view = board_view_base(calibration.rectify(frame, self.settings.ui.board_view_size),
                                     self.orientation, self.show_labels)
        highlights: dict[str, tuple[int, int, int]] = {}

        text(camera_view, "CHECKMATE - GESTURE MOVE CAPTURE", (10, 28), 0.65, GREEN, 2)
        if status_line:
            text(camera_view, status_line, (10, height - 14), 0.45, WHITE, 1)
        tracks = [t for t in self.engine.tracks.values() if t.seen_this_frame]
        if not tracks:
            text(camera_view, "NO HAND DETECTED", (10, 62), 0.65, RED, 2)
        for line_index, track in enumerate(tracks):
            observation = track.observation
            if observation is not None:
                draw_hand(camera_view, observation.points, (track.smooth_x, track.smooth_y),
                          track.pinch_active or track.grab_on)
            text(camera_view, track.status, (10, 62 + 30 * line_index), 0.58, YELLOW, 2)

            live = track.live_square
            if not track.release_pending and time_ok(track, timestamp) and live is not None:
                if track.pinch_active:
                    color = RED
                elif track.confirmed_square == live:
                    color = GREEN
                else:
                    color = YELLOW
                highlight_board_square(board_view, self.orientation, live, color, track.label[0].upper())
                highlights.setdefault(live, color)
                row, col = self.orientation.cell_of(live)
                draw_square_outline(camera_view, calibration, row, col, color, 2)
            if track.pinch_active and track.move_source:
                highlight_board_square(board_view, self.orientation, track.move_source, MAGENTA, "SRC")
                highlights[track.move_source] = MAGENTA
            if track.pinch_active:
                destination = track.release_destination if track.release_pending else track.move_destination
                if destination:
                    highlight_board_square(board_view, self.orientation, destination, CYAN,
                                           "LOCK" if track.release_pending else "DST")
                    highlights[destination] = CYAN

        if timestamp < self._realigned_until:
            text(camera_view, self._realigned_text, (10, height - 40), 0.6, ORANGE, 2)
        text(board_view, f"Hands: {len(tracks)} | {self.orientation.describe()}", (10, 24), 0.55, GREEN, 1)
        text(board_view, "GREEN confirmed | RED holding | CYAN destination | MAGENTA source",
             (10, board_view.shape[0] - 12), 0.42, WHITE, 1)
        return FrameResult(events, camera_view, board_view, highlights, notices)

    def _follow_board(self, frame: np.ndarray, timestamp: float, hands_in_view: bool) -> list[str]:
        """Re-align the grid if the board moved. Only while no hand is in view and no move is open."""
        if self.follower is None:
            return []
        busy = (hands_in_view or self.engine.active_owner is not None
                or any(t.seen_this_frame for t in self.engine.tracks.values()))
        if busy:
            if self._board_clear:
                self.follower.interrupt()
                self._board_clear = False
            return []
        self._board_clear = True
        self.follower.offer(frame)
        grid = self.follower.take(self.calibration)
        if grid is None:
            return []
        try:
            new = realigned_calibration(self.calibration, grid)
        except CalibrationError as error:
            return [f"Board re-check ignored: {error}"]
        self.base_calibration = self.calibration = new
        self.engine.reset()
        self._realigned_until = timestamp + 4.0
        self._realigned_text = f"GRID RE-ALIGNED - board moved {grid.shift_px:.0f} px"
        notices = [f"Board moved {grid.shift_px:.1f} px - grid re-aligned automatically."]
        if self.calibration_path is not None and self.settings.calibration.auto_align_save:
            try:
                new.save(self.calibration_path)
                notices.append(f"  -> saved to {self.calibration_path.name} (old one kept as "
                               f"{self.calibration_path.stem}.previous.json)")
            except OSError as error:
                notices.append(f"  -> could not save {self.calibration_path}: {error}")
        return notices

    def set_orientation(self, orientation: BoardOrientation) -> None:
        self.orientation = orientation
        self.engine.reset()


def time_ok(track, now: float) -> bool:
    return now >= track.suspended_until


def run(settings: Settings) -> int:
    banner("CHECKMATE - LIVE GESTURE MOVE CAPTURE")
    calibration_path = paths.resolve(settings.calibration.file)
    calibration = load_calibration(calibration_path)
    check_calibration_matches(settings, calibration)
    model_path = paths.resolve(settings.hands.model_file)
    log.info("Camera:       %s", settings.camera.stream_url)
    log.info("Calibration:  %s (%s, %dx%d)", calibration_path.name, calibration.source, *calibration.frame_size)
    log.info("Square names: %s", BoardOrientation.from_config(settings.board).describe())
    log.info("Moves log:    %s", settings.events.jsonl_file or "off")
    if settings.events.udp_enabled:
        log.info("Moves UDP:    %s:%d", settings.events.udp_host, settings.events.udp_port)
    log.info("Keys: Q quit | G grid | L names | R rotate names | M mirror names | S snapshot | P projector")
    if settings.gestures.mode == "two_finger":
        log.info("Gesture: point with your index finger until the square turns green, raise the MIDDLE")
        log.info("         finger to pick it up, move with both fingers up, fold the middle finger to drop.")
    else:
        log.info("Gesture: hold a fingertip on a square until it turns green, pinch, drag, pause, open.")
    log.info("Moves are CANDIDATES - the CHECKMATE app decides if they are legal.")
    log.info("")

    apply_startup_resolution(settings)
    publisher = MovePublisher(settings.events)
    projector = ProjectorWindow(settings.projector)
    projector_on = settings.projector.enabled
    stream = CameraStream(settings.camera.stream_url, settings.camera.timeout_s,
                          settings.camera.mirror_horizontal).start()
    tracker = HandTracker(model_path, settings.hands.num_hands, settings.hands.min_hand_detection_confidence,
                          settings.hands.min_hand_presence_confidence, settings.hands.min_tracking_confidence)
    follower = BoardFollower(settings) if settings.calibration.auto_align else None
    if follower is not None:
        log.info("Board:        auto-align ON (re-checks the board while no hand is in view)")
    session = RunSession(settings, calibration, tracker, follower, calibration_path)
    cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(BOARD_WINDOW, cv2.WINDOW_NORMAL)
    closers = [keys.CloseWatcher(CAMERA_WINDOW), keys.CloseWatcher(BOARD_WINDOW)]
    last_result: FrameResult | None = None
    last_status_log = 0.0
    processing_times: list[float] = []
    exit_code = 0
    try:
        while True:
            frame, info = stream.read(timeout=0.25)
            if frame is not None and info is not None:
                started = time.perf_counter()
                age_ms = (time.monotonic() - info.received_at) * 1000
                avg_ms = (sum(processing_times) / len(processing_times)) if processing_times else 0.0
                status = (f"camera {stream.fps:.0f} fps | {frame.shape[1]}x{frame.shape[0]} | "
                          f"frame age {age_ms:.0f} ms | processing {avg_ms:.0f} ms")
                try:
                    result = session.process(frame, info.received_at, status)
                except CalibrationError as error:
                    log.error("ERROR: %s", error)
                    exit_code = 2
                    break
                processing_times = (processing_times + [(time.perf_counter() - started) * 1000])[-30:]
                for notice in result.notices:
                    log.info(notice)
                for event in result.events:
                    log.info(event.message)
                    message = publisher.publish(event)
                    if message is not None:
                        log.info("  -> published %s (candidate; legality is checked by CHECKMATE)", message["uci"])
                cv2.imshow(CAMERA_WINDOW, result.camera_view)
                cv2.imshow(BOARD_WINDOW, result.board_view)
                if last_result is None:  # first frame: put the two windows side by side
                    cam_w, cam_h = fit_size(frame.shape[1], frame.shape[0])
                    board_side = min(settings.ui.board_view_size, 720)
                    place_window(CAMERA_WINDOW, 10, 30, cam_w, cam_h)
                    place_window(BOARD_WINDOW, 20 + cam_w, 30, board_side, board_side)
                if projector_on:
                    projector.show(render_projector(settings.projector, result.highlights))
                last_result = result
            elif last_result is None:
                cv2.imshow(CAMERA_WINDOW, waiting_screen("Connecting to the camera...",
                                                         f"{settings.camera.stream_url} - {stream.status_text()}"))
                if time.monotonic() - last_status_log > 5:
                    log.info("Camera: %s", stream.status_text())
                    last_status_log = time.monotonic()
            elif not stream.connected:
                view = last_result.camera_view.copy()
                text(view, "CAMERA DISCONNECTED - reconnecting...", (10, 100), 0.7, ORANGE, 2)
                cv2.imshow(CAMERA_WINDOW, view)

            key = keys.poll(1)
            if key in ("q", "esc") or any(c.closed() for c in closers):
                break
            if key == "g":
                session.show_grid = not session.show_grid
            elif key == "l":
                session.show_labels = not session.show_labels
            elif key in ("r", "m"):
                orientation = session.orientation.rotated() if key == "r" else session.orientation.mirrored()
                session.set_orientation(orientation)
                update_settings({"board": {"a8_corner": orientation.a8_corner,
                                           "h8_corner": orientation.h8_corner}})
                log.info("Square names: %s (saved to settings)", orientation.describe())
            elif key == "s" and last_result is not None:
                log.info("Snapshot saved: %s", save_snapshot(last_result.camera_view, "camera"))
                log.info("Snapshot saved: %s", save_snapshot(last_result.board_view, "board"))
            elif key == "p":
                projector_on = not projector_on
                if not projector_on:
                    projector.close()
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        tracker.close()
        publisher.close()
        projector.close()
        cv2.destroyAllWindows()
        log.info("CHECKMATE stopped. Moves published this session: %d", publisher.published)
    return exit_code
