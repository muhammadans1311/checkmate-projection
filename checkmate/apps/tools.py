"""Diagnostic and maintenance commands."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import platform
import statistics
import sys
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .. import __version__, camera_api, keys, paths
from ..board import BoardOrientation
from ..calibration import CalibrationError, load_calibration
from ..config import Settings, update_settings
from ..gestures import index_extension, middle_finger_ratio
from ..hands import HandTracker
from ..overlay import GREEN, YELLOW, draw_hand, text
from ..stream import CameraStream
from .common import banner, fit_size, place_window, save_snapshot, waiting_screen

log = logging.getLogger("checkmate.tools")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"  # the version tested
# Official download address from the MediaPipe Hand Landmarker documentation.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PARTS = {"hand_detector.tflite", "hand_landmarks_detector.tflite"}


class ModelDownloadError(RuntimeError):
    pass


def download_model(destination: Path, url: str = MODEL_URL, timeout: float = 60.0) -> None:
    """Download the MediaPipe hand model to `destination`, checking that it is a real model.

    Written to a .part file first, so an interrupted download never leaves a broken model."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, part.open("wb") as file:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                file.write(chunk)
        if not zipfile.is_zipfile(part):
            raise ModelDownloadError("the downloaded file is not a MediaPipe model (not a .task archive)")
        with zipfile.ZipFile(part) as archive:
            missing = MODEL_PARTS - set(archive.namelist())
        if missing:
            raise ModelDownloadError(f"the downloaded model is missing {', '.join(sorted(missing))}")
        os.replace(part, destination)
    except OSError as error:
        raise ModelDownloadError(f"download failed: {error}") from error
    finally:
        if part.exists():
            part.unlink()


def get_model(settings: Settings, url: str = MODEL_URL) -> int:
    model = paths.resolve(settings.hands.model_file)
    if model.exists() and model.stat().st_size > 0:
        log.info("Hand model already present: %s", model.name)
        return 0
    log.info("Downloading the MediaPipe hand model (about 7.5 MB) from Google...")
    try:
        download_model(model, url)
    except ModelDownloadError as error:
        log.error("ERROR: %s", error)
        log.error("Check the internet connection and run SETUP.bat again, or download it by hand from")
        log.error("  %s", MODEL_URL)
        log.error("and save it as %s", model)
        return 1
    tested = _sha256(model) == MODEL_SHA256
    log.info("Hand model saved: %s (%s)", model, "the version this project was tested with" if tested
             else "a newer version than the one tested")
    return 0


# ---------------------------------------------------------------------------
# camera-check
# ---------------------------------------------------------------------------

def camera_check(settings: Settings, seconds: float = 10.0, window: bool = True) -> int:
    banner("CHECKMATE - CAMERA CHECK")
    cam = settings.camera
    log.info("Stream:  %s", cam.stream_url)
    log.info("Control: %s", cam.control_url)
    try:
        status = camera_api.get_status(cam.control_url, timeout_s=min(cam.timeout_s, 5))
        log.info("Camera web page OK: framesize code %s, JPEG quality %s",
                 status.get("framesize"), status.get("quality"))
    except camera_api.CameraControlError as error:
        log.warning("Camera web page (port %d) did not answer: %s", cam.control_port, error)

    stream = CameraStream(cam.stream_url, cam.timeout_s, cam.mirror_horizontal).start()
    sizes: list[int] = []
    ages: list[float] = []
    resolution = None
    last_frame = None
    started = time.monotonic()
    first_frame_at = None
    if window:
        cv2.namedWindow("CHECKMATE - Camera check", cv2.WINDOW_NORMAL)
    try:
        while time.monotonic() - started < seconds + (0 if first_frame_at else cam.timeout_s * 2):
            frame, info = stream.read(timeout=0.5)
            if frame is not None and info is not None:
                if first_frame_at is None:
                    first_frame_at = time.monotonic()
                    started = first_frame_at
                    log.info("First frame received. Measuring for %.0f seconds...", seconds)
                last_frame = frame
                resolution = (frame.shape[1], frame.shape[0])
                sizes.append(info.jpeg_bytes)
                ages.append((time.monotonic() - info.received_at) * 1000)
                if window:
                    view = frame.copy()
                    text(view, f"{resolution[0]}x{resolution[1]} | {stream.fps:.1f} fps | "
                               f"age {ages[-1]:.0f} ms", (10, 28), 0.6, GREEN, 2)
                    text(view, "Q = stop early", (10, view.shape[0] - 14), 0.5)
                    cv2.imshow("CHECKMATE - Camera check", view)
                    if len(sizes) == 1:
                        place_window("CHECKMATE - Camera check", 10, 30, *fit_size(view.shape[1], view.shape[0]))
            elif window and last_frame is None:
                cv2.imshow("CHECKMATE - Camera check",
                           waiting_screen("Connecting...", f"{cam.stream_url} - {stream.status_text()}"))
            if window and keys.poll(1) in ("q", "esc"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        fps = stream.fps
        received = stream.frames_received
        error = stream.last_error
        stream.stop()
        if window:
            cv2.destroyAllWindows()

    log.info("")
    if not sizes:
        log.error("NO FRAMES RECEIVED. Last error: %s", error or "none reported")
        log.error("Checks: camera powered? same Wi-Fi? IP changed (run FIND_CAMERA.bat)? "
                  "Another program or browser tab using the stream?")
        return 1
    snapshot = save_snapshot(last_frame, "camera_check")
    log.info("RESULT")
    log.info("  Resolution:        %dx%d", *resolution)
    log.info("  Frames received:   %d", received)
    log.info("  Frame rate:        %.1f fps", fps)
    log.info("  Average JPEG size: %s bytes", f"{statistics.mean(sizes):,.0f}")
    log.info("  Frame age (lag):   %.0f ms median", statistics.median(ages))
    log.info("  Snapshot:          %s", snapshot)
    if fps < 5:
        log.info("  Low frame rate: lower the resolution or raise the JPEG quality number "
                 "(see README - Camera speed).")
    return 0


# ---------------------------------------------------------------------------
# find-camera
# ---------------------------------------------------------------------------

def find_camera(settings: Settings, subnet: str | None = None, save: bool = True) -> int:
    banner("CHECKMATE - FIND CAMERA")
    cam = settings.camera
    log.info("Checking the saved address %s first...", cam.host)
    current = camera_api.probe_camera(cam.host, cam.control_port, cam.stream_port, timeout_s=1.5)
    if current is not None:
        log.info("Camera found at the saved address %s. Nothing to change.", cam.host)
        return 0

    if subnet:
        networks = [str(ipaddress.ip_network(subnet if "/" in subnet else f"{subnet}/24", strict=False))]
    else:
        networks = camera_api.networks_for_local_addresses(camera_api.local_ipv4_addresses())
        if not networks:
            log.error("Could not work out this computer's network. Use: --subnet 192.168.0.0/24")
            return 1
    log.info("Not there. Scanning %s for the ESP32 camera (about 10-30 seconds)...", ", ".join(networks))

    def progress(done: int, total: int) -> None:
        if done % 64 == 0 or done == total:
            log.info("  scanned %d/%d", done, total)

    found = camera_api.scan_for_cameras(networks, cam.control_port, cam.stream_port, progress=progress)
    if not found:
        log.error("No camera found. Is it powered and joined to the home Wi-Fi? "
                  "The Serial Monitor (9600 baud) shows its IP after a reset.")
        return 1
    for camera in found:
        log.info("  Found camera at %s (framesize code %s, quality %s)", camera.host, camera.framesize,
                 camera.quality)
    chosen = found[0].host
    if len(found) > 1:
        log.info("More than one camera answered.")
        if sys.stdin and sys.stdin.isatty():
            answer = input(f"Type the IP to use [{chosen}]: ").strip()
            if answer:
                chosen = answer
        else:
            log.info("Using the first one. Run with --subnet or edit config/settings.json to choose.")
    if save:
        update_settings({"camera": {"host": chosen}})
        log.info("Saved camera.host = %s in config/settings.json", chosen)
    log.info("Tip: give the camera a fixed address in your router (DHCP reservation) so it never moves.")
    return 0


# ---------------------------------------------------------------------------
# camera-settings
# ---------------------------------------------------------------------------

def camera_settings(settings: Settings, resolution: str | None, quality: int | None,
                    make_default: bool) -> int:
    banner("CHECKMATE - CAMERA SETTINGS")
    cam = settings.camera
    try:
        if quality is not None:
            camera_api.set_quality(cam.control_url, quality)
            log.info("JPEG quality set to %d (higher number = smaller, faster frames).", quality)
        if resolution is not None:
            log.info("Setting resolution %s and checking the real frame size...", resolution.upper())
            result = camera_api.set_resolution(cam.control_url, cam.stream_url, resolution,
                                               cam.framesize_numbering, cam.timeout_s)
            if result.ok:
                log.info("Camera now sends %dx%d (%s, code %d, '%s' numbering).", *result.actual_size,
                         result.name, result.code_used, result.numbering)
                changes = {"framesize_numbering": result.numbering}
                if make_default:
                    changes["resolution_on_connect"] = result.name
                update_settings({"camera": changes})
                if make_default:
                    log.info("Saved: CHECKMATE sets %s each time it connects.", result.name)
                log.info("Remember: run CALIBRATE.bat again after changing resolution.")
            else:
                log.error("Camera sends %dx%d, not the requested %dx%d.", *result.actual_size,
                          *result.requested_size)
                return 1
        status = camera_api.get_status(cam.control_url)
        log.info("Camera status: framesize code %s, quality %s, brightness %s, contrast %s",
                 status.get("framesize"), status.get("quality"), status.get("brightness"),
                 status.get("contrast"))
    except camera_api.CameraControlError as error:
        log.error("ERROR: %s", error)
        log.error("Close every other program/browser tab using the camera and try again.")
        return 1
    return 0


# ---------------------------------------------------------------------------
# hand-test
# ---------------------------------------------------------------------------

def hand_test(settings: Settings) -> int:
    banner("CHECKMATE - HAND TRACKING TEST (no calibration needed)")
    cam = settings.camera
    tracker = HandTracker(paths.resolve(settings.hands.model_file), settings.hands.num_hands,
                          settings.hands.min_hand_detection_confidence, settings.hands.min_hand_presence_confidence,
                          settings.hands.min_tracking_confidence)
    stream = CameraStream(cam.stream_url, cam.timeout_s, cam.mirror_horizontal).start()
    window = "CHECKMATE - Hand test"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    closer = keys.CloseWatcher(window)
    shown = False
    try:
        while True:
            frame, info = stream.read(timeout=0.25)
            if frame is not None and info is not None:
                hands = tracker.detect(frame, info.received_at)
                view = frame.copy()
                short_side = min(frame.shape[:2])
                g = settings.gestures
                for i, hand in enumerate(hands):
                    if g.mode == "two_finger":
                        ratio = middle_finger_ratio(hand.points)
                        pointing = np.isfinite(ratio) and index_extension(hand.points) >= g.pointer_min_ratio
                        if not pointing:
                            state = "index finger not stretched out"
                        elif ratio >= g.middle_up_ratio:
                            state = "MIDDLE UP = holding"
                        elif ratio <= g.middle_down_ratio:
                            state = "middle folded = pointing"
                        else:
                            state = "in between (no change)"
                        grabbing = pointing and ratio >= g.middle_up_ratio
                        label = f"{hand.handedness}: middle {ratio:.2f} - {state}"
                    else:
                        ix, iy = hand.index_tip
                        tx, ty = hand.thumb_tip
                        ratio = float(np.hypot(ix - tx, iy - ty)) / short_side
                        grabbing = ratio <= g.pinch_start_ratio
                        label = f"{hand.handedness}: pinch ratio {ratio:.3f} ({'PINCH' if grabbing else 'open'})"
                    draw_hand(view, hand.points, hand.index_tip, grabbing)
                    text(view, label, (10, 60 + 28 * i), 0.55, YELLOW, 2)
                text(view, f"Hands: {len(hands)} | {stream.fps:.0f} fps | Q = quit", (10, 28), 0.6, GREEN, 2)
                if g.mode == "two_finger":
                    text(view, f"middle up >= {g.middle_up_ratio:.2f} | folded <= {g.middle_down_ratio:.2f}",
                         (10, view.shape[0] - 14), 0.5, GREEN, 1)
                cv2.imshow(window, view)
                if not shown:
                    place_window(window, 10, 30, *fit_size(view.shape[1], view.shape[0]))
                shown = True
            elif not shown:
                cv2.imshow(window, waiting_screen("Connecting...", f"{cam.stream_url} - {stream.status_text()}"))
            if keys.poll(1) in ("q", "esc") or closer.closed():
                break
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


# ---------------------------------------------------------------------------
# calibration file tools
# ---------------------------------------------------------------------------

def validate_calibration(settings: Settings, file: str | None) -> int:
    banner("CHECKMATE - VALIDATE CALIBRATION")
    path = paths.resolve(file or settings.calibration.file)
    try:
        calibration = load_calibration(path)
    except CalibrationError as error:
        log.error("INVALID: %s", error)
        return 1
    orientation = BoardOrientation.from_config(settings.board)
    log.info("File:          %s", path)
    log.info("Source:        %s", calibration.source)
    log.info("Created:       %s", calibration.created_at or "unknown")
    log.info("Resolution:    %dx%d", *calibration.frame_size)
    log.info("Mirrored:      %s", calibration.mirror_horizontal)
    log.info("Grid:          9 x 9 = 81 intersections, ordered, no crossing lines - OK")
    log.info("Fit error:     %.4f squares (0 = perfect straight grid; hand-drawn grids are higher)",
             calibration.fit_error)
    errors = 0
    for row in range(8):
        for col in range(8):
            x, y = calibration.cell_center(row, col)
            if calibration.cell_at(x, y) != (row, col):
                errors += 1
    log.info("Square lookup: %d/64 square centres map back to the right square", 64 - errors)
    for name in ("a8", "h8", "a1", "h1", "e4"):
        r, c = orientation.cell_of(name)
        x, y = calibration.cell_center(r, c)
        log.info("  %s centre at camera pixel (%.0f, %.0f)", name, x, y)
    if calibration.mirror_horizontal != settings.camera.mirror_horizontal:
        log.error("MISMATCH: calibration mirrored=%s but settings camera.mirror_horizontal=%s",
                  calibration.mirror_horizontal, settings.camera.mirror_horizontal)
        return 1
    return 0 if errors == 0 else 1


def import_calibration(settings: Settings, source_file: str) -> int:
    banner("CHECKMATE - IMPORT CALIBRATION")
    source = paths.resolve(source_file)
    try:
        calibration = load_calibration(source)
    except CalibrationError as error:
        log.error("Cannot import %s: %s", source, error)
        return 1
    target = paths.resolve(settings.calibration.file)
    calibration.save(target)
    load_calibration(target)
    log.info("Imported %s", source)
    log.info("  as:        %s", target)
    log.info("  source:    %s", calibration.source)
    log.info("  mirrored:  %s", calibration.mirror_horizontal)
    if calibration.mirror_horizontal != settings.camera.mirror_horizontal:
        log.warning("This calibration was made with mirrored frames = %s. Set camera.mirror_horizontal "
                    "to %s in config/settings.json, or calibrate again.", calibration.mirror_horizontal,
                    str(calibration.mirror_horizontal).lower())
    return 0


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------

def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def info(settings: Settings) -> int:
    banner(f"CHECKMATE Projection {__version__}")
    log.info("Project folder: %s", paths.PROJECT_ROOT)
    log.info("Python:         %s (%s)", platform.python_version(), sys.executable)
    log.info("OpenCV:         %s", cv2.__version__)
    log.info("NumPy:          %s", np.__version__)
    try:
        import mediapipe as mp
        log.info("MediaPipe:      %s (Tasks API: %s)", mp.__version__, hasattr(mp, "tasks"))
    except ImportError as error:
        log.error("MediaPipe:      NOT INSTALLED (%s) - run SETUP.bat", error)
        return 1
    model = paths.resolve(settings.hands.model_file)
    if model.exists():
        ok = _sha256(model) == MODEL_SHA256
        log.info("Hand model:     %s (%s)", model.name, "tested version" if ok else "different version than tested")
    else:
        log.error("Hand model:     MISSING at %s - run SETUP.bat (or: python -m checkmate get-model)", model)
        return 1
    log.info("Camera stream:  %s", settings.camera.stream_url)
    calibration_path = paths.resolve(settings.calibration.file)
    if calibration_path.exists():
        try:
            calibration = load_calibration(calibration_path)
            log.info("Calibration:    %s (%dx%d)", calibration_path.name, *calibration.frame_size)
        except CalibrationError as error:
            log.warning("Calibration:    INVALID - %s", error)
    else:
        log.info("Calibration:    not made yet - run CALIBRATE.bat")
    return 0
