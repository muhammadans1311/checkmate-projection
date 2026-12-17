"""Shared helpers for the runnable programs."""

from __future__ import annotations

import logging
import logging.handlers
import sys
from datetime import datetime

import cv2
import numpy as np

from .. import camera_api, paths
from ..config import Settings
from ..overlay import ORANGE, WHITE, text

log = logging.getLogger("checkmate")


def setup_logging(verbose: bool = False) -> None:
    paths.ensure_data_dirs()
    root = logging.getLogger()
    if getattr(root, "_checkmate_configured", False):
        return
    root.setLevel(logging.DEBUG)
    console = _CurrentStdoutHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console)
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            paths.LOG_DIR / "checkmate.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(file_handler)
    except OSError as error:
        print(f"(log file disabled: {error})")
    root._checkmate_configured = True  # type: ignore[attr-defined]


class _CurrentStdoutHandler(logging.StreamHandler):
    """Writes to whatever sys.stdout is at the moment (works with redirected output)."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:
        pass


def banner(title: str) -> None:
    log.info("")
    log.info(title)
    log.info("=" * len(title))


def apply_startup_resolution(settings: Settings) -> None:
    """Set camera.resolution_on_connect (if configured) before the stream opens."""
    name = settings.camera.resolution_on_connect
    if not name:
        return
    log.info("Setting camera resolution to %s (camera.resolution_on_connect)...", name)
    try:
        result = camera_api.set_resolution(settings.camera.control_url, settings.camera.stream_url, name,
                                           settings.camera.framesize_numbering, settings.camera.timeout_s)
    except camera_api.CameraControlError as error:
        log.warning("Could not set resolution: %s. Continuing with the camera's current resolution.", error)
        return
    if result.ok:
        log.info("Camera resolution is %dx%d.", *result.actual_size)
    else:
        log.warning("Camera sends %dx%d instead of %dx%d. Continuing with that.",
                    *result.actual_size, *result.requested_size)


def place_window(name: str, x: int, y: int, width: int, height: int) -> None:
    """Give a window a sensible size and position (call once, after its first imshow)."""
    try:
        cv2.resizeWindow(name, int(width), int(height))
        cv2.moveWindow(name, int(x), int(y))
    except cv2.error:
        pass


def fit_size(width: int, height: int, max_width: int = 960, max_height: int = 760) -> tuple[int, int]:
    scale = min(1.0, max_width / width, max_height / height)
    return int(width * scale), int(height * scale)


def waiting_screen(message: str, detail: str, size: tuple[int, int] = (800, 600)) -> np.ndarray:
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    text(image, message, (20, 40), 0.7, ORANGE, 2)
    y = 80
    for line in _wrap(detail, 70):
        text(image, line, (20, y), 0.5, WHITE, 1)
        y += 26
    text(image, "Q = quit", (20, size[1] - 20), 0.5, WHITE, 1)
    return image


def _wrap(message: str, width: int) -> list[str]:
    words = message.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width and current:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def save_snapshot(image: np.ndarray, prefix: str) -> str:
    paths.ensure_data_dirs()
    name = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    target = paths.SNAPSHOT_DIR / name
    cv2.imwrite(str(target), image)
    return str(target)
