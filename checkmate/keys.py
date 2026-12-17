"""Keyboard input from BOTH the OpenCV window and the console.

OpenCV only receives a key press when its window has focus. Earlier, pressing
S while the terminal was focused silently did nothing and the calibration was
never saved. On Windows, keys typed into the console window now work too.
"""

from __future__ import annotations

import sys

import cv2

try:  # Windows only
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - other platforms
    msvcrt = None


def _console_key() -> str | None:
    if msvcrt is None or not sys.stdin or not sys.stdin.isatty():
        return None
    key = None
    while msvcrt.kbhit():
        char = msvcrt.getwch()
        if char in ("\x00", "\xe0"):  # arrow/function key prefix: skip the second code
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        key = char
    return key


def poll(wait_ms: int = 1) -> str | None:
    """Lower-case key pressed in the window or console, 'esc' for Escape, or None."""
    code = cv2.waitKey(wait_ms)
    key = None
    if code != -1:
        code &= 0xFF
        key = "esc" if code == 27 else chr(code).lower()
    console = _console_key()
    if console is not None:
        key = "esc" if console == "\x1b" else console.lower()
    return key


class CloseWatcher:
    """Detects a window closed with its X button.

    Only reports "closed" after the window was once seen as visible, so a
    platform that cannot report visibility never causes a false exit.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._seen_visible = False

    def closed(self) -> bool:
        try:
            visible = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return self._seen_visible
        if visible >= 1:
            self._seen_visible = True
            return False
        return self._seen_visible
