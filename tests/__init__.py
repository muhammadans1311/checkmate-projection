"""Offline test suite. Run with SELF_TEST.bat, or: python -m unittest discover -s tests -t ."""

import contextlib
import logging
import os
import sys

# Reconnect warnings are expected while tests switch fake cameras on and off.
logging.getLogger("checkmate.stream").setLevel(logging.ERROR)


@contextlib.contextmanager
def quiet_native_stderr():
    """Silence C-library messages (libjpeg 'Corrupt JPEG data') during fuzz tests."""
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)
