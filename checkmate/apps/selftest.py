"""SELF-TEST: check the installation and run the offline test suite.

Needs no camera. Runs the same automated tests used during development, at a
size that finishes in about a minute on a laptop. Use --full for the large
randomized runs (several minutes).
"""

from __future__ import annotations

import logging
import os
import sys
import time
import unittest

from .. import paths
from ..config import Settings
from .common import banner
from .tools import info

log = logging.getLogger("checkmate.selftest")


def run(settings: Settings, full: bool = False) -> int:
    if info(settings) != 0:
        log.error("Installation check failed - fix the item above (usually: run SETUP.bat).")
        return 1
    banner("OFFLINE TEST SUITE" + (" (FULL)" if full else ""))
    os.environ["CHECKMATE_TEST_SCALE"] = "full" if full else "quick"
    loader = unittest.TestLoader()
    suite = loader.discover(str(paths.TESTS_DIR), top_level_dir=str(paths.PROJECT_ROOT))
    started = time.monotonic()
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
    elapsed = time.monotonic() - started
    log.info("")
    if result.wasSuccessful():
        log.info("SELF-TEST PASSED: %d tests in %.0f s.", result.testsRun, elapsed)
        log.info("Note: offline tests cannot check your real camera, board, lighting or projector.")
        return 0
    log.error("SELF-TEST FAILED: %d failures, %d errors out of %d tests.",
              len(result.failures), len(result.errors), result.testsRun)
    return 1
