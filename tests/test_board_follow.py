"""Auto-align: the grid follows the board when the board or the camera has moved."""

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from checkmate.apps.run import RunSession
from checkmate.board_follow import BoardFollower, match_corner_order
from checkmate.calibration import Calibration, load_calibration
from checkmate.config import settings_from_dict
from tests.helpers import make_board_scene, make_negative_scene
from tests.test_gestures import hand


class NoHands:
    def detect(self, frame, timestamp):
        return []


class OneHand:
    def detect(self, frame, timestamp):
        return [hand(60.0, 60.0, 90.0)]


def shifted(image, truth, dx, dy, angle=0.0):
    """The same board, moved by (dx, dy) px and turned by `angle` degrees."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    matrix[:, 2] += (dx, dy)
    moved = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    pts = truth.reshape(-1, 2) @ matrix[:, :2].T + matrix[:, 2]
    return moved, pts.reshape(9, 9, 2)


class BoardFollowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "calibration.json"
        self.settings = settings_from_dict({"calibration": {"file": str(self.path)}})
        self.base, self.truth, _ = make_board_scene(77, occlusion=False, wobble=0.3)
        self.calibration = Calibration(self.truth, (800, 600))
        self.calibration.save(self.path)

    def tearDown(self):
        self.folder.cleanup()

    def session(self, hands=None, synchronous=True):
        follower = BoardFollower(self.settings, synchronous=synchronous)
        follower.interval = 0.0
        return RunSession(self.settings, self.calibration, hands or NoHands(), follower, self.path)

    def run_frames(self, session, frames, start=0.0):
        notices = []
        for i, frame in enumerate(frames):
            notices += session.process(frame, start + i * 0.1).notices
        return notices

    def test_moved_board_is_followed(self):
        for dx, dy, angle in [(14, -9, 0.0), (-25, 18, 0.0), (6, 4, 2.5), (40, 30, -4.0)]:
            with self.subTest(dx=dx, dy=dy, angle=angle):
                moved, truth = shifted(self.base, self.truth, dx, dy, angle)
                session = self.session()
                notices = self.run_frames(session, [moved] * 5)
                error = float(np.abs(session.calibration.points - truth).max())
                self.assertLess(error, 4.0)
                self.assertTrue(any("grid re-aligned" in n for n in notices), notices)
                saved = load_calibration(self.path)
                self.assertLess(float(np.abs(saved.points - truth).max()), 4.0)
                self.assertTrue(self.path.with_name("calibration.previous.json").exists())

    def test_square_names_stay_the_same_after_realign(self):
        moved, truth = shifted(self.base, self.truth, 22, -15)
        session = self.session()
        self.run_frames(session, [moved] * 5)
        for row in range(8):
            for col in range(8):
                cx, cy = truth[row:row + 2, col:col + 2].reshape(-1, 2).mean(axis=0)
                self.assertEqual(session.calibration.cell_at(cx, cy), (row, col))

    def test_needs_three_agreeing_checks(self):
        moved, _ = shifted(self.base, self.truth, 14, -9)
        session = self.session()
        self.run_frames(session, [moved] * 2)
        self.assertIs(session.calibration, self.calibration)
        self.run_frames(session, [moved], start=1.0)
        self.assertIsNot(session.calibration, self.calibration)

    def test_still_board_changes_nothing(self):
        before = self.path.read_bytes()
        session = self.session()
        notices = self.run_frames(session, [self.base] * 8)
        self.assertEqual(notices, [])
        self.assertIs(session.calibration, self.calibration)
        self.assertEqual(self.path.read_bytes(), before)

    def test_no_checks_while_a_hand_is_in_view(self):
        moved, _ = shifted(self.base, self.truth, 14, -9)
        session = self.session(OneHand())
        self.run_frames(session, [moved] * 8)
        self.assertEqual(session.follower.checks, 0)
        self.assertIs(session.calibration, self.calibration)

    def test_a_hand_in_between_restarts_the_count(self):
        moved, _ = shifted(self.base, self.truth, 14, -9)
        follower = BoardFollower(self.settings, synchronous=True)
        follower.interval = 0.0
        hands = NoHands()
        session = RunSession(self.settings, self.calibration, hands, follower, self.path)
        self.run_frames(session, [moved] * 2)
        session.hands = OneHand()
        self.run_frames(session, [moved], start=1.0)
        session.engine.tracks.clear()
        session.hands = NoHands()
        self.run_frames(session, [moved] * 2, start=2.0)
        self.assertIs(session.calibration, self.calibration)      # only 2 fresh checks so far
        self.run_frames(session, [moved], start=3.0)
        self.assertIsNot(session.calibration, self.calibration)

    def test_never_changes_during_a_move(self):
        moved, _ = shifted(self.base, self.truth, 14, -9)
        session = self.session()
        session.engine.active_owner = 1                           # a move is in progress
        self.run_frames(session, [moved] * 6)
        self.assertIs(session.calibration, self.calibration)
        self.assertEqual(session.follower.checks, 0)

    def test_no_board_in_picture_changes_nothing(self):
        session = self.session()
        frames = [make_negative_scene(seed) for seed in range(8)]
        notices = self.run_frames(session, frames)
        self.assertEqual(notices, [])
        self.assertIs(session.calibration, self.calibration)

    def test_switched_off(self):
        moved, _ = shifted(self.base, self.truth, 14, -9)
        session = RunSession(self.settings, self.calibration, NoHands(), None, self.path)
        self.run_frames(session, [moved] * 6)
        self.assertIs(session.calibration, self.calibration)

    def test_not_saved_when_saving_is_off(self):
        self.settings.calibration.auto_align_save = False
        before = self.path.read_bytes()
        moved, _ = shifted(self.base, self.truth, 14, -9)
        session = self.session()
        self.run_frames(session, [moved] * 5)
        self.assertIsNot(session.calibration, self.calibration)
        self.assertEqual(self.path.read_bytes(), before)

    def test_background_thread(self):
        moved, truth = shifted(self.base, self.truth, 14, -9)
        session = self.session(synchronous=False)
        deadline = time.monotonic() + 60
        t = 0.0
        while session.calibration is self.calibration and time.monotonic() < deadline:
            started = time.perf_counter()
            session.process(moved, t)
            self.assertLess(time.perf_counter() - started, 0.5)   # the main loop never waits for detection
            t += 0.1
            time.sleep(0.02)
        self.assertLess(float(np.abs(session.calibration.points - truth).max()), 4.0)

    def test_match_corner_order(self):
        for k in range(4):
            turned = np.rot90(self.truth, k, axes=(0, 1))
            np.testing.assert_allclose(match_corner_order(self.truth, turned), self.truth)


if __name__ == "__main__":
    unittest.main()
