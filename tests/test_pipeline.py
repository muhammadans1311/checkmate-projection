"""End-to-end without hardware: camera frame -> automatic calibration -> saved file ->
reload -> fingertip on squares -> gesture -> published move. Plus events, projector,
command line and the real MediaPipe model."""

import io
import json
import os
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from checkmate import cli, paths
from checkmate.apps.calibrate import CalibrationSession, save_and_verify
from checkmate.apps.run import RunSession
from checkmate.board import BoardOrientation
from checkmate.calibration import CalibrationError, load_calibration
from checkmate.config import EventsConfig, ProjectorConfig, Settings, settings_from_dict
from checkmate.events import MovePublisher
from checkmate.gestures import GestureEvent
from checkmate.hands import HandObservation, HandTracker
from checkmate.projector import board_geometry, render, render_calibration_pattern, square_rect
from tests.helpers import make_board_scene


class ScriptedHands:
    """Stands in for MediaPipe: returns whatever hand the test scripted for this frame."""

    def __init__(self):
        self.next = []

    def detect(self, frame, timestamp):
        return list(self.next)


def hand_at(x, y, distance):
    # thumb distance 10 / 80 px  <->  middle finger up / folded (valid in both gesture modes)
    from tests.test_gestures import hand
    return hand(x, y, distance)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.target = Path(self.folder.name) / "calibration.json"
        self.settings = settings_from_dict({"calibration": {"file": str(self.target), "detect_every_n_frames": 1},
                                            "events": {"jsonl_file": str(Path(self.folder.name) / "moves.jsonl")}})

    def tearDown(self):
        self.folder.cleanup()

    def calibrate(self, frames):
        session = CalibrationSession(self.settings)
        for frame in frames:
            session.process(frame)
            if session.locked:
                return session, save_and_verify(session, frame, self.target)
        self.fail(f"board never locked ({session.last_reason})")

    def test_full_pipeline_move_e2_e4(self):
        self.run_pipeline("two_finger")

    def test_full_pipeline_move_e2_e4_pinch_mode(self):
        self.run_pipeline("pinch")

    def run_pipeline(self, mode):
        self.settings.gestures.mode = mode
        rng = np.random.default_rng(0)
        base, truth, _ = make_board_scene(77, occlusion=False, wobble=0.3)
        frames = [np.clip(base.astype(np.int16) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
                  for _ in range(20)]
        session, calibration = self.calibrate(frames)
        self.assertTrue((self.target.with_name("calibration_preview.png")).exists())
        self.assertLess(float(np.abs(calibration.points - truth).max()), 4.0)

        loaded = load_calibration(self.target)
        hands = ScriptedHands()
        run = RunSession(self.settings, loaded, hands)
        orientation = BoardOrientation()
        publisher = MovePublisher(self.settings.events)

        def centre(square):
            return loaded.cell_center(*orientation.cell_of(square))

        def play(seconds, position, distance, t0):
            t = t0
            events = []
            for _ in range(int(seconds * 30)):
                t += 1 / 30
                hands.next = [hand_at(*position, distance)]
                result = run.process(base, t)
                self.assertEqual(result.camera_view.shape, base.shape)
                self.assertEqual(result.board_view.shape, (800, 800, 3))
                events += result.events
            return t, events

        e2, e4 = centre("e2"), centre("e4")
        t, events = play(0.5, e2, 80, 0.0)
        t, more = play(0.2, e2, 10, t); events += more
        for i in range(1, 10):
            point = (e2[0] + (e4[0] - e2[0]) * i / 9, e2[1] + (e4[1] - e2[1]) * i / 9)
            t, more = play(1 / 30 + 1e-9, point, 10, t); events += more
        t, more = play(0.2, e4, 10, t); events += more
        t, more = play(0.4, e4, 80, t); events += more

        moves = [e for e in events if e.kind == "move"]
        self.assertEqual([m.uci for m in moves], ["e2e4"])
        message = publisher.publish(moves[0])
        self.assertEqual(message["uci"], "e2e4")
        line = json.loads(Path(self.settings.events.jsonl_file).read_text().strip())
        self.assertEqual(line["from"], "e2")
        publisher.close()

    def test_mirror_mismatch_is_refused(self):
        _, truth, _ = make_board_scene(5, occlusion=False)
        from checkmate.calibration import Calibration
        calibration = Calibration(truth, (800, 600), mirror_horizontal=True)
        with self.assertRaises(CalibrationError):
            RunSession(self.settings, calibration, ScriptedHands())

    def test_resolution_change_is_adapted(self):
        _, truth, _ = make_board_scene(6, occlusion=False)
        from checkmate.calibration import Calibration
        import cv2
        calibration = Calibration(truth, (800, 600))
        run = RunSession(self.settings, calibration, ScriptedHands())
        big = cv2.resize(make_board_scene(6, occlusion=False)[0], (1024, 768))
        with self.assertLogs("checkmate.run", "INFO") as logs:
            result = run.process(big, 1.0)
        self.assertIn("scaled to match", "".join(logs.output))
        self.assertEqual(result.camera_view.shape, (768, 1024, 3))
        self.assertEqual(run.calibration.frame_size, (1024, 768))
        x, y = calibration.cell_center(3, 3)
        self.assertEqual(run.square_at(x * 1.28, y * 1.28), BoardOrientation().square_name(3, 3))


class Events(unittest.TestCase):
    def test_jsonl_and_udp(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2)
        port = receiver.getsockname()[1]
        with tempfile.TemporaryDirectory() as folder:
            log_file = Path(folder) / "sub" / "moves.jsonl"
            publisher = MovePublisher(EventsConfig(str(log_file), True, "127.0.0.1", port))
            event = GestureEvent("move", "Hand 1", "msg", "g1", "f3")
            self.assertIsNone(publisher.publish(GestureEvent("pinch_started", "Hand 1", "x", "g1")))
            publisher.publish(event)
            publisher.publish(GestureEvent("move", "Hand 1", "msg", "b8", "c6"))
            data, _ = receiver.recvfrom(4096)
            self.assertEqual(json.loads(data)["uci"], "g1f3")
            lines = log_file.read_text().strip().splitlines()
            self.assertEqual([json.loads(x)["uci"] for x in lines], ["g1f3", "b8c6"])
            publisher.close()
        receiver.close()

    def test_unwritable_log_does_not_crash(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "file"
            blocker.write_text("x")
            publisher = MovePublisher(EventsConfig(str(blocker / "moves.jsonl")))
            with self.assertLogs("checkmate.events", "ERROR"):
                self.assertIsNotNone(publisher.publish(GestureEvent("move", "Hand 1", "m", "a2", "a4")))


class Projector(unittest.TestCase):
    def test_board_is_square_centred_and_unstretched(self):
        for width, height, fraction in ((1920, 1080, 0.9), (1280, 720, 0.5), (800, 1280, 1.0)):
            left, top, side = board_geometry(width, height, fraction)
            self.assertEqual(side % 8, 0)
            self.assertLessEqual(side, min(width, height))
            self.assertLessEqual(abs((width - side) / 2 - left), 1)
            self.assertLessEqual(abs((height - side) / 2 - top), 1)

    def test_render(self):
        config = ProjectorConfig(width=1280, height=720)
        image = render(config, {"e4": (255, 255, 0), "bad": (1, 2, 3)})
        left, top, side = board_geometry(1280, 720, config.board_fraction)
        self.assertEqual(image[5, 5].tolist(), [0, 0, 0])                   # black surround
        x, y, w, h = square_rect(left, top, side, "a1")
        self.assertEqual((x, y + h), (left, top + side))                   # a1 bottom-left
        light = image[y + h // 2, x + w // 2]
        x8, y8, _, _ = square_rect(left, top, side, "a8")
        self.assertEqual((x8, y8), (left, top))
        self.assertFalse(np.array_equal(light, image[y + h // 2, x + w // 2 + w]))  # colours alternate

    def test_calibration_pattern_is_detectable(self):
        from checkmate.config import DetectorConfig
        from checkmate.grid_detector import detect_grid_scaled
        import cv2
        config = ProjectorConfig(width=1280, height=720, board_fraction=0.85)
        pattern = cv2.resize(render_calibration_pattern(config), (800, 450))
        result, diagnostics = detect_grid_scaled(pattern, DetectorConfig(), 960)
        self.assertIsNotNone(result, diagnostics)


class MediaPipeModel(unittest.TestCase):
    def test_real_model_runs_on_blank_frames(self):
        model = paths.resolve(Settings().hands.model_file)
        with HandTracker(model) as tracker:
            frame = np.zeros((600, 800, 3), np.uint8)
            for i in range(3):
                self.assertEqual(tracker.detect(frame, 1.0), [])   # same timestamp: must still work

    def test_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            HandTracker(Path("does/not/exist.task"))


class CommandLine(unittest.TestCase):
    def run_cli(self, *args, settings=None):
        old = os.environ.get("CHECKMATE_SETTINGS")
        if settings is not None:
            os.environ["CHECKMATE_SETTINGS"] = str(settings)
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                code = cli.main(list(args))
        finally:
            if old is None:
                os.environ.pop("CHECKMATE_SETTINGS", None)
            else:
                os.environ["CHECKMATE_SETTINGS"] = old
        return code, out.getvalue()

    def test_info(self):
        code, out = self.run_cli("info")
        self.assertEqual(code, 0, out)
        self.assertIn("MediaPipe", out)

    def test_bad_settings_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "s.json"
            path.write_text('{"camera": {"hots": "x"}}')
            code, out = self.run_cli("info", settings=path)
            self.assertEqual(code, 2)
            self.assertIn("camera.hots", out)

    def test_import_and_validate_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "cal.json"
            settings = Path(folder) / "s.json"
            settings.write_text(json.dumps({"calibration": {"file": str(target)},
                                            "camera": {"mirror_horizontal": True}}))
            legacy = paths.PROJECT_ROOT / "tests" / "data" / "legacy_board_calibration.json"
            code, out = self.run_cli("import-calibration", str(legacy), settings=settings)
            self.assertEqual(code, 0, out)
            code, out = self.run_cli("validate-calibration", settings=settings)
            self.assertEqual(code, 0, out)
            self.assertIn("64/64", out)

    def test_validate_missing_file(self):
        code, out = self.run_cli("validate-calibration", "--file", "no/such/file.json")
        self.assertEqual(code, 1)

    def test_find_camera_and_settings_against_fake_camera(self):
        from unittest import mock
        from tests.helpers import FakeEsp32
        with tempfile.TemporaryDirectory() as folder, FakeEsp32() as cam, \
                mock.patch.object(paths, "SNAPSHOT_DIR", Path(folder) / "snapshots"):
            settings = Path(folder) / "s.json"
            settings.write_text(json.dumps({"camera": {"host": "127.0.0.1", "stream_port": cam.stream_port,
                                                       "control_port": cam.control_port}}))
            code, out = self.run_cli("find-camera", settings=settings)
            self.assertEqual(code, 0, out)
            self.assertIn("saved address", out)
            code, out = self.run_cli("camera-settings", "--resolution", "XGA", "--make-default", settings=settings)
            self.assertEqual(code, 0, out)
            saved = json.loads(settings.read_text())
            self.assertEqual(saved["camera"]["resolution_on_connect"], "XGA")
            self.assertEqual(saved["camera"]["framesize_numbering"], "new")
            code, out = self.run_cli("camera-check", "--seconds", "1", "--no-window", settings=settings)
            self.assertEqual(code, 0, out)
            self.assertIn("1024x768", out)
            self.assertEqual(len(list((Path(folder) / "snapshots").glob("camera_check_*.png"))), 1)

    def test_camera_check_reports_offline_camera(self):
        from tests.helpers import free_port
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "s.json"
            settings.write_text(json.dumps({"camera": {"host": "127.0.0.1", "stream_port": free_port(),
                                                       "control_port": free_port(), "timeout_s": 0.5}}))
            code, out = self.run_cli("camera-check", "--seconds", "0.5", "--no-window", settings=settings)
            self.assertEqual(code, 1)
            self.assertIn("NO FRAMES RECEIVED", out)


if __name__ == "__main__":
    unittest.main()
