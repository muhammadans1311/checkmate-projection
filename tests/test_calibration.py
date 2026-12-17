import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from checkmate import paths
from checkmate.calibration import (Calibration, CalibrationError, calibration_from_dict, cell_polygon,
                                   load_calibration, validate_grid)
from tests.helpers import make_board_scene, scaled

LEGACY_FILE = paths.PROJECT_ROOT / "tests" / "data" / "legacy_board_calibration.json"


def perspective_grid(seed=0, size=(800, 600)):
    _, truth, _ = make_board_scene(seed, width=size[0], height=size[1], occlusion=False)
    return truth.astype(np.float64)


class CalibrationModel(unittest.TestCase):
    def setUp(self):
        self.points = perspective_grid(3)
        self.calibration = Calibration(self.points, (800, 600))

    def test_square_centres_map_back(self):
        for row in range(8):
            for col in range(8):
                x, y = self.calibration.cell_center(row, col)
                self.assertEqual(self.calibration.cell_at(x, y), (row, col))

    def test_outside_points_are_none(self):
        for x, y in ((0, 0), (799, 599), (-500, 300), (5000, 5000), (400, -1e6)):
            self.assertIsNone(self.calibration.cell_at(x, y))

    def test_matches_brute_force_polygon_lookup(self):
        """Random points: the fast lookup must agree with testing all 64 squares."""
        rng = np.random.default_rng(1)
        cells = [[cell_polygon(self.points, r, c).astype(np.float32) for c in range(8)] for r in range(8)]
        lo = self.points.reshape(-1, 2).min(axis=0) - 40
        hi = self.points.reshape(-1, 2).max(axis=0) + 40
        for _ in range(scaled(3000, 200000)):
            x, y = rng.uniform(lo, hi)
            fast = self.calibration.cell_at(x, y)
            inside = [(r, c) for r in range(8) for c in range(8)
                      if cv2.pointPolygonTest(cells[r][c], (float(x), float(y)), False) >= 0]
            if inside:
                self.assertIn(fast, inside)  # on a shared edge both neighbours are acceptable
            else:
                self.assertIsNone(fast)

    def test_wobbly_hand_drawn_grid(self):
        rng = np.random.default_rng(5)
        wobbly = self.points + rng.normal(0, 1.5, self.points.shape)
        calibration = Calibration(wobbly, (800, 600))
        for row in range(8):
            for col in range(8):
                self.assertEqual(calibration.cell_at(*calibration.cell_center(row, col)), (row, col))
        self.assertGreater(calibration.fit_error, 0)

    def test_fit_error_near_zero_for_perfect_grid(self):
        self.assertLess(self.calibration.fit_error, 0.01)

    def test_rectified_view(self):
        frame = np.zeros((600, 800, 3), np.uint8)
        cv2.fillConvexPoly(frame, cell_polygon(self.points, 2, 5).astype(np.int32), (255, 255, 255))
        view = self.calibration.rectify(frame, 800)
        self.assertEqual(view.shape, (800, 800, 3))
        self.assertGreater(view[250, 550].mean(), 200)   # centre of row 2, col 5
        self.assertLess(view[50, 50].mean(), 30)

    def test_scaled_resolution(self):
        bigger = self.calibration.for_frame_size(1024, 768)
        self.assertEqual(bigger.frame_size, (1024, 768))
        for row, col in ((0, 0), (3, 4), (7, 7)):
            x, y = self.calibration.cell_center(row, col)
            self.assertEqual(bigger.cell_at(x * 1.28, y * 1.28), (row, col))
        self.assertIs(self.calibration.for_frame_size(800, 600), self.calibration)

    def test_different_aspect_ratio_refused(self):
        with self.assertRaises(CalibrationError):
            self.calibration.for_frame_size(1280, 720)


class Validation(unittest.TestCase):
    def setUp(self):
        self.points = perspective_grid(8)

    def test_rejects_bad_grids(self):
        cases = {}
        cases["shape"] = self.points[:8]
        nan = self.points.copy(); nan[3, 3, 0] = np.nan; cases["nan"] = nan
        swapped = self.points.copy(); swapped[:, [2, 3]] = swapped[:, [3, 2]]; cases["columns"] = swapped
        flipped = self.points[::-1].copy(); cases["rows"] = flipped
        crossing = self.points.copy(); crossing[4, 4] = crossing[5, 5] + 1; cases["crossing"] = crossing
        far = self.points + 5000; cases["outside"] = far
        for name, grid in cases.items():
            with self.subTest(name), self.assertRaises(CalibrationError):
                validate_grid(np.asarray(grid), (800, 600))

    def test_accepts_good_grid(self):
        validate_grid(self.points, (800, 600))


class Files(unittest.TestCase):
    def test_round_trip(self):
        calibration = Calibration(perspective_grid(2), (800, 600), mirror_horizontal=True,
                                  metrics={"quality_score": 0.4, "squares": 64})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            calibration.save(path)
            loaded = load_calibration(path)
            self.assertTrue(np.allclose(loaded.points, calibration.points, atol=0.001))
            self.assertEqual(loaded.frame_size, (800, 600))
            self.assertTrue(loaded.mirror_horizontal)
            calibration.save(path)                                 # second save keeps a backup
            self.assertTrue((Path(folder) / "calibration.previous.json").exists())
            data = json.loads(path.read_text())
            self.assertEqual(len(data["grid_intersections"]), 9)
            self.assertEqual(data["board_squares"], [8, 8])

    def test_imports_real_legacy_file(self):
        """The user's real board_calibration.json from the four-corner tool."""
        calibration = load_calibration(LEGACY_FILE)
        self.assertTrue(calibration.mirror_horizontal)
        self.assertEqual(calibration.frame_size, (800, 600))
        corners = json.loads(LEGACY_FILE.read_text())["corners_px"]
        self.assertTrue(np.allclose(calibration.points[0, 0], corners[0], atol=0.5))
        self.assertTrue(np.allclose(calibration.points[0, 8], corners[1], atol=2.0))
        self.assertTrue(np.allclose(calibration.points[8, 8], corners[2], atol=2.0))
        self.assertTrue(np.allclose(calibration.points[8, 0], corners[3], atol=2.0))
        # Same square as the legacy homography (V6 logic: floor(board_px / 100)).
        legacy = np.asarray(json.loads(LEGACY_FILE.read_text())["homography"])
        rng = np.random.default_rng(0)
        for _ in range(scaled(500, 20000)):
            x, y = rng.uniform([200, 160], [600, 480])
            bx, by = cv2.perspectiveTransform(np.float64([[[x, y]]]), legacy)[0, 0]
            expected = (int(by // 100), int(bx // 100)) if 0 <= bx < 800 and 0 <= by < 800 else None
            got = calibration.cell_at(x, y)
            if expected is None or got is None:
                continue
            if abs(bx % 100) > 1.5 and abs(by % 100) > 1.5 and abs(bx % 100) < 98.5 and abs(by % 100) < 98.5:
                self.assertEqual(got, expected)

    def test_imports_v4_auto_format(self):
        points = perspective_grid(4)
        data = {"format": "CHECKMATE_AUTO_GRID_V3", "camera_resolution": [800, 600],
                "camera_stream_url": "http://x:81/stream", "grid_intersections": points.tolist(),
                "detection_metrics": {"quality_score": 0.5, "squares": 64}}
        calibration = calibration_from_dict(data)
        self.assertFalse(calibration.mirror_horizontal)
        self.assertTrue(np.allclose(calibration.points, points))

    def test_damaged_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "c.json"
            for content in ('{"format": "CHECKMATE_CALIBRATION", "format_version": 1}', "[1, 2]", "{nope",
                            '{"format": "CHECKMATE_CALIBRATION", "format_version": 99}', '{"hello": 1}'):
                path.write_text(content)
                with self.subTest(content=content), self.assertRaises(CalibrationError):
                    load_calibration(path)
            with self.assertRaises(CalibrationError):
                load_calibration(Path(folder) / "missing.json")


if __name__ == "__main__":
    unittest.main()
