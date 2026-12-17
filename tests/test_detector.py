"""Automatic board detector.

The key safety property: the detector may fail to find a board in a frame
(calibration simply waits for a better frame), but it must NEVER return a
grid on the wrong lines. A wrong grid would make every later fingertip land
on the wrong square.
"""

import unittest

import cv2
import numpy as np

from checkmate.config import CalibrationConfig, DetectorConfig
from checkmate.grid_detector import GridStabilizer, check_line_evidence, detect_grid_scaled, line_valleys
from checkmate.projector import board_geometry, render_calibration_pattern
from checkmate.config import ProjectorConfig
from tests import v4_synthetic
from tests.helpers import make_board_scene, make_negative_scene, scaled

P = DetectorConfig()


def grid_errors(points, truth):
    pitch = float(np.mean(np.linalg.norm(np.diff(truth, axis=1), axis=2)))
    errors = np.linalg.norm(points - truth, axis=2)
    return errors.mean() / pitch, errors.max() / pitch, errors.mean()


def closest_candidate_error(image, truth):
    """Max error (in squares) of the geometric candidate closest to the truth."""
    from checkmate import grid_detector as gd
    h, v, _ = gd.extract_line_segments(image, P)
    hc, _ = gd.select_line_family_candidates(h, image.shape[0], P)
    vc, _ = gd.select_line_family_candidates(v, image.shape[1], P)
    best = float("inf")
    for a in hc:
        for b in vc:
            candidate = gd.evaluate_grid_candidate(image, a, b, h, v, P)
            if candidate is not None:
                best = min(best, grid_errors(candidate["points"], truth)[1])
    return best


def is_wrong(points, truth):
    """Wrong = on other lines (shifted/mixed), not just a slightly imprecise point."""
    mean_rel, max_rel, _ = grid_errors(points, truth)
    return mean_rel > 0.30 or max_rel > 0.60


class OriginalV4Scenes(unittest.TestCase):
    """The 14 scenes of the V4 self-test (run in the original at 960 px width)."""

    def test_v4_boards_never_wrong_and_every_refusal_explained(self):
        # The original V4 self-test only checked that 81 points came back. Checked
        # against the true grid, V4 board 4 was actually one row off (a table line is
        # drawn exactly over the board's top line). The current detector never
        # returns a wrong grid; when a scene is genuinely ambiguous it refuses, and
        # this test proves each refusal: the TRUE grid itself shows the ambiguity.
        accepted = 0
        for index in range(12):
            image, truth = v4_synthetic.make_synthetic_board(1000 + index)
            result, diagnostics = detect_grid_scaled(image, P, 960)
            if result is None:
                # Acceptable refusal: the true grid is itself ambiguous in the image, or
                # the closest grid the detector could build was not precise enough.
                scale = 960 / image.shape[1]
                small = cv2.resize(image, (960, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                truth_ok, _ = check_line_evidence(small, truth * scale, P)
                closest = closest_candidate_error(small, truth * scale)
                self.assertTrue(not truth_ok or closest > 0.25,
                                f"V4 board {index} refused although a precise, unambiguous grid exists")
                continue
            accepted += 1
            self.assertFalse(is_wrong(result["points"], truth), f"V4 board {index}: wrong grid")
            mean_rel, max_rel, _ = grid_errors(result["points"], truth)
            self.assertLess(max_rel, 0.25, f"V4 board {index}: imprecise")
        self.assertGreaterEqual(accepted, 8)

    def test_v4_negative_scenes_rejected(self):
        for kind in ("plain", "table_edges"):
            result, _ = detect_grid_scaled(v4_synthetic.make_negative_scene(kind), P, 960)
            self.assertIsNone(result, kind)


class RealisticScenes(unittest.TestCase):
    def run_scenes(self, count, seed0, **kwargs):
        found = wrong = 0
        mean_px = []
        for i in range(count):
            image, truth, params = make_board_scene(seed0 + i, **kwargs)
            result, _ = detect_grid_scaled(image, P, 960)
            if result is None:
                continue
            if is_wrong(result["points"], truth):
                wrong += 1
                print(f"\n  WRONG GRID seed {seed0 + i} {params}")
            else:
                found += 1
                mean_px.append(grid_errors(result["points"], truth)[2])
        return found, wrong, (float(np.mean(mean_px)) if mean_px else float("nan"))

    def test_random_mix_never_wrong(self):
        count = scaled(30, 400)
        found, wrong, err = self.run_scenes(count, 20000)
        self.assertEqual(wrong, 0)
        self.assertGreaterEqual(found / count, 0.70, f"found {found}/{count}")
        self.assertLess(err, 2.0)

    def test_camera_angles_found(self):
        for tilt in (1.0, 0.8, 0.6):
            count = scaled(8, 60)
            with self.subTest(tilt=tilt):
                found, wrong, err = self.run_scenes(count, 30000 + int(tilt * 1000), tilt=tilt, occlusion=False,
                                                    noise=2.5, blur=False, wobble=0.5)
                self.assertEqual(wrong, 0)
                self.assertGreaterEqual(found / count, 0.85, f"tilt {tilt}: found {found}/{count}")
                self.assertLess(err, 1.8)

    def test_hard_conditions_never_wrong(self):
        hard = [dict(brightness=0.45), dict(line_value=140), dict(occlusion=True), dict(wobble=2.0),
                dict(tilt=0.45), dict(noise=8.0, blur=True), dict(jpeg_quality=40)]
        for kwargs in hard:
            with self.subTest(**kwargs):
                found, wrong, _ = self.run_scenes(scaled(5, 40), 40000 + 97 * len(str(kwargs)), **kwargs)
                self.assertEqual(wrong, 0)

    def test_resolutions(self):
        for size in ((640, 480), (800, 600), (1024, 768), (1280, 1024)):
            with self.subTest(size=size):
                found, wrong, _ = self.run_scenes(scaled(4, 20), 50000 + size[0], width=size[0], height=size[1],
                                                  occlusion=False, wobble=0.5)
                self.assertEqual(wrong, 0)
                self.assertGreaterEqual(found, 1)

    def test_negative_scenes_rejected(self):
        accepted = []
        for seed in range(scaled(25, 400)):
            result, _ = detect_grid_scaled(make_negative_scene(seed), P, 960)
            if result is not None:
                accepted.append(seed)
        self.assertEqual(accepted, [])


class ProjectedPattern(unittest.TestCase):
    def test_projected_calibration_pattern_is_detected(self):
        config = ProjectorConfig(width=1280, height=720, board_fraction=0.8)
        pattern = render_calibration_pattern(config)
        left, top, side = board_geometry(config.width, config.height, config.board_fraction)
        rng = np.random.default_rng(3)
        found = 0
        count = scaled(6, 40)
        for i in range(count):
            # Projector image as seen by the camera: perspective, blur, uneven light, noise.
            dst = np.float32([[150, 90], [650, 80], [690, 520], [110, 530]]) + rng.normal(0, 12, (4, 2)).astype(np.float32)
            src = np.float32([[0, 0], [config.width, 0], [config.width, config.height], [0, config.height]])
            homography = cv2.getPerspectiveTransform(src, dst)
            view = cv2.warpPerspective(pattern, homography, (800, 600))
            view = cv2.GaussianBlur(view, (5, 5), 0).astype(np.float32)
            view = view * np.linspace(0.6, 1.0, 800, dtype=np.float32)[None, :, None] * 0.8 + 25
            view = np.clip(view + rng.normal(0, 4, view.shape), 0, 255).astype(np.uint8)
            lines = [[[left + c * side / 8, top + r * side / 8] for c in range(9)] for r in range(9)]
            truth = cv2.perspectiveTransform(np.float32(lines).reshape(-1, 1, 2), homography).reshape(9, 9, 2)
            result, _ = detect_grid_scaled(view, P, 960)
            if result is not None:
                self.assertFalse(is_wrong(result["points"], truth))
                found += 1
        self.assertGreaterEqual(found / count, 0.8, f"found {found}/{count}")


class LineEvidence(unittest.TestCase):
    def test_edges_are_not_lines(self):
        # Nine vertical grid positions; at the first one there is only a step edge
        # (cardboard against table), every other position has a drawn dark line.
        image = np.full((600, 800, 3), 200, np.uint8)
        xs = [120 + 70 * i for i in range(9)]
        ys = [60 + 60 * i for i in range(9)]
        image[:, :xs[0]] = 120
        for x in xs[1:]:
            cv2.line(image, (x, ys[0]), (x, ys[-1]), (40, 40, 40), 3)
        for y in ys:
            cv2.line(image, (xs[0], y), (xs[-1], y), (40, 40, 40), 3)
        points = np.float32([[[x, y] for x in xs] for y in ys])
        inside, _ = line_valleys(image, points)
        vertical = inside[9:]
        self.assertLess(vertical[0], 3.0)                    # the edge is not a line
        self.assertTrue(all(v > 60 for v in vertical[1:]))   # drawn lines clearly are
        self.assertTrue(all(v > 60 for v in inside[:9]))

    def test_true_grid_passes_and_shifted_grids_fail(self):
        image, truth, _ = make_board_scene(1, occlusion=False, wobble=0.0, noise=2.0)
        self.assertTrue(check_line_evidence(image, truth, P)[0])
        lattice = np.stack(np.meshgrid(np.arange(9), np.arange(9)), axis=2).reshape(-1, 2).astype(np.float32)
        homography, _ = cv2.findHomography(lattice, truth.reshape(-1, 2))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            moved = (lattice + np.float32([dc, dr])).reshape(-1, 1, 2)
            shifted = cv2.perspectiveTransform(moved, homography).reshape(9, 9, 2)
            self.assertFalse(check_line_evidence(image, shifted, P)[0], f"shift {dr},{dc}")


class Stabilizer(unittest.TestCase):
    def setUp(self):
        self.config = CalibrationConfig(stable_detections_required=4, max_missed_detections_before_reset=2)
        image, self.truth, _ = make_board_scene(5, occlusion=False)

    def test_locks_after_required_detections(self):
        stab = GridStabilizer(self.config)
        rng = np.random.default_rng(0)
        for i in range(4):
            self.assertFalse(stab.locked)
            stab.add_detection(self.truth + rng.normal(0, 0.5, self.truth.shape), {"quality_score": 0.3})
        self.assertTrue(stab.locked)
        self.assertLess(float(np.abs(stab.points - self.truth).max()), 1.5)

    def test_movement_restarts_count(self):
        stab = GridStabilizer(self.config)
        for _ in range(3):
            stab.add_detection(self.truth, {})
        stab.add_detection(self.truth + 30, {})
        self.assertEqual(stab.count, 1)
        self.assertFalse(stab.locked)

    def test_misses_reset(self):
        stab = GridStabilizer(self.config)
        for _ in range(4):
            stab.add_detection(self.truth, {})
        stab.add_miss()
        self.assertTrue(stab.locked)          # a single miss is tolerated
        stab.add_miss()
        self.assertFalse(stab.locked)
        self.assertIsNone(stab.points)


if __name__ == "__main__":
    unittest.main()
