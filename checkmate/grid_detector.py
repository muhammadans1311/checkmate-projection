"""Automatic full-frame 8x8 board detector.

Ported from checkmate_auto_calibrate_v4.py (including the perspective
tolerance changes made on 15 Dec 2026). The algorithm is unchanged:

1. CLAHE + mild sharpening, OpenCV Line Segment Detector on the whole frame.
2. Split segments into near-horizontal and near-vertical families.
3. Histogram the line positions and search for nine plausible lines per family.
4. Fit each line to its supporting segments and intersect: 9 x 9 = 81 points.
5. Validate: ordering, convexity, area, projective regularity, line coverage,
   dark-line contrast. Keep the best-scoring candidate.

A board has 8 x 8 = 64 squares and therefore 9 boundary lines per direction.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import CalibrationConfig, DetectorConfig

BOARD_SQUARES = 8
GRID_LINES = BOARD_SQUARES + 1
INTERSECTIONS = GRID_LINES * GRID_LINES


# ---------------------------------------------------------------------------
# Line segments
# ---------------------------------------------------------------------------

def extract_line_segments(frame: np.ndarray, p: DetectorConfig):
    height, width = frame.shape[:2]
    minimum_dimension = min(width, height)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    min_length = max(15.0, minimum_dimension * p.lsd_min_segment_length_fraction)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(sharpened)[0]

    horizontal: list = []
    vertical: list = []
    if detected is None:
        return horizontal, vertical, {"line_segments": 0, "horizontal_segments": 0, "vertical_segments": 0}

    x_reference = width / 2.0
    y_reference = height / 2.0
    tolerance = p.line_angle_tolerance_degrees
    total = 0

    for raw in detected.reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in raw)
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < min_length:
            continue
        total += 1
        angle = abs(math.degrees(math.atan2(dy, dx)))

        if angle < tolerance or angle > 180.0 - tolerance:
            if abs(dx) < 1e-6:
                continue
            slope = dy / dx
            position = y1 + slope * (x_reference - x1)
            if -0.20 * height <= position <= 1.20 * height:
                horizontal.append((float(position), float(length), (x1, y1, x2, y2)))
        elif abs(angle - 90.0) < tolerance:
            if abs(dy) < 1e-6:
                continue
            slope = dx / dy
            position = x1 + slope * (y_reference - y1)
            if -0.20 * width <= position <= 1.20 * width:
                vertical.append((float(position), float(length), (x1, y1, x2, y2)))

    return horizontal, vertical, {
        "line_segments": int(total),
        "horizontal_segments": len(horizontal),
        "vertical_segments": len(vertical),
    }


# ---------------------------------------------------------------------------
# Nine-line family search
# ---------------------------------------------------------------------------

def smooth_histogram(histogram: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    radius = max(3, int(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return np.convolve(histogram.astype(np.float32), kernel, mode="same")


def find_histogram_peaks(histogram: np.ndarray, minimum_distance: int):
    smoothed = smooth_histogram(histogram)
    if smoothed.size < 3 or float(np.max(smoothed)) <= 0:
        return [], smoothed
    threshold = max(float(np.max(smoothed)) * 0.008, 0.8)
    candidates = [
        i for i in range(1, len(smoothed) - 1)
        if smoothed[i] >= smoothed[i - 1] and smoothed[i] > smoothed[i + 1] and smoothed[i] >= threshold
    ]
    kept: list[int] = []
    for peak in sorted(candidates, key=lambda q: smoothed[q], reverse=True):
        if all(abs(peak - existing) >= minimum_distance for existing in kept):
            kept.append(peak)
    return sorted(kept), smoothed


def select_line_family_candidates(segments, dimension: int, p: DetectorConfig):
    histogram = np.zeros(dimension, dtype=np.float32)
    for position, length, _ in segments:
        index = int(round(position))
        if 0 <= index < dimension:
            histogram[index] += length

    minimum_distance = max(p.peak_min_distance_px, int(dimension * p.peak_min_distance_fraction))
    peaks, smoothed = find_histogram_peaks(histogram, minimum_distance)
    if len(peaks) < GRID_LINES:
        return [], {"peak_count": len(peaks), "candidate_count": 0}

    if len(peaks) > p.max_line_peaks_per_family:
        peaks = sorted(sorted(peaks, key=lambda q: smoothed[q], reverse=True)[: p.max_line_peaks_per_family])

    combinations = np.asarray(list(itertools.combinations(peaks, GRID_LINES)), dtype=np.float32)
    gaps = np.diff(combinations, axis=1)
    means = np.mean(gaps, axis=1)
    stds = np.std(gaps, axis=1)

    valid = means > 10.0
    spacing_cv = np.zeros_like(means)
    spacing_cv[valid] = stds[valid] / means[valid]

    minimum_gaps = np.maximum(np.min(gaps, axis=1), 1.0)
    gap_ratio = np.max(gaps, axis=1) / minimum_gaps
    spans = (combinations[:, -1] - combinations[:, 0]) / float(dimension)

    gap_changes = np.diff(gaps, axis=1)
    positive = np.sum(np.maximum(0.0, gap_changes), axis=1)
    negative = np.sum(np.maximum(0.0, -gap_changes), axis=1)
    reversals = np.minimum(positive, negative) / np.maximum(means, 1.0)

    strength = np.mean(smoothed[combinations.astype(np.int32)], axis=1) / max(float(np.max(smoothed)), 1.0)

    valid &= spacing_cv <= p.family_max_spacing_cv
    valid &= gap_ratio <= p.family_max_gap_ratio
    valid &= spans >= p.family_min_span_fraction
    if not np.any(valid):
        return [], {"peak_count": len(peaks), "candidate_count": 0}

    scores = spacing_cv + 0.18 * reversals + 0.12 * np.abs(spans - 0.58) - 0.04 * strength
    valid_indices = np.where(valid)[0]
    ranked = valid_indices[np.argsort(scores[valid_indices])][: p.max_family_candidates]

    candidates = [{
        "score": float(scores[i]),
        "peaks": tuple(int(v) for v in combinations[i].tolist()),
        "spacing_cv": float(spacing_cv[i]),
        "span_fraction": float(spans[i]),
    } for i in ranked]
    return candidates, {"peak_count": len(peaks), "candidate_count": len(candidates)}


# ---------------------------------------------------------------------------
# Line fitting and intersections
# ---------------------------------------------------------------------------

def _segment_line(segment, is_horizontal: bool):
    x1, y1, x2, y2 = segment
    if is_horizontal:
        dx = x2 - x1
        if abs(dx) < 1e-6:
            return None
        slope = (y2 - y1) / dx
        return slope, y1 - slope * x1
    dy = y2 - y1
    if abs(dy) < 1e-6:
        return None
    slope = (x2 - x1) / dy
    return slope, x1 - slope * y1


def fit_line_family(segments, selected_peaks, is_horizontal: bool, width: int, height: int):
    fitted = []
    assigned = []
    dimension = height if is_horizontal else width
    tolerance = max(8.0, dimension * 0.012)
    reference = width / 2.0 if is_horizontal else height / 2.0

    for peak in selected_peaks:
        group = [s for s in segments if abs(s[0] - peak) <= tolerance]
        if len(group) < 2:
            return None, None
        lines = [line for line in (_segment_line(s[2], is_horizontal) for s in group) if line is not None]
        if len(lines) < 2:
            return None, None
        median_slope = float(np.median([line[0] for line in lines]))
        median_intercept = float(np.median([line[1] for line in lines]))
        median_position = median_slope * reference + median_intercept

        inlier_points = []
        inlier_segments = []
        for _, _, segment in group:
            line = _segment_line(segment, is_horizontal)
            if line is None:
                continue
            position = line[0] * reference + line[1]
            if abs(position - median_position) <= tolerance * 1.6:
                x1, y1, x2, y2 = segment
                inlier_points.extend([[x1, y1], [x2, y2]])
                inlier_segments.append(segment)
        if len(inlier_points) < 4:
            return None, None

        points = np.asarray(inlier_points, dtype=np.float64)
        try:
            if is_horizontal:
                slope, intercept = np.polyfit(points[:, 0], points[:, 1], 1)
            else:
                slope, intercept = np.polyfit(points[:, 1], points[:, 0], 1)
        except (np.linalg.LinAlgError, ValueError):
            return None, None
        centre = slope * reference + intercept
        if abs(float(centre) - float(peak)) > tolerance * 2.5:
            return None, None
        fitted.append((float(slope), float(intercept), float(centre)))
        assigned.append(inlier_segments)

    order = np.argsort([line[2] for line in fitted])
    return [fitted[int(i)] for i in order], [assigned[int(i)] for i in order]


def calculate_grid_intersections(horizontal_fit, vertical_fit):
    points = []
    for h_slope, h_intercept, _ in horizontal_fit:
        row = []
        for v_slope, v_intercept, _ in vertical_fit:
            denominator = 1.0 - h_slope * v_slope
            if abs(denominator) < 0.20:
                return None
            y = (h_slope * v_intercept + h_intercept) / denominator
            x = v_slope * y + v_intercept
            row.append([float(x), float(y)])
        points.append(row)
    return np.asarray(points, dtype=np.float32)


# ---------------------------------------------------------------------------
# Validation measures
# ---------------------------------------------------------------------------

def interval_union_length(intervals, lower: float, upper: float) -> float:
    clipped = []
    for start, end in intervals:
        start = max(lower, min(upper, start))
        end = max(lower, min(upper, end))
        if end > start:
            clipped.append((start, end))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    current_start, current_end = clipped[0]
    for start, end in clipped[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return float(total + current_end - current_start)


def calculate_line_coverage(points, horizontal_segments, vertical_segments):
    horizontal = []
    vertical = []
    for row, segments in enumerate(horizontal_segments):
        lower, upper = float(points[row, 0, 0]), float(points[row, 8, 0])
        intervals = [(min(s[0], s[2]), max(s[0], s[2])) for s in segments]
        horizontal.append(interval_union_length(intervals, lower, upper) / max(upper - lower, 1.0))
    for column, segments in enumerate(vertical_segments):
        lower, upper = float(points[0, column, 1]), float(points[8, column, 1])
        intervals = [(min(s[1], s[3]), max(s[1], s[3])) for s in segments]
        vertical.append(interval_union_length(intervals, lower, upper) / max(upper - lower, 1.0))
    return float(np.mean(horizontal)), float(np.mean(vertical)), float(np.min(horizontal + vertical))


def outer_corners(points: np.ndarray) -> np.ndarray:
    return np.asarray([points[0, 0], points[0, 8], points[8, 8], points[8, 0]], dtype=np.float32)


def calculate_projective_regularity(points: np.ndarray):
    destination = np.asarray([[0, 0], [800, 0], [800, 800], [0, 800]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(outer_corners(points), destination)
    transformed = cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(GRID_LINES, GRID_LINES, 2)
    columns, rows = np.meshgrid(np.arange(GRID_LINES), np.arange(GRID_LINES))
    ideal = np.stack([columns * 100.0, rows * 100.0], axis=2)
    errors = np.linalg.norm(transformed - ideal, axis=2) / 100.0
    interior = errors[1:8, 1:8]
    return float(np.mean(interior)), float(np.percentile(interior, 90)), transform


def refine_lines(points: np.ndarray, fits: list, assigned: list, is_horizontal: bool,
                 margin_fraction: float = 0.25) -> list:
    """Refit each line using only the parts of its segments that lie on the board.

    The first fit uses every collinear fragment in the whole image, so a long
    table edge that happens to line up with a board row bends that row. Here
    each segment is clipped to the board's extent along the line, sampled
    densely, and fitted with a robust (Huber) line fit so stray fragments near
    the line (a cardboard edge, a hand outline) have little influence.
    """
    pitch = average_square_pitch(points)
    margin = margin_fraction * pitch
    refined = []
    for index, (slope, intercept, centre) in enumerate(fits):
        if is_horizontal:
            low = float(min(points[index, 0, 0], points[index, 8, 0])) - margin
            high = float(max(points[index, 0, 0], points[index, 8, 0])) + margin
        else:
            low = float(min(points[0, index, 1], points[8, index, 1])) - margin
            high = float(max(points[0, index, 1], points[8, index, 1])) + margin
        samples = []
        for x1, y1, x2, y2 in assigned[index]:
            # a = coordinate along the line (x for horizontal lines, y for vertical lines)
            a1, b1, a2, b2 = (x1, y1, x2, y2) if is_horizontal else (y1, x1, y2, x2)
            if a2 < a1:
                a1, b1, a2, b2 = a2, b2, a1, b1
            lo, hi = max(a1, low), min(a2, high)
            if hi - lo < 3.0 or a2 - a1 < 1e-6:
                continue
            for a in np.arange(lo, hi + 1e-9, 4.0):
                samples.append((a, b1 + (a - a1) / (a2 - a1) * (b2 - b1)))
        if len(samples) >= 4:
            data = np.asarray(samples, dtype=np.float32).reshape(-1, 1, 2)
            vx, vy, x0, y0 = cv2.fitLine(data, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            if abs(vx) > 1e-6:
                new_slope = float(vy / vx)
                new_intercept = float(y0 - new_slope * x0)
                if abs(new_slope - slope) < 0.5:
                    refined.append((new_slope, new_intercept, centre))
                    continue
        refined.append((slope, intercept, centre))
    return refined


def _line_through(points: np.ndarray, index: int, horizontal: bool):
    """(slope, intercept) of grid line ``index`` from its 9 points: y=m*x+b or x=m*y+b."""
    pts = points[index, :, :] if horizontal else points[:, index, :]
    a, b = (pts[:, 0], pts[:, 1]) if horizontal else (pts[:, 1], pts[:, 0])
    slope, intercept = np.polyfit(a.astype(np.float64), b.astype(np.float64), 1)
    return float(slope), float(intercept)


def snap_lines_to_image(frame: np.ndarray, points: np.ndarray, iterations: int = 2):
    """Move every grid line onto the dark ridge actually visible in the image.

    The first fit comes from line-segment fragments. Where a drawn line is wavy
    or faint, those fragments can cover only part of it and the fitted line
    ends up tilted. Here each line is re-measured directly: at many places along
    it, the darkest point across the line (within a third of a square) is found
    and a robust line is fitted through those points. Places near a crossing
    line, and places without a clear dark valley (a hand, glare), are skipped.
    Returns new 9x9 points, or None if the result is not a sensible grid.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    height, width = gray.shape
    current = points.astype(np.float64)
    for _ in range(iterations):
        fits = {True: [], False: []}
        for horizontal in (True, False):
            for index in range(GRID_LINES):
                slope, intercept = _line_through(current, index, horizontal)
                pts = current[index, :, :] if horizontal else current[:, index, :]
                along = pts[:, 0] if horizontal else pts[:, 1]          # crossing positions along the line
                neighbour = current[index + 1 if index < 8 else index - 1, :, :] if horizontal \
                    else current[:, index + 1 if index < 8 else index - 1, :]
                gap = np.abs((neighbour[:, 1] - pts[:, 1]) if horizontal else (neighbour[:, 0] - pts[:, 0]))
                samples_a = []
                samples_b = []
                for k in range(8):                                     # each square along the line
                    span = along[k + 1] - along[k]
                    reach = 0.33 * float((gap[k] + gap[k + 1]) / 2)
                    if span < 6 or reach < 2:
                        continue
                    for f in np.linspace(0.25, 0.75, 4):               # stay clear of crossing lines
                        a = along[k] + f * span
                        centre = slope * a + intercept
                        offsets = np.linspace(-reach, reach, max(7, int(reach * 2) | 1))
                        if horizontal:
                            xs = np.full_like(offsets, a); ys = centre + offsets
                        else:
                            ys = np.full_like(offsets, a); xs = centre + offsets
                        if xs.min() < 1 or ys.min() < 1 or xs.max() > width - 2 or ys.max() > height - 2:
                            continue
                        profile = cv2.remap(gray, xs.astype(np.float32).reshape(1, -1),
                                            ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
                        darkest = int(np.argmin(profile))
                        ends = min(float(profile[:2].mean()), float(profile[-2:].mean()))
                        if 0 < darkest < len(profile) - 1 and ends - float(profile[darkest]) > 6.0:
                            samples_a.append(a)
                            samples_b.append(centre + offsets[darkest])
                if len(samples_a) < 8:
                    fits[horizontal].append((slope, intercept, 0.0))
                    continue
                data = np.stack([samples_a, samples_b], axis=1).astype(np.float32).reshape(-1, 1, 2)
                va, vb, a0, b0 = cv2.fitLine(data, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                if abs(va) < 1e-6:
                    fits[horizontal].append((slope, intercept, 0.0))
                    continue
                new_slope = float(vb / va)
                fits[horizontal].append((new_slope, float(b0 - new_slope * a0), 0.0))
        snapped = calculate_grid_intersections(fits[True], fits[False])
        if not _plausible_points(snapped, width, height):
            return None
        current = snapped.astype(np.float64)
    return current.astype(np.float32)


def _rectify_with_margin(frame: np.ndarray, points: np.ndarray, cell: int, margin_cells: float):
    margin = int(round(margin_cells * cell))
    side = BOARD_SQUARES * cell
    destination = np.asarray([[margin, margin], [margin + side, margin], [margin + side, margin + side],
                              [margin, margin + side]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(outer_corners(points), destination)
    size = side + 2 * margin
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    warped = cv2.warpPerspective(gray, transform, (size, size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpPerspective(np.full(gray.shape, 255, np.uint8), transform, (size, size),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped.astype(np.float32), valid > 0, margin


def line_valleys(frame: np.ndarray, points: np.ndarray, cell: int = 48):
    """How strongly each grid line is a thin DARK line (darker than both sides).

    Returns (inside, outside): ``inside`` has 18 values (9 horizontal then 9
    vertical lines), ``outside`` has 4 values for where a 10th line would be
    one square beyond each board edge (top, bottom, left, right; NaN when that
    area is outside the camera image).

    A cardboard edge or a table edge is a step (light on one side, darker on
    the other), not a valley, so it scores near zero or below. A real board
    line scores clearly positive. Each value is the median along the line, so
    a hand covering part of a line does not change it much.
    """
    warped, valid, margin = _rectify_with_margin(frame, points, cell, 1.5)
    box = 5
    mean = cv2.blur(warped, (box, box))                       # 5x5 patch mean at every pixel
    usable = cv2.erode(valid.astype(np.uint8), np.ones((box, box), np.uint8)) > 0
    size = warped.shape[0]
    side_offset = int(round(0.32 * cell))
    samples = np.linspace(margin + 0.2 * cell, margin + BOARD_SQUARES * cell - 0.2 * cell, 24).astype(int)
    shifts = np.arange(-max(1, int(round(0.08 * cell))), max(1, int(round(0.08 * cell))) + 1)

    def valley(index: int, horizontal: bool) -> float:
        across = margin + index * cell + shifts[:, None]          # (S, 1) position across the line
        along = np.broadcast_to(samples[None, :], (len(shifts), len(samples)))
        rows = [across - side_offset, across, across + side_offset]
        inside = np.ones(along.shape, dtype=bool)
        values = []
        for r in rows:
            r = np.broadcast_to(r, along.shape)
            ok = (r >= 0) & (r < size)
            rc = np.clip(r, 0, size - 1)
            y, x = (rc, along) if horizontal else (along, rc)
            ok &= usable[y, x]
            inside &= ok
            values.append(mean[y, x])
        side_a, centre, side_b = values
        v = np.where(inside, np.minimum(side_a, side_b) - centre, -np.inf)
        best = v.max(axis=0)                                      # best shift per sample (wobbly lines)
        good = np.isfinite(best)
        if good.sum() < len(samples) // 2:
            return float("nan")
        return float(np.median(best[good]))

    inside = [valley(i, True) for i in range(GRID_LINES)] + [valley(i, False) for i in range(GRID_LINES)]
    outside = [valley(-1, True), valley(GRID_LINES, True), valley(-1, False), valley(GRID_LINES, False)]
    return inside, outside


def calculate_line_contrast(frame: np.ndarray, points: np.ndarray) -> float:
    size = 640
    destination = np.asarray([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(outer_corners(points), destination)
    warped = cv2.warpPerspective(frame, transform, (size, size), flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    cell = (size - 1.0) / BOARD_SQUARES
    line_darkness = []
    square_darkness = []
    for index in range(1, BOARD_SQUARES):
        c = int(round(index * cell))
        line_darkness.append(255.0 - float(np.mean(gray[24:size - 24, max(0, c - 2):min(size, c + 3)])))
        line_darkness.append(255.0 - float(np.mean(gray[max(0, c - 2):min(size, c + 3), 24:size - 24])))
    for row in range(BOARD_SQUARES):
        for column in range(BOARD_SQUARES):
            x = int(round((column + 0.5) * cell))
            y = int(round((row + 0.5) * cell))
            patch = gray[max(0, y - 3):min(size, y + 4), max(0, x - 3):min(size, x + 4)]
            square_darkness.append(255.0 - float(np.mean(patch)))
    return float(np.mean(line_darkness) - np.mean(square_darkness))


# ---------------------------------------------------------------------------
# Candidate evaluation and detection
# ---------------------------------------------------------------------------

def _plausible_points(points, width: int, height: int) -> bool:
    if points is None:
        return False
    if (np.any(points[:, :, 0] < 0) or np.any(points[:, :, 0] >= width)
            or np.any(points[:, :, 1] < 0) or np.any(points[:, :, 1] >= height)):
        return False
    # Columns run left-to-right and rows top-to-bottom in the camera image.
    return not (np.any(np.diff(points[:, :, 0], axis=1) < 6.0) or np.any(np.diff(points[:, :, 1], axis=0) < 6.0))


def evaluate_grid_candidate(frame, horizontal_candidate, vertical_candidate,
                            horizontal_segments, vertical_segments, p: DetectorConfig):
    height, width = frame.shape[:2]
    h_fit, h_assigned = fit_line_family(horizontal_segments, horizontal_candidate["peaks"], True, width, height)
    v_fit, v_assigned = fit_line_family(vertical_segments, vertical_candidate["peaks"], False, width, height)
    if h_fit is None or v_fit is None:
        return None

    points = calculate_grid_intersections(h_fit, v_fit)
    if not _plausible_points(points, width, height):
        return None

    # Refit every line on its on-board part only, then intersect again (twice:
    # the board extent itself improves after the first pass).
    for _ in range(2):
        h_fit = refine_lines(points, h_fit, h_assigned, True)
        v_fit = refine_lines(points, v_fit, v_assigned, False)
        refined = calculate_grid_intersections(h_fit, v_fit)
        if not _plausible_points(refined, width, height):
            break
        points = refined

    corners = outer_corners(points)
    if not cv2.isContourConvex(corners.astype(np.int32)):
        return None
    board_area = abs(float(cv2.contourArea(corners)))
    if board_area < width * height * p.min_board_area_fraction:
        return None
    if board_area > width * height * p.max_board_area_fraction:
        return None

    h_sizes = np.linalg.norm(np.diff(points, axis=1), axis=2)
    v_sizes = np.linalg.norm(np.diff(points, axis=0), axis=2)
    h_mean = float(np.mean(h_sizes))
    v_mean = float(np.mean(v_sizes))
    if h_mean <= 0 or v_mean <= 0:
        return None
    h_cv = float(np.std(h_sizes) / h_mean)
    v_cv = float(np.std(v_sizes) / v_mean)
    if h_cv > p.max_image_spacing_cv or v_cv > p.max_image_spacing_cv:
        return None

    regularity_mean, regularity_p90, _ = calculate_projective_regularity(points)
    if regularity_mean > p.max_grid_regularity_mean or regularity_p90 > p.max_grid_regularity_p90:
        return None

    h_coverage, v_coverage, worst_coverage = calculate_line_coverage(points, h_assigned, v_assigned)
    if (h_coverage < p.min_mean_line_coverage or v_coverage < p.min_mean_line_coverage
            or worst_coverage < p.min_worst_line_coverage):
        return None

    contrast = calculate_line_contrast(frame, points)
    if contrast < p.min_line_contrast:
        return None

    score = (horizontal_candidate["score"] + vertical_candidate["score"]
             + regularity_mean * 1.5
             + ((1.0 - h_coverage) + (1.0 - v_coverage)) * 0.40
             + max(0.0, 10.0 - contrast) * 0.025
             + (h_cv + v_cv) * 0.25)
    if score > p.max_detection_score:
        return None

    return {
        "points": points,
        "metrics": {
            "quality_score": float(score),
            "horizontal_spacing_cv": h_cv,
            "vertical_spacing_cv": v_cv,
            "projective_grid_error_mean": float(regularity_mean),
            "projective_grid_error_p90": float(regularity_p90),
            "horizontal_line_coverage": float(h_coverage),
            "vertical_line_coverage": float(v_coverage),
            "worst_line_coverage": float(worst_coverage),
            "line_contrast": float(contrast),
            "board_area_percent": float(100.0 * board_area / (width * height)),
            "average_square_width_px": h_mean,
            "average_square_height_px": v_mean,
        },
    }


def detect_grid(frame: np.ndarray, p: DetectorConfig):
    """Find the best 8x8 grid in ``frame``. Returns (result or None, diagnostics)."""
    height, width = frame.shape[:2]
    horizontal, vertical, diagnostics = extract_line_segments(frame, p)
    if len(horizontal) < GRID_LINES or len(vertical) < GRID_LINES:
        return None, {**diagnostics, "reason": "Not enough line evidence in both directions"}

    h_candidates, h_info = select_line_family_candidates(horizontal, height, p)
    v_candidates, v_info = select_line_family_candidates(vertical, width, p)
    if not h_candidates or not v_candidates:
        return None, {**diagnostics, "horizontal_peaks": h_info["peak_count"],
                      "vertical_peaks": v_info["peak_count"],
                      "reason": "Could not find nine plausible lines in both directions"}

    candidates = []
    for hc in h_candidates:
        for vc in v_candidates:
            candidate = evaluate_grid_candidate(frame, hc, vc, horizontal, vertical, p)
            if candidate is not None:
                candidates.append(candidate)
    if not candidates:
        return None, {**diagnostics, "horizontal_candidates": len(h_candidates),
                      "vertical_candidates": len(v_candidates),
                      "reason": "Line groups failed board geometry or image-evidence checks"}

    # Best score first; the first candidate whose 18 lines are all real dark lines,
    # and which does not continue one square further, wins.
    candidates.sort(key=lambda c: c["metrics"]["quality_score"])
    seen: list[np.ndarray] = []
    checked = 0
    first_reason = None
    for candidate in candidates:
        if any(float(np.max(np.abs(candidate["points"] - other))) < 1.0 for other in seen):
            continue  # same grid as one already rejected
        seen.append(candidate["points"])
        checked += 1
        if checked > p.max_line_checks:
            break
        snapped = snap_lines_to_image(frame, candidate["points"])
        if snapped is None:
            continue
        candidate["points"] = snapped
        ok, line_metrics = check_line_evidence(frame, candidate["points"], p)
        candidate["metrics"].update({k: v for k, v in line_metrics.items() if k != "reject_reason"})
        if ok:
            return candidate, diagnostics
        if first_reason is None:
            first_reason = line_metrics.get("reject_reason")
    return None, {**diagnostics, "reason": f"Board not accepted: {first_reason or 'line check failed'}"}


def check_line_evidence(frame: np.ndarray, points: np.ndarray, p: DetectorConfig):
    inside, outside = line_valleys(frame, points)
    inside_arr = np.asarray(inside, dtype=np.float64)
    if np.any(~np.isfinite(inside_arr)):
        return False, {"line_valley_min": float("nan"),
                       "reject_reason": "part of the board is outside the camera image"}
    typical = float(np.median(inside_arr))
    weakest = float(np.min(inside_arr))
    beyond = [v for v in outside if np.isfinite(v)]
    metrics = {"line_valley_median": typical, "line_valley_min": weakest,
               "line_valley_beyond_max": max(beyond) if beyond else float("nan")}
    if typical < p.min_line_valley:
        metrics["reject_reason"] = "grid lines too faint - more light or darker lines needed"
        return False, metrics
    if weakest < max(p.min_line_valley * 0.5, p.min_line_valley_fraction * typical):
        index = int(np.argmin(inside_arr))
        which = f"horizontal line {index + 1}" if index < GRID_LINES else f"vertical line {index - 8}"
        metrics["reject_reason"] = (f"{which} is not a drawn line (an edge, hidden by a hand, or missing) "
                                    "- keep the whole board visible")
        return False, metrics       # one of the 18 lines is an edge, not a drawn line
    # A line one square beyond the board on ONE side means the true board may be
    # shifted by a square (its real edge line was dropped). A frame drawn around
    # the board shows such a line on BOTH opposite sides, which is fine.
    limit = p.max_beyond_valley_fraction * typical
    for names, (near, far) in ((("top", "bottom"), (outside[0], outside[1])),
                               (("left", "right"), (outside[2], outside[3]))):
        strong = [v for v in (near, far) if np.isfinite(v) and v > limit]
        if not strong:
            continue
        pair_known = np.isfinite(near) and np.isfinite(far)
        symmetric = pair_known and min(near, far) >= 0.5 * max(near, far)
        if not symmetric:
            side = names[0] if (np.isfinite(near) and near > limit) else names[1]
            metrics["reject_reason"] = (f"a dark line one square beyond the {side} edge makes the board "
                                        "ambiguous - move it away or cover it")
            return False, metrics   # the grid continues on one side: shifted/partial board
    return True, metrics


def detect_grid_scaled(frame: np.ndarray, p: DetectorConfig, max_width: int = 960):
    """Run detection on a copy no wider than ``max_width``; points come back in frame pixels."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / float(width))
    work = frame
    if scale < 1.0:
        work = cv2.resize(frame, (int(round(width * scale)), int(round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    result, diagnostics = detect_grid(work, p)
    if result is not None and scale < 1.0:
        result["points"] = result["points"] / scale
        result["metrics"]["average_square_width_px"] /= scale
        result["metrics"]["average_square_height_px"] /= scale
    return result, diagnostics


# ---------------------------------------------------------------------------
# Temporal stability
# ---------------------------------------------------------------------------

def average_square_pitch(points: np.ndarray) -> float:
    h = np.linalg.norm(np.diff(points, axis=1), axis=2)
    v = np.linalg.norm(np.diff(points, axis=0), axis=2)
    return float((np.mean(h) + np.mean(v)) / 2.0)


@dataclass
class GridStabilizer:
    """Locks the grid only after N consecutive detections agree with each other."""

    settings: CalibrationConfig
    history: list = field(default_factory=list)
    missed: int = 0
    points: np.ndarray | None = None
    metrics: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.history)

    @property
    def locked(self) -> bool:
        return self.points is not None and self.count >= self.settings.stable_detections_required

    def reset(self) -> None:
        self.history.clear()
        self.missed = 0
        self.points = None
        self.metrics = {}

    def add_detection(self, points: np.ndarray, metrics: dict) -> None:
        points = np.asarray(points, dtype=np.float32)
        if self.history:
            reference = np.median(np.stack(self.history), axis=0)
            movement = float(np.median(np.linalg.norm(points - reference, axis=2)))
            limit = max(self.settings.stability_min_movement_px,
                        average_square_pitch(reference) * self.settings.stability_fraction_of_square)
            if movement > limit:
                self.history.clear()
        self.history.append(points)
        keep = max(self.settings.stable_detections_required, 2)
        if len(self.history) > keep:
            del self.history[:-keep]
        self.points = np.median(np.stack(self.history), axis=0).astype(np.float32)
        self.metrics = dict(metrics)
        self.missed = 0

    def add_miss(self) -> None:
        self.missed += 1
        if self.missed >= self.settings.max_missed_detections_before_reset:
            self.reset()
