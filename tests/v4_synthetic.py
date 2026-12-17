"""The synthetic scenes from checkmate_auto_calibrate_v4.py --self-test, unchanged,
except that the board generator now also returns the true 81 intersections."""

import cv2
import numpy as np

GRID_LINES = 9


def make_synthetic_board(seed, width=1024, height=768):
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 235, dtype=np.uint8)
    image[:] = (222, 222, 222)
    centre_x = width * 0.50
    centre_y = height * 0.54
    scale = float(rng.uniform(0.40, 0.72))
    half = scale * min(width, height) / 2.0
    corners = np.asarray([
        [centre_x - half * 0.90 + rng.normal(0, 10), centre_y - half * 0.78 + rng.normal(0, 8)],
        [centre_x + half * 0.90 + rng.normal(0, 10), centre_y - half * 0.72 + rng.normal(0, 8)],
        [centre_x + half * 0.96 + rng.normal(0, 10), centre_y + half * 0.82 + rng.normal(0, 8)],
        [centre_x - half * 0.96 + rng.normal(0, 10), centre_y + half * 0.86 + rng.normal(0, 8)],
    ], dtype=np.float32)
    cardboard = corners.copy()
    card_centre = np.mean(cardboard, axis=0)
    cardboard = card_centre + (cardboard - card_centre) * 1.25
    cv2.fillConvexPoly(image, cardboard.astype(np.int32), (170, 165, 150))
    cv2.polylines(image, [cardboard.astype(np.int32)], True, (140, 135, 125), 2)
    board = np.full((800, 800, 3), (170, 165, 150), dtype=np.uint8)
    contrast = float(rng.uniform(0.45, 1.30))
    line_value = int(170 - 100 * contrast)
    coordinates = [int(round(index * 799 / 8)) for index in range(GRID_LINES)]
    for coordinate in coordinates:
        cv2.line(board, (coordinate, 0), (coordinate, 799), (line_value, line_value - 3, line_value - 10), 2,
                 cv2.LINE_AA)
        cv2.line(board, (0, coordinate), (799, coordinate), (line_value, line_value - 3, line_value - 10), 2,
                 cv2.LINE_AA)
    source = np.asarray([[0.0, 0.0], [799.0, 0.0], [799.0, 799.0], [0.0, 799.0]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, corners)
    warped = cv2.warpPerspective(board, transform, (width, height))
    warped_mask = cv2.warpPerspective(np.full((800, 800), 255, dtype=np.uint8), transform, (width, height))
    image[warped_mask > 0] = warped[warped_mask > 0]
    cv2.line(image, (0, int(height * 0.40)), (width - 1, int(height * 0.41)), (185, 185, 185), 2)
    cv2.line(image, (int(width * 0.05), int(height * 0.92)), (int(width * 0.88), int(height * 0.93)),
             (185, 185, 185), 2)
    noise = rng.normal(0, float(rng.uniform(1.0, 8.0)), (height, width, 1))
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if seed % 3 == 0:
        cv2.ellipse(image, (int(width * 0.22), int(height * 0.53)), (28, 90), 8, 0, 360, (110, 95, 85), -1)
    if seed % 4 == 0:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    grid = np.asarray([[[x, y] for x in coordinates] for y in coordinates], dtype=np.float32).reshape(-1, 1, 2)
    truth = cv2.perspectiveTransform(grid, transform).reshape(GRID_LINES, GRID_LINES, 2)
    return image, truth


def make_negative_scene(kind, width=1024, height=768):
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    if kind == "plain":
        return image
    cv2.line(image, (0, int(height * 0.18)), (width - 1, int(height * 0.20)), (90, 90, 90), 4)
    cv2.line(image, (0, int(height * 0.52)), (width - 1, int(height * 0.53)), (100, 100, 100), 4)
    cv2.line(image, (int(width * 0.12), 0), (int(width * 0.13), height - 1), (95, 95, 95), 4)
    cv2.line(image, (int(width * 0.88), 0), (int(width * 0.89), height - 1), (95, 95, 95), 4)
    return image
