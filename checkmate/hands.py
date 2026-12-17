"""Hand landmarks via MediaPipe Tasks (the legacy mp.solutions API does not exist
in the installed MediaPipe, so it is never used here)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class HandObservation:
    points: list[tuple[float, float]]   # 21 landmarks in frame pixels
    handedness: str                     # "Left", "Right" or "Hand"

    @property
    def index_tip(self) -> tuple[float, float]:
        return self.points[INDEX_TIP]

    @property
    def thumb_tip(self) -> tuple[float, float]:
        return self.points[THUMB_TIP]


class HandTracker:
    def __init__(self, model_path: Path, num_hands: int = 2, min_detection: float = 0.5,
                 min_presence: float = 0.5, min_tracking: float = 0.5) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe hand model not found: {model_path}")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> list[HandObservation]:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)  # must strictly increase
        self._last_timestamp_ms = timestamp_ms
        result = self._detector.detect_for_video(image, timestamp_ms)

        hands: list[HandObservation] = []
        for index, landmarks in enumerate(result.hand_landmarks or []):
            label = "Hand"
            try:
                categories = result.handedness[index]
                if categories and categories[0].category_name:
                    label = categories[0].category_name
            except (AttributeError, IndexError, TypeError):
                pass
            points = [(float(lm.x * width), float(lm.y * height)) for lm in landmarks]
            if len(points) == 21:
                hands.append(HandObservation(points, label))
        return hands

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
