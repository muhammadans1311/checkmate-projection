"""Single source of configuration: config/settings.json.

Every setting has a default here. settings.json only needs the values that
differ, but the shipped file lists them all so they are easy to find.

Loading is strict: a misspelled key or a wrong type stops the program with a
message that names the exact setting, instead of being silently ignored.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import os
import tempfile
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths

CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
RESOLUTION_NAMES = ("QQVGA", "QVGA", "CIF", "HVGA", "VGA", "SVGA", "XGA", "HD", "SXGA", "UXGA")


class ConfigError(ValueError):
    """Raised when settings.json is missing, malformed or contains an invalid value."""


def _check(condition: bool, key: str, message: str) -> None:
    if not condition:
        raise ConfigError(f"Setting '{key}' {message}")


@dataclass
class CameraConfig:
    host: str = "192.168.0.104"
    stream_port: int = 81
    control_port: int = 80
    stream_path: str = "/stream"
    timeout_s: float = 8.0
    mirror_horizontal: bool = False
    resolution_on_connect: str | None = None
    framesize_numbering: str = "auto"

    def validate(self) -> None:
        _check(bool(self.host.strip()) and " " not in self.host.strip(), "camera.host",
               "must be an IP address or host name without spaces")
        for name in ("stream_port", "control_port"):
            value = getattr(self, name)
            _check(1 <= value <= 65535, f"camera.{name}", "must be between 1 and 65535")
        _check(self.stream_path.startswith("/"), "camera.stream_path", "must start with '/'")
        _check(0.5 <= self.timeout_s <= 120, "camera.timeout_s", "must be between 0.5 and 120 seconds")
        _check(self.resolution_on_connect is None or self.resolution_on_connect in RESOLUTION_NAMES,
               "camera.resolution_on_connect", f"must be null or one of {', '.join(RESOLUTION_NAMES)}")
        _check(self.framesize_numbering in ("auto", "new", "old"), "camera.framesize_numbering",
               "must be 'auto', 'new' or 'old'")

    @property
    def stream_url(self) -> str:
        return f"http://{self.host.strip()}:{self.stream_port}{self.stream_path}"

    @property
    def control_url(self) -> str:
        if self.control_port == 80:
            return f"http://{self.host.strip()}"
        return f"http://{self.host.strip()}:{self.control_port}"


@dataclass
class BoardConfig:
    a8_corner: str = "top_left"
    h8_corner: str = "top_right"

    def validate(self) -> None:
        _check(self.a8_corner in CORNERS, "board.a8_corner", f"must be one of {', '.join(CORNERS)}")
        _check(self.h8_corner in CORNERS, "board.h8_corner", f"must be one of {', '.join(CORNERS)}")
        a = CORNERS.index(self.a8_corner)
        h = CORNERS.index(self.h8_corner)
        _check((a - h) % 4 in (1, 3), "board.h8_corner",
               "must be a corner next to board.a8_corner (a8 and h8 share one board edge)")


@dataclass
class CalibrationConfig:
    file: str = "data/calibration.json"
    detect_every_n_frames: int = 2
    stable_detections_required: int = 6
    max_missed_detections_before_reset: int = 3
    stability_fraction_of_square: float = 0.15
    stability_min_movement_px: float = 5.0
    max_detection_width: int = 960
    auto_align: bool = True               # RUN: re-find the board and re-align the grid if it moved
    auto_align_interval_s: float = 1.0    # how often to look (only while no hand is in view)
    auto_align_confirmations: int = 3     # checks in a row that must agree before re-aligning
    auto_align_min_shift_px: float = 1.5  # smaller movements are ignored
    auto_align_save: bool = True          # write the re-aligned grid to the calibration file

    def validate(self) -> None:
        _check(bool(self.file.strip()), "calibration.file", "must not be empty")
        _check(0.2 <= self.auto_align_interval_s <= 60, "calibration.auto_align_interval_s", "must be 0.2-60")
        _check(2 <= self.auto_align_confirmations <= 30, "calibration.auto_align_confirmations", "must be 2-30")
        _check(0.5 <= self.auto_align_min_shift_px <= 50, "calibration.auto_align_min_shift_px", "must be 0.5-50")
        _check(1 <= self.detect_every_n_frames <= 60, "calibration.detect_every_n_frames", "must be 1-60")
        _check(2 <= self.stable_detections_required <= 60, "calibration.stable_detections_required",
               "must be 2-60")
        _check(1 <= self.max_missed_detections_before_reset <= 60,
               "calibration.max_missed_detections_before_reset", "must be 1-60")
        _check(0.01 <= self.stability_fraction_of_square <= 1.0,
               "calibration.stability_fraction_of_square", "must be 0.01-1.0")
        _check(0.5 <= self.stability_min_movement_px <= 100,
               "calibration.stability_min_movement_px", "must be 0.5-100")
        _check(320 <= self.max_detection_width <= 4096, "calibration.max_detection_width", "must be 320-4096")


@dataclass
class DetectorConfig:
    """Tuning of the automatic grid detector. Change only when a test shows a need."""

    lsd_min_segment_length_fraction: float = 0.02
    line_angle_tolerance_degrees: float = 30.0
    max_line_peaks_per_family: int = 16
    max_family_candidates: int = 12
    peak_min_distance_fraction: float = 0.010
    peak_min_distance_px: int = 6
    family_max_spacing_cv: float = 0.75
    family_max_gap_ratio: float = 6.0
    family_min_span_fraction: float = 0.25
    min_board_area_fraction: float = 0.035
    max_board_area_fraction: float = 0.88
    max_grid_regularity_mean: float = 0.32
    max_grid_regularity_p90: float = 0.62
    min_mean_line_coverage: float = 0.28
    min_worst_line_coverage: float = 0.10
    min_line_contrast: float = 1.0
    max_image_spacing_cv: float = 0.62
    max_detection_score: float = 1.35
    min_line_valley: float = 4.0
    min_line_valley_fraction: float = 0.12
    max_beyond_valley_fraction: float = 0.45
    max_line_checks: int = 8

    def validate(self) -> None:
        _check(0.001 <= self.lsd_min_segment_length_fraction <= 0.5,
               "detector.lsd_min_segment_length_fraction", "must be 0.001-0.5")
        _check(1 <= self.line_angle_tolerance_degrees <= 44,
               "detector.line_angle_tolerance_degrees", "must be 1-44")
        _check(9 <= self.max_line_peaks_per_family <= 24, "detector.max_line_peaks_per_family",
               "must be 9-24 (higher values make detection very slow)")
        _check(1 <= self.max_family_candidates <= 50, "detector.max_family_candidates", "must be 1-50")
        _check(0.001 <= self.peak_min_distance_fraction <= 0.2, "detector.peak_min_distance_fraction",
               "must be 0.001-0.2")
        _check(1 <= self.peak_min_distance_px <= 200, "detector.peak_min_distance_px", "must be 1-200")
        _check(0.01 <= self.family_max_spacing_cv <= 3, "detector.family_max_spacing_cv", "must be 0.01-3")
        _check(1 <= self.family_max_gap_ratio <= 50, "detector.family_max_gap_ratio", "must be 1-50")
        _check(0.01 <= self.family_min_span_fraction <= 1, "detector.family_min_span_fraction",
               "must be 0.01-1")
        _check(0 < self.min_board_area_fraction < self.max_board_area_fraction <= 1,
               "detector.min_board_area_fraction", "must be above 0 and below max_board_area_fraction")
        for name in ("max_grid_regularity_mean", "max_grid_regularity_p90", "min_mean_line_coverage",
                     "min_worst_line_coverage", "max_image_spacing_cv", "max_detection_score"):
            _check(0 < getattr(self, name) <= 10, f"detector.{name}", "must be above 0 and at most 10")
        _check(0 <= self.min_line_contrast <= 255, "detector.min_line_contrast", "must be 0-255")
        _check(0 <= self.min_line_valley <= 255, "detector.min_line_valley", "must be 0-255")
        _check(0 <= self.min_line_valley_fraction <= 1, "detector.min_line_valley_fraction", "must be 0-1")
        _check(0 <= self.max_beyond_valley_fraction <= 2, "detector.max_beyond_valley_fraction", "must be 0-2")
        _check(1 <= self.max_line_checks <= 200, "detector.max_line_checks", "must be 1-200")


@dataclass
class HandsConfig:
    model_file: str = "models/hand_landmarker.task"
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def validate(self) -> None:
        _check(1 <= self.num_hands <= 4, "hands.num_hands", "must be 1-4")
        for name in ("min_hand_detection_confidence", "min_hand_presence_confidence",
                     "min_tracking_confidence"):
            _check(0.0 <= getattr(self, name) <= 1.0, f"hands.{name}", "must be 0.0-1.0")


@dataclass
class GestureConfig:
    mode: str = "two_finger"            # "two_finger" (index points, middle up = hold) or "pinch"
    smoothing_alpha: float = 0.35
    square_confirm_seconds: float = 0.18
    square_confirm_frames: int = 3
    outside_confirm_seconds: float = 0.20
    hand_lost_seconds: float = 0.80
    release_confirm_seconds: float = 0.14
    release_confirm_frames: int = 3
    post_release_lock_seconds: float = 0.25
    pinch_start_ratio: float = 0.070
    pinch_release_ratio: float = 0.090
    drag_confirm_seconds: float = 0.035
    drag_confirm_frames: int = 2
    identity_match_distance_ratio: float = 0.25
    middle_up_ratio: float = 0.80       # middle/index length at or above this = middle finger up
    middle_down_ratio: float = 0.60     # at or below this = middle finger folded
    pointer_min_ratio: float = 0.45     # index length / palm length needed to count as pointing
    pickup_confirm_seconds: float = 0.25  # two_finger: middle finger must stay up this long ...
    pickup_confirm_frames: int = 3        # ... and for this many camera frames, on one square

    def validate(self) -> None:
        _check(self.mode in ("two_finger", "pinch"), "gestures.mode", 'must be "two_finger" or "pinch"')
        _check(0.1 <= self.middle_down_ratio < self.middle_up_ratio <= 2.0,
               "gestures.middle_down_ratio", "must be at least 0.1 and below gestures.middle_up_ratio (max 2.0)")
        _check(0.05 <= self.pointer_min_ratio <= 1.5, "gestures.pointer_min_ratio", "must be 0.05-1.5")
        _check(0.01 <= self.smoothing_alpha <= 1.0, "gestures.smoothing_alpha", "must be 0.01-1.0")
        for name in ("square_confirm_seconds", "outside_confirm_seconds", "release_confirm_seconds",
                     "post_release_lock_seconds", "drag_confirm_seconds", "pickup_confirm_seconds"):
            _check(0.0 <= getattr(self, name) <= 5.0, f"gestures.{name}", "must be 0-5 seconds")
        _check(0.05 <= self.hand_lost_seconds <= 10, "gestures.hand_lost_seconds", "must be 0.05-10 seconds")
        for name in ("square_confirm_frames", "release_confirm_frames", "drag_confirm_frames",
                     "pickup_confirm_frames"):
            _check(1 <= getattr(self, name) <= 60, f"gestures.{name}", "must be 1-60")
        _check(0.005 <= self.pinch_start_ratio < self.pinch_release_ratio <= 0.5,
               "gestures.pinch_start_ratio", "must be at least 0.005 and below gestures.pinch_release_ratio")
        _check(0.02 <= self.identity_match_distance_ratio <= 1.0,
               "gestures.identity_match_distance_ratio", "must be 0.02-1.0")


@dataclass
class EventsConfig:
    jsonl_file: str | None = "data/moves.jsonl"
    udp_enabled: bool = False
    udp_host: str = "127.0.0.1"
    udp_port: int = 47800

    def validate(self) -> None:
        _check(1 <= self.udp_port <= 65535, "events.udp_port", "must be between 1 and 65535")
        _check(bool(self.udp_host.strip()), "events.udp_host", "must not be empty")


@dataclass
class ProjectorConfig:
    enabled: bool = False
    window_x: int = 1920
    window_y: int = 0
    width: int = 1920
    height: int = 1080
    fullscreen: bool = True
    board_fraction: float = 0.90
    show_labels: bool = False

    def validate(self) -> None:
        _check(160 <= self.width <= 8192, "projector.width", "must be 160-8192")
        _check(120 <= self.height <= 8192, "projector.height", "must be 120-8192")
        _check(0.1 <= self.board_fraction <= 1.0, "projector.board_fraction", "must be 0.1-1.0")


@dataclass
class UIConfig:
    board_view_size: int = 800
    show_square_labels: bool = True
    show_grid_overlay: bool = True

    def validate(self) -> None:
        _check(240 <= self.board_view_size <= 2000, "ui.board_view_size", "must be 240-2000")


@dataclass
class Settings:
    camera: CameraConfig = field(default_factory=CameraConfig)
    board: BoardConfig = field(default_factory=BoardConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    hands: HandsConfig = field(default_factory=HandsConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    def validate(self) -> None:
        for section in dataclasses.fields(self):
            getattr(self, section.name).validate()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Strict dict -> dataclass conversion
# ---------------------------------------------------------------------------

def _type_name(tp: Any) -> str:
    if tp is type(None):
        return "null"
    return getattr(tp, "__name__", str(tp))


def _convert(value: Any, tp: Any, key: str) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(tp)
        if value is None and type(None) in options:
            return None
        for option in options:
            if option is type(None):
                continue
            try:
                return _convert(value, option, key)
            except ConfigError:
                pass
        allowed = " or ".join(_type_name(o) for o in options)
        raise ConfigError(f"Setting '{key}' must be {allowed}, got {json.dumps(value)}")
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"Setting '{key}' must be true or false, got {json.dumps(value)}")
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ConfigError(f"Setting '{key}' must be a whole number, got {json.dumps(value)}")
        return int(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"Setting '{key}' must be a number, got {json.dumps(value)}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"Setting '{key}' must be text in quotes, got {json.dumps(value)}")
        return value
    raise ConfigError(f"Setting '{key}' has an unsupported type")


def _build(cls: type, data: Any, prefix: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"Section '{prefix}' must be a JSON object {{ ... }}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    for key in data:
        if key.startswith("_"):
            continue  # "_comment" style keys are allowed
        if key not in known:
            suggestion = difflib.get_close_matches(key, sorted(known), n=1)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            where = f"{prefix}.{key}" if prefix else key
            raise ConfigError(f"Unknown setting '{where}'.{hint}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        key = f"{prefix}.{f.name}" if prefix else f.name
        tp = hints[f.name]
        if dataclasses.is_dataclass(tp):
            kwargs[f.name] = _build(tp, data[f.name], key)
        else:
            kwargs[f.name] = _convert(data[f.name], tp, key)
    return cls(**kwargs)


def settings_from_dict(data: dict[str, Any]) -> Settings:
    settings = _build(Settings, data, "")
    settings.validate()
    return settings


def settings_path() -> Path:
    """config/settings.json, or the file named by the CHECKMATE_SETTINGS environment variable."""
    override = os.environ.get("CHECKMATE_SETTINGS")
    return Path(override) if override else paths.CONFIG_FILE


def load_settings(path: Path | None = None) -> Settings:
    path = Path(path) if path else settings_path()
    if not path.exists():
        raise ConfigError(f"Settings file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigError(
            f"{path.name} is not valid JSON (line {error.lineno}, column {error.colno}): {error.msg}. "
            "Check for a missing comma or quote near that position."
        ) from None
    return settings_from_dict(data)


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so that a crash can never leave a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def update_settings(changes: dict[str, dict[str, Any]], path: Path | None = None) -> Settings:
    """Change values in settings.json, keep everything else, re-validate, write atomically.

    Example: update_settings({"camera": {"host": "192.168.0.110"}})
    """
    path = Path(path) if path else settings_path()
    data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    for section, values in changes.items():
        target = data.setdefault(section, {})
        if not isinstance(target, dict):
            raise ConfigError(f"Section '{section}' in {path.name} must be a JSON object")
        target.update(values)
    settings = settings_from_dict(data)  # refuse to write an invalid file
    write_json_atomic(path, data)
    return settings
