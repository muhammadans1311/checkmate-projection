"""Command line entry point: python -m checkmate <command>."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback

from . import __version__
from .config import ConfigError, load_settings

log = logging.getLogger("checkmate")

COMMANDS = {
    "run": "Live hand tracking on the calibrated board (main program)",
    "calibrate": "Find the board automatically and save the calibration",
    "camera-check": "Test the camera stream: resolution, frame rate, lag",
    "find-camera": "Find the camera on the network and save its IP",
    "camera-settings": "Show or change camera resolution / JPEG quality",
    "hand-test": "Hand tracking only (no calibration needed)",
    "validate-calibration": "Re-check a saved calibration file",
    "import-calibration": "Convert an older calibration file to the current format",
    "self-test": "Check the installation and run the offline tests",
    "info": "Show versions, paths and settings",
    "get-model": "Download the MediaPipe hand model if it is missing",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m checkmate",
                                     description=f"CHECKMATE Projection {__version__}")
    parser.add_argument("--verbose", action="store_true", help="more detailed console output")
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True
    for name, text in COMMANDS.items():
        sub.add_parser(name, help=text, description=text)
    sp = sub.choices
    sp["calibrate"].add_argument("--auto-save", action="store_true",
                                 help="save automatically as soon as the board is locked")
    sp["camera-check"].add_argument("--seconds", type=float, default=10.0, help="measurement time")
    sp["camera-check"].add_argument("--no-window", action="store_true", help="do not open a preview window")
    sp["find-camera"].add_argument("--subnet", help="network to scan, e.g. 192.168.0.0/24")
    sp["find-camera"].add_argument("--no-save", action="store_true", help="only report, do not change settings")
    sp["camera-settings"].add_argument("--resolution", help="QVGA, VGA, SVGA, XGA, HD, SXGA or UXGA")
    sp["camera-settings"].add_argument("--quality", type=int, help="JPEG quality 4-63 (higher = smaller frames)")
    sp["camera-settings"].add_argument("--make-default", action="store_true",
                                       help="apply this resolution every time CHECKMATE connects")
    sp["validate-calibration"].add_argument("--file", help="calibration file (default: the configured one)")
    sp["import-calibration"].add_argument("file", help="old calibration JSON to convert")
    sp["self-test"].add_argument("--full", action="store_true", help="large randomized test runs (slow)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .apps.common import setup_logging
    setup_logging(args.verbose)
    try:
        settings = load_settings()
    except ConfigError as error:
        log.error("SETTINGS ERROR: %s", error)
        log.error("File: config/settings.json")
        return 2

    try:
        if args.command == "run":
            from .apps import run
            return run.run(settings)
        if args.command == "calibrate":
            from .apps import calibrate
            return calibrate.run(settings, auto_save=args.auto_save)
        from .apps import tools
        if args.command == "camera-check":
            return tools.camera_check(settings, args.seconds, not args.no_window)
        if args.command == "find-camera":
            return tools.find_camera(settings, args.subnet, not args.no_save)
        if args.command == "camera-settings":
            return tools.camera_settings(settings, args.resolution, args.quality, args.make_default)
        if args.command == "hand-test":
            return tools.hand_test(settings)
        if args.command == "validate-calibration":
            return tools.validate_calibration(settings, args.file)
        if args.command == "import-calibration":
            return tools.import_calibration(settings, args.file)
        if args.command == "info":
            return tools.info(settings)
        if args.command == "get-model":
            return tools.get_model(settings)
        if args.command == "self-test":
            from .apps import selftest
            return selftest.run(settings, args.full)
    except KeyboardInterrupt:
        log.info("Stopped.")
        return 0
    except Exception as error:  # last-resort: always explain, always log the details
        from .calibration import CalibrationError
        from .config import ConfigError as SettingsError
        if isinstance(error, (CalibrationError, SettingsError, FileNotFoundError)):
            log.error("ERROR: %s", error)
        else:
            log.error("UNEXPECTED ERROR: %s: %s", type(error).__name__, error)
            log.debug(traceback.format_exc())
            log.error("Full details are in data/logs/checkmate.log")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
