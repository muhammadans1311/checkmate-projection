import json
import os
import tempfile
import unittest
from pathlib import Path

from checkmate import paths
from checkmate.config import (ConfigError, Settings, load_settings, settings_from_dict, update_settings,
                              write_json_atomic)


class ConfigTests(unittest.TestCase):
    def test_shipped_settings_file_loads(self):
        settings = load_settings(paths.CONFIG_FILE)
        self.assertEqual(settings.camera.stream_url, f"http://{settings.camera.host}:81/stream")

    def test_defaults_are_valid(self):
        Settings().validate()

    def test_partial_file_uses_defaults(self):
        settings = settings_from_dict({"camera": {"host": "10.0.0.5"}})
        self.assertEqual(settings.camera.host, "10.0.0.5")
        self.assertEqual(settings.gestures.pinch_start_ratio, 0.07)

    def test_typo_is_reported_with_suggestion(self):
        with self.assertRaises(ConfigError) as ctx:
            settings_from_dict({"camera": {"hots": "1.2.3.4"}})
        self.assertIn("camera.hots", str(ctx.exception))
        self.assertIn("host", str(ctx.exception))

    def test_unknown_section(self):
        with self.assertRaises(ConfigError):
            settings_from_dict({"camra": {}})

    def test_comment_keys_allowed(self):
        settings_from_dict({"_readme": "x", "camera": {"_note": "y"}})

    def test_wrong_types_rejected(self):
        bad = [
            {"camera": {"stream_port": "81"}},
            {"camera": {"stream_port": 81.5}},
            {"camera": {"mirror_horizontal": "false"}},
            {"camera": {"mirror_horizontal": 0}},
            {"gestures": {"smoothing_alpha": True}},
            {"camera": {"host": 5}},
            {"camera": []},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ConfigError):
                settings_from_dict(data)

    def test_int_accepted_for_float(self):
        self.assertEqual(settings_from_dict({"camera": {"timeout_s": 5}}).camera.timeout_s, 5.0)

    def test_range_checks(self):
        bad = [
            {"camera": {"stream_port": 0}},
            {"camera": {"stream_path": "stream"}},
            {"camera": {"host": "  "}},
            {"camera": {"resolution_on_connect": "4K"}},
            {"board": {"a8_corner": "top_left", "h8_corner": "bottom_right"}},  # diagonal, not adjacent
            {"board": {"a8_corner": "middle"}},
            {"gestures": {"pinch_start_ratio": 0.1, "pinch_release_ratio": 0.09}},
            {"gestures": {"mode": "fist"}},
            {"gestures": {"middle_up_ratio": 0.5, "middle_down_ratio": 0.6}},
            {"gestures": {"pointer_min_ratio": 0.0}},
            {"calibration": {"stable_detections_required": 1}},
            {"projector": {"board_fraction": 1.5}},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ConfigError):
                settings_from_dict(data)

    def test_nullable_values(self):
        settings = settings_from_dict({"camera": {"resolution_on_connect": None}, "events": {"jsonl_file": None}})
        self.assertIsNone(settings.camera.resolution_on_connect)
        self.assertIsNone(settings.events.jsonl_file)
        self.assertEqual(settings_from_dict({"camera": {"resolution_on_connect": "XGA"}})
                         .camera.resolution_on_connect, "XGA")

    def test_control_url(self):
        self.assertEqual(settings_from_dict({"camera": {"host": "a"}}).camera.control_url, "http://a")
        self.assertEqual(settings_from_dict({"camera": {"host": "a", "control_port": 8080}}).camera.control_url,
                         "http://a:8080")

    def test_invalid_json_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"camera": {"host": "1.2.3.4",}}', encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                load_settings(path)
            self.assertIn("line 1", str(ctx.exception))

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_settings(Path(tempfile.gettempdir()) / "does_not_exist_checkmate.json")

    def test_utf8_bom_accepted(self):
        # Windows Notepad may save with a byte-order mark.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"camera": {"host": "9.9.9.9"}}).encode())
            self.assertEqual(load_settings(path).camera.host, "9.9.9.9")

    def test_update_settings_keeps_other_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({"_readme": "keep", "camera": {"host": "1.1.1.1", "timeout_s": 3}}),
                            encoding="utf-8")
            update_settings({"camera": {"host": "2.2.2.2"}, "board": {"a8_corner": "top_right",
                                                                         "h8_corner": "bottom_right"}}, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["camera"], {"host": "2.2.2.2", "timeout_s": 3})
            self.assertEqual(data["_readme"], "keep")
            self.assertEqual(load_settings(path).board.a8_corner, "top_right")

    def test_update_settings_refuses_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({"camera": {"host": "1.1.1.1"}}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                update_settings({"camera": {"stream_port": 99999}}, path)
            self.assertEqual(json.loads(path.read_text())["camera"], {"host": "1.1.1.1"})

    def test_settings_env_override(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "s.json"
            path.write_text(json.dumps({"camera": {"host": "7.7.7.7"}}), encoding="utf-8")
            old = os.environ.get("CHECKMATE_SETTINGS")
            os.environ["CHECKMATE_SETTINGS"] = str(path)
            try:
                self.assertEqual(load_settings().camera.host, "7.7.7.7")
            finally:
                if old is None:
                    del os.environ["CHECKMATE_SETTINGS"]
                else:
                    os.environ["CHECKMATE_SETTINGS"] = old

    def test_atomic_write_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "x.json"
            for i in range(20):
                write_json_atomic(target, {"i": i})
            self.assertEqual(json.loads(target.read_text())["i"], 19)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["x.json"])


if __name__ == "__main__":
    unittest.main()
