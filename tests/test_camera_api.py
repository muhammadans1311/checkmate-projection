import time
import unittest

from checkmate import camera_api
from checkmate.camera_api import (NEW_FRAMESIZE, OLD_FRAMESIZE, RESOLUTIONS, CameraControlError,
                                  networks_for_local_addresses, probe_camera, scan_for_cameras, set_resolution)
from tests.helpers import FakeEsp32, free_port


class CameraApiTests(unittest.TestCase):
    def test_status(self):
        with FakeEsp32() as cam:
            status = camera_api.get_status(cam.control_url)
            self.assertEqual(status["framesize"], NEW_FRAMESIZE["SVGA"])

    def test_status_on_non_camera(self):
        with self.assertRaises(CameraControlError):
            camera_api.get_status(f"http://127.0.0.1:{free_port()}", timeout_s=1)

    def test_set_resolution_with_new_numbering(self):
        with FakeEsp32(numbering="new") as cam:
            for name in ("XGA", "VGA", "SVGA"):
                result = set_resolution(cam.control_url, cam.stream_url, name, "auto", 3, settle_s=0.05)
                self.assertTrue(result.ok, result)
                self.assertEqual(result.numbering, "new")
                self.assertEqual(result.actual_size, RESOLUTIONS[name])

    def test_set_resolution_falls_back_to_old_numbering(self):
        # A firmware built with the OLD library: the new code for XGA (10) means UXGA there.
        with FakeEsp32(numbering="old") as cam:
            result = set_resolution(cam.control_url, cam.stream_url, "XGA", "auto", 3, settle_s=0.05)
            self.assertTrue(result.ok, result)
            self.assertEqual(result.numbering, "old")
            self.assertEqual(result.code_used, OLD_FRAMESIZE["XGA"])
            self.assertEqual(cam.size_name, "XGA")

    def test_forced_numbering(self):
        with FakeEsp32(numbering="old") as cam:
            result = set_resolution(cam.control_url, cam.stream_url, "SVGA", "old", 3, settle_s=0.05)
            self.assertTrue(result.ok)
            # With 'new' forced on an old firmware, the verification must notice the wrong size.
            result = set_resolution(cam.control_url, cam.stream_url, "SVGA", "new", 3, settle_s=0.05)
            self.assertFalse(result.ok)

    def test_unknown_resolution(self):
        with self.assertRaises(CameraControlError):
            set_resolution("http://127.0.0.1:1", "http://127.0.0.1:1/stream", "8K")

    def test_quality_validation(self):
        with self.assertRaises(CameraControlError):
            camera_api.set_quality("http://127.0.0.1:1", 2)
        with FakeEsp32() as cam:
            camera_api.set_quality(cam.control_url, 20)
            self.assertEqual(cam.quality, 20)

    def test_probe(self):
        with FakeEsp32() as cam:
            found = probe_camera("127.0.0.1", cam.control_port, cam.stream_port, timeout_s=1)
            self.assertIsNotNone(found)
            self.assertEqual(found.host, "127.0.0.1")
        self.assertIsNone(probe_camera("127.0.0.1", free_port(), free_port(), timeout_s=0.5))

    def test_scan_finds_camera_on_its_address_only(self):
        # Every 127.x.x.x address is this machine; the fake camera listens on 127.0.0.77 only.
        try:
            cam = FakeEsp32(host="127.0.0.77").start()
        except OSError:
            self.skipTest("this system cannot bind 127.0.0.77")
        try:
            started = time.monotonic()
            found = scan_for_cameras(["127.0.0.64/26"], cam.control_port, cam.stream_port, timeout_s=0.3)
            self.assertEqual([c.host for c in found], ["127.0.0.77"])
            self.assertLess(time.monotonic() - started, 30)
        finally:
            cam.stop()

    def test_scan_rejects_huge_networks(self):
        with self.assertRaises(ValueError):
            scan_for_cameras(["10.0.0.0/8"])

    def test_networks_for_addresses(self):
        self.assertEqual(networks_for_local_addresses(["192.168.0.101", "192.168.0.7", "10.1.2.3"]),
                         ["192.168.0.0/24", "10.1.2.0/24"])

    def test_tables_consistent(self):
        for name in OLD_FRAMESIZE:
            self.assertIn(name, RESOLUTIONS)
        self.assertEqual(set(NEW_FRAMESIZE), set(RESOLUTIONS))
        self.assertEqual(len(set(NEW_FRAMESIZE.values())), len(NEW_FRAMESIZE))


if __name__ == "__main__":
    unittest.main()
