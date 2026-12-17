import random
import threading
import time
import unittest

import numpy as np

from checkmate.stream import CameraStream, MjpegParser, decode_jpeg, describe_network_error, grab_single_frame
from tests import quiet_native_stderr
from tests.helpers import FakeEsp32, free_port, jpeg_bytes, scaled, solid_jpeg


def multipart(jpegs, boundary=b"123456789000000000000987654321"):
    out = bytearray()
    for jpeg in jpegs:
        out += b"\r\n--" + boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
        out += str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg
    return bytes(out)


class ParserTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.images = [jpeg_bytes(rng.integers(0, 255, (24 + i, 32 + 2 * i, 3), dtype=np.uint8), 70)
                       for i in range(6)]

    def test_whole_stream_in_one_chunk(self):
        self.assertEqual(MjpegParser().feed(multipart(self.images)), self.images)

    def test_every_possible_two_way_split(self):
        data = multipart(self.images[:2])
        for cut in range(len(data) + 1):
            parser = MjpegParser()
            out = parser.feed(data[:cut]) + parser.feed(data[cut:])
            self.assertEqual(out, self.images[:2], f"failed at cut {cut}")

    def test_byte_by_byte(self):
        parser = MjpegParser()
        out = []
        for byte in multipart(self.images):
            out += parser.feed(bytes([byte]))
        self.assertEqual(out, self.images)

    def test_random_chunking_fuzz(self):
        rng = random.Random(7)
        data = multipart(self.images)
        for trial in range(scaled(300, 20000)):
            parser = MjpegParser()
            out, pos = [], 0
            while pos < len(data):
                step = rng.randint(1, 5000)
                out += parser.feed(data[pos:pos + step])
                pos += step
            self.assertEqual(out, self.images, f"trial {trial}")

    def test_garbage_and_truncated_images_skipped(self):
        good = self.images
        truncated = good[0][: len(good[0]) // 2]
        data = b"junk\xff\x00\xff" + multipart([good[1]]) + b"\xff\xd8" + truncated[2:] + multipart(good[2:4])
        out = MjpegParser().feed(data)
        # The truncated image is dropped; every complete image survives intact.
        self.assertEqual(out, [good[1], good[2], good[3]])
        for jpeg in out:
            self.assertIsNotNone(decode_jpeg(jpeg))

    def test_random_corruption_never_crashes_and_never_emits_garbage_starts(self):
        rng = random.Random(11)
        base = multipart(self.images)
        for _ in range(scaled(300, 20000)):
            data = bytearray(base)
            for _ in range(rng.randint(1, 30)):
                kind = rng.random()
                pos = rng.randrange(len(data))
                if kind < 0.4:
                    data[pos] = rng.randrange(256)
                elif kind < 0.7:
                    del data[pos:pos + rng.randint(1, 200)]
                else:
                    data[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 50)))
            parser = MjpegParser(max_buffer_bytes=50_000)
            pos = 0
            with quiet_native_stderr():
                while pos < len(data):
                    step = rng.randint(1, 3000)
                    for jpeg in parser.feed(bytes(data[pos:pos + step])):
                        self.assertTrue(jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"))
                        decode_jpeg(jpeg)  # may be None for damaged data, must not raise
                    pos += step
            self.assertLessEqual(parser.pending_bytes, 50_000 + 3000)

    def test_buffer_bounded_without_end_marker(self):
        parser = MjpegParser(max_buffer_bytes=10_000)
        parser.feed(b"\xff\xd8" + b"\x00" * 50_000)
        self.assertLessEqual(parser.pending_bytes, 10_000)
        self.assertEqual(parser.feed(multipart([self.images[0]])), [self.images[0]])

    def test_no_marker_keeps_only_one_byte(self):
        parser = MjpegParser()
        parser.feed(b"x" * 100000 + b"\xff")
        self.assertEqual(parser.pending_bytes, 1)
        self.assertEqual(parser.feed(b"\xd8" + self.images[0][2:]), [self.images[0]])

    def test_decode_rejects_bad_data(self):
        self.assertIsNone(decode_jpeg(b""))
        self.assertIsNone(decode_jpeg(b"\xff\xd8\xff\xd9"))
        self.assertIsNotNone(decode_jpeg(solid_jpeg(64, 48)))


class StreamTests(unittest.TestCase):
    def test_receives_frames_chunked_and_plain(self):
        for chunked in (True, False):
            with self.subTest(chunked=chunked), FakeEsp32(chunked=chunked) as cam:
                with CameraStream(cam.stream_url, timeout_s=3) as stream:
                    frame, info = stream.read(timeout=5)
                    self.assertIsNotNone(frame)
                    self.assertEqual(frame.shape, (600, 800, 3))
                    self.assertTrue(stream.connected)

    def test_slow_consumer_always_gets_newest_frame(self):
        with FakeEsp32(fps=60) as cam, CameraStream(cam.stream_url, timeout_s=3) as stream:
            frame, first = stream.read(timeout=5)
            self.assertIsNotNone(frame)
            time.sleep(0.6)                              # simulate slow processing
            frame, info = stream.read(timeout=2)
            self.assertIsNotNone(info)
            self.assertGreater(info.skipped_since_last_read, 5)       # old frames were dropped...
            self.assertLess(time.monotonic() - info.received_at, 0.2)  # ...and this one is fresh

    def test_read_never_returns_same_frame_twice(self):
        with FakeEsp32(fps=20) as cam, CameraStream(cam.stream_url, timeout_s=3) as stream:
            seen = []
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                frame, info = stream.read(timeout=1)
                if info:
                    seen.append(info.sequence)
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(seen, sorted(seen))

    def test_reconnects_after_camera_drops_connection(self):
        with FakeEsp32(fps=50, frames_before_drop=10) as cam:
            with CameraStream(cam.stream_url, timeout_s=3, retry_max_s=0.3) as stream:
                got = 0
                deadline = time.monotonic() + 6
                while time.monotonic() < deadline and cam.connections < 3:
                    frame, info = stream.read(timeout=1)
                    got += frame is not None
                self.assertGreaterEqual(cam.connections, 3)
                self.assertGreater(got, 10)

    def test_truncated_frames_in_stream_are_skipped(self):
        with FakeEsp32(fps=50, garbage_every=3) as cam, CameraStream(cam.stream_url, timeout_s=3) as stream, \
                quiet_native_stderr():
            good = 0
            for _ in range(15):
                frame, _ = stream.read(timeout=2)
                good += frame is not None
            self.assertGreater(good, 10)

    def test_camera_offline_reports_error_and_keeps_trying(self):
        url = f"http://127.0.0.1:{free_port()}/stream"   # nothing listening
        with CameraStream(url, timeout_s=1, retry_max_s=0.2) as stream:
            frame, info = stream.read(timeout=1.5)
            self.assertIsNone(frame)
            self.assertFalse(stream.connected)
            self.assertIsNotNone(stream.last_error)
            # Linux refuses a closed port at once; Windows retries for ~2 s, so the
            # 1 s limit reports a timeout there. Either is a correct, clear report.
            self.assertTrue("refused" in stream.last_error or "timed out" in stream.last_error,
                            stream.last_error)
            self.assertTrue(stream.running)

    def test_stop_is_prompt(self):
        with FakeEsp32(fps=30) as cam:
            stream = CameraStream(cam.stream_url, timeout_s=3).start()
            stream.read(timeout=5)
            started = time.monotonic()
            stream.stop()
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertFalse(stream.running)

    def test_stop_unblocks_waiting_reader(self):
        url = f"http://127.0.0.1:{free_port()}/stream"
        stream = CameraStream(url, timeout_s=1, retry_max_s=0.2).start()
        results = []
        reader = threading.Thread(target=lambda: results.append(stream.read(timeout=10)))
        reader.start()
        time.sleep(0.2)
        stream.stop()
        reader.join(timeout=2)
        self.assertFalse(reader.is_alive())
        self.assertEqual(results, [(None, None)])

    def test_mirror_option(self):
        with FakeEsp32() as cam:
            image = np.zeros((600, 800, 3), np.uint8)
            image[:, :400] = 255
            cam._jpeg_cache["SVGA"] = jpeg_bytes(image, 95)
            with CameraStream(cam.stream_url, timeout_s=3, mirror_horizontal=True) as stream:
                frame, _ = stream.read(timeout=5)
                self.assertLess(frame[:, :300].mean(), 30)
                self.assertGreater(frame[:, 500:].mean(), 220)

    def test_grab_single_frame(self):
        with FakeEsp32(start_size="XGA") as cam:
            frame, size = grab_single_frame(cam.stream_url, timeout_s=3)
            self.assertEqual(frame.shape[:2], (768, 1024))
            self.assertGreater(size, 0)

    def test_error_descriptions(self):
        self.assertIn("one viewer", describe_network_error(TimeoutError("timed out"), "u"))
        self.assertIn("refused", describe_network_error(ConnectionRefusedError("Connection refused"), "u"))


if __name__ == "__main__":
    unittest.main()
