"""ESP32 MJPEG stream reading.

Two pieces:

* MjpegParser  - turns the raw byte stream into complete JPEG images.
* CameraStream - a background thread that keeps only the NEWEST image.

Why the background thread matters: the old scripts read frames one after the
other. Whenever processing (MediaPipe, grid detection, drawing) was slower
than the camera, unread frames piled up in the network buffer and the picture
fell seconds behind reality. CameraStream reads continuously and throws away
everything except the latest image, so what you see is always "now".
The JPEG is only decoded when the program actually asks for a frame, so
skipped frames cost almost nothing.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from urllib.request import Request, urlopen

import cv2
import numpy as np

log = logging.getLogger(__name__)

SOI = b"\xff\xd8"  # JPEG start-of-image marker
EOI = b"\xff\xd9"  # JPEG end-of-image marker

# Header set that is recorded as known-good with this ESP32 firmware.
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


class MjpegParser:
    """Incremental JPEG extractor for a multipart MJPEG byte stream.

    Robust against markers split across chunk boundaries, garbage between
    images, truncated images and unbounded growth when the stream is broken.
    """

    def __init__(self, max_buffer_bytes: int = 4_000_000) -> None:
        self._buffer = bytearray()
        self._scan_from = 0
        self.max_buffer_bytes = max_buffer_bytes
        self.discarded_bytes = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        if chunk:
            self._buffer.extend(chunk)
        images: list[bytes] = []
        buffer = self._buffer
        while True:
            start = buffer.find(SOI)
            if start < 0:
                # Keep the last byte: it may be the first half of a split SOI marker.
                if len(buffer) > 1:
                    self.discarded_bytes += len(buffer) - 1
                    del buffer[:-1]
                self._scan_from = 0
                break
            if start > 0:
                self.discarded_bytes += start
                del buffer[:start]
                self._scan_from = 0
            end = buffer.find(EOI, max(2, self._scan_from))
            if end < 0:
                # Next search can resume near the end (minus one byte for a split marker).
                self._scan_from = max(2, len(buffer) - 1)
                if len(buffer) > self.max_buffer_bytes:
                    # No end marker in a huge buffer: the stream is corrupt. Start over.
                    self.discarded_bytes += len(buffer)
                    buffer.clear()
                    self._scan_from = 0
                break
            restart = buffer.find(SOI, 2, end)
            if restart >= 0:
                # A new image began before this one ended: the first image was
                # truncated in transit. SOI cannot occur inside JPEG data, so drop
                # the broken part and parse from the new start.
                self.discarded_bytes += restart
                del buffer[:restart]
                self._scan_from = 0
                continue
            images.append(bytes(buffer[: end + 2]))
            del buffer[: end + 2]
            self._scan_from = 0
        return images

    @property
    def pending_bytes(self) -> int:
        return len(self._buffer)


def decode_jpeg(jpeg: bytes) -> np.ndarray | None:
    if not jpeg:
        return None
    array = np.frombuffer(jpeg, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3 or frame.shape[0] < 8 or frame.shape[1] < 8:
        return None
    return frame


@dataclass
class FrameInfo:
    sequence: int
    received_at: float      # time.monotonic() when the JPEG arrived
    jpeg_bytes: int
    skipped_since_last_read: int


class CameraStream:
    """Background MJPEG reader that always hands out the newest frame.

    The ESP32 stream serves ONE client at a time. If another program (a
    browser tab, a second script) holds the stream, connecting here will time
    out. Errors are reported through ``status`` and the reader keeps retrying.
    """

    def __init__(self, url: str, timeout_s: float = 8.0, mirror_horizontal: bool = False,
                 retry_max_s: float = 5.0, chunk_size: int = 65536) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.mirror_horizontal = mirror_horizontal
        self.retry_max_s = retry_max_s
        self.chunk_size = chunk_size

        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_jpeg: bytes | None = None
        self._latest_seq = 0
        self._latest_time = 0.0
        self._consumed_seq = 0
        self._skipped = 0

        self.connected = False
        self.last_error: str | None = None
        self.connect_count = 0
        self.frames_received = 0
        self.decode_failures = 0
        self._arrivals: deque[float] = deque(maxlen=60)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "CameraStream":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="CameraStream", daemon=True)
        self._thread.start()
        return self

    def stop(self, join_timeout: float = 3.0) -> None:
        self._stop.set()
        with self._new_frame:
            self._new_frame.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- consumer API ------------------------------------------------------

    def read(self, timeout: float = 1.0) -> tuple[np.ndarray | None, FrameInfo | None]:
        """Return the newest frame not returned before, waiting up to ``timeout``.

        Returns (None, None) when no new frame arrived in time.
        Frames that could not be decoded are skipped transparently.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._new_frame:
                while self._latest_seq == self._consumed_seq and not self._stop.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None, None
                    self._new_frame.wait(remaining)
                if self._latest_seq == self._consumed_seq:
                    return None, None
                jpeg = self._latest_jpeg
                info = FrameInfo(self._latest_seq, self._latest_time, len(jpeg or b""), self._skipped)
                self._consumed_seq = self._latest_seq
                self._skipped = 0
            frame = decode_jpeg(jpeg or b"")
            if frame is not None:
                if self.mirror_horizontal:
                    frame = cv2.flip(frame, 1)
                return frame, info
            self.decode_failures += 1
            if time.monotonic() >= deadline:
                return None, None

    @property
    def fps(self) -> float:
        with self._lock:
            arrivals = list(self._arrivals)
        if len(arrivals) < 2 or arrivals[-1] <= arrivals[0]:
            return 0.0
        return (len(arrivals) - 1) / (arrivals[-1] - arrivals[0])

    def status_text(self) -> str:
        if self.connected:
            return f"connected | {self.fps:.1f} fps"
        if self.last_error:
            return f"reconnecting | {self.last_error}"
        return "connecting..."

    # -- background thread -------------------------------------------------

    def _publish(self, jpeg: bytes) -> None:
        now = time.monotonic()
        with self._new_frame:
            if self._latest_seq != self._consumed_seq:
                self._skipped += 1
            self._latest_jpeg = jpeg
            self._latest_seq += 1
            self._latest_time = now
            self.frames_received += 1
            self._arrivals.append(now)
            self._new_frame.notify_all()

    def _run(self) -> None:
        delay = 0.5
        while not self._stop.is_set():
            try:
                request = Request(self.url, headers=REQUEST_HEADERS)
                with urlopen(request, timeout=self.timeout_s) as response:
                    status = getattr(response, "status", 200)
                    if status != 200:
                        raise ConnectionError(f"HTTP status {status}")
                    self.connect_count += 1
                    reader = getattr(response, "read1", None) or response.read
                    parser = MjpegParser()
                    got_frame = False
                    while not self._stop.is_set():
                        chunk = reader(self.chunk_size)
                        if not chunk:
                            raise ConnectionError("camera closed the stream")
                        for jpeg in parser.feed(chunk):
                            self._publish(jpeg)
                            if not got_frame:
                                got_frame = True
                                self.connected = True
                                self.last_error = None
                                delay = 0.5
            except Exception as error:  # network errors of every kind end up here
                self.connected = False
                self.last_error = describe_network_error(error, self.url)
                log.warning("Camera stream: %s", self.last_error)
                if self._stop.wait(delay):
                    break
                delay = min(self.retry_max_s, delay * 2)
        self.connected = False


def describe_network_error(error: BaseException, url: str) -> str:
    """Short, actionable description of a camera connection problem."""
    text = str(error) or type(error).__name__
    lowered = text.lower()
    if "timed out" in lowered or isinstance(error, TimeoutError):
        return ("timed out - camera off, wrong IP, or another program/browser tab is using the stream "
                "(it allows one viewer). Run FIND_CAMERA.bat if the IP changed.")
    if "refused" in lowered:
        return "connection refused - the camera is reachable but its stream server is not running"
    if "unreachable" in lowered or "no route" in lowered:
        return "network unreachable - is the laptop on the same Wi-Fi as the camera?"
    if ("closed the stream" in lowered or "remote end closed" in lowered
            or type(error).__name__ in ("IncompleteRead", "RemoteDisconnected", "ConnectionResetError")):
        return "camera closed the stream (it restarts itself after a reset) - reconnecting"
    return f"{type(error).__name__}: {text}"


def grab_single_frame(url: str, timeout_s: float = 8.0, max_seconds: float = 10.0
                      ) -> tuple[np.ndarray | None, int]:
    """Connect, return the first decodable frame and its JPEG size, then disconnect."""
    request = Request(url, headers=REQUEST_HEADERS)
    deadline = time.monotonic() + max_seconds
    with urlopen(request, timeout=timeout_s) as response:
        reader = getattr(response, "read1", None) or response.read
        parser = MjpegParser()
        while time.monotonic() < deadline:
            chunk = reader(65536)
            if not chunk:
                break
            for jpeg in parser.feed(chunk):
                frame = decode_jpeg(jpeg)
                if frame is not None:
                    return frame, len(jpeg)
    return None, 0
