"""Shared test helpers: synthetic boards, a fake ESP32 camera, test-size control.

CHECKMATE_TEST_SCALE=quick (default, used by SELF_TEST.bat) or full (large
randomized runs used during development).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from checkmate.camera_api import NEW_FRAMESIZE, OLD_FRAMESIZE, RESOLUTIONS


def full_scale() -> bool:
    return os.environ.get("CHECKMATE_TEST_SCALE", "quick") == "full"


def scaled(quick: int, full: int) -> int:
    return full if full_scale() else quick


# ---------------------------------------------------------------------------
# Synthetic boards
# ---------------------------------------------------------------------------

def board_corners(rng: np.random.Generator, width: int, height: int, size: float, tilt: float,
                  rotation_deg: float = 0.0, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Outer corners (TL, TR, BR, BL) of a board seen by a tilted camera.

    ``tilt`` 1.0 = straight down; 0.35 = far edge only 35% as wide as the near edge.
    """
    half = size * min(width, height) / 2.0
    cx = width / 2.0 + shift[0] * width
    cy = height / 2.0 + shift[1] * height
    top = half * tilt
    depth = half * (0.55 + 0.45 * tilt)
    corners = np.array([[-top, -depth], [top, -depth], [half, depth], [-half, depth]], dtype=np.float64)
    angle = np.radians(rotation_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = corners @ rotation.T
    corners += rng.normal(0, 0.006 * min(width, height), corners.shape)
    return (corners + [cx, cy]).astype(np.float32)


def make_board_scene(seed: int, width: int = 800, height: int = 600, size: float | None = None,
                     tilt: float | None = None, rotation_deg: float | None = None, noise: float | None = None,
                     blur: bool | None = None, line_value: int | None = None, brightness: float | None = None,
                     wobble: float | None = None, occlusion: bool | None = None, jpeg_quality: int | None = None,
                     distractors: bool = True):
    """Return (BGR image, true 9x9x2 intersections, parameters used)."""
    rng = np.random.default_rng(seed)
    size = float(rng.uniform(0.45, 0.80)) if size is None else size
    tilt = float(rng.uniform(0.45, 1.0)) if tilt is None else tilt
    rotation_deg = float(rng.uniform(-10, 10)) if rotation_deg is None else rotation_deg
    noise = float(rng.uniform(1.0, 7.0)) if noise is None else noise
    blur = bool(rng.random() < 0.3) if blur is None else blur
    line_value = int(rng.uniform(25, 110)) if line_value is None else line_value
    brightness = float(rng.uniform(0.55, 1.1)) if brightness is None else brightness
    wobble = float(rng.uniform(0.0, 1.5)) if wobble is None else wobble
    occlusion = bool(rng.random() < 0.25) if occlusion is None else occlusion
    jpeg_quality = int(rng.integers(55, 95)) if jpeg_quality is None else jpeg_quality
    shift = (float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.04, 0.06)))

    corners = board_corners(rng, width, height, size, tilt, rotation_deg, shift)

    table = np.zeros((height, width, 3), dtype=np.uint8)
    table[:] = (int(rng.uniform(150, 200)), int(rng.uniform(165, 210)), int(rng.uniform(185, 225)))
    if distractors:
        for _ in range(int(rng.integers(1, 4))):
            y = int(rng.uniform(0.05, 0.95) * height)
            cv2.line(table, (0, y), (width - 1, y + int(rng.uniform(-8, 8))), (120, 130, 140), 2)

    # The cardboard: an 800 px board (100 px squares) with a plain margin around it.
    margin = int(rng.uniform(0.3, 1.0) * 100)
    texture_size = 800 + 2 * margin
    board = np.full((texture_size, texture_size, 3), (178, 180, 176), dtype=np.uint8)
    lines = [margin + i * 100 for i in range(9)]
    color = (line_value, line_value, line_value)
    for c in lines:
        for horizontal in (True, False):
            t = np.linspace(margin - 2, margin + 802, 48)
            offset = wobble * 4 * np.sin(t / 800 * np.pi * rng.uniform(1, 3) + rng.uniform(0, 6))
            pts = np.stack([t, c + offset], axis=1) if horizontal else np.stack([c + offset, t], axis=1)
            cv2.polylines(board, [np.round(pts).astype(np.int32)], False, color, 3, cv2.LINE_AA)

    board_square = np.array([[lines[0], lines[0]], [lines[8], lines[0]], [lines[8], lines[8]],
                             [lines[0], lines[8]]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(board_square, corners)
    warped = cv2.warpPerspective(board, homography, (width, height), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((texture_size, texture_size), 255, np.uint8), homography, (width, height))
    image = table.copy()
    image[mask > 0] = warped[mask > 0]

    grid = np.array([[[x, y] for x in lines] for y in lines], dtype=np.float32).reshape(-1, 1, 2)
    truth = cv2.perspectiveTransform(grid, homography).reshape(9, 9, 2)

    if occlusion:  # a hand-sized blob near one edge of the board
        edge = corners[int(rng.integers(0, 4))]
        centre = (edge * 0.75 + corners.mean(axis=0) * 0.25).astype(int)
        cv2.ellipse(image, tuple(int(v) for v in centre), (int(width * 0.04), int(height * 0.10)),
                    float(rng.uniform(0, 180)), 0, 360, (95, 120, 160), -1)

    shade = np.linspace(brightness * 0.85, brightness * 1.05, width, dtype=np.float32)[None, :, None]
    image = image.astype(np.float32) * shade
    image += rng.normal(0, noise, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if blur:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    params = dict(size=size, tilt=tilt, rotation_deg=rotation_deg, noise=noise, blur=blur, line_value=line_value,
                  brightness=brightness, wobble=wobble, occlusion=occlusion, jpeg_quality=jpeg_quality)
    return image, truth, params


def make_negative_scene(seed: int, width: int = 800, height: int = 600) -> np.ndarray:
    """Scenes that must NOT be accepted as an 8x8 board."""
    rng = np.random.default_rng(seed)
    kind = seed % 5
    image = np.full((height, width, 3), int(rng.uniform(150, 230)), dtype=np.uint8)
    if kind == 0:
        pass  # plain table
    elif kind == 1:  # table edges and seams
        for _ in range(int(rng.integers(2, 7))):
            if rng.random() < 0.5:
                y = int(rng.uniform(0, height))
                cv2.line(image, (0, y), (width - 1, y + int(rng.uniform(-20, 20))), (90, 90, 90), 4)
            else:
                x = int(rng.uniform(0, width))
                cv2.line(image, (x, 0), (x + int(rng.uniform(-20, 20)), height - 1), (95, 95, 95), 4)
    elif kind == 2:  # random clutter of short lines
        for _ in range(int(rng.integers(30, 120))):
            p1 = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
            p2 = (p1[0] + int(rng.uniform(-90, 90)), p1[1] + int(rng.uniform(-90, 90)))
            cv2.line(image, p1, p2, (int(rng.uniform(30, 120)),) * 3, 2)
    elif kind == 3:  # a keyboard-like block of small rectangles (seen in the user's frames)
        x0, y0 = int(width * 0.2), int(height * 0.55)
        for r in range(4):
            for c in range(14):
                tl = (x0 + c * 34, y0 + r * 30)
                cv2.rectangle(image, tl, (tl[0] + 28, tl[1] + 24), (40, 40, 40), -1)
    else:  # only 5 lines each way: too few for a board
        for i in range(5):
            c = int(150 + i * 90)
            cv2.line(image, (c, 100), (c, 500), (60, 60, 60), 3)
            cv2.line(image, (150, 100 + i * 100), (510, 100 + i * 100), (60, 60, 60), 3)
    noise = rng.normal(0, 3.0, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_bytes(image: np.ndarray, quality: int = 80) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return encoded.tobytes()


def solid_jpeg(width: int, height: int, value: int = 128, quality: int = 80) -> bytes:
    return jpeg_bytes(np.full((height, width, 3), value, dtype=np.uint8), quality)


# ---------------------------------------------------------------------------
# Fake ESP32 camera (status/control server + MJPEG stream server)
# ---------------------------------------------------------------------------

class FakeEsp32:
    """Imitates the ESP32 CameraWebServer: /status, /control on one port, /stream on another."""

    BOUNDARY = "123456789000000000000987654321"

    def __init__(self, host: str = "127.0.0.1", numbering: str = "new", fps: float = 25.0,
                 start_size: str = "SVGA", chunked: bool = True, frames_before_drop: int | None = None,
                 garbage_every: int = 0) -> None:
        self.host = host
        self.numbering = numbering
        self.fps = fps
        self.size_name = start_size
        self.quality = 12
        self.chunked = chunked
        self.frames_before_drop = frames_before_drop
        self.garbage_every = garbage_every
        self.frames_sent = 0
        self.stream_clients = 0
        self.connections = 0
        self._jpeg_cache: dict[str, bytes] = {}
        self._stop = threading.Event()
        table = NEW_FRAMESIZE if numbering == "new" else OLD_FRAMESIZE
        self._code_to_name = {code: name for name, code in table.items()}
        self._name_to_code = dict(table)
        fake = self

        class ControlHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output clean
                pass

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/status":
                    body = json.dumps({"framesize": fake._name_to_code.get(fake.size_name, -1),
                                       "quality": fake.quality, "brightness": 0, "contrast": 0}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif url.path == "/control":
                    query = parse_qs(url.query)
                    var = query.get("var", [""])[0]
                    val = int(query.get("val", ["-1"])[0])
                    if var == "framesize" and val in fake._code_to_name:
                        fake.size_name = fake._code_to_name[val]
                    elif var == "quality":
                        fake.quality = val
                    else:
                        self.send_response(500)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        class StreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _write(self, data: bytes) -> None:
                if fake.chunked:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                else:
                    self.wfile.write(data)

            def do_GET(self):
                if urlparse(self.path).path != "/stream":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                fake.connections += 1
                fake.stream_clients += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", f"multipart/x-mixed-replace;boundary={fake.BOUNDARY}")
                    if fake.chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    sent_here = 0
                    while not fake._stop.is_set():
                        jpeg = fake.current_jpeg()
                        part = (f"\r\n--{fake.BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(jpeg)}\r\n\r\n").encode()
                        self._write(part + jpeg)
                        if fake.garbage_every and (fake.frames_sent + 1) % fake.garbage_every == 0:
                            self._write(jpeg[: len(jpeg) // 2])  # truncated image, as on a bad link
                        fake.frames_sent += 1
                        sent_here += 1
                        self.wfile.flush()
                        if fake.frames_before_drop and sent_here >= fake.frames_before_drop:
                            return  # drop the connection like a camera reset
                        time.sleep(1.0 / fake.fps)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    fake.stream_clients -= 1
                    self.close_connection = True

        self.control_server = ThreadingHTTPServer((host, 0), ControlHandler)
        self.stream_server = ThreadingHTTPServer((host, 0), StreamHandler)
        self.control_server.daemon_threads = True
        self.stream_server.daemon_threads = True
        self.control_port = self.control_server.server_address[1]
        self.stream_port = self.stream_server.server_address[1]
        self._threads = [threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                         for s in (self.control_server, self.stream_server)]

    def current_jpeg(self) -> bytes:
        name = self.size_name
        if name not in self._jpeg_cache:
            w, h = RESOLUTIONS[name]
            self._jpeg_cache[name] = solid_jpeg(w, h, 100)
        return self._jpeg_cache[name]

    @property
    def control_url(self) -> str:
        return f"http://{self.host}:{self.control_port}"

    @property
    def stream_url(self) -> str:
        return f"http://{self.host}:{self.stream_port}/stream"

    def start(self) -> "FakeEsp32":
        for thread in self._threads:
            thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        for server in (self.control_server, self.stream_server):
            server.shutdown()
            server.server_close()

    def __enter__(self) -> "FakeEsp32":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
