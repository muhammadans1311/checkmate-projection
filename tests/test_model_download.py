"""SETUP downloads the hand model: a real model is saved, anything else is refused."""

import http.server
import io
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

from checkmate.apps.tools import ModelDownloadError, download_model


def fake_model() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hand_detector.tflite", b"detector")
        archive.writestr("hand_landmarks_detector.tflite", b"landmarks")
    return buffer.getvalue()


class Server:
    def __init__(self, routes):
        routes = dict(routes)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in routes:
                    self.send_error(404)
                    return
                body = routes[self.path]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ModelDownload(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.target = Path(self.folder.name) / "models" / "hand_landmarker.task"
        self.server = Server({"/model.task": fake_model(), "/page.html": b"<html>not found</html>",
                              "/broken.task": self._zip_without_parts()})

    def tearDown(self):
        self.server.close()
        self.folder.cleanup()

    @staticmethod
    def _zip_without_parts() -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("readme.txt", b"x")
        return buffer.getvalue()

    def leftovers(self):
        return [p.name for p in self.target.parent.glob("*.part")] if self.target.parent.exists() else []

    def test_real_model_is_saved(self):
        download_model(self.target, self.server.url + "/model.task")
        self.assertEqual(self.target.read_bytes(), fake_model())
        self.assertEqual(self.leftovers(), [])

    def test_web_page_instead_of_model_is_refused(self):
        with self.assertRaises(ModelDownloadError):
            download_model(self.target, self.server.url + "/page.html")
        self.assertFalse(self.target.exists())
        self.assertEqual(self.leftovers(), [])

    def test_archive_without_model_parts_is_refused(self):
        with self.assertRaises(ModelDownloadError):
            download_model(self.target, self.server.url + "/broken.task")
        self.assertFalse(self.target.exists())

    def test_missing_file_on_server(self):
        with self.assertRaises(ModelDownloadError):
            download_model(self.target, self.server.url + "/nothing.task")
        self.assertFalse(self.target.exists())
        self.assertEqual(self.leftovers(), [])

    def test_no_connection(self):
        with self.assertRaises(ModelDownloadError):
            download_model(self.target, "http://127.0.0.1:9/model.task", timeout=3)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
