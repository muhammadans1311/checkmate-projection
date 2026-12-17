"""ESP32 camera control (port 80) and network discovery.

Resolution numbering
--------------------
The camera web page in this firmware was written for an OLD version of the
ESP32 camera library (SVGA = 7), but the firmware was compiled with a NEWER
library where the numbers moved (SVGA = 9). Picking a size in the browser
therefore gives a different size than the label says. ``set_resolution``
avoids the problem: it sets the size by name, then checks the real frame size
coming from the stream, and tries the other numbering if needed.

Resolution changes made this way last until the camera restarts; the firmware
always boots at SVGA (800x600).
"""

from __future__ import annotations

import concurrent.futures
import ipaddress
import json
import socket
import time
from dataclasses import dataclass
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .stream import REQUEST_HEADERS, grab_single_frame

RESOLUTIONS = {
    "QQVGA": (160, 120),
    "QVGA": (320, 240),
    "CIF": (400, 296),
    "HVGA": (480, 320),
    "VGA": (640, 480),
    "SVGA": (800, 600),
    "XGA": (1024, 768),
    "HD": (1280, 720),
    "SXGA": (1280, 1024),
    "UXGA": (1600, 1200),
}

# framesize_t numbering in the newer esp32-camera library (used by ESP32 Arduino core 2.x)
NEW_FRAMESIZE = {"QQVGA": 1, "QVGA": 5, "CIF": 6, "HVGA": 7, "VGA": 8, "SVGA": 9,
                 "XGA": 10, "HD": 11, "SXGA": 12, "UXGA": 13}
# numbering in the older library that this firmware's web page was written for
OLD_FRAMESIZE = {"QQVGA": 0, "QVGA": 4, "CIF": 5, "VGA": 6, "SVGA": 7,
                 "XGA": 8, "SXGA": 9, "UXGA": 10}


class CameraControlError(RuntimeError):
    pass


def _get(url: str, timeout_s: float) -> bytes:
    request = Request(url, headers=REQUEST_HEADERS)
    try:
        with urlopen(request, timeout=timeout_s) as response:
            return response.read()
    except (URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise CameraControlError(f"{url}: {reason}") from None


def get_status(control_url: str, timeout_s: float = 4.0) -> dict:
    body = _get(f"{control_url}/status", timeout_s)
    try:
        status = json.loads(body.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        raise CameraControlError(f"{control_url}/status did not return camera settings") from None
    if not isinstance(status, dict) or "framesize" not in status:
        raise CameraControlError(f"{control_url}/status is not an ESP32 camera status page")
    return status


def set_control(control_url: str, variable: str, value: int, timeout_s: float = 4.0) -> None:
    query = urlencode({"var": variable, "val": int(value)})
    _get(f"{control_url}/control?{query}", timeout_s)


@dataclass
class ResolutionResult:
    name: str
    requested_size: tuple[int, int]
    actual_size: tuple[int, int]
    code_used: int
    numbering: str

    @property
    def ok(self) -> bool:
        return self.actual_size == self.requested_size


def set_resolution(control_url: str, stream_url: str, name: str, numbering: str = "auto",
                   timeout_s: float = 8.0, settle_s: float = 0.8) -> ResolutionResult:
    """Set the camera resolution by name and verify it from a real frame.

    The stream must not be in use by another program while this runs.
    """
    name = name.upper()
    if name not in RESOLUTIONS:
        raise CameraControlError(f"Unknown resolution '{name}'. Use one of: {', '.join(RESOLUTIONS)}")
    wanted = RESOLUTIONS[name]
    order = {"new": ["new"], "old": ["old"], "auto": ["new", "old"]}[numbering]
    last: ResolutionResult | None = None
    for scheme in order:
        table = NEW_FRAMESIZE if scheme == "new" else OLD_FRAMESIZE
        if name not in table:
            continue
        code = table[name]
        set_control(control_url, "framesize", code, timeout_s=min(timeout_s, 4.0))
        time.sleep(settle_s)
        frame, _ = grab_single_frame(stream_url, timeout_s=timeout_s, max_seconds=timeout_s + 4)
        if frame is None:
            raise CameraControlError("Resolution was sent, but no frame could be read back to verify it.")
        actual = (int(frame.shape[1]), int(frame.shape[0]))
        last = ResolutionResult(name, wanted, actual, code, scheme)
        if last.ok:
            return last
    if last is None:
        raise CameraControlError(f"{name} is not available with the '{numbering}' numbering")
    return last


def set_quality(control_url: str, quality: int, timeout_s: float = 4.0) -> None:
    """JPEG quality 4-63. HIGHER number = more compression = smaller, faster frames."""
    if not 4 <= int(quality) <= 63:
        raise CameraControlError("JPEG quality must be between 4 and 63 (higher = smaller frames)")
    set_control(control_url, "quality", int(quality), timeout_s)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def local_ipv4_addresses() -> list[str]:
    """IPv4 addresses of this computer that could share a LAN with the camera."""
    found: list[str] = []
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # No packet is sent: connect() on UDP only picks the outgoing interface.
        probe.connect(("192.0.2.1", 9))
        found.append(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        probe.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if address not in found:
                found.append(address)
    except OSError:
        pass
    return [a for a in found if not a.startswith("127.") and not a.startswith("169.254.")]


def _port_open(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


@dataclass
class FoundCamera:
    host: str
    framesize: int | None
    quality: int | None


def probe_camera(host: str, control_port: int = 80, stream_port: int = 81,
                 timeout_s: float = 0.6) -> FoundCamera | None:
    """Return camera details if ``host`` answers like this ESP32 camera firmware."""
    if not _port_open(host, stream_port, timeout_s):
        return None
    control_url = f"http://{host}" if control_port == 80 else f"http://{host}:{control_port}"
    try:
        status = get_status(control_url, timeout_s=max(1.5, timeout_s * 3))
    except CameraControlError:
        return None
    return FoundCamera(host, status.get("framesize"), status.get("quality"))


def scan_for_cameras(networks: list[str], control_port: int = 80, stream_port: int = 81,
                     timeout_s: float = 0.6, workers: int = 64,
                     progress: callable | None = None) -> list[FoundCamera]:
    """Scan whole /24 (or other) networks, e.g. ['192.168.0.0/24']."""
    hosts: list[str] = []
    for network in networks:
        net = ipaddress.ip_network(network, strict=False)
        if net.num_addresses > 4096:
            raise ValueError(f"{network} is too large to scan; use a /24 network such as 192.168.0.0/24")
        hosts.extend(str(h) for h in net.hosts())
    found: list[FoundCamera] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(probe_camera, h, control_port, stream_port, timeout_s): h for h in hosts}
        for future in concurrent.futures.as_completed(futures):
            done += 1
            result = future.result()
            if result is not None:
                found.append(result)
            if progress is not None:
                progress(done, len(hosts))
    found.sort(key=lambda c: ipaddress.ip_address(c.host))
    return found


def networks_for_local_addresses(addresses: list[str]) -> list[str]:
    networks = []
    for address in addresses:
        network = str(ipaddress.ip_network(f"{address}/24", strict=False))
        if network not in networks:
            networks.append(network)
    return networks
