"""Where captured moves go.

The CHECKMATE chess application decides whether a move is legal. This layer
only publishes the player's intent:

* JSON Lines file (data/moves.jsonl): one line per captured move.
* Optional UDP datagram to localhost, so the chess app (any language) can
  listen without polling a file. Message example:
  {"type": "move_candidate", "uci": "e2e4", "from": "e2", "to": "e4", ...}
"""

from __future__ import annotations

import json
import logging
import socket
from datetime import datetime
from pathlib import Path

from .config import EventsConfig
from .gestures import GestureEvent
from . import paths

log = logging.getLogger(__name__)


def move_message(event: GestureEvent) -> dict:
    return {
        "type": "move_candidate",
        "uci": event.uci,
        "from": event.source,
        "to": event.destination,
        "hand": event.hand,
        "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "note": "candidate only - legality is decided by the CHECKMATE application",
    }


class MovePublisher:
    def __init__(self, config: EventsConfig) -> None:
        self.jsonl_path: Path | None = paths.resolve(config.jsonl_file) if config.jsonl_file else None
        self.udp_target = (config.udp_host, config.udp_port) if config.udp_enabled else None
        self._socket: socket.socket | None = None
        if self.udp_target:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.published = 0

    def publish(self, event: GestureEvent) -> dict | None:
        if event.kind != "move" or not event.uci:
            return None
        message = move_message(event)
        line = json.dumps(message)
        if self.jsonl_path is not None:
            try:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as file:
                    file.write(line + "\n")
            except OSError as error:
                log.error("Could not write %s: %s", self.jsonl_path, error)
        if self._socket is not None and self.udp_target is not None:
            try:
                self._socket.sendto(line.encode("utf-8"), self.udp_target)
            except OSError as error:
                log.error("Could not send move over UDP to %s:%s: %s", *self.udp_target, error)
        self.published += 1
        return message

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
