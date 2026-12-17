"""Pick -> drag -> drop gesture engine (logic of checkmate_gesture_moves_v6).

Two ways to "grab" (gestures.mode):
* "two_finger" (default): point with the index finger; raise the MIDDLE finger
  next to it to pick up the square; move with both fingers up; fold the middle
  finger to drop. Middle finger "up" = its length (tip to knuckle) compared with
  the index finger's length, so it does not depend on hand size or distance.
* "pinch": thumb tip close to index tip (the original V6 gesture).

Pure logic: no camera, no windows, no MediaPipe. It receives hand landmarks and
a function that names the square under a camera pixel, and returns events.
That makes every rule testable with scripted hand movements.

Rules (unchanged from V6):
* A square is confirmed after the smoothed fingertip stays in it for
  square_confirm_seconds AND square_confirm_frames.
* Free movement (pointing only) never locks anything. In two-finger mode a pick-up
  needs the fingertip resting on the green square it is in, and the middle finger
  staying up there for pickup_confirm_seconds AND pickup_confirm_frames; moving
  on while raising it, or a brief misreading, picks up nothing.
* A grab (middle finger up / pinch) only starts on a confirmed square,
  and only one hand can own a move at a time.
* While dragging, the destination follows the fingertip quickly
  (drag_confirm_seconds / drag_confirm_frames).
* On the FIRST frame of letting go (middle finger folding / pinch opening) the
  destination is locked, so the fingertip's jump while letting go cannot change it.
* The move is emitted once the grab stays released (release_confirm_*).
  Same-square releases and lost hands cancel safely.

Change from V6: hands are followed by position instead of by MediaPipe's
Left/Right label. The label can flip between frames (and both hands can get
the same label), which in V6 reset or mixed up a gesture mid-drag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .config import GestureConfig
from .hands import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, THUMB_TIP, WRIST, HandObservation

SquareLookup = Callable[[float, float], "str | None"]


@dataclass
class GestureEvent:
    kind: str
    hand: str
    message: str
    source: str | None = None
    destination: str | None = None
    time: float = 0.0

    @property
    def uci(self) -> str | None:
        if self.kind == "move" and self.source and self.destination:
            return f"{self.source}{self.destination}"
        return None


@dataclass
class HandTrack:
    track_id: int
    label: str
    smooth_x: float
    smooth_y: float
    raw_x: float
    raw_y: float
    last_seen: float
    candidate_square: str | None = None
    candidate_since: float = 0.0
    candidate_frames: int = 0
    confirmed_square: str | None = None
    pinch_active: bool = False
    pinch_blocked: bool = False
    move_source: str | None = None
    move_destination: str | None = None
    release_pending: bool = False
    pickup_since: float | None = None      # two_finger: middle finger raised, waiting to confirm
    pickup_frames: int = 0
    pickup_square: str | None = None
    release_since: float | None = None
    release_frames: int = 0
    release_destination: str | None = None
    suspended_until: float = 0.0
    # Display-only values from the latest frame
    live_square: str | None = None
    pinch_distance: float = 0.0          # pinch: thumb-index px; two_finger: middle/index ratio
    grab_on: bool = False
    seen_this_frame: bool = False
    status: str = ""
    observation: HandObservation | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        """Stable name for the whole life of the track (Left/Right labels can flip)."""
        return f"Hand {self.track_id}"

    @property
    def display_name(self) -> str:
        return f"Hand {self.track_id} ({self.label})"


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def middle_finger_ratio(points) -> float:
    """Middle finger length (knuckle to tip) / index finger length (knuckle to tip).

    About 1.0 when the middle finger is up next to the index finger, about 0.2-0.5
    when it is folded into the palm. NaN when the index finger is not stretched out
    (then no pointing hand is shown and nothing changes)."""
    index_len = _dist(points[INDEX_TIP], points[INDEX_MCP])
    palm_len = _dist(points[WRIST], points[MIDDLE_MCP])
    if not (index_len > 1e-6 and palm_len > 1e-6):
        return float("nan")
    return _dist(points[MIDDLE_TIP], points[MIDDLE_MCP]) / index_len


def index_extension(points) -> float:
    palm_len = _dist(points[WRIST], points[MIDDLE_MCP])
    if not palm_len > 1e-6:
        return float("nan")
    return _dist(points[INDEX_TIP], points[INDEX_MCP]) / palm_len


class GestureEngine:
    def __init__(self, params: GestureConfig) -> None:
        self.p = params
        self.two_finger = params.mode == "two_finger"
        self.tracks: dict[int, HandTrack] = {}
        self.active_owner: int | None = None
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self.active_owner = None

    # -- identity ------------------------------------------------------------

    def _assign(self, hands: list[HandObservation], now: float, frame_w: int, frame_h: int
                ) -> list[tuple[HandTrack, HandObservation]]:
        max_distance = self.p.identity_match_distance_ratio * min(frame_w, frame_h)
        pairs = []
        for oi, hand in enumerate(hands):
            hx, hy = hand.index_tip
            for tid, track in self.tracks.items():
                pairs.append((math.hypot(hx - track.raw_x, hy - track.raw_y), oi, tid))
        pairs.sort()
        used_obs: set[int] = set()
        used_tracks: set[int] = set()
        assigned: list[tuple[HandTrack, HandObservation]] = []
        for distance, oi, tid in pairs:
            if distance > max_distance:
                break
            if oi in used_obs or tid in used_tracks:
                continue
            used_obs.add(oi)
            used_tracks.add(tid)
            assigned.append((self.tracks[tid], hands[oi]))
        for oi, hand in enumerate(hands):
            if oi in used_obs:
                continue
            x, y = hand.index_tip
            track = HandTrack(self._next_id, hand.handedness, x, y, x, y, now,
                              candidate_since=now)
            self._next_id += 1
            self.tracks[track.track_id] = track
            assigned.append((track, hand))
        return assigned

    # -- main update ---------------------------------------------------------

    def update(self, hands: list[HandObservation], now: float, frame_w: int, frame_h: int,
               square_at: SquareLookup) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        p = self.p
        for track in self.tracks.values():
            track.seen_this_frame = False

        pinch_start_distance = min(frame_w, frame_h) * p.pinch_start_ratio
        pinch_release_distance = min(frame_w, frame_h) * p.pinch_release_ratio
        needed = (WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP)

        hands = [h for h in hands if len(h.points) == 21 and all(
            math.isfinite(v) for i in needed for v in h.points[i])]
        for track, hand in self._assign(hands, now, frame_w, frame_h):
            raw_x, raw_y = hand.index_tip
            track.label = hand.handedness
            track.observation = hand
            track.seen_this_frame = True
            track.raw_x, track.raw_y = raw_x, raw_y
            track.smooth_x = p.smoothing_alpha * raw_x + (1.0 - p.smoothing_alpha) * track.smooth_x
            track.smooth_y = p.smoothing_alpha * raw_y + (1.0 - p.smoothing_alpha) * track.smooth_y
            track.last_seen = now

            if self.two_finger:
                ratio = middle_finger_ratio(hand.points)
                pointing = math.isfinite(ratio) and index_extension(hand.points) >= p.pointer_min_ratio
                track.pinch_distance = ratio
                grab_on = pointing and ratio >= p.middle_up_ratio
                grab_off = pointing and ratio <= p.middle_down_ratio
            else:
                distance = math.hypot(raw_x - hand.thumb_tip[0], raw_y - hand.thumb_tip[1])
                track.pinch_distance = distance
                grab_on = distance <= pinch_start_distance
                grab_off = distance >= pinch_release_distance
            track.grab_on = grab_on
            square = square_at(track.smooth_x, track.smooth_y)
            track.live_square = square

            release_starting_now = track.pinch_active and not track.release_pending and grab_off
            suspended = now < track.suspended_until or track.release_pending or release_starting_now
            if not suspended:
                self._update_square(track, square, now, events)

            if not track.pinch_active:
                self._idle(track, grab_on, grab_off, now, events)
            elif track.release_pending:
                self._releasing(track, grab_on, grab_off, now, events)
            else:
                self._dragging(track, grab_off, now, events)

            track.status = self._status(track, square, now)

        # Forget hands that have not been seen for a while.
        for tid in [tid for tid, t in self.tracks.items() if now - t.last_seen > p.hand_lost_seconds]:
            track = self.tracks.pop(tid)
            if track.pinch_active:
                events.append(GestureEvent("cancelled", track.name,
                                           f"{track.name}: GESTURE CANCELLED - hand tracking lost", time=now))
            if self.active_owner == tid:
                self.active_owner = None
            events.append(GestureEvent("hand_lost", track.name, f"{track.name}: tracking lost", time=now))
        return events

    # -- square confirmation -------------------------------------------------

    def _update_square(self, track: HandTrack, square: str | None, now: float,
                       events: list[GestureEvent]) -> None:
        p = self.p
        if square != track.candidate_square:
            track.candidate_square = square
            track.candidate_since = now
            track.candidate_frames = 1
        else:
            track.candidate_frames += 1

        if square is None:
            if (track.candidate_frames >= p.square_confirm_frames
                    and now - track.candidate_since >= p.outside_confirm_seconds):
                if track.confirmed_square is not None:
                    events.append(GestureEvent("left_board", track.name,
                                               f"{track.name}: left the board from "
                                               f"{track.confirmed_square.upper()}", time=now))
                track.confirmed_square = None
            return

        if (track.candidate_frames >= p.square_confirm_frames
                and now - track.candidate_since >= p.square_confirm_seconds
                and track.confirmed_square != square):
            previous = track.confirmed_square
            text = (f"{track.name}: entered {square.upper()} (confirmed)" if previous is None
                    else f"{track.name}: {previous.upper()} -> {square.upper()} (confirmed)")
            track.confirmed_square = square
            events.append(GestureEvent("square_confirmed", track.name, text, destination=square, time=now))

    # -- pinch state machine -------------------------------------------------

    def _idle(self, track: HandTrack, grab_on: bool, grab_off: bool, now: float,
              events: list[GestureEvent]) -> None:
        if grab_on:
            if self.active_owner is not None or track.pinch_blocked:
                # Another hand owns the move, or this hand must let go before trying again.
                self._clear_pickup(track)
                track.pinch_blocked = True
                return
            square = track.confirmed_square
            moving = self.two_finger and track.live_square != square
            if square is None or moving or (track.pickup_square not in (None, square)):
                # Not resting on a green square (still moving across the board): never a pick-up.
                self._clear_pickup(track)
                events.append(GestureEvent("pinch_ignored", track.name,
                                           f"{track.name}: {self._grab_word} ignored - "
                                           f"{self._ignored_hint}", time=now))
                track.pinch_blocked = True
                return
            if self.two_finger:
                # The middle finger must STAY up on the same square before anything is picked up,
                # so a one-frame misreading while the hand moves can never lock a square.
                if track.pickup_since is None:
                    track.pickup_since, track.pickup_frames, track.pickup_square = now, 1, square
                else:
                    track.pickup_frames += 1
                if (track.pickup_frames < self.p.pickup_confirm_frames
                        or now - track.pickup_since < self.p.pickup_confirm_seconds):
                    return
            self._clear_pickup(track)
            track.pinch_active = True
            track.move_source = square
            track.move_destination = square
            track.release_pending = False
            track.release_since = None
            track.release_frames = 0
            track.release_destination = None
            self.active_owner = track.track_id
            detail = (f"middle finger up, {track.pinch_distance:.2f}" if self.two_finger else "pinch")
            events.append(GestureEvent("pinch_started", track.name,
                                       f"{track.name}: PICKED UP {square.upper()} ({detail})",
                                       source=square, time=now))
        else:
            # Not clearly up: free movement. A pending pick-up starts over, so separate
            # brief misreadings can never add up to a pick-up.
            self._clear_pickup(track)
            if grab_off:
                track.pinch_blocked = False

    @staticmethod
    def _clear_pickup(track: HandTrack) -> None:
        track.pickup_since = None
        track.pickup_frames = 0
        track.pickup_square = None

    def _dragging(self, track: HandTrack, grab_off: bool, now: float,
                  events: list[GestureEvent]) -> None:
        p = self.p
        candidate = track.candidate_square
        if (candidate is not None and track.candidate_frames >= p.drag_confirm_frames
                and now - track.candidate_since >= p.drag_confirm_seconds
                and candidate != track.move_destination):
            track.move_destination = candidate
            events.append(GestureEvent("drag_updated", track.name,
                                       f"{track.name}: drag destination updated to {candidate.upper()}",
                                       source=track.move_source, destination=candidate, time=now))
        if grab_off:
            track.release_pending = True
            track.release_since = now
            track.release_frames = 1
            track.release_destination = track.move_destination
            locked = track.release_destination
            text = (f"{track.name}: DROP STARTED ({self._release_word}) - destination locked on "
                    f"{locked.upper()}" if locked
                    else f"{track.name}: DROP STARTED - no destination could be locked")
            events.append(GestureEvent("release_started", track.name, text,
                                       source=track.move_source, destination=locked, time=now))

    def _releasing(self, track: HandTrack, grab_on: bool, grab_off: bool, now: float,
                   events: list[GestureEvent]) -> None:
        p = self.p
        if grab_on:
            track.release_pending = False
            track.release_since = None
            track.release_frames = 0
            track.release_destination = None
            events.append(GestureEvent("release_cancelled", track.name,
                                       f"{track.name}: drop cancelled - {self._grab_word} again; "
                                       "continuing drag",
                                       time=now))
            return
        track.release_frames = track.release_frames + 1 if grab_off else 0
        duration = now - track.release_since if track.release_since is not None else 0.0
        if track.release_frames < p.release_confirm_frames or duration < p.release_confirm_seconds:
            return

        source, destination = track.move_source, track.release_destination
        if source is None:
            events.append(GestureEvent("cancelled", track.name,
                                       f"{track.name}: GESTURE CANCELLED - source square was not confirmed",
                                       time=now))
        elif destination is None:
            events.append(GestureEvent("cancelled", track.name,
                                       f"{track.name}: GESTURE CANCELLED - no valid destination square was locked",
                                       source=source, time=now))
        elif source == destination:
            events.append(GestureEvent("cancelled", track.name,
                                       f"{track.name}: GESTURE CANCELLED - same source and destination square",
                                       source=source, destination=destination, time=now))
        else:
            events.append(GestureEvent("move", track.name,
                                       f"GESTURE MOVE CAPTURED: {track.name}: {source.upper()} -> "
                                       f"{destination.upper()} [{source}{destination}]",
                                       source=source, destination=destination, time=now))

        track.pinch_active = False
        track.move_source = None
        track.move_destination = None
        track.release_pending = False
        track.release_since = None
        track.release_frames = 0
        track.release_destination = None
        track.suspended_until = now + p.post_release_lock_seconds
        track.candidate_square = None
        track.candidate_since = now
        track.candidate_frames = 0
        if self.active_owner == track.track_id:
            self.active_owner = None

    # -- display text --------------------------------------------------------

    @property
    def _grab_word(self) -> str:
        return "middle finger up" if self.two_finger else "pinch"

    @property
    def _release_word(self) -> str:
        return "middle finger folded" if self.two_finger else "fingers opened"

    @property
    def _ignored_hint(self) -> str:
        if self.two_finger:
            return "point and hold still until the square is green, then raise the middle finger"
        return "wait until a source square is confirmed"

    def _status(self, track: HandTrack, square: str | None, now: float) -> str:
        if self.two_finger:
            gesture = "TWO FINGERS" if track.grab_on else "POINTING"
        else:
            gesture = "PINCH" if track.grab_on else "OPEN"
        name = track.display_name
        if track.pinch_active and track.release_pending:
            return (f"{name}: DROPPING - LOCKED {(track.move_source or '?').upper()} -> "
                    f"{(track.release_destination or '?').upper()}")
        if track.pinch_active:
            return (f"{name}: HOLDING {(track.move_source or '?').upper()} -> "
                    f"{(track.move_destination or '?').upper()}")
        if now < track.suspended_until:
            return f"{name}: DROPPED | SETTLING"
        if square is None:
            return f"{name}: OUTSIDE BOARD | {gesture}"
        if track.confirmed_square == square:
            return f"{name}: {square.upper()} | CONFIRMED | {gesture}"
        return f"{name}: {square.upper()} | CHECKING... | {gesture}"
