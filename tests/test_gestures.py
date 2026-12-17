"""Gesture engine: scripted hand movements with known correct outcomes, plus fuzzing."""

import random
import unittest

from checkmate.config import GestureConfig
from checkmate.gestures import GestureEngine
from checkmate.hands import HandObservation
from tests.helpers import scaled

W, H = 800, 600
LEFT, TOP, CELL = 160, 60, 60          # board drawn at x 160..640, y 60..540
FILES = "abcdefgh"
DT = 1 / 30
OPEN, PINCH = 90.0, 15.0               # thumb-index distances (start < 42 px, release >= 54 px)
PICKUP = 0.35                          # hold the grab this long to pick up (two-finger mode needs 0.25 s)
# Every scripted hand moves the thumb AND the middle finger together, so one script is a
# valid gesture in both modes: "grab" = pinch closed = middle finger up.
#   distance 15 -> middle ratio 1.00 (up)     distance 90 -> 0.30 (folded)
#   distance 48 -> 0.69 (in between: no change in either mode)   distance 60 -> 0.58 (folded)


def square_at(x, y):
    if not (abs(x) < 1e6 and abs(y) < 1e6):
        return None
    col = int((x - LEFT) // CELL)
    row = int((y - TOP) // CELL)
    if 0 <= col < 8 and 0 <= row < 8 and x >= LEFT and y >= TOP:
        return f"{FILES[col]}{8 - row}"
    return None


def centre(square):
    col = FILES.index(square[0])
    row = 8 - int(square[1])
    return LEFT + col * CELL + CELL / 2, TOP + row * CELL + CELL / 2


def middle_ratio_for(distance):
    return 1.0 - (distance - 15.0) * 0.7 / 75.0


def make_hand(x, y, thumb_distance, middle_ratio, index_length=40.0, label="Right"):
    """A pointing hand with the index tip at (x, y), fingers pointing up the image."""
    points = [(x + 20, y + 70)] * 21                     # ring/pinky folded into the palm
    points[0] = (x, y + 100)                             # wrist
    points[1], points[2], points[3] = (x - 20, y + 85), (x - 30, y + 65), (x - 25, y + 50)
    points[4] = (x + thumb_distance, y)                  # thumb tip
    points[5] = (x, y + index_length)                    # index knuckle
    points[6], points[7] = (x, y + index_length * 0.66), (x, y + index_length * 0.33)
    points[8] = (x, y)                                   # index tip
    mx, my = x + 14, y + 42                              # middle knuckle
    points[9] = (mx, my)
    points[10], points[11] = (mx, my - 40.0 * middle_ratio * 0.4), (mx, my - 40.0 * middle_ratio * 0.7)
    points[12] = (mx, my - 40.0 * middle_ratio)          # middle tip
    return HandObservation(points, label)


def hand(x, y, distance, label="Right"):
    return make_hand(x, y, distance, middle_ratio_for(distance), label=label)


class Sim:
    def __init__(self, config=None, dt=DT):
        self.engine = GestureEngine(config or GestureConfig())
        self.t = 0.0
        self.dt = dt
        self.events = []

    def step(self, hands):
        self.t += self.dt
        self.events += self.engine.update(hands, self.t, W, H, square_at)

    def hold(self, seconds, make):
        for _ in range(int(round(seconds / self.dt))):
            self.step(make())

    def glide(self, start, end, seconds, distance, label="Right"):
        (x0, y0), (x1, y1) = start, end
        frames = max(1, int(round(seconds / self.dt)))
        for i in range(1, frames + 1):
            f = i / frames
            self.step([hand(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, distance, label)])

    def kinds(self):
        return [e.kind for e in self.events]

    def moves(self):
        return [e.uci for e in self.events if e.kind == "move"]


def normal_move(sim, src, dst, label="Right"):
    a, b = centre(src), centre(dst)
    sim.hold(0.5, lambda: [hand(*a, OPEN, label)])        # hover: square confirms
    sim.hold(PICKUP, lambda: [hand(*a, PINCH, label)])      # pinch
    sim.glide(a, b, 0.4, PINCH, label)                    # drag
    sim.hold(0.15, lambda: [hand(*b, PINCH, label)])      # pause on destination
    sim.hold(0.4, lambda: [hand(*b, OPEN, label)])        # open


class GestureScenarios(unittest.TestCase):
    MODE = "pinch"

    def sim(self):
        return Sim(GestureConfig(mode=self.MODE))

    def test_normal_move(self):
        sim = self.sim()
        normal_move(sim, "e2", "e4")
        self.assertEqual(sim.moves(), ["e2e4"])
        kinds = sim.kinds()
        self.assertLess(kinds.index("pinch_started"), kinds.index("release_started"))
        self.assertLess(kinds.index("release_started"), kinds.index("move"))

    def test_many_moves_in_a_row(self):
        sim = self.sim()
        for src, dst in (("e2", "e4"), ("g1", "f3"), ("a7", "a5"), ("h8", "a1")):
            normal_move(sim, src, dst)
        self.assertEqual(sim.moves(), ["e2e4", "g1f3", "a7a5", "h8a1"])

    def test_same_square_cancels(self):
        sim = self.sim()
        a = centre("d4")
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        sim.hold(0.4, lambda: [hand(*a, OPEN)])
        self.assertEqual(sim.moves(), [])
        self.assertIn("cancelled", sim.kinds())

    def test_pinch_before_square_confirmed_is_ignored(self):
        sim = self.sim()
        a, b = centre("c3"), centre("c5")
        sim.hold(0.06, lambda: [hand(*a, PINCH)])            # pinch immediately on arrival
        self.assertIn("pinch_ignored", sim.kinds())
        sim.glide(a, b, 0.3, PINCH)
        sim.hold(0.4, lambda: [hand(*b, OPEN)])
        self.assertEqual(sim.moves(), [])
        # After opening, a proper gesture works.
        normal_move(sim, "c3", "c5")
        self.assertEqual(sim.moves(), ["c3c5"])

    def test_destination_locked_while_fingers_open(self):
        sim = self.sim()
        a, b = centre("b1"), centre("c3")
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        sim.glide(a, b, 0.3, PINCH)
        sim.hold(0.15, lambda: [hand(*b, PINCH)])
        jump = (b[0] + CELL, b[1])                            # fingertip slides into d3 while opening
        sim.hold(0.4, lambda: [hand(*jump, OPEN)])
        self.assertEqual(sim.moves(), ["b1c3"])

    def test_release_cancelled_by_closing_again(self):
        sim = self.sim()
        a, b, c = centre("e7"), centre("e6"), centre("e5")
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        sim.glide(a, b, 0.2, PINCH)
        sim.hold(0.1, lambda: [hand(*b, PINCH)])
        sim.hold(2 * DT, lambda: [hand(*b, 60.0)])           # starts opening (>= 54 px) ...
        sim.hold(0.1, lambda: [hand(*b, PINCH)])              # ... closes again: drag continues
        self.assertIn("release_cancelled", sim.kinds())
        sim.glide(b, c, 0.2, PINCH)
        sim.hold(0.15, lambda: [hand(*c, PINCH)])
        sim.hold(0.4, lambda: [hand(*c, OPEN)])
        self.assertEqual(sim.moves(), ["e7e5"])

    def test_hand_lost_mid_drag_cancels(self):
        sim = self.sim()
        a, b = centre("a2"), centre("a4")
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        sim.glide(a, b, 0.2, PINCH)
        sim.hold(1.0, lambda: [])                               # hand disappears
        self.assertEqual(sim.moves(), [])
        self.assertIn("hand_lost", sim.kinds())
        self.assertIn("cancelled", sim.kinds())
        self.assertIsNone(sim.engine.active_owner)
        normal_move(sim, "a2", "a4")                            # next gesture works normally
        self.assertEqual(sim.moves(), ["a2a4"])

    def test_dragging_outside_board_keeps_last_destination(self):
        sim = self.sim()
        a, b = centre("h2"), centre("h4")
        outside = (720, b[1])
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        sim.glide(a, b, 0.3, PINCH)
        sim.hold(0.1, lambda: [hand(*b, PINCH)])
        sim.glide(b, outside, 0.2, PINCH)
        sim.hold(0.4, lambda: [hand(*outside, OPEN)])
        self.assertEqual(sim.moves(), ["h2h4"])

    def test_only_one_hand_owns_a_move(self):
        sim = self.sim()
        a, b = centre("d2"), centre("d4")
        c = centre("g7")
        sim.hold(0.5, lambda: [hand(*a, OPEN, "Right"), hand(*c, OPEN, "Left")])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH, "Right"), hand(*c, OPEN, "Left")])
        sim.hold(0.2, lambda: [hand(*a, PINCH, "Right"), hand(*c, PINCH, "Left")])   # second hand pinches
        for i in range(1, 10):
            f = i / 9
            x, y = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
            sim.step([hand(x, y, PINCH, "Right"), hand(*c, PINCH, "Left")])
        sim.hold(0.15, lambda: [hand(*b, PINCH, "Right"), hand(*c, PINCH, "Left")])
        sim.hold(0.4, lambda: [hand(*b, OPEN, "Right"), hand(*c, PINCH, "Left")])
        self.assertEqual(sim.moves(), ["d2d4"])
        self.assertEqual(sum(1 for e in sim.events if e.kind == "pinch_started"), 1)
        # The second hand is still pinched from before: it must open first, then it can move.
        sim.hold(0.3, lambda: [hand(*c, PINCH, "Left")])
        self.assertEqual(sim.moves(), ["d2d4"])
        sim.hold(0.2, lambda: [hand(*c, OPEN, "Left")])
        normal_move(sim, "g7", "g5", "Left")
        self.assertEqual(sim.moves(), ["d2d4", "g7g5"])

    def test_handedness_label_flipping_does_not_break_a_move(self):
        sim = self.sim()
        a, b = centre("b8"), centre("c6")
        labels = ["Left", "Right"]
        frame = [0]

        def flip():
            frame[0] += 1
            return labels[frame[0] % 2]

        sim.hold(0.5, lambda: [hand(*a, OPEN, flip())])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH, flip())])
        for i in range(1, 13):
            f = i / 12
            sim.step([hand(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, PINCH, flip())])
        sim.hold(0.15, lambda: [hand(*b, PINCH, flip())])
        sim.hold(0.4, lambda: [hand(*b, OPEN, flip())])
        self.assertEqual(sim.moves(), ["b8c6"])
        self.assertEqual(len(sim.engine.tracks), 1)

    def test_two_hands_with_same_label_are_separate(self):
        sim = self.sim()
        a, c = centre("a1"), centre("h8")
        sim.hold(0.5, lambda: [hand(*a, OPEN, "Left"), hand(*c, OPEN, "Left")])
        self.assertEqual(len(sim.engine.tracks), 2)
        confirmed = sorted(t.confirmed_square for t in sim.engine.tracks.values())
        self.assertEqual(confirmed, ["a1", "h8"])

    def test_post_release_settling(self):
        sim = self.sim()
        normal_move(sim, "e2", "e4")
        track = next(iter(sim.engine.tracks.values()))
        self.assertGreater(track.suspended_until, 0)
        jump = centre("f5")
        before = len([e for e in sim.events if e.kind == "square_confirmed"])
        sim.hold(0.2, lambda: [hand(*jump, OPEN)])           # inside the 0.25 s settling time
        after = len([e for e in sim.events if e.kind == "square_confirmed"])
        self.assertEqual(before, after)

    def test_drag_destination_follows_quickly(self):
        sim = self.sim()
        a = centre("a4")
        sim.hold(0.5, lambda: [hand(*a, OPEN)])
        sim.hold(PICKUP, lambda: [hand(*a, PINCH)])
        x, y = a
        updates = []
        for square in ("b4", "c4", "d4", "e4"):
            sim.glide((x, y), centre(square), 0.1, PINCH)
            x, y = centre(square)
            sim.hold(0.1, lambda: [hand(x, y, PINCH)])
            updates.append(sim.engine.tracks[next(iter(sim.engine.tracks))].move_destination)
        self.assertEqual(updates, ["b4", "c4", "d4", "e4"])


class GestureFuzz(unittest.TestCase):
    MODE = "pinch"

    def sim(self):
        return Sim(GestureConfig(mode=self.MODE))

    def test_random_hand_motion_invariants(self):
        rng = random.Random(1234)
        steps = scaled(20000, 600000)
        sim = self.sim()
        hands_state = [[400.0, 300.0, OPEN, "Right"], [300.0, 200.0, OPEN, "Left"]]
        present = [True, False]
        pinch_starts: dict[str, list[str]] = {}
        for _ in range(steps):
            for i in range(2):
                if rng.random() < 0.01:
                    present[i] = not present[i]
                h = hands_state[i]
                h[0] = min(max(h[0] + rng.gauss(0, 12), -50), W + 50)
                h[1] = min(max(h[1] + rng.gauss(0, 12), -50), H + 50)
                if rng.random() < 0.06:
                    h[2] = rng.choice([PINCH, OPEN, 48.0, 60.0])
                if rng.random() < 0.02:
                    h[3] = rng.choice(["Left", "Right", "Hand"])
            observed = [hand(*hands_state[i]) for i in range(2) if present[i]]
            if rng.random() < 0.05:
                observed = observed[::-1]
            before = len(sim.events)
            sim.step(observed)
            for event in sim.events[before:]:
                if event.kind == "pinch_started":
                    pinch_starts.setdefault(event.hand, []).append(event.source)
                if event.kind == "move":
                    self.assertNotEqual(event.source, event.destination)
                    self.assertIsNotNone(square_at(*centre(event.source)))
                    self.assertIsNotNone(square_at(*centre(event.destination)))
                    self.assertEqual(len(event.uci), 4)
                    self.assertIn(event.source, pinch_starts.get(event.hand, []))
            active = [t for t in sim.engine.tracks.values() if t.pinch_active]
            self.assertLessEqual(len(active), 1)
            if active:
                self.assertEqual(sim.engine.active_owner, active[0].track_id)
            else:
                self.assertIsNone(sim.engine.active_owner)
            self.assertLessEqual(len(sim.engine.tracks), 4)
        moves = sim.moves()
        starts = sum(1 for e in sim.events if e.kind == "pinch_started")
        self.assertLessEqual(len(moves), starts)

    def test_extreme_inputs_do_not_crash(self):
        sim = self.sim()
        for x, y, d in ((float("inf"), 0, 10), (0, float("nan"), 10), (-1e12, 1e12, 0), (1e9, 1e9, 1e9)):
            try:
                sim.step([hand(x, y, d)])
            except Exception as error:  # pragma: no cover - reported as a failure
                self.fail(f"crashed on {(x, y, d)}: {error}")



class TwoFingerScenarios(GestureScenarios):
    """Every scenario above, with the index-finger + middle-finger gesture."""
    MODE = "two_finger"


class TwoFingerFuzz(GestureFuzz):
    MODE = "two_finger"


class TwoFingerRules(unittest.TestCase):
    """Rules that only exist in the two-finger mode."""

    def make(self):
        return Sim(GestureConfig(mode="two_finger"))

    def test_e2_to_e4_exactly_as_described(self):
        sim = self.make()
        e2, e4 = centre("e2"), centre("e4")
        sim.hold(0.5, lambda: [make_hand(*e2, OPEN, 0.3)])      # point at e2 (middle folded)
        self.assertEqual(sim.engine.tracks[1].confirmed_square, "e2")
        sim.hold(PICKUP, lambda: [make_hand(*e2, OPEN, 1.05)])     # middle finger up -> e2 locked
        self.assertIn("pinch_started", sim.kinds())
        for i in range(1, 13):                                  # move with both fingers up
            f = i / 12
            sim.step([make_hand(e2[0], e2[1] + (e4[1] - e2[1]) * f, OPEN, 1.05)])
        sim.hold(0.15, lambda: [make_hand(*e4, OPEN, 1.05)])
        sim.hold(0.4, lambda: [make_hand(*e4, OPEN, 0.3)])      # middle finger folds -> drop on e4
        self.assertEqual(sim.moves(), ["e2e4"])

    def test_thumb_does_nothing_in_two_finger_mode(self):
        sim = self.make()
        a = centre("b2")
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 0.3)])
        sim.hold(0.5, lambda: [make_hand(*a, PINCH, 0.3)])      # thumb touches index, middle folded
        self.assertNotIn("pinch_started", sim.kinds())

    def test_middle_finger_does_nothing_in_pinch_mode(self):
        sim = Sim(GestureConfig(mode="pinch"))
        a = centre("b2")
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 0.3)])
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 1.05)])
        self.assertNotIn("pinch_started", sim.kinds())

    def test_fist_does_not_pick_up(self):
        sim = self.make()
        a = centre("c3")
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 0.3)])
        # index finger folded too (short): not pointing, so a long middle finger is ignored
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 3.0, index_length=12.0)])
        self.assertNotIn("pinch_started", sim.kinds())

    def test_fist_while_holding_keeps_holding(self):
        sim = self.make()
        a, b = centre("c3"), centre("c5")
        sim.hold(0.5, lambda: [make_hand(*a, OPEN, 0.3)])
        sim.hold(PICKUP, lambda: [make_hand(*a, OPEN, 1.05)])
        sim.hold(0.3, lambda: [make_hand(*a, OPEN, 3.0, index_length=12.0)])   # unclear hand shape
        self.assertNotIn("release_started", sim.kinds())
        sim.glide(a, b, 0.3, PINCH)
        sim.hold(0.15, lambda: [hand(*b, PINCH)])
        sim.hold(0.4, lambda: [hand(*b, OPEN)])
        self.assertEqual(sim.moves(), ["c3c5"])

    def test_middle_already_up_on_arrival_must_fold_first(self):
        sim = self.make()
        a, b = centre("d2"), centre("d4")
        sim.hold(0.6, lambda: [make_hand(*a, OPEN, 1.05)])      # arrive with two fingers up
        self.assertNotIn("pinch_started", sim.kinds())
        sim.hold(0.2, lambda: [make_hand(*a, OPEN, 0.3)])       # fold ...
        sim.hold(PICKUP, lambda: [make_hand(*a, OPEN, 1.05)])   # ... raise again: now it picks up
        self.assertIn("pinch_started", sim.kinds())

    def test_ratio_is_size_independent(self):
        from checkmate.gestures import middle_finger_ratio
        small = make_hand(100, 100, OPEN, 1.0).points
        big = [(x * 3.0, y * 3.0) for x, y in small]
        self.assertAlmostEqual(middle_finger_ratio(small), middle_finger_ratio(big), places=9)
        self.assertAlmostEqual(middle_finger_ratio(small), 1.0, places=9)

    def test_messages_name_the_middle_finger(self):
        sim = self.make()
        normal_move(sim, "e2", "e4")
        text = " ".join(e.message for e in sim.events)
        self.assertIn("PICKED UP E2 (middle finger up, 1.0", text)
        self.assertIn("middle finger folded", text)
        sim.hold(0.6, lambda: [make_hand(*centre("a1"), OPEN, 0.3)])   # far jump = new hand track
        newest = lambda: sim.engine.tracks[max(sim.engine.tracks)]
        self.assertIn("A1 | CONFIRMED | POINTING", newest().status)
        sim.hold(PICKUP, lambda: [make_hand(*centre("a1"), OPEN, 1.05)])
        self.assertIn("HOLDING A1", newest().status)



class FreeMovement(unittest.TestCase):
    """Pointing and moving across the board must never pick anything up (two-finger mode)."""

    def picked(self, sim):
        return [e for e in sim.events if e.kind == "pinch_started"]

    def test_flicker_while_resting_on_a_square_picks_nothing(self):
        # Seen on the real camera: E7 picked up and dropped within 0.15 s.
        for dt in (1 / 30, 1 / 10):
            with self.subTest(fps=round(1 / dt)):
                sim = Sim(GestureConfig(mode="two_finger"), dt=dt)
                e7 = centre("e7")
                sim.hold(0.6, lambda: [make_hand(*e7, OPEN, 0.3)])
                sim.hold(0.15, lambda: [make_hand(*e7, OPEN, 1.05)])   # brief misreading
                sim.hold(0.6, lambda: [make_hand(*e7, OPEN, 0.3)])
                self.assertEqual(self.picked(sim), [])
                self.assertEqual(sim.moves(), [])

    def test_separate_flickers_do_not_add_up(self):
        sim = Sim(GestureConfig(mode="two_finger"))
        a = centre("f6")
        sim.hold(0.6, lambda: [make_hand(*a, OPEN, 0.3)])
        for _ in range(10):                                   # 0.13 s up, 1 frame in between, ...
            sim.hold(0.13, lambda: [make_hand(*a, OPEN, 1.05)])
            sim.step([make_hand(*a, OPEN, 0.7)])
        self.assertEqual(self.picked(sim), [])

    def test_raising_while_moving_picks_nothing(self):
        sim = Sim(GestureConfig(mode="two_finger"))
        a, b = centre("b2"), centre("g2")
        sim.hold(0.6, lambda: [make_hand(*a, OPEN, 0.3)])
        frames = 30
        for i in range(1, frames + 1):                      # move right, middle up half way
            x = a[0] + (b[0] - a[0]) * i / frames
            sim.step([make_hand(x, a[1], OPEN, 1.05 if i > 10 else 0.3)])
        sim.hold(0.6, lambda: [make_hand(*b, OPEN, 1.05)])   # arrive and rest, middle still up
        self.assertEqual(self.picked(sim), [])               # must fold and raise again first
        sim.hold(0.2, lambda: [make_hand(*b, OPEN, 0.3)])
        sim.hold(PICKUP, lambda: [make_hand(*b, OPEN, 1.05)])
        self.assertEqual([e.source for e in self.picked(sim)], ["g2"])

    def test_old_square_is_not_picked_after_the_finger_left_it(self):
        # The green square lags a moving finger by ~0.2 s: raising the middle finger just
        # after crossing into the next square must not pick up the square that was left.
        sim = Sim(GestureConfig(mode="two_finger"))
        a, b = centre("c3"), centre("d3")
        sim.hold(0.6, lambda: [make_hand(*a, OPEN, 0.3)])
        sim.hold(0.1, lambda: [make_hand(*b, OPEN, 0.3)])        # crossed; d3 not green yet
        sim.hold(PICKUP, lambda: [make_hand(*b, OPEN, 1.05)])
        self.assertNotIn("c3", [e.source for e in self.picked(sim)])

    def test_random_free_movement_never_locks(self):
        rng = random.Random(77)
        for dt in (1 / 30, 1 / 10):
            sim = Sim(GestureConfig(mode="two_finger"), dt=dt)
            x, y, vx, vy = 400.0, 300.0, 0.0, 0.0
            spike = 0
            max_spike = max(1, int(0.2 / dt))                # misreadings up to 0.2 s long
            steps = scaled(6000, 200000) if dt < 0.05 else scaled(2000, 60000)
            for _ in range(steps):
                if rng.random() < 0.02:                      # sometimes pause, sometimes dash
                    vx, vy = (0.0, 0.0) if rng.random() < 0.3 else (rng.gauss(0, 250), rng.gauss(0, 250))
                x = min(max(x + vx * dt + rng.gauss(0, 2), LEFT - 40), LEFT + 8 * CELL + 40)
                y = min(max(y + vy * dt + rng.gauss(0, 2), TOP - 40), TOP + 8 * CELL + 40)
                if spike:
                    ratio = rng.choice([1.05, 0.9, 0.85])            # misread as "up"
                    spike -= 1
                else:
                    ratio = rng.choice([0.3, 0.35, 0.45, 0.55, 0.65, 0.75])   # folded or in between
                    if rng.random() < 0.08:                          # next misreading after a gap
                        spike = rng.randint(1, max_spike)
                sim.step([make_hand(x, y, OPEN, ratio)])
            self.assertEqual(self.picked(sim), [], f"picked up during free movement at {1 / dt:.0f} fps")
            self.assertEqual(sim.moves(), [])


if __name__ == "__main__":
    unittest.main()
