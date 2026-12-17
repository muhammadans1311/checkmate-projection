# Changelog

## 1.2.1 - 17 December 2026: hand model downloaded during setup

- The MediaPipe hand model is no longer stored in the repository. `SETUP.bat` downloads it from
  Google's official address (`python -m checkmate get-model`) and checks that the file really is
  a hand model before saving it. An interrupted download never leaves a broken file behind.

## 1.2.0 - 16 December 2026: the grid follows the board

The next morning the saved grid was off the board lines: the board or camera had moved a few
millimetres overnight, and a saved calibration cannot notice that.

- **Auto-align** (`calibration.auto_align`, on by default): while CHECKMATE runs, the board
  is re-found about once a second (`auto_align_interval_s`) with the same line detector as
  CALIBRATE, in a background thread so the camera view does not stutter.
- It only looks while no hand is in view and no move is in progress; a hand appearing
  restarts the count, so the grid never changes in the middle of a move.
- The grid is moved only after 3 checks in a row agree (`auto_align_confirmations`) and the
  board moved at least 1.5 px (`auto_align_min_shift_px`). Square names keep their corners.
- The camera window shows "GRID RE-ALIGNED - board moved N px"; the new grid is saved to the
  calibration file (`auto_align_save`), the old one kept as calibration.previous.json.
- Tests: moved and turned boards (up to 50 px, 4 degrees), square names unchanged after
  re-aligning, 3 agreeing checks needed, still board changes nothing, no checks with a hand
  in view or during a move, a hand in between restarts the count, no board in the picture
  changes nothing, switched off, not saved when saving is off, real background thread.

## 1.1.1 - 16 December 2026: free movement is always free

Found in the log of the first real session: while the hand moved across the board, the middle
finger was sometimes misread as "up" for a moment, which picked up a square (E7 -> D6 was
published within 0.6 s; C7 was picked up and dropped within 0.17 s). A fast-moving finger could
also pick up the square it had just left, because the green square lags the fingertip.

- A pick-up now needs the middle finger clearly up for 0.25 s **and** 3 camera frames
  (`gestures.pickup_confirm_seconds` / `pickup_confirm_frames`), with any frame that is not
  clearly up restarting the wait, so separate misreadings cannot add up.
- The fingertip must be resting on the green square it is in for the whole wait. Raising
  the middle finger while still moving picks up nothing (fold and raise again once resting).
- The pick-up message shows the middle-finger number, e.g. `PICKED UP E2 (middle finger up, 0.97)`.
- New tests: the E7 case at 30 and 10 fps, flickers that do not add up, raising while moving,
  the lagging-square case, and a random free-movement run (hundreds of thousands of frames
  with misreadings up to 0.2 s long) that must never pick anything up.

## 1.1.0 - 16 December 2026: two-finger gesture

- **New default gesture** (`gestures.mode = "two_finger"`): point with the index finger;
  raise the middle finger to pick up the square; move with both fingers up; fold the middle
  finger to drop. Same safety rules as before (square must be green first, destination locks
  the moment the middle finger starts folding, same-square drop cancels, one hand at a time).
- "Middle finger up" is measured as middle-finger length / index-finger length, so hand size
  and distance from the camera do not matter. A hand with the index finger folded (fist) is
  ignored instead of being read as a gesture.
- The pinch gesture is still available: `gestures.mode = "pinch"`.
- New **HAND_TEST.bat**: live middle-finger number and state for tuning.
- On-screen texts: HOLDING / DROPPING / POINTING / TWO FINGERS.
- Tests: every gesture scenario and both fuzz runs now run in both modes, plus new two-finger
  rules (e2 → e4 exactly as described, thumb ignored in two-finger mode, fist ignored,
  middle finger already up on arrival, size independence) and end-to-end in both modes.
- **Not yet checked on a real hand:** the 0.80 / 0.60 switch points come from normal hand
  proportions. HAND_TEST.bat shows the real numbers for a given hand.

## 1.0.0 - 15 December 2026: clean rebuild

Rebuilt the earlier prototype scripts (separate camera, calibration and gesture scripts, V3 to V6)
into one package with one settings file, one calibration format, Windows launchers and an
automated test suite.

### Fixes

- **Camera IP in one place.** It was hard-coded in 15 scripts. Now only `config/settings.json`;
  `FIND_CAMERA.bat` finds the camera on the network and updates it.
- **Lag removed.** The stream is read in the background and only the newest frame is processed,
  so slow processing can no longer make the picture fall behind.
- **Automatic reconnect** when the camera restarts or Wi-Fi drops, with a clear on-screen message.
- **One calibration format** used by calibration and by gesture tracking (V6 still read the old file).
- **Calibration save was easy to miss.** S (and every key) now also works from the console window,
  and the file is re-read and validated right after saving, with a preview picture.
- **Mirroring kept consistent.** The calibration records whether the image was mirrored; RUN refuses
  a mismatch instead of silently mapping to wrong squares.
- **Hands followed by position**, not by MediaPipe's Left/Right label, which can flip between frames
  and used to reset a move half-way. Hands are named "Hand 1", "Hand 2".
- **Crash fix:** drawing the grid passed a non-contiguous array to OpenCV, which raises an error.
- **Resolution setting by real frame size.** The camera web page uses outdated numbers;
  `camera-settings` verifies the size actually received.
- **Settings checked on start:** a typo or wrong value names the exact setting.

### Board detector improvements (measured against known ground truth)

Hold-out test on 600 random synthetic scenes the detector was never tuned on
(angles, lighting, blur, noise, hand occlusion, hand-drawn lines, table lines):

| | correct grid | no grid (waits for next frame) | **wrong grid** | mean point error |
|---|---|---|---|---|
| V4 (previous prototype) | 475 | 80 | **45** | 1.34 px |
| 1.0 | 541 | 59 | **0** | 0.93 px |

A wrong grid is the dangerous case: every fingertip then lands on the wrong square. In V4 it was
mostly a shift by one square onto a cardboard or table edge. V4's own self-test had this too:
its board 4 is one row off, but the test only checked that 81 points came back.

- Every one of the 18 lines must be a real thin dark line, not an edge between two surfaces.
- The grid must not continue one square further on just one side (a sign of a shifted board).
- Lines are refitted on the board part only (robust fit), then snapped onto the dark ridge actually
  visible in the image, which fixes tilted fits on wavy or faint lines.
- Line angle tolerance 22° → 30° so boards seen at a steeper angle are found.
- Trade-off, by design: when something lines up exactly one square beyond the board on one side,
  the board is refused, with that reason shown on screen, instead of guessed.

### Added

- Projector output: square board centred on black, never stretched; during calibration a
  white-board/dark-line pattern that the detector finds reliably.
- Moves published to `data/moves.jsonl` and optionally over UDP, for a future chess-app bridge.
- Board orientation keys (R rotate, M mirror), saved to settings.
- Automated test suite (`SELF_TEST.bat`, `self-test --full`).
