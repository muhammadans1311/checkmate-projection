# CHECKMATE Projection: user guide (Windows)

Turns a desk into an interactive chessboard: the ESP32 camera watches the board, the laptop
finds your fingertip with MediaPipe, and a point → pick up → move → drop gesture becomes a move
such as `e2e4`. The CHECKMATE chess app stays in charge of the rules; this project only
reports what the player did.

---

## 1. First-time setup (about 10 minutes)

1. **Download** the repository (Code → Download ZIP, or `git clone`) to a simple folder, e.g. `D:\checkmate-projection`.
2. Double-click **`SETUP.bat`**. It creates this project's own Python environment
   (`.venv`), installs the exact, tested package versions and downloads the MediaPipe hand
   model. Needs Python 3.13 and internet.
3. Double-click **`SELF_TEST.bat`**. Checks the installation and runs the offline tests
   (one to two minutes, no camera needed). It must end with `SELF-TEST PASSED`.
4. Power the camera, then double-click **`CAMERA_CHECK.bat`**. You should see the live
   picture and a result such as `Resolution: 800x600`, `Frame rate: 12 fps`.
   *No frames?* → run **`FIND_CAMERA.bat`** (finds the camera's new IP and saves it), then try again.
5. Put the board in view, light on, hands away. Double-click **`CALIBRATE.bat`**.
   Wait for **BOARD LOCKED**, then press **S** (in the camera window *or* the console window).
6. Double-click **`RUN_CHECKMATE.bat`**. Play.

## 2. Every day

`RUN_CHECKMATE.bat`. That's it. Run `CALIBRATE.bat` again only if the camera or board moved,
or after changing the camera resolution.

## Board moved? The grid follows it

While `RUN_CHECKMATE.bat` runs, it re-checks where the board is about once a second
whenever no hand is in view and no move is in progress. If the board or the camera has
moved (even a few millimetres), the grid re-aligns by itself after 3 checks in a row agree,
the camera window shows **GRID RE-ALIGNED**, and the new grid is saved to
`data/calibration.json` (the old one is kept as `calibration.previous.json`).
So after moving things, just take your hand out of view for a few seconds.
Switch it off with `"auto_align": false` under `calibration` in `config/settings.json`.
You still need `CALIBRATE.bat` once to set up a new board.

## 3. Making a move

Example: e2 → e4.

1. **Point** at e2 with your index finger (other fingers folded). Wait until the square
   turns **green** (confirmed, ~0.2 s).
2. **Raise your middle finger** next to the index finger and keep it up for a moment
   (¼ s). e2 is picked up: it turns **magenta** (source).
3. Keep **both fingers up** and move to e4. The target shows in **cyan**.
4. Pause briefly, then **fold the middle finger** back down. e4 is locked the moment the
   middle finger starts folding, so the hand shifting while it folds does not change it.

**Free movement is always free.** While you only point (middle finger folded), nothing is
ever picked up, wherever your hand goes. A pick-up needs the fingertip resting on its green
square *and* the middle finger clearly up for ¼ s; a brief misreading, or raising it while
your hand is still moving, picks up nothing.

The console prints `GESTURE MOVE CAPTURED: Hand 1: E2 -> E4 [e2e4]`.
Dropping on the same square, losing the hand, or raising the middle finger before the square
is green all cancel safely (if the middle finger was already up, fold it and raise it again).
Only one hand can own a move at a time.

**`HAND_TEST.bat`** shows the live "middle" number for your hand: about 1.0 with the middle
finger up, well below 0.6 when it is folded. The switch points are `gestures.middle_up_ratio`
(0.80) and `gestures.middle_down_ratio` (0.60) in `config/settings.json`.

**Prefer the old pinch?** Set `"mode": "pinch"` under `gestures` in `config/settings.json`:
pinch thumb and index together to pick up, open them to drop.

## 4. Keys

| Window | Key | Action |
|---|---|---|
| Calibration | **S** | save (once locked) |
| | **R** | restart the search |
| | **D** | diagnostics on/off |
| | **Q** / Esc | quit without saving |
| Run | **Q** / Esc | quit |
| | **G** | grid overlay on/off |
| | **L** | square names on/off |
| | **R** | rotate square names 90° (saved) |
| | **M** | mirror square names a↔h (saved) |
| | **S** | save a snapshot to `data\snapshots` |
| | **P** | projector window on/off |

Keys work when the OpenCV window is focused **and** when the console window is focused.

## 5. Folder layout

```
checkmate-projection\
  SETUP.bat  SELF_TEST.bat  CAMERA_CHECK.bat  FIND_CAMERA.bat  CALIBRATE.bat  RUN_CHECKMATE.bat
  HAND_TEST.bat
  config\settings.json      <- the ONE settings file (camera IP etc.)
  checkmate\                <- the program (Python package)
    stream.py               camera stream reader (always the newest frame, auto-reconnect)
    camera_api.py           camera control: status, resolution, network search
    grid_detector.py        automatic 8x8 board finder
    calibration.py          calibration file: save, load, check, square lookup
    board.py                square names (a8 ... h1) and board orientation
    hands.py                MediaPipe hand landmarks
    gestures.py             pick up / move / drop rules (two-finger or pinch)
    board_follow.py         re-aligns the grid while running if the board moved
    events.py               where moves are published (moves.jsonl, optional UDP)
    projector.py            projector picture (board centred on black)
    apps\                   the programs behind the .bat files
  models\hand_landmarker.task   MediaPipe hand model (downloaded by SETUP.bat)
  data\                     your calibration, moves log, snapshots, logs (created as you go)
  firmware\                 notes on the ESP32 camera firmware (see firmware\README.md)
  tests\                    the automated test suite
  docs\                     this guide and images
```

Every program finds its files from the project folder, so it does not matter where it is
started from.

## 6. Settings (`config\settings.json`)

Open with Notepad. A typo is reported by name when any program starts, e.g.
`Unknown setting 'camera.hots'. Did you mean 'host'?`

| Setting | Meaning |
|---|---|
| `camera.host` | camera IP (FIND_CAMERA.bat updates it) |
| `camera.mirror_horizontal` | mirror the image; the calibration remembers this, keep it unchanged afterwards |
| `camera.resolution_on_connect` | `null` = leave the camera as it is; or `"SVGA"`, `"XGA"`... set on every start |
| `board.a8_corner` / `board.h8_corner` | which camera-image corner is a8 / h8 (R and M keys change these) |
| `calibration.stable_detections_required` | how many agreeing detections before the board locks (6) |
| `gestures.mode` | `"two_finger"` (index points, middle finger up = holding) or `"pinch"` |
| `gestures.middle_up_ratio` / `middle_down_ratio` | middle finger counts as up at ≥ 0.80, folded at ≤ 0.60 (see HAND_TEST.bat) |
| `gestures.pickup_confirm_seconds` / `_frames` | how long the middle finger must stay up to pick up (0.25 s and 3 frames) |
| `gestures.*` (others) | timing and pinch thresholds, identical to the V6 values |
| `events.udp_enabled` | also send each move as a UDP message to `udp_host:udp_port` |
| `projector.*` | projector window position/size, board size (`board_fraction`) |
| `detector.*` | board-detector tuning; leave as is unless a test shows a need |

## 7. Camera speed and resolution

The OV2640 camera can do up to 1600×1200, but over Wi-Fi big frames mean few frames per second.
The camera **always starts at 800×600** (the firmware sets it on every boot).

*Lag* (the picture running behind) is already removed: the program always processes the newest
frame and drops older ones. *Frame rate* depends on resolution and Wi-Fi.

To try a higher resolution (close CHECKMATE first; the stream allows one viewer):

```
.venv\Scripts\python.exe -m checkmate camera-settings --resolution XGA
.venv\Scripts\python.exe -m checkmate camera-check
```

If the frame rate is still good, make it permanent with `--make-default`, then **run CALIBRATE.bat
again**. Smaller, faster frames: `--quality 15` (a HIGHER number means more compression).

Do not use the resolution menu on the camera's own web page: it was written for an older camera
library, so its numbers very likely point to different sizes in this firmware (its "UXGA" entry
would give 1024×768). `camera-settings` checks the real
frame size coming back from the camera and uses whichever number is right.

## 8. Moves for the CHECKMATE app

Each captured move is appended to `data\moves.jsonl`:

```json
{"type": "move_candidate", "uci": "e2e4", "from": "e2", "to": "e4", "hand": "Hand 1", "time": "...", "note": "..."}
```

With `events.udp_enabled: true` the same text is sent as a UDP datagram to `127.0.0.1:47800`.
These are *candidates*: the CHECKMATE app must check legality. The bridge into the CHECKMATE app
itself is not built yet.

## 9. Projector (implemented, not yet tested with a projector)

Set `projector.enabled` to `true` and `projector.window_x` to the left edge of the projector
display (1920 if it sits to the right of a 1920-wide laptop screen). CALIBRATE then projects a
white board with dark lines, which the detector finds reliably, so the camera is calibrated
against the projected board itself. RUN shows the board on black with the highlighted squares.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `timed out` / no frames | Camera powered? Laptop on the same Wi-Fi? Run **FIND_CAMERA.bat** (IP changes after a router/camera restart). Close any browser tab or other program using the stream: it serves **one viewer** at a time. |
| IP keeps changing | In the router (normally http://192.168.0.1) give the camera a fixed address (DHCP reservation). |
| Slow / laggy | See section 7. Keep the camera close to the router. |
| Calibration never locks | The window shows the reason, e.g. *"vertical line 1 is not a drawn line"* (a hand or object covers it, or the edge is outside the picture) or *"a dark line one square beyond the top edge"* (something lines up with the board: move it). More light helps. The camera should look down at the board: the far edge should appear at least ~60% as wide as the near edge. |
| Pressing S does nothing | It now works from the console too. The board must be **locked** first (6/6). |
| Square names wrong way round | In RUN press **R** (rotate) or **M** (mirror) until the board window matches; it is saved. |
| `Corrupt JPEG data: ... extraneous bytes` | Harmless: a damaged frame from Wi-Fi was skipped. |
| `W0000 ... inference_feedback_manager` lines at start | Harmless MediaPipe start-up messages. |
| `calibration was made with camera.mirror_horizontal = ...` | Set `mirror_horizontal` back to the value named, or calibrate again. |
| `camera now sends 1280x720 ... different image shape` | Resolution changed to a different shape: run CALIBRATE.bat again. |
| Anything else | The full error is in `data\logs\checkmate.log`. |

## 11. More commands

Run from this folder (`.venv\Scripts\python.exe -m checkmate <command> --help` explains each):

| Command | Purpose |
|---|---|
| `hand-test` | hand tracking only (**HAND_TEST.bat**), shows the middle-finger number (or pinch ratio), no calibration needed |
| `camera-settings` | show or change resolution and JPEG quality |
| `validate-calibration` | re-check the saved calibration (all 64 squares) |
| `import-calibration FILE` | convert an older calibration (V4 `board_calibration_auto.json` or the old `board_calibration.json`) |
| `calibrate --auto-save` | save automatically as soon as the board locks |
| `self-test --full` | the large randomized test run (several minutes) |
| `info` | versions, paths, calibration status |
| `get-model` | download the MediaPipe hand model if it is missing |

## 12. What is and is not verified

Verified by automated tests (see `tests\`): stream parsing and reconnecting against a simulated
ESP32, resolution setting with both camera-number schemes, network search, board detection on
synthetic boards (angles, lighting, blur, occlusion, hand-drawn lines) with **no wrong-grid locks**,
calibration save/load/validation including a real calibration file from the earlier prototype, all 8 board
orientations, the full V6 gesture rules plus randomized fuzzing, move publishing, and an
end-to-end run (frame → calibration → scripted hand → `e2e4`). All windowed programs were run
against a simulated camera.

Tested on the real hardware (ESP32-WROVER camera, cardboard 8×8 board, Windows 11): camera
stream, automatic calibration, two-finger moves. Not yet tested on hardware: the automatic
re-alignment (1.2.0), the projector output, and a connection to a chess app (not built).
