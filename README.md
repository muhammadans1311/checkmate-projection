# CHECKMATE Projection

A chessboard on the desk that is played with finger gestures. An ESP32 camera looks down at the board, the laptop finds the board and the player's hand, and a simple two-finger gesture becomes a chess move such as `e2e4`. No mouse, no touchscreen and no markers on the board.

Personal project by Muhammad Ans, December 2026. The camera is the ESP32-WROVER camera module from an ELEGOO Smart Robot Car Kit V4.0, taken off the car, powered over USB and moved from the car's own Wi-Fi to the home network.

![Automatic board detection on a hand-drawn cardboard board](docs/board_detection.png)

*Automatic calibration on the real camera image: all 81 grid intersections found without clicking a single corner, every square named.*

## Highlights

- **Tested on real hardware:** ESP32-WROVER camera over home Wi-Fi at 800 x 600, automatic calibration on a hand-drawn cardboard board, moves captured with the two-finger gesture.
- **Automatic board detection** with OpenCV: line detection, robust line fitting and a homography over all 81 intersections. On 600 generated test boards it never placed a wrong grid (the previous prototype did 45 times).
- **Two-finger gesture** with MediaPipe hand tracking: point, raise the middle finger to pick up, fold it to drop. Moving the hand across the board never triggers anything.
- **Lag-free stream:** only the newest camera frame is processed, with automatic reconnect.
- **159 automated tests** against a simulated camera and generated boards with known ground truth.

**Tech stack:** Python 3.13 · OpenCV · MediaPipe Tasks (Hand Landmarker) · NumPy · ESP32-WROVER (OV2640) · MJPEG over HTTP · Windows batch launchers

## How it works

1. The ESP32-WROVER camera streams MJPEG over home Wi-Fi.
2. A background thread on the laptop reads the stream and keeps only the newest frame, so slow processing never makes the picture lag behind.
3. During calibration the board is found automatically: line segments are grouped into two families of 9 lines, and a homography over the 81 intersections maps every camera pixel to a square.
4. MediaPipe returns 21 landmarks per hand. The index fingertip is mapped to a square.
5. The gesture rules turn finger positions into a move, which is written to `data/moves.jsonl` and can also be sent over UDP.

## Making a move

1. Point at a square with the index finger until it turns green.
2. Raise the middle finger and hold it up for a moment: the square is picked up.
3. Move to the target square with both fingers up.
4. Fold the middle finger: the move is captured.

Dropping back on the same square cancels the move.

## Design decisions

| Decision | Reason |
|---|---|
| Fixed camera above the board, board found by line detection | No markers or printed patterns needed; any board with dark lines works, including a hand-drawn one. |
| Board accepted only when several frames in a row agree | One noisy frame cannot produce a calibration. A wrong grid is the worst case, because every move would land on the wrong square, so the detector waits rather than guesses. |
| Middle finger measured relative to the index finger | Works for any hand size and distance to the camera. |
| Destination locked on the first frame of folding the finger | The fingertip shifts while the finger folds; the move must not change because of that. |
| Only the newest frame is processed | Buffered old frames made the picture fall behind the real board. |
| Wi-Fi credentials in `secrets.h`, excluded from git | No credentials in the public repository. |

## Results

**15 December 2026, camera check:** 800 x 600 at about 11 fps over home Wi-Fi, average JPEG size 35 KB, median frame age 10 ms.

**16 December 2026, real setup:** the board was found automatically on the hand-drawn cardboard board (image above) and moves were captured with the two-finger gesture.

**Board detector, 600 generated boards it was never tuned on** (angle, lighting, blur, noise, hand in the picture):

| Version | Correct grid | No grid (waits for next frame) | Wrong grid | Mean point error |
|---|---|---|---|---|
| V4 prototype | 475 | 80 | 45 | 1.34 px |
| Current | 541 | 59 | 0 | 0.93 px |

## Problems and how they were solved

**1. Moving the camera from the car's own Wi-Fi to the home network.** Out of the box, the ELEGOO camera firmware only opens its own access point (192.168.4.1) for the car app, so the laptop would have to leave the home network to see the camera. Getting it onto the home Wi-Fi took several steps:

- The chip was identified with esptool (ESP32-D0WDQ6, 4 MB flash, CH340 USB serial on COM5), and a full 4 MB backup of the original flash was read before changing anything, so the camera can always be restored.
- The Wi-Fi start-up in the ELEGOO firmware was changed from access point only to access point plus station mode: the ELEGOO access point stays as a fallback and the camera also joins the home router. Built with the Arduino ESP32 core 2.0.0 (board ESP32 Wrover Module, partition scheme Huge APP).
- The Serial Monitor only showed readable output at 9600 baud. There the camera reported both networks and its new home IP address.
- A ping to the camera timed out although it was working. Testing the actual service ports (80 for the web page, 81 for the stream) showed both were reachable.
- OpenCV could not open the MJPEG stream directly. The stream is now read over HTTP in Python and the JPEG frames are cut out of it by their start and end markers. A timeout in the first Python version was fixed by changing the request headers.
- Later the Wi-Fi password was moved out of the firmware source into a separate `secrets.h` that is never uploaded.

**2. Camera suddenly not reachable (timeouts).** The router had given the camera a new IP address (.121 became .104), and the old address was hard-coded in 15 scripts. The new address was read from the Serial Monitor. Now the address is stored in one settings file, and `FIND_CAMERA.bat` scans the network for the camera and saves it.

**3. Picture lagging behind the real board.** After choosing a higher resolution on the camera's web page, the stream became slow and delayed. Cause: the web page uses resolution numbers from an older version of the camera library, so it selected a different size than it showed. A reset brought the camera back to 800 x 600, the stream reader now always processes only the newest frame, and resolution is changed with a tool that checks the frame size actually received.

**4. Finding the grid automatically took several versions.** The first version needed the four board corners to be clicked by hand, later versions needed the board area to be marked, and only V4 found the board on its own. V4 still failed on a tilted board until its limits were adjusted for perspective, and in testing it sometimes placed the grid one square off on a cardboard or table edge (45 of 600 test boards). The current detector checks that each of the 18 lines is a thin dark line and not just an edge, fits each line again on the board only, snaps it onto the line visible in the image, and refuses a grid that continues one square past the board on one side. Result: 0 wrong grids on the same 600 boards.

**5. Board not found on the first try.** In the first camera picture the board was turned by about 45°, one corner was outside the image and the light was low. With the board square to the camera, fully in view and lit by a lamp, it was found immediately.

**6. Pinch gesture felt unnatural.** Replaced by the two-finger gesture: point with the index finger, raise the middle finger to pick up, fold it to drop.

**7. Squares picked up by accident.** The log of the first real session showed the middle finger being misread as raised for a few frames while the hand only moved across the board, and one such misreading produced a move nobody made (e7 to d6). A pick-up now needs the finger clearly up for 0.25 s with the fingertip resting on its square; replaying that case at the camera's real frame rate picks up nothing.

**8. Move reset halfway.** MediaPipe's left/right label for a hand can switch between frames, and the earlier version tied a move to that label. Hands are now followed by their position instead.

**9. Grid off the board the next morning.** The board or camera had moved slightly overnight, so the saved grid no longer matched the lines. While running, the board is now checked again whenever no hand is in view, and the grid re-aligns itself after three checks agree (tested in software, not yet on the hardware).

## Hardware

| Part | Role |
|---|---|
| ESP32-WROVER camera board with OV2640, taken from the ELEGOO Smart Robot Car Kit V4.0 | Camera, powered over USB, streams MJPEG over home Wi-Fi |
| Windows 11 laptop | Image processing, hand tracking, gesture rules |
| Cardboard with a hand-drawn 8 x 8 grid | Test board |

## Software setup

1. Install Python 3.13 (64-bit) with the py launcher.
2. Run `SETUP.bat`: creates `.venv`, installs the pinned packages and downloads the MediaPipe hand model.
3. Run `SELF_TEST.bat` (no camera needed).
4. Set the camera IP in `config/settings.json` or run `FIND_CAMERA.bat`, then run `CAMERA_CHECK.bat`.
5. Run `CALIBRATE.bat`, wait for BOARD LOCKED and press S.
6. Run `RUN_CHECKMATE.bat`.

Settings, keys and troubleshooting: [docs/USER_GUIDE.md](docs/USER_GUIDE.md). Camera firmware notes: [firmware/README.md](firmware/README.md). Version history: [CHANGELOG.md](CHANGELOG.md).

## Repository structure

```
checkmate/        Python package: stream, board detector, calibration, hand tracking, gestures
checkmate/apps/   the programs behind the .bat launchers
config/           settings.json (camera IP, gesture and detector settings)
tests/            automated tests
docs/             user guide and images
firmware/         notes on the ESP32 camera firmware, secrets.example.h
models/           MediaPipe hand model (downloaded by SETUP.bat)
```

## Next steps

- Test the automatic re-alignment on the real setup.
- Replace the cardboard board with a board projected onto the desk by a mini projector.
- Connect the moves to a chess engine that checks them and plays the reply.

## License

MIT. The MediaPipe hand model is by Google under the Apache License 2.0, see [models/README.md](models/README.md).
