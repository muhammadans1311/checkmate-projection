# ESP32 camera firmware

The camera runs ELEGOO's `ESP32_CameraServer_AP_20210107` firmware from the ELEGOO Smart Robot
Car Kit V4.0 download package (access point plus home Wi-Fi). The firmware source is ELEGOO's and
is not included here; get it from the kit's official download page.

## Only change made

The home Wi-Fi name and password were written directly in `CameraWebServer_AP.cpp`. They were moved
into a separate `secrets.h`, which is never committed (see `.gitignore`):

1. In `CameraWebServer_AP.cpp`, replace the Wi-Fi name/password lines with `#include "secrets.h"`.
2. Copy `secrets.example.h` from this folder next to the `.ino` as `secrets.h` and fill it in.

## Build settings (known good)

| Setting | Value |
|---|---|
| Arduino ESP32 core | 2.0.0 |
| Board | ESP32 Wrover Module |
| Partition scheme | Huge APP (3MB No OTA/1MB SPIFFS) |
| Serial Monitor | 9600 baud |

After a reset the Serial Monitor prints the camera's IP address on the home network. The firmware
starts the camera at 800 × 600 (`FRAMESIZE_SVGA`). Its web page uses resolution numbers from an
older camera library; `python -m checkmate camera-settings` sets the resolution by checking the
real frame size instead.
