# rust-uav-target-lock

Lightweight Rust MVP for UAV-style visual target lock. It reads frames from a webcam or video file, runs a YOLO ONNX detector, selects one target, tracks it with simple association, draws a visual lock overlay, and prints mock UAV control commands.

This project does not control a real UAV.

## Why Rust for UAV and Edge Vision

Rust is a strong fit for UAV-adjacent edge software because it gives predictable performance, explicit error handling, memory safety without a garbage collector, and good deployment ergonomics for small Linux systems. This MVP keeps the computer vision path simple while leaving room for simulator integration and flight-stack bridges later.

## Features

- Rust-first implementation.
- ONNX Runtime via the `ort` crate.
- OpenCV only for capture, display, resizing, color conversion, and overlay drawing.
- Webcam input with `--webcam 0`.
- Video-file input with `--video examples/demo.mp4`.
- COCO object classes by default via YOLOv8n ONNX.
- Terminal object selection before tracking.
- Optional auto-select mode that locks the detection closest to frame center.
- Lightweight tracking using center-distance or IoU matching.
- Frame-center crosshair, target line, bounding box, class, confidence, and track ID.
- Mock yaw, pitch, and forward/backward command generation.
- Terminal command logging every N frames.

## Quick Start

Install system dependencies for OpenCV as required by your platform, then place a YOLO ONNX model at `models/yolov8n.onnx`.

On Windows, the recommended setup is:

```powershell
# Install or clone vcpkg somewhere outside the repo, for example D:\Drogon\vcpkg.
D:\Drogon\vcpkg\bootstrap-vcpkg.bat
D:\Drogon\vcpkg\vcpkg.exe install --triplet x64-windows --x-manifest-root . --x-install-root .\vcpkg_installed

# Install LLVM/clang and set LLVM_ROOT if it is not in the default helper-script location.
$env:LLVM_ROOT = "D:\path\to\LLVM"
```

Download a YOLOv8n ONNX model into `models/yolov8n.onnx`. One small test model is available from:

```text
https://huggingface.co/webml/yolov8n/resolve/main/onnx/yolov8n.onnx
```

Run with the PowerShell helper:

```powershell
.\scripts\run.ps1 -Release -Webcam 0
.\scripts\run.ps1 -Release -Video D:\path\to\your-video.mp4
```

Or run directly after setting the OpenCV/LLVM environment variables:

```bash
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --video examples/demo.mp4
```

Press `q` or `Esc` to quit the display window.

Default flow:

1. The program scans frames until it detects objects.
2. It prints numbered options in the terminal.
3. Enter a number, for example `1`.
4. The OpenCV window opens and tracks that selected object with a highlighted box.

For the older center-lock behavior:

```powershell
.\scripts\run.ps1 -Release -Video D:\path\to\your-video.mp4 -AutoSelect
```

For a very lightweight first test without a YOLO model, use the synthetic detector:

```bash
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --video examples/demo.mp4 --mock-detector
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --webcam 0 --mock-detector
```

This validates video input, display, tracking, target lock overlay, target offset math, and mock UAV command logging before model setup.

### OpenCV Notes

The Rust `opencv` crate binds to an installed OpenCV development package. On Windows, the usual routes are vcpkg or a prebuilt OpenCV SDK:

If CMake cannot find `OpenCVConfig.cmake` or `opencv-config.cmake`, set `OpenCV_DIR` or `CMAKE_PREFIX_PATH` to the OpenCV install directory before running Cargo. On recent Visual Studio Build Tools, the `opencv` crate also needs LLVM/clang; set `CLANG_PATH` and `LIBCLANG_PATH` if clang is not discoverable from `PATH`.

## Model Setup

Place a YOLO ONNX model at:

```text
models/yolov8n.onnx
```

The detector loads the ONNX model and performs basic image preprocessing. `src/detector/postprocess.rs` supports common YOLOv8/YOLOv11 `[1, attrs, anchors]`, YOLOv5-style `[1, anchors, attrs]`, and simple graph-level NMS output rows.

## Architecture

```text
src/
  main.rs
  config.rs
  video.rs
  detector/
    mod.rs
    yolo.rs
    postprocess.rs
  tracker/
    mod.rs
    simple_tracker.rs
  control/
    mod.rs
    visual_servo.rs
  overlay.rs
  types.rs
```

Runtime flow:

```text
OpenCV VideoCapture
  -> YOLO ONNX Detector
  -> Simple Tracker
  -> Target Selection
  -> Visual Servo Mock Control
  -> OpenCV Overlay + Terminal Logs
```

## Demo Commands

```bash
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --video examples/demo.mp4
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --webcam 0
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --video examples/demo.mp4 --mock-detector
```

## Limitations

- No RTSP input in the first MVP.
- Target selection is terminal-based, not mouse-click based yet.
- No Kalman filtering or smoothing yet.
- No real MAVLink, PX4, ArduPilot, serial, network, or UAV control output.
- CPU-first design; no GPU requirement or GPU optimization.

## Roadmap

- Mouse click target selection.
- RTSP input.
- MAVLink mock bridge.
- PX4/ArduPilot SITL demo.
- Kalman filter smoothing.
- YOLOv5/v8/v11 parser options.
- Edge device benchmark.

## Safety Disclaimer

This project only generates mock UAV control commands. It must not be connected to a real UAV without simulator validation, geofencing, manual override, failsafe logic, and human supervision.
