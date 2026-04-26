# rust-uav-target-lock

Rust MVP for UAV-style visual target lock. The app reads a webcam or video file, runs a YOLO ONNX detector, lets you choose one object, tracks that object across frames, draws a lock overlay, and prints mock yaw/pitch/forward commands.

This project is for vision and tracking experiments only. It does not control a real UAV.

## Highlights

- Rust-first target lock pipeline.
- YOLO ONNX inference through `ort`.
- OpenCV video input, display, optical flow, and overlay drawing.
- Manual target selection from detected objects.
- Lightweight multi-object memory to reduce target switching when multiple similar vehicles are visible.
- Short-horizon prediction for brief detection misses.
- Mock UAV command output for simulator/prototyping work.

## Screenshots

Initial object selection:

![Initial object selection](ref_pics/1_object_choose.png)

Target lock overlay:

![Target lock overlay](ref_pics/2_object_lock.png)

Occlusion and blind-zone tracking case:

![Occlusion case](ref_pics/3_occlusion_case.png)

## Requirements

- Rust stable toolchain.
- OpenCV development package.
- LLVM/clang for the Rust OpenCV bindings.
- YOLO ONNX model at `models/yolov8n.onnx`.

On Windows, this repo is set up to work with vcpkg:

```powershell
D:\USER_PATH_NAME\vcpkg\bootstrap-vcpkg.bat
D:\USER_PATH_NAME\vcpkg\vcpkg.exe install --triplet x64-windows --x-manifest-root . --x-install-root .\vcpkg_installed
```

If LLVM is not in the default helper-script path, set:

```powershell
$env:LLVM_ROOT = "D:\path\to\LLVM"
```

## Model

Place the YOLO model here:

```text
models/yolov8n.onnx
```

Example source:

```text
https://huggingface.co/webml/yolov8n/resolve/main/onnx/yolov8n.onnx
```

## Run

Use the helper script:

```powershell
.\scripts\run.ps1 -Release -Video .\examples\uav_drone_traffic_sample.mp4
.\scripts\run.ps1 -Release -Webcam 0
```

When objects are detected, enter the target number in the terminal. Press `q` or `Esc` to quit the video window.

Auto-select the object closest to the frame center:

```powershell
.\scripts\run.ps1 -Release -Video .\examples\uav_drone_traffic_sample.mp4 -AutoSelect
```

Run without a YOLO model using synthetic detections:

```powershell
.\scripts\run.ps1 -Release -Video .\examples\uav_drone_traffic_sample.mp4 -MockDetector
```

## Direct Cargo Run

If OpenCV and LLVM environment variables are already configured:

```powershell
cargo run --release --bin rust-uav-target-lock -- --config configs/config.toml --video .\examples\uav_drone_traffic_sample.mp4
```

## Safety

The printed control commands are mock outputs. Do not connect this project to real UAV hardware without simulator validation, geofencing, manual override, failsafe logic, and human supervision.
