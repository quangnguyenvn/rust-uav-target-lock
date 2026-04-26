# Architecture

`rust-uav-target-lock` is a small CPU-first visual target-lock demo.

```text
VideoCapture -> Detector -> SimpleTracker -> TargetSelection -> VisualServo -> Overlay + Logs
```

## Modules

- `video`: webcam and video-file input through OpenCV.
- `detector`: stable detector trait plus YOLO ONNX implementation shell.
- `tracker`: lightweight IoU or center-distance association.
- `control`: visual-servo style mock UAV command generation.
- `overlay`: OpenCV drawing for bounding boxes, crosshair, target offset, and command text.
- `types`: shared domain structs.

## Detection Boundary

The detector returns plain `Detection` values. This keeps ONNX output parsing independent from target tracking and control. Real YOLO postprocessing can evolve from a placeholder parser to model-specific parsers without changing the downstream code.

## Safety Boundary

The control module only computes mock commands. It does not send MAVLink, PWM, serial, network, or flight-controller commands.

