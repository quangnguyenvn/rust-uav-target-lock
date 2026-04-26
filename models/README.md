# Models

Place a YOLO ONNX model here:

```text
models/yolov8n.onnx
```

The detector loads this model through ONNX Runtime. YOLO output parsing is isolated in `src/detector/postprocess.rs` so YOLOv5, YOLOv8, YOLOv11, or custom exports can be supported without changing the rest of the application.

One small test model:

```text
https://huggingface.co/webml/yolov8n/resolve/main/onnx/yolov8n.onnx
```

Large model files are ignored by git.
