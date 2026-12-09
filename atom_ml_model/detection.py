"""Object detection specialist (YOLO) used by ATOM.detect()."""
from __future__ import annotations

from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class DetectionModel:
    """Thin wrapper over ultralytics YOLO for images and videos.

    Images return a flat list of detections:
        [{"box": [...], "label": "dog", "confidence": 0.81}]
    Videos return one entry per sampled frame:
        [{"frame": 0, "t": 0.0, "detections": [...]}]
    """

    def __init__(self, model: str = "yolo11n.pt", device: str = "cpu",
                 conf: float = 0.25, frame_stride: int = 10):
        self.model = model
        self.device = device
        self.conf = conf
        self.frame_stride = frame_stride

    def _load(self):
        from ultralytics import YOLO

        self.model_ = YOLO(self.model)
        return self

    @staticmethod
    def _rows(results):
        out = []
        for result in results:
            names = result.names
            for box in result.boxes:
                out.append(
                    {
                        "box": [round(v, 1) for v in box.xyxy[0].tolist()],
                        "label": names[int(box.cls[0])],
                        "confidence": round(float(box.conf[0]), 3),
                    }
                )
        return out

    def _fps(self, path):
        try:
            import cv2

            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            return fps
        except Exception:
            return 30.0

    def _predict_video(self, path, device):
        fps = self._fps(path)
        frames = []
        stream = self.model_(path, device=device, conf=self.conf, verbose=False, stream=True)
        for i, result in enumerate(stream):
            if i % self.frame_stride:
                continue
            dets = self._rows([result])
            if dets:
                frames.append({"frame": i, "t": round(i / fps, 2), "detections": dets})
        return frames

    def predict(self, X):
        if not hasattr(self, "model_"):
            self._load()
        device = 0 if self.device == "cuda" else "cpu"
        path = str(X)
        if Path(path).suffix.lower() in VIDEO_EXTS:
            return self._predict_video(path, device)
        return self._rows(self.model_(path, device=device, conf=self.conf, verbose=False))
