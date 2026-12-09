"""Annotate a video with person/hat/phone boxes + per-track gender labels.

Tracks people with YOLO-World so each person gets one stable ID, classifies
gender once per track, and writes an annotated MP4.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from PIL import Image
from transformers import pipeline
from ultralytics import YOLOWorld

VIDEO = r"C:\Users\vicky\Downloads\store-aisle-detection.mp4"
OUT = Path(r"C:\Users\vicky\Desktop\atom_detection\store-aisle-detection-people-attrs.mp4")
COLORS = {"person": (0, 255, 0), "hat": (255, 128, 0), "cell phone": (0, 0, 255)}


def main():
    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(["person", "hat", "cell phone"])
    gender = pipeline("image-classification", model="rizvandwiki/gender-classification", device=0)

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    gcache, counts = {}, Counter()

    for r in model.track(source=VIDEO, persist=True, stream=True, conf=0.3,
                         imgsz=960, device=0, verbose=False):
        frame = r.orig_img.copy()
        names = r.names
        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
        for box, tid in zip(r.boxes, ids):
            label = names[int(box.cls[0])]
            counts[label] += 1
            x0, y0, x1, y1 = (int(v) for v in box.xyxy[0].tolist())
            color = COLORS.get(label, (200, 200, 200))
            text = f"{label} {float(box.conf[0]):.2f}"
            if label == "person" and tid is not None:
                if tid not in gcache:
                    crop = frame[max(0, y0):y1, max(0, x0):x1]
                    gcache[tid] = "?"
                    if crop.size:
                        try:
                            top = gender(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))[0]
                            gcache[tid] = top["label"]
                        except Exception:
                            pass
                text += f" {gcache[tid]}"
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            cv2.putText(frame, text, (x0, max(12, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    print("detections  :", dict(counts))
    print("gender      :", dict(Counter(gcache.values())))
    print("people tracks:", len(gcache))
    print("saved       :", OUT, "|", round(OUT.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
