"""People-attributes demo: hat / phone detection + gender classification.

Samples frames from a video, runs open-vocabulary YOLO-World for
person/hat/cell phone, then classifies gender on each person crop.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLOWorld
from transformers import pipeline

VIDEO = r"C:\Users\vicky\Downloads\store-aisle-detection.mp4"
N_FRAMES = 8


def sample_frames(video, n):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = {}
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames[int(i)] = frame
    cap.release()
    return frames


def main():
    frames = sample_frames(VIDEO, N_FRAMES)

    world = YOLOWorld("yolov8s-worldv2.pt")
    world.set_classes(["person", "hat", "cell phone"])
    device = 0 if torch.cuda.is_available() else -1
    gender = pipeline(
        "image-classification", model="rizvandwiki/gender-classification", device=device
    )

    counts, genders, gconf = Counter(), Counter(), {}
    for frame in frames.values():
        result = world(frame, conf=0.25, verbose=False)[0]
        names = result.names
        for box in result.boxes:
            label = names[int(box.cls[0])]
            counts[label] += 1
            if label != "person" or float(box.conf[0]) < 0.5:
                continue
            x0, y0, x1, y1 = (int(v) for v in box.xyxy[0].tolist())
            crop = frame[max(0, y0) : y1, max(0, x0) : x1]
            if crop.size == 0:
                continue
            top = gender(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))[0]
            genders[top["label"]] += 1
            gconf.setdefault(top["label"], []).append(top["score"])

    print("frames sampled:", len(frames))
    print("detections    :", dict(counts))
    print("gender        :", dict(genders))
    print("gender conf   :", {k: round(sum(v) / len(v), 3) for k, v in gconf.items()})


if __name__ == "__main__":
    main()
