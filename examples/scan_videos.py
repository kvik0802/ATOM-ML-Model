"""Quick scan: sample a few frames per video and report what YOLO detects."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"C:\Users\vicky\Downloads\sample-videos-master\sample-videos-master")
N = 5


def main():
    videos = sorted(ROOT.glob("*.mp4")) + sorted((ROOT / "asl_gestures").glob("*.mkv"))
    model = YOLO("yolo11m.pt")
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        counts = Counter()
        for i in np.linspace(0, max(total - 1, 0), N).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                continue
            result = model(frame, conf=0.4, imgsz=960, device=0, verbose=False)[0]
            for box in result.boxes:
                counts[result.names[int(box.cls[0])]] += 1
        cap.release()
        top = ", ".join(f"{k} x{v}" for k, v in counts.most_common(5)) or "nothing detected"
        print(f"{video.name:45s} -> {top}", flush=True)


if __name__ == "__main__":
    main()
