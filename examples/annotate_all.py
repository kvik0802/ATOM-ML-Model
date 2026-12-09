"""Annotate every sample video into C:\\Users\\vicky\\Desktop\\atom_detection."""
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

ROOT = Path(r"C:\Users\vicky\Downloads\sample-videos-master\sample-videos-master")
OUT = Path(r"C:\Users\vicky\Desktop\atom_detection")
TMP = OUT / "_tmp"


def main():
    videos = sorted(ROOT.glob("*.mp4")) + sorted((ROOT / "asl_gestures").glob("*.mkv"))
    model = YOLO("yolo11m.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(videos)

    for n, video in enumerate(videos, 1):
        start = time.time()
        shutil.rmtree(TMP, ignore_errors=True)
        try:
            for _ in model(
                source=str(video),
                save=True,
                project=str(OUT),
                name="_tmp",
                exist_ok=True,
                conf=0.4,
                imgsz=960,
                device=0,
                verbose=False,
                stream=True,
            ):
                pass
            produced = [p for p in TMP.glob("*") if p.is_file()]
            if not produced:
                print(f"[{n}/{total}] {video.name}: no output", flush=True)
                continue
            dst = OUT / f"{video.stem}.avi"
            dst.unlink(missing_ok=True)
            shutil.move(str(produced[-1]), dst)
            print(f"[{n}/{total}] {video.name} -> {dst.name} ({time.time() - start:.0f}s)", flush=True)
        except Exception as exc:
            print(f"[{n}/{total}] {video.name} FAILED: {type(exc).__name__}: {exc}", flush=True)

    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
