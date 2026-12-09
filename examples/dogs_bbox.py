"""Dogs bbox-crop experiment: does cropping the dog help over full images?

Full-image ResNet50 features + logistic regression scored 0.815 on 12k/2k.
This script crops each image to its annotated bounding box (10% margin)
before extracting features, keeping everything else identical.
"""
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from atom_ml_model.estimators import _normalize

BASE = Path(r"C:\Users\vicky\Downloads\ml\cv")
IMG_ROOT = BASE / "images" / "Images"
ANN_ROOT = BASE / "annotation" / "Annotation"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 128


def list_paths(mat):
    return [str(IMG_ROOT / str(row[0][0])) for row in mat["file_list"]]


def bbox_for(path):
    p = Path(path)
    ann = ANN_ROOT / p.parent.name / p.stem
    try:
        root = ET.parse(ann).getroot()
        bb = root.find(".//bndbox")
        return tuple(int(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
    except Exception:
        return None


def load_crop(path):
    img = Image.open(path).convert("RGB")
    bb = bbox_for(path)
    if bb:
        x0, y0, x1, y1 = bb
        w, h = img.size
        mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        img = img.crop(
            (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))
        )
    img = img.resize((SIZE, SIZE))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def main():
    rng = np.random.default_rng(0)
    tr = list(rng.choice(list_paths(sio.loadmat(BASE / "lists" / "train_list.mat")), 12000, replace=False))
    te = list(rng.choice(list_paths(sio.loadmat(BASE / "lists" / "test_list.mat")), 2000, replace=False))
    ytr = np.array([Path(p).parent.name for p in tr])
    yte = np.array([Path(p).parent.name for p in te])

    start = time.time()
    Xtr = torch.stack([torch.from_numpy(load_crop(p)) for p in tr])
    Xte = torch.stack([torch.from_numpy(load_crop(p)) for p in te])
    print(f"loaded crops: {Xtr.shape[0] + Xte.shape[0]} images in {time.time() - start:.0f}s", flush=True)

    backbone = sys.argv[1] if len(sys.argv) > 1 else "resnet50"
    if backbone == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        net.classifier[2] = nn.Identity()
    else:
        from torchvision.models import ResNet50_Weights, resnet50

        net = resnet50(weights=ResNet50_Weights.DEFAULT)
        net.fc = nn.Identity()
    print("backbone:", backbone, flush=True)
    net = net.to(DEVICE).eval()

    def embed(X):
        feats = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                feats.append(net(_normalize(X[i : i + 256], DEVICE)).cpu().numpy())
        return np.concatenate(feats)

    Ftr, Fte = embed(Xtr), embed(Xte)
    clf = LogisticRegression(max_iter=2000).fit(Ftr, ytr)
    print("bbox-crop feature accuracy:", round(accuracy_score(yte, clf.predict(Fte)), 3), flush=True)


if __name__ == "__main__":
    main()
