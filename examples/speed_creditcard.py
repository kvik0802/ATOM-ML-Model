"""Speed vs accuracy trade-offs for ATOM on credit-card fraud."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"

df = pd.read_csv(PATH)
X, y = df.drop(columns=["Class"]), df["Class"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

configs = {
    "current (100 trees)": {"n_estimators": 100, "extra_params": {"scale_pos_weight": 5}},
    "80 trees": {"n_estimators": 80, "extra_params": {"scale_pos_weight": 5}},
    "max_bin=64": {"n_estimators": 100, "extra_params": {"scale_pos_weight": 5, "max_bin": 64}},
    "max_bin=64 + 80 trees": {"n_estimators": 80, "extra_params": {"scale_pos_weight": 5, "max_bin": 64}},
}

for name, params in configs.items():
    times = []
    for _ in range(3):
        start = time.time()
        model = ATOM(tabular_params=params).fit(Xtr, ytr)
        times.append(time.time() - start)
    pred = model.predict(Xte)
    print(f"{name:22s} fit={np.mean(times):.2f}s macroF1={f1_score(yte, pred, average='macro'):.4f}", flush=True)
