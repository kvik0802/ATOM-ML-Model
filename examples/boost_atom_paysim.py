"""Sweep ATOM hyperparameters on the PaySim fraud sample."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (13)\AIML Dataset.csv"

df = pd.read_csv(PATH)
df, _ = train_test_split(df, train_size=400_000, random_state=0, stratify=df["isFraud"])
y = df["isFraud"]
X = pd.get_dummies(df.drop(columns=["isFraud", "nameOrig", "nameDest"]), columns=["type"], dtype=float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

best = None
for spw in [1, 5, 20, 50]:
    for trees in [80, 200]:
        model = ATOM(
            tabular_params={"n_estimators": trees, "extra_params": {"scale_pos_weight": spw}}
        ).fit(Xtr, ytr)
        pred = model.predict(Xte)
        f1 = f1_score(yte, pred, average="macro")
        rec = recall_score(yte, pred)
        pre = precision_score(yte, pred, zero_division=0)
        print(f"spw={spw:3d} trees={trees:3d} macroF1={f1:.4f} recall={rec:.4f} precision={pre:.4f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, spw, trees, model)

f1, spw, trees, model = best
print(f"\nbest config: spw={spw} trees={trees} macroF1={f1:.4f}")

fraud_col = list(model.model_.encoder_.classes_).index(1)
proba = model.predict_proba(Xte)[:, fraud_col]
for t in np.arange(0.3, 0.9, 0.1):
    pred = (proba >= t).astype(int)
    print(
        f"threshold={t:.1f} macroF1={f1_score(yte, pred, average='macro'):.4f} "
        f"recall={recall_score(yte, pred):.4f} precision={precision_score(yte, pred, zero_division=0):.4f}",
        flush=True,
    )
