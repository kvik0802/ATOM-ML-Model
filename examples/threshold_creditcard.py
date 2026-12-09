"""Threshold sweep for ATOM on the credit-card fraud dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"

df = pd.read_csv(PATH)
X, y = df.drop(columns=["Class"]), df["Class"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

model = ATOM(
    tabular_params={"n_estimators": 100, "extra_params": {"scale_pos_weight": 5}}
).fit(Xtr, ytr)
fraud_col = list(model.model_.encoder_.classes_).index(1)
proba = model.predict_proba(Xte)[:, fraud_col]

best = None
for t in np.arange(0.1, 0.95, 0.05):
    pred = (proba >= t).astype(int)
    f1 = f1_score(yte, pred, average="macro")
    rec = recall_score(yte, pred)
    pre = precision_score(yte, pred, zero_division=0)
    if best is None or f1 > best[1]:
        best = (t, f1, rec, pre)
    if round(t * 100) % 10 == 0:
        print(f"threshold={t:.2f} macroF1={f1:.4f} recall={rec:.4f} precision={pre:.4f}", flush=True)

print(f"\nBEST threshold={best[0]:.2f} macroF1={best[1]:.4f} recall={best[2]:.4f} precision={best[3]:.4f}")
