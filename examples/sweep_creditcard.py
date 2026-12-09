"""Class-weight sweep for ATOM on the credit-card fraud dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"

df = pd.read_csv(PATH)
X, y = df.drop(columns=["Class"]), df["Class"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

for spw in [1, 5, 20, 100]:
    model = ATOM(
        tabular_params={"n_estimators": 100, "extra_params": {"scale_pos_weight": spw}}
    ).fit(Xtr, ytr)
    pred = model.predict(Xte)
    print(
        f"scale_pos_weight={spw:3d} "
        f"acc={accuracy_score(yte, pred):.5f} "
        f"macroF1={f1_score(yte, pred, average='macro'):.4f} "
        f"recall={recall_score(yte, pred):.4f} "
        f"precision={precision_score(yte, pred, zero_division=0):.4f}",
        flush=True,
    )
