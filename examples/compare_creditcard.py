"""XGBoost vs LightGBM vs ATOM on the credit-card fraud dataset."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"


def main():
    df = pd.read_csv(PATH)
    X, y = df.drop(columns=["Class"]), df["Class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.05,
            tree_method="hist", n_jobs=-1, eval_metric="logloss",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.05, n_jobs=-1, verbose=-1,
        ),
        "ATOM": ATOM(tabular_params={"n_estimators": 100}),
        "ATOM (ensemble)": ATOM(tabular_params={"n_estimators": 100, "ensemble": True}),
    }

    rows = []
    for name, model in models.items():
        start = time.time()
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(yte, pred), 5),
                "Macro F1": round(f1_score(yte, pred, average="macro"), 4),
                "Fraud recall": round(recall_score(yte, pred), 4),
                "Fraud precision": round(precision_score(yte, pred, zero_division=0), 4),
                "Time (s)": round(time.time() - start, 1),
            }
        )

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\ntest rows: {len(yte):,} | frauds in test: {int(yte.sum())}")


if __name__ == "__main__":
    main()
