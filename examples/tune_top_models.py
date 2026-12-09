"""Tune the top models on the PaySim fraud sample and compare."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\archive (13)\AIML Dataset.csv"

df = pd.read_csv(PATH)
df, _ = train_test_split(df, train_size=400_000, random_state=0, stratify=df["isFraud"])
y = df["isFraud"]
X = pd.get_dummies(df.drop(columns=["isFraud", "nameOrig", "nameDest"]), columns=["type"], dtype=float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

candidates = {
    "CatBoost (default)": CatBoostClassifier(iterations=200, depth=6, verbose=0),
    "CatBoost (balanced)": CatBoostClassifier(iterations=200, depth=6, auto_class_weights="Balanced", verbose=0),
    "CatBoost (500 it)": CatBoostClassifier(iterations=500, depth=6, verbose=0),
    "XGBoost (spw=5)": XGBClassifier(n_estimators=100, max_depth=6, scale_pos_weight=5, tree_method="hist", n_jobs=-1, eval_metric="logloss"),
    "LightGBM (unbalanced)": LGBMClassifier(n_estimators=100, max_depth=6, is_unbalance=True, n_jobs=-1, verbose=-1),
    "RF (balanced)": RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=0),
    "ATOM (200 trees, spw=5)": ATOM(tabular_params={"n_estimators": 200, "extra_params": {"scale_pos_weight": 5}}),
}

rows = []
for name, model in candidates.items():
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    rows.append({
        "Config": name,
        "Macro F1": f1_score(yte, pred, average="macro"),
        "Recall": recall_score(yte, pred),
        "Precision": precision_score(yte, pred, zero_division=0),
    })

# ATOM threshold sweep on the best probability cut
atom = candidates["ATOM (200 trees, spw=5)"]
pos = list(atom.model_.encoder_.classes_).index(1)
proba = atom.predict_proba(Xte)[:, pos]
for t in [0.5, 0.6, 0.7]:
    pred = (proba >= t).astype(int)
    rows.append({
        "Config": f"ATOM (200 trees, spw=5, threshold={t})",
        "Macro F1": f1_score(yte, pred, average="macro"),
        "Recall": recall_score(yte, pred),
        "Precision": precision_score(yte, pred, zero_division=0),
    })

out = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(out.to_string(index=False))
