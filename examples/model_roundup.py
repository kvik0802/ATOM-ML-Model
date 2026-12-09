"""Model round-up on a tabular CSV, ATOM included.

Usage:
    python examples/model_roundup.py                          # credit-card default
    python examples/model_roundup.py "path.csv" isFraud 400000
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from atom_ml_model import ATOM

DEFAULT_PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"
DEFAULT_TARGET = "Class"
DEFAULT_SAMPLE = 0


def load(path, target, sample):
    df = pd.read_csv(path)
    if sample and sample < len(df):
        df, _ = train_test_split(df, train_size=sample, random_state=0, stratify=df[target])
    y = df[target]
    X = df.drop(columns=[target])
    # Drop identifier-like text columns (millions of unique values, no signal).
    ids = [c for c in X.columns if X[c].dtype == object and X[c].nunique() > 100]
    X = X.drop(columns=ids)
    X = pd.get_dummies(X, columns=[c for c in X.columns if X[c].dtype == object], dtype=float)
    return X, y, df


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    target = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TARGET
    sample = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_SAMPLE

    X, y, df = load(path, target, sample)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    print(f"rows={len(df):,} features={X.shape[1]} classes={y.nunique()} positives={int(y.sum()):,}", flush=True)

    # kNN / RBF-SVM are O(n^2): evaluate them on a smaller stratified slice.
    Xtr_s, _, ytr_s, _ = train_test_split(Xtr, ytr, train_size=min(30_000, len(Xtr)), random_state=0, stratify=ytr)
    Xtr_tiny, _, ytr_tiny, _ = train_test_split(Xtr, ytr, train_size=min(15_000, len(Xtr)), random_state=0, stratify=ytr)
    Xte_s, _, yte_s, _ = train_test_split(Xte, yte, train_size=min(10_000, len(Xte)), random_state=0, stratify=yte)

    scale = lambda m: Pipeline([("scaler", StandardScaler()), ("model", m)])  # noqa: E731

    models = {
        "XGBoost": (XGBClassifier(n_estimators=100, max_depth=6, tree_method="hist", n_jobs=-1, eval_metric="logloss"), None),
        "LightGBM": (LGBMClassifier(n_estimators=100, max_depth=6, n_jobs=-1, verbose=-1), None),
        "CatBoost": (CatBoostClassifier(iterations=200, depth=6, verbose=0), None),
        "HistGradientBoosting": (HistGradientBoostingClassifier(), None),
        "Random Forest": (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0), None),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=0), None),
        "Decision Tree": (DecisionTreeClassifier(random_state=0), None),
        "Logistic Regression": (scale(LogisticRegression(max_iter=1000)), None),
        "Ridge": (scale(RidgeClassifier()), None),
        "Naive Bayes": (GaussianNB(), None),
        "kNN (30k train)": (scale(KNeighborsClassifier(n_jobs=-1)), (Xtr_s, ytr_s, Xte_s, yte_s)),
        "SVM RBF (15k train)": (scale(SVC()), (Xtr_tiny, ytr_tiny, Xte_s, yte_s)),
        "SVM linear (full)": (scale(LinearSVC()), None),
        "ATOM": (ATOM(tabular_params={"n_estimators": 80, "extra_params": {"scale_pos_weight": 5}}), None),
    }

    rows = []
    for name, (model, subset) in models.items():
        Xa, ya, Xb, yb = subset if subset else (Xtr, ytr, Xte, yte)
        start = time.time()
        try:
            model.fit(Xa, ya)
            pred = model.predict(Xb)
            rows.append(
                {
                    "Model": name,
                    "Accuracy": accuracy_score(yb, pred),
                    "Macro F1": f1_score(yb, pred, average="macro"),
                    "Recall": recall_score(yb, pred),
                    "Precision": precision_score(yb, pred, zero_division=0),
                    "Time (s)": time.time() - start,
                }
            )
            print(f"done: {name}", flush=True)
        except Exception as exc:
            print(f"FAILED: {name}: {type(exc).__name__}: {exc}", flush=True)

    out = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
