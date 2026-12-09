"""Model round-up on the credit-card fraud dataset, ATOM included."""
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

PATH = r"C:\Users\vicky\Downloads\archive (12)\creditcard.csv"

df = pd.read_csv(PATH)
X, y = df.drop(columns=["Class"]), df["Class"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

# kNN / RBF-SVM are O(n^2): evaluate them on a smaller stratified slice.
Xtr_s, _, ytr_s, _ = train_test_split(Xtr, ytr, train_size=30_000, random_state=0, stratify=ytr)
Xtr_tiny, _, ytr_tiny, _ = train_test_split(Xtr, ytr, train_size=15_000, random_state=0, stratify=ytr)
Xte_s, _, yte_s, _ = train_test_split(Xte, yte, train_size=10_000, random_state=0, stratify=yte)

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
