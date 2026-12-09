"""Build the model-roundup notebook and save it to the Desktop."""
import json
from pathlib import Path

OUT = Path(r"C:\Users\vicky\Desktop\atom_model_roundup.ipynb")

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }
    )


md("""# ATOM Model Roundup

Compare all models on a tabular dataset. Edit the **config** cell, then Run All.

Requires: the `atom_ml_model` project and its dependencies (installed on this machine).""")

code('''import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.append(r"C:\\Users\\vicky\\universal_ml")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from atom_ml_model import ATOM''')

md("## Config\nChange the path / target / sample size for another dataset.")

code('''DATASET_PATH = r"C:\\Users\\vicky\\Downloads\\archive (13)\\AIML Dataset.csv"
TARGET = "isFraud"
SAMPLE_ROWS = 400_000   # 0 = use every row

# Other datasets on this machine:
# DATASET_PATH, TARGET = r"C:\\Users\\vicky\\Downloads\\archive (12)\\creditcard.csv", "Class"
# DATASET_PATH, TARGET = r"C:\\Users\\vicky\\Downloads\\Merged01-compressed\\Merged01.csv", "Label"''')

md("## Load and prepare")

code('''df = pd.read_csv(DATASET_PATH)
if SAMPLE_ROWS and SAMPLE_ROWS < len(df):
    df, _ = train_test_split(df, train_size=SAMPLE_ROWS, random_state=0, stratify=df[TARGET])

y = df[TARGET]
X = df.drop(columns=[TARGET])
# Drop identifier-like text columns (millions of unique values, no signal).
ids = [c for c in X.columns if X[c].dtype == object and X[c].nunique() > 100]
X = X.drop(columns=ids)
# One-hot encode the remaining categorical columns.
X = pd.get_dummies(X, columns=[c for c in X.columns if X[c].dtype == object], dtype=float)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
print(f"rows={len(df):,} features={X.shape[1]} classes={y.nunique()} positives={int(y.sum()):,}")''')

md("""## Small slices for the slow models
kNN and RBF-SVM are O(n²), so they are evaluated on smaller stratified slices.""")

code('''Xtr_s, _, ytr_s, _ = train_test_split(Xtr, ytr, train_size=min(30_000, len(Xtr)), random_state=0, stratify=ytr)
Xtr_tiny, _, ytr_tiny, _ = train_test_split(Xtr, ytr, train_size=min(15_000, len(Xtr)), random_state=0, stratify=ytr)
Xte_s, _, yte_s, _ = train_test_split(Xte, yte, train_size=min(10_000, len(Xte)), random_state=0, stratify=yte)''')

md("## Models")

code('''scale = lambda m: Pipeline([("scaler", StandardScaler()), ("model", m)])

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
    "ATOM": (ATOM(tabular_params={"n_estimators": 200, "extra_params": {"scale_pos_weight": 5}}), None),
}''')

md("## Run all models")

code('''rows = []
for name, (model, subset) in models.items():
    Xa, ya, Xb, yb = subset if subset else (Xtr, ytr, Xte, yte)
    start = time.time()
    try:
        model.fit(Xa, ya)
        pred = model.predict(Xb)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yb, pred),
            "Macro F1": f1_score(yb, pred, average="macro"),
            "Recall": recall_score(yb, pred),
            "Precision": precision_score(yb, pred, zero_division=0),
            "Time (s)": time.time() - start,
        })
        print("done:", name)
    except Exception as exc:
        print("FAILED:", name, type(exc).__name__, exc)

results = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
results''')

md("""## Reading the results

- **Accuracy** is misleading on imbalanced data: predicting the majority class already scores ~99.9% here.
- **Macro F1** treats both classes equally: the column that matters.
- **Recall** = share of real frauds caught; **Precision** = share of alarms that were real.
- Small test sets make the top rows statistically tied: differences of ~0.005 F1 are noise.""")

md("## Optional: ATOM threshold tuning (binary targets only)")

code('''if y.nunique() == 2:
    atom = ATOM(tabular_params={"n_estimators": 200, "extra_params": {"scale_pos_weight": 5}}).fit(Xtr, ytr)
    pos = list(atom.model_.encoder_.classes_).index(1)
    proba = atom.predict_proba(Xte)[:, pos]
    for t in np.arange(0.3, 0.9, 0.1):
        pred = (proba >= t).astype(int)
        print(f"threshold={t:.1f} macroF1={f1_score(yte, pred, average='macro'):.4f}")
else:
    print("threshold tuning is for binary targets")''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("saved:", OUT, "| cells:", len(cells))
