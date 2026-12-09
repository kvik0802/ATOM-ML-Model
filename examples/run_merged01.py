"""ATOM on the Merged01 network-intrusion dataset.

Usage:
    python examples/run_merged01.py            # all 712k rows
    python examples/run_merged01.py 150000     # quick sample
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

PATH = r"C:\Users\vicky\Downloads\Merged01-compressed\Merged01.csv"


def main():
    n_sample = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    df = pd.read_csv(PATH)
    if n_sample and n_sample < len(df):
        df = df.sample(n=n_sample, random_state=0)

    X, y = df.drop(columns=["Label"]), df["Label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    start = time.time()
    model = ATOM(tabular_params={"n_estimators": 100}).fit(Xtr, ytr)
    pred = model.predict(Xte)
    elapsed = time.time() - start

    print(f"rows={len(df):,} train={len(Xtr):,} test={len(Xte):,} time={elapsed:.0f}s")
    print(
        f"accuracy={accuracy_score(yte, pred):.4f} "
        f"macro_f1={f1_score(yte, pred, average='macro'):.4f} "
        f"weighted_f1={f1_score(yte, pred, average='weighted'):.4f}"
    )


if __name__ == "__main__":
    main()
