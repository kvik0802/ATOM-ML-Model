"""Benchmark ATOM on the four local datasets in C:\\Users\\vicky\\Downloads\\ml.

Run all:        python examples/benchmark_local.py
Run one path:   python examples/benchmark_local.py images
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

from atom_ml_model import ATOM

BASE = Path(r"C:\Users\vicky\Downloads\ml")


def bench_tabular():
    df = pd.read_csv(BASE / "bank+marketing" / "bank" / "bank-full.csv", sep=";")
    X, y = df.drop(columns=["y"]), df["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    m = ATOM().fit(Xtr, ytr)
    pred = m.predict(Xte)
    return f"accuracy={accuracy_score(yte, pred):.3f}", len(df)


def bench_text():
    df = pd.read_csv(BASE / "archive (10)" / "IMDB Dataset.csv")
    df = df.sample(n=20_000, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(
        df["review"], df["sentiment"], test_size=0.2, random_state=0, stratify=df["sentiment"]
    )
    m = ATOM().fit(Xtr, ytr)
    pred = m.predict(Xte)
    return f"accuracy={accuracy_score(yte, pred):.3f}", len(df)


def bench_images():
    img_root = BASE / "cv" / "images" / "Images"
    train = sio.loadmat(BASE / "cv" / "lists" / "train_list.mat")
    test = sio.loadmat(BASE / "cv" / "lists" / "test_list.mat")

    def to_paths(mat):
        return [str(img_root / str(row[0][0])) for row in mat["file_list"]]

    tr_paths, te_paths = to_paths(train), to_paths(test)
    rng = np.random.default_rng(0)
    n_tr, n_te = 3000, 600
    tr_idx = rng.choice(len(tr_paths), n_tr, replace=False)
    te_idx = rng.choice(len(te_paths), n_te, replace=False)
    Xtr = [tr_paths[i] for i in tr_idx]
    Xte = [te_paths[i] for i in te_idx]
    ytr = [Path(p).parent.name for p in Xtr]
    yte = [Path(p).parent.name for p in Xte]

    m = ATOM().fit(Xtr, ytr)
    pred = m.predict(Xte)
    mode = getattr(m.model_, "mode_", "?")
    return (
        f"accuracy={accuracy_score(yte, pred):.3f} "
        f"({len(set(ytr))} breeds in subset, random={1 / len(set(ytr)):.3f}, mode={mode})",
        n_tr + n_te,
    )


def bench_timeseries():
    folder = BASE / "Daily Climate time series data"
    train = pd.read_csv(folder / "DailyDelhiClimateTrain.csv", parse_dates=["date"]).sort_values("date")
    test = pd.read_csv(folder / "DailyDelhiClimateTest.csv", parse_dates=["date"]).sort_values("date")
    series = train["meantemp"].to_numpy()
    m = ATOM().fit(series)
    pred = m.predict(len(test))
    mae = mean_absolute_error(test["meantemp"].to_numpy(), pred)
    return f"MAE={mae:.2f} degC", len(train)


BENCHES = {
    "tabular": bench_tabular,
    "text": bench_text,
    "images": bench_images,
    "timeseries": bench_timeseries,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(BENCHES)
    for name in names:
        start = time.time()
        try:
            metric, n = BENCHES[name]()
            print(f"[{name:10s}] {metric}  n={n:,}  ({time.time() - start:.1f}s)", flush=True)
        except Exception as exc:  # keep going so one bad path doesn't hide the rest
            print(f"[{name:10s}] FAILED: {type(exc).__name__}: {exc}", flush=True)
