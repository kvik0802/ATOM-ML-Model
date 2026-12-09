"""Quick demo of UniversalModel on all four supported data types."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

from atom_ml_model import UniversalModel

CODE_SNIPPETS = [
    "def add(a, b):\n    return a + b",
    "for i in range(10):\n    print(i)",
    "import numpy as np\nx = np.zeros((3, 3))",
    "class Foo:\n    def __init__(self):\n        self.x = 1",
    "if x > 0:\n    y = x * 2\nelse:\n    y = -x",
    "with open('f.txt') as f:\n    data = f.read()",
    "try:\n    risky()\nexcept ValueError as e:\n    print(e)",
    "result = [i * i for i in range(100)]",
    "SELECT * FROM users WHERE age > 18;",
    "async def fetch(url):\n    return await get(url)",
    "const x = arr.map(v => v + 1);",
    "while (queue.length) { process(queue.shift()); }",
]
PROSE = [
    "The morning was quiet and the coffee had gone cold by the time she returned.",
    "I think the plan needs more work before we present it to the team.",
    "He walked along the river, watching the boats drift slowly downstream.",
    "The report explains why sales dropped in the third quarter of the year.",
    "We should probably ask the client what they actually meant by that.",
    "Her first novel was rejected twelve times before it found a publisher.",
    "The committee will meet again on Thursday to discuss the budget.",
    "It was raining so hard that the streets had turned into small rivers.",
    "Honestly, nobody expected the experiment to work on the first try.",
    "The old library smelled of paper, dust, and a hundred summers.",
    "They argued for an hour but finally agreed on a compromise.",
    "Writing clearly is harder than writing cleverly, and more useful.",
]


def demo_tabular():
    X, y = load_wine(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    m = UniversalModel().fit(Xtr, ytr)
    pred = m.predict(Xte)
    return m, f"accuracy={accuracy_score(yte, pred):.3f}"


def demo_text():
    X = CODE_SNIPPETS + PROSE
    y = ["code"] * len(CODE_SNIPPETS) + ["prose"] * len(PROSE)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    m = UniversalModel().fit(Xtr, ytr)
    pred = m.predict(Xte)
    return m, f"accuracy={accuracy_score(yte, pred):.3f}"


def demo_images():
    digits = load_digits()
    imgs = digits.images.astype(np.uint8)
    Xtr, Xte, ytr, yte = train_test_split(
        imgs, digits.target, test_size=0.2, random_state=0, stratify=digits.target
    )
    # keep the demo fast
    Xtr, ytr = Xtr[:600], ytr[:600]
    m = UniversalModel().fit(Xtr, ytr)
    pred = m.predict(Xte[:200])
    return m, f"accuracy={accuracy_score(yte[:200], pred):.3f}"


def demo_timeseries():
    rng = np.random.default_rng(0)
    t = np.arange(400)
    series = np.sin(t / 10) + 0.5 * np.sin(t / 3) + rng.normal(0, 0.1, len(t))
    train, test = series[:-30], series[-30:]
    m = UniversalModel().fit(train)
    pred = m.predict(len(test))
    return m, f"MAE={mean_absolute_error(test, pred):.3f}"


if __name__ == "__main__":
    for name, fn in [
        ("tabular", demo_tabular),
        ("text", demo_text),
        ("images", demo_images),
        ("time series", demo_timeseries),
    ]:
        start = time.time()
        model, metric = fn()
        print(f"[{name:11s}] {metric}  ({time.time() - start:.1f}s, device={model.device})")
