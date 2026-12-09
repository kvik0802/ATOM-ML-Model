# ATOM

**One model. Every data type. Best small model for the job.**

> *ATOM is a lightweight, supervised machine learning system that detects the type of input data (tabular, text, image, time series or video) and routes it to the most suitable small model, predicting categories, values or object locations through a single unified interface.*

ATOM (package `atom_ml_model`) is not one monolithic neural network. It's a tiny, honest dispatcher: it recognizes *what kind of data* you gave it and sends it to the model that actually wins for that kind. XGBoost for spreadsheets. TF-IDF + logistic regression for text. A pretrained CNN for images. XGBoost on lag windows for time series. YOLO for detecting objects in images and video. One `fit` / `predict` / `detect` API in front of all of it.

Fast. Local. Free. Runs on CPU, uses a GPU when it finds one.

---

## Why ATOM?

- **One interface, every data type.** Stop stitching five different libraries with five different APIs. `ATOM().fit(X, y).predict(X)` just works.
- **The right model per data type.** Every type gets the architecture that performs best for it, instead of forcing everything through one model that's mediocre at everything.
- **Small and cheap.** No cloud, no API keys, no gigantic LLM. Base model ~50 MB; full install ~1 GB. Seconds to minutes of training on a laptop.
- **Honest by design.** We publish real held-out numbers, we don't claim 97% we can't reproduce, and we say plainly where a bigger specialist would beat ATOM.
- **Preprocessing built in.** Categorical columns, missing values, infinities, image resizing/normalization, text vectorization, lag construction. You pass raw data.

## Features

| | |
|---|---|
| Classification | categorical targets on tabular, text, images |
| Regression | numeric targets on tabular, images |
| Forecasting | univariate time-series, `predict(horizon)` |
| Object detection | `detect(image_or_video)` with boxes + labels + confidence (YOLO, 80 classes) |
| Video | per-frame detections with timestamps; optional tracking |
| Auto device | `cuda` when available, `cpu` otherwise |
| Classic + deep | XGBoost / LightGBM / CatBoost optional ensemble; ResNet18/50 / ConvNeXt / tiny CNN; scikit-learn pipeline |
| Tuning | exposed `n_estimators`, `max_depth`, `learning_rate`, `scale_pos_weight`, `backbone`, `finetune`, `lr`, `epochs`, `ensemble`, thresholding on `predict_proba` |

## Install

```bash
pip install -e .                # core
pip install -e ".[images]"      # + torch, torchvision, pillow
pip install -e ".[detect]"      # + ultralytics (YOLO)
pip install -e ".[boosting]"    # + lightgbm, catboost
pip install -e ".[all]"         # everything
```

Plain `pip install -r requirements.txt` into your own venv works too.

Requires Python 3.9+. GPU is optional (`pip install torch --index-url https://download.pytorch.org/whl/cu124` for CUDA builds).

## Quickstart

```python
from atom_ml_model import ATOM

atom = ATOM()                  # device auto-detected
```

### Tabular / business data

```python
atom = ATOM()
atom.fit(X_train, y_train)     # DataFrame or 2D array; mixed types, NaNs, inf OK
preds = atom.predict(X_test)
```

### Text / code (classification)

```python
atom = ATOM()
atom.fit(["def f(): return 1", "the river was quiet"], ["code", "prose"])
atom.predict(["for i in range(3): print(i)"])
```

### Images

```python
atom = ATOM()
atom.fit(["cat.png", "dog.png"], ["cat", "dog"])
atom.predict(["new.png"])
```

On GPU the backbone is ResNet50; CPU uses ResNet18; a tiny CNN keeps it working
offline. Tiny images (<64 px, e.g. digits) use the purpose-trained CNN. Tune it:

```python
from atom_ml_model.estimators import ImageModel

model = ImageModel(
    device="cuda",
    backbone="resnet50",   # or "resnet18", "scratch"
    finetune=True,         # fine-tune the backbone instead of frozen features
    epochs=3, lr=1e-4, batch_size=32,
)
```

### Time series

```python
atom = ATOM()
atom.fit(series)               # 1D numeric sequence
next_values = atom.predict(12) # forecast 12 steps ahead
```

### Object detection (images + video, no training)

```python
ATOM().detect("photo.jpg")
# [{'box': [x1, y1, x2, y2], 'label': 'person', 'confidence': 0.91}, ...]

ATOM().detect("clip.mp4")
# [{'frame': 0, 't': 0.0, 'detections': [...]}, ...]
```

### Predicted probabilities + thresholding (tabular classification)

```python
atom = ATOM(tabular_params={
    "n_estimators": 200,
    "extra_params": {"scale_pos_weight": 5},   # class weighting
}).fit(X_train, y_train)

proba = atom.predict_proba(X_test)
classes = list(atom.model_.encoder_.classes_)
pos = classes.index(1)                          # e.g. fraud class
pred = (proba[:, pos] >= 0.6).astype(int)       # custom threshold
```

### Hyperparameters

```python
ATOM(tabular_params={
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "ensemble": False,        # add LightGBM voting when installed
    "extra_params": {"scale_pos_weight": 5, "max_bin": 64},
})
```

## Real benchmarks (held-out test sets, GPU machine, reproducible scripts in `examples/`)

| Data | Dataset | Result |
|---|---|---|
| Tabular | Bank marketing, 45,211 rows | accuracy **0.910** |
| Tabular | PaySim fraud, 6.36M rows | accuracy **0.9996**, macro F1 **0.9238** |
| Tabular | Credit-card fraud, 284k rows | accuracy **0.9994**, macro F1 **0.9507** |
| Tabular | Merged01, 712k rows / 34 attacks | accuracy **0.7816**, macro F1 **0.5803** |
| Text | IMDB reviews, 20k | accuracy **0.890** |
| Images | Stanford Dogs, 12k / 120 breeds | accuracy **0.815** |
| Images | Digits (8x8), MNIST-style | accuracy **0.980** |
| Time series | Delhi daily climate | MAE **2.08 °C** |

**Full model roundup** (14 classic + ATOM models, Credit-card + PaySim, tuned + untuned): run the shipped notebook or `python examples/model_roundup.py`. Typical outcome on PaySim (400k stratified sample):

1. CatBoost ~0.9473  2. ATOM ~0.9444 -> **0.9507** with class weight + threshold  3. XGBoost ~0.9444  ...

### Image accuracy ladder (Stanford Dogs, 120 breeds)

| Setup | Accuracy |
|---|---|
| ResNet18 features | 0.541 |
| ResNet50 features | 0.815 |
| ResNet50 + bounding-box crops | 0.882 |
| ConvNeXt-Tiny + bounding-box crops | **0.915** |

## How it works

```
            ┌─────────────┐
 your data  │  ATOM       │   detect_modality() ──► route
 ─────────► │             │
            └──────┬──────┘
        ┌──────────┼──────────┬──────────────┬────────────┐
        ▼          ▼          ▼              ▼            ▼
   XGBoost    TF-IDF +   ResNet18/50 /   Lag-XGBoost   YOLO
   (+ cat     logreg     tiny CNN /      recursive     (images,
    enc,       classify   finetuning      forecast      video,
    imputer)   code       (GPU)                        tracking)
   tabular     text       images          timeseries
```

## Project layout

```
universal_ml/
├── atom_ml_model/
│   ├── __init__.py        # exports ATOM, UniversalModel
│   ├── universal.py       # UniversalModel / ATOM dispatcher
│   ├── detect.py          # input type detection
│   ├── estimators.py      # tabular / text / image / time series specialists
│   └── detection.py       # YOLO wrapper (images + video)
├── examples/              # demos + reproducible benchmarks
│   ├── demo.py
│   ├── benchmark_local.py
│   ├── model_roundup.py   # 14-model comparison, ATOM included
│   ├── make_roundup_notebook.py   # builds atom_model_roundup.ipynb
│   ├── tune_top_models.py
│   ├── boost_atom_paysim.py
│   ├── threshold_creditcard.py
│   ├── run_merged01.py
│   ├── scan_videos.py
│   ├── annotate_all.py    # annotate a folder of videos
│   └── people_attributes.py
├── pyproject.toml
├── requirements.txt
├── LICENSE                # MIT
└── README.md
```

A ready-to-run comparison notebook, **`atom_model_roundup.ipynb`**, ships on your Desktop output / can be built with `python examples/make_roundup_notebook.py`.

## Honest limitations

- **Not one giant model.** ATOM is a dispatcher over small specialists, and it stays exactly as strong as those specialists. A fine-tuned ViT would out-score it on images; a big transformer would out-score it on text; CatBoost can slightly out-score it on tabular. ATOM's claim is *one interface + right model per type + speed + accuracy for the effort*.
- **No 97%+ on 120-class fine-grained images** without leakage. The honest ceiling for this stack on Stanford Dogs is ~91%; published SOTA (much larger models) is ~90-95%.
- **Accuracy saturation on imbalanced data.** On fraud, ~99.9% accuracy means nothing; read macro F1 / recall / precision. ATOM exposes `predict_proba` for threshold tuning.
- **Text path is classification only**, not generation. Bring a small quantized LLM for generation.
- **Time series** is univariate recursive; no exogenous variables.
- **Detection knows 80 common classes** (COCO), not breeds or products; open-vocabulary YOLO-World or custom training extends it.
- **Pickling**: not yet packaged; `save()` / `load()` are planned.

## Contributing

Contributions welcome. The modular design means adding a specialist = one new
estimator with `fit` / `predict`, routed in `UniversalModel.fit`. Please include
a reproducible benchmark for accuracy claims. Run `python examples/demo.py` as a smoke test.

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@software{atom_ml_model,
  title  = {ATOM: one model interface, the best small model per data type},
  author = {Vicky},
  year   = {2026},
  url    = {https://github.com/kvik0802/ATOM-ML-Model}
}
```
