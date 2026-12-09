"""Small, fast specialists used inside UniversalModel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from xgboost import XGBClassifier, XGBRegressor


# --------------------------------------------------------------------------
# Tabular
# --------------------------------------------------------------------------
def _xgb(kind: str, device: str, **params):
    cls = XGBClassifier if kind == "clf" else XGBRegressor
    kwargs = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1,
        tree_method="hist",
    )
    kwargs.update(params)
    try:
        return cls(device=device, **kwargs)
    except TypeError:  # older xgboost without device=
        return cls(**kwargs)


class TabularModel(BaseEstimator):
    """XGBoost wrapper: encodes categorical columns, label-encodes targets."""

    def __init__(self, device: str = "cpu", n_estimators: int = 300,
                 max_depth: int = 6, learning_rate: float = 0.05,
                 ensemble: bool = False, extra_params: dict | None = None):
        self.device = device
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.ensemble = ensemble
        self.extra_params = extra_params or {}

    def _preprocessor(self, X):
        if not isinstance(X, pd.DataFrame):
            return None
        cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "category"]
        num = [c for c in X.columns if c not in cat]
        if not cat and not X.isna().any().any():
            return None  # nothing to encode or impute: hand the frame straight to XGBoost
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median"), num),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            (
                                "enc",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value", unknown_value=-1
                                ),
                            ),
                        ]
                    ),
                    cat,
                ),
            ],
            remainder="drop",
        )

    def _sanitize(self, X):
        """Replace inf/-inf with NaN, but only when the data actually has them."""
        if isinstance(X, pd.DataFrame):
            num = X.select_dtypes(include=[np.number])
            if num.size and not np.isfinite(num.to_numpy()).all():
                return X.replace([np.inf, -np.inf], np.nan)
            return X
        if isinstance(X, np.ndarray) and X.dtype.kind == "f":
            if not np.isfinite(X).all():
                X = X.copy()
                X[~np.isfinite(X)] = np.nan
        return X

    def fit(self, X, y):
        X = self._sanitize(X)
        self.pre_ = self._preprocessor(X)
        Xp = self.pre_.fit_transform(X) if self.pre_ is not None else X
        y = np.asarray(y)
        if y.dtype.kind in "USO" or len(np.unique(y)) <= 20:
            self.kind_ = "clf"
            self.encoder_ = LabelEncoder().fit(y)
            target = self.encoder_.transform(y)
        else:
            self.kind_ = "reg"
            target = y.astype(float)
        self.models_ = []
        self.models_.append(
            _xgb(
                self.kind_, self.device,
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                **self.extra_params,
            ).fit(Xp, target)
        )
        if self.ensemble:
            try:
                from lightgbm import LGBMClassifier, LGBMRegressor

                cls = LGBMClassifier if self.kind_ == "clf" else LGBMRegressor
                self.models_.append(
                    cls(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        n_jobs=-1,
                        verbose=-1,
                    ).fit(Xp, target)
                )
            except ImportError:
                pass
        return self

    def predict(self, X):
        X = self._sanitize(X)
        Xp = self.pre_.transform(X) if self.pre_ is not None else X
        if self.kind_ == "clf":
            proba = np.mean([m.predict_proba(Xp) for m in self.models_], axis=0)
            return self.encoder_.inverse_transform(proba.argmax(1))
        return np.mean([m.predict(Xp) for m in self.models_], axis=0)

    def predict_proba(self, X):
        if self.kind_ != "clf":
            raise ValueError("predict_proba is only available for classification.")
        X = self._sanitize(X)
        Xp = self.pre_.transform(X) if self.pre_ is not None else X
        return np.mean([m.predict_proba(Xp) for m in self.models_], axis=0)


# --------------------------------------------------------------------------
# Text / code
# --------------------------------------------------------------------------
class TextModel(BaseEstimator):
    """TF-IDF + logistic regression. Fast, strong baseline on CPU."""

    def fit(self, X, y):
        self.model_ = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ).fit([str(x) for x in X], y)
        return self

    def predict(self, X):
        return self.model_.predict([str(x) for x in X])


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, n_outputs: int):
        super().__init__()
        g = lambda c: nn.GroupNorm(min(8, c), c)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            g(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            g(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            g(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, n_outputs)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.flatten(1))


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_image(item) -> Image.Image:
    if isinstance(item, (str, Path)):
        return Image.open(item)
    if isinstance(item, Image.Image):
        return item
    arr = np.asarray(item)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return Image.fromarray(arr)


def _to_gray_tensor(item, size: int = 32) -> np.ndarray:
    """Convert an image path / 2D array / HxWxC array to a 1xSxS float image in [0, 1]."""
    img = _load_image(item).convert("L").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0


def _to_rgb_uint8(item, size: int = 128) -> np.ndarray:
    """CHW uint8 RGB, kept compact so large datasets fit in RAM."""
    img = _load_image(item).convert("RGB").resize((size, size))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def _normalize(batch: torch.Tensor, device) -> torch.Tensor:
    """uint8 NCHW -> ImageNet-normalized float on the target device."""
    x = batch.float().div(255).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _to_rgb_tensor(item, size: int = 128) -> np.ndarray:
    """Convert to ImageNet-normalized CHW RGB, as pretrained backbones expect."""
    arr = torch.from_numpy(_to_rgb_uint8(item, size)).unsqueeze(0)
    return _normalize(arr, "cpu")[0].numpy()


class ImageModel(BaseEstimator):
    """Pretrained ResNet18 embeddings when available, tiny CNN otherwise."""

    def __init__(self, device: str = "cpu", epochs: int | None = None,
                 batch_size: int = 256, backbone: str = "auto",
                 finetune: bool = False, lr: float | None = None):
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.backbone = backbone
        self.finetune = finetune
        self.lr = lr

    def _pretrained_encoder(self):
        choice = self.backbone
        if choice == "auto":
            choice = "resnet50" if self.device == "cuda" else "resnet18"
        if choice == "scratch":
            return None
        try:
            import torchvision.models as tvm

            if choice == "resnet50":
                net = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
                self.backbone_used_ = "resnet50"
            else:
                net = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
                self.backbone_used_ = "resnet18"
            self.n_features_ = net.fc.in_features
            net.fc = nn.Identity()
            return net.to(self.device).eval()
        except Exception:
            return None

    def _embed(self, X):
        feats = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch = torch.stack(
                    [torch.from_numpy(_to_rgb_uint8(x)) for x in X[i : i + self.batch_size]]
                )
                feats.append(self.net_(_normalize(batch, self.device)).cpu().numpy())
        return np.concatenate(feats)

    def _fit_finetune(self, X, net, target):
        self.mode_ = "finetune"
        if self.is_clf_:
            n_out = len(self.encoder_.classes_)
            y_t = torch.tensor(target, dtype=torch.long).to(self.device)
            loss_fn = nn.CrossEntropyLoss()
        else:
            n_out = 1
            y_t = torch.tensor(target, dtype=torch.float32).unsqueeze(1).to(self.device)
            loss_fn = nn.MSELoss()

        net.fc = nn.Linear(self.n_features_, n_out)
        self.net_ = net.to(self.device)
        X_u8 = torch.stack([torch.from_numpy(_to_rgb_uint8(x)) for x in X])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr or 1e-4)

        n = len(X_u8)
        bs = min(self.batch_size, 64, n)
        epochs = self.epochs or 3
        self.net_.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(self.net_(_normalize(X_u8[idx], self.device)), y_t[idx])
                loss.backward()
                opt.step()
        return self

    def fit(self, X, y):
        X = list(X)
        y = np.asarray(y)
        self.is_clf_ = y.dtype.kind in "USO" or len(np.unique(y)) <= 20
        self.encoder_ = LabelEncoder().fit(y) if self.is_clf_ else None
        target = self.encoder_.transform(y) if self.is_clf_ else y.astype(float)

        # Tiny images (e.g. 8x8 digits) do better with a purpose-trained CNN
        # than with ImageNet features upscaled; real photos get the backbone.
        small = min(_load_image(X[0]).size) < 64
        net = None if small else self._pretrained_encoder()
        if net is not None and self.finetune:
            return self._fit_finetune(X, net, target)
        if net is not None:
            self.mode_ = "features"
            self.net_ = net
            feats = self._embed(X)
            if self.is_clf_:
                self.model_ = LogisticRegression(max_iter=2000).fit(feats, target)
            else:
                from sklearn.linear_model import Ridge

                self.model_ = Ridge().fit(feats, target)
            return self

        self.mode_ = "cnn"
        imgs = np.stack([_to_gray_tensor(x) for x in X])[:, None, :, :]
        self.X_ = torch.tensor(imgs, dtype=torch.float32).to(self.device)
        if self.is_clf_:
            target_t = torch.tensor(target, dtype=torch.long)
            n_out = len(self.encoder_.classes_)
            self.loss_ = nn.CrossEntropyLoss()
        else:
            target_t = torch.tensor(target, dtype=torch.float32).unsqueeze(1)
            n_out = 1
            self.loss_ = nn.MSELoss()
        self.y_ = target_t.to(self.device)
        self.net_ = SmallCNN(n_out).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=3e-3)

        self.net_.train()
        n = len(self.X_)
        bs = min(self.batch_size, n)
        batches = max(1, (n + bs - 1) // bs)
        # Aim for ~1500 optimizer steps, bounded so huge datasets stay quick.
        epochs = self.epochs if self.epochs is not None else int(np.clip(1500 / batches, 20, 300))
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = self.loss_(self.net_(self.X_[idx]), self.y_[idx])
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        X = list(X)
        if self.mode_ == "finetune":
            self.net_.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, len(X), self.batch_size):
                    batch = torch.stack(
                        [torch.from_numpy(_to_rgb_uint8(x)) for x in X[i : i + self.batch_size]]
                    )
                    outs.append(self.net_(_normalize(batch, self.device)).cpu())
            out = torch.cat(outs)
            if self.is_clf_:
                return self.encoder_.inverse_transform(out.argmax(1).numpy())
            return out.squeeze(1).numpy()
        if self.mode_ == "features":
            pred = self.model_.predict(self._embed(X))
            return self.encoder_.inverse_transform(pred.astype(int)) if self.is_clf_ else pred
        imgs = np.stack([_to_gray_tensor(x) for x in X])[:, None, :, :]
        tensor = torch.tensor(imgs, dtype=torch.float32).to(self.device)
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(tensor)
            if self.is_clf_:
                pred = out.argmax(1).cpu().numpy()
                return self.encoder_.inverse_transform(pred)
            return out.squeeze(1).cpu().numpy()


# --------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------
class TimeSeriesModel(BaseEstimator):
    """Windowed lag features + XGBoost regressor, recursive forecasting."""

    def __init__(self, window: int | None = None, device: str = "cpu"):
        self.window = window
        self.device = device

    def _windows(self, series, window):
        X, y = [], []
        for i in range(len(series) - window):
            X.append(series[i : i + window])
            y.append(series[i + window])
        return np.asarray(X), np.asarray(y)

    def fit(self, series):
        series = np.asarray(series, dtype=float).ravel()
        # Long enough to see seasonality, short enough to leave training rows.
        self.window_ = self.window or min(365, max(7, len(series) // 4))
        X, y = self._windows(series, self.window_)
        if len(X) < 10:
            self.window_ = max(2, len(series) // 2)
            X, y = self._windows(series, self.window_)
        self.model_ = _xgb("reg", self.device).fit(X, y)
        self.history_ = series.tolist()
        return self

    def predict(self, steps: int = 1):
        steps = int(steps)
        history = list(self.history_)
        out = []
        for _ in range(steps):
            window = np.asarray(history[-self.window_ :], dtype=float).reshape(1, -1)
            nxt = float(self.model_.predict(window)[0])
            out.append(nxt)
            history.append(nxt)
        return np.asarray(out)
