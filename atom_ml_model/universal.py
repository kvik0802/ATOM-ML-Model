"""UniversalModel: one fit/predict API over the best small model per data type."""
from __future__ import annotations

import torch

from .detect import detect_modality
from .estimators import ImageModel, TabularModel, TextModel, TimeSeriesModel


class UniversalModel:
    """Single model interface that dispatches to a specialist per input type.

    Supported: tabular rows/columns, text/code, images, univariate time series.
    """

    def __init__(self, device: str | None = None, tabular_params: dict | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tabular_params = tabular_params or {}

    def fit(self, X, y=None):
        self.modality_ = detect_modality(X)

        if self.modality_ == "tabular":
            if y is None:
                raise ValueError("Tabular data needs a target y.")
            # XGBoost receives numpy data (CPU), so keep the booster on CPU.
            self.model_ = TabularModel(device="cpu", **self.tabular_params).fit(X, y)

        elif self.modality_ == "text":
            if y is None:
                raise ValueError("Text data needs a target y (classification labels).")
            self.model_ = TextModel().fit(X, y)

        elif self.modality_ == "image":
            if y is None:
                raise ValueError("Image data needs a target y.")
            self.model_ = ImageModel(device=self.device).fit(X, y)

        elif self.modality_ == "timeseries":
            self.model_ = TimeSeriesModel(device="cpu").fit(X)

        return self

    def predict(self, X):
        if not hasattr(self, "modality_"):
            raise RuntimeError("Call fit() before predict().")

        if self.modality_ == "timeseries":
            # X is the forecast horizon, e.g. predict(12)
            horizon = int(X) if not hasattr(X, "__len__") else int(len(X))
            return self.model_.predict(horizon)

        return self.model_.predict(X)

    def predict_proba(self, X):
        """Class probabilities (tabular classification only)."""
        if not hasattr(self, "modality_"):
            raise RuntimeError("Call fit() before predict_proba().")
        if self.modality_ != "tabular":
            raise NotImplementedError("predict_proba is only available for tabular classification.")
        return self.model_.predict_proba(X)

    def fit_predict(self, X, y=None):
        return self.fit(X, y).predict(X)

    def detect(self, X):
        """Detect objects in an image with YOLO; returns box/label/confidence dicts."""
        if not hasattr(self, "detector_"):
            from .detection import DetectionModel

            self.detector_ = DetectionModel(device=self.device)
        return self.detector_.predict(X)


class ATOM(UniversalModel):
    """ATOM: one model interface, the best small model per data type."""
