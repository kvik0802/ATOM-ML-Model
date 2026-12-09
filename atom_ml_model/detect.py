"""Detect which kind of data an input represents."""
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def _is_image_path(value) -> bool:
    try:
        return Path(str(value)).suffix.lower() in IMAGE_EXTS
    except Exception:
        return False


def detect_modality(X) -> str:
    """Return one of: 'tabular', 'text', 'image', 'timeseries'."""
    if isinstance(X, (str, Path)):
        return "image" if _is_image_path(X) else "text"

    if isinstance(X, pd.DataFrame):
        # A column of image paths is still an image dataset.
        if X.shape[1] == 1 and all(_is_image_path(v) for v in X.iloc[:, 0]):
            return "image"
        return "tabular"

    if isinstance(X, pd.Series):
        if pd.api.types.is_numeric_dtype(X):
            return "timeseries"
        return "text"

    if isinstance(X, np.ndarray):
        if X.ndim == 1:
            return "text" if X.dtype.kind in "UOS" else "timeseries"
        if X.ndim in (3, 4):
            return "image"
        if X.dtype.kind in "UO":
            return "text"
        return "tabular"

    if isinstance(X, list):
        if not X:
            return "tabular"
        first = X[0]
        if isinstance(first, (str, Path)):
            return "image" if _is_image_path(first) else "text"
        if isinstance(first, np.ndarray) and first.ndim == 2:
            return "image" if len(X) > 1 and np.asarray(X[0]).ndim == 2 and _looks_like_image(first) else "tabular"
        return detect_modality(np.asarray(X))

    return "tabular"


def _looks_like_image(arr: np.ndarray) -> bool:
    """Heuristic: square-ish 2D arrays with a moderate size are images."""
    return arr.ndim == 2 and min(arr.shape) >= 8 and max(arr.shape) <= 4096
