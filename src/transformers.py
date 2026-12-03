"""Custom sklearn transformers for the reef bleaching pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin


class IQRWinsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Clip continuous columns to [Q1 - factor*IQR, Q3 + factor*IQR] using training bounds."""

    def __init__(self, factor: float = 3.0):
        self.factor = factor

    def fit(self, X: np.ndarray, y: Any = None) -> "IQRWinsorizer":
        X_arr = np.asarray(X, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = np.where(iqr > 0, q1 - self.factor * iqr, -np.inf)
        self.upper_ = np.where(iqr > 0, q3 + self.factor * iqr, np.inf)
        return self

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        n = getattr(self, "n_features_in_", len(self.lower_))
        return np.asarray([f"x{i}" for i in range(n)], dtype=object)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_, self.upper_)
