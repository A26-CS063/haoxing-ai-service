"""Penanganan ketidakseimbangan kelas: oversampling acak yang hanya berlaku pada data latih tiap lipatan.

Dibungkus sebagai estimator sklearn supaya cross_val_score otomatis melakukan oversampling di dalam lipatan
(tanpa kebocoran ke data validasi).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class Oversample(BaseEstimator, ClassifierMixin):
    def __init__(self, base=None, seed=42):
        self.base = base
        self.seed = seed

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = pd.Series(np.asarray(y, dtype=object))
        n = int(y.value_counts().max())
        rng = np.random.default_rng(self.seed)
        idx = []
        for c in sorted(y.unique()):
            pos = np.where(y.values == c)[0]
            idx.append(rng.choice(pos, size=n, replace=len(pos) < n))
        idx = np.concatenate(idx)
        self.model_ = clone(self.base).fit(X.iloc[idx], y.iloc[idx])
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
