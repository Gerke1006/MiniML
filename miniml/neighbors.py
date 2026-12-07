"""miniml.neighbors:K 近邻分类器(向量化距离计算)。"""

from __future__ import annotations

import numpy as np


class KNeighborsClassifier:
    def __init__(self, n_neighbors: int = 5):
        self.k = n_neighbors
        self.X_: np.ndarray | None = None
        self.y_: np.ndarray | None = None

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y)
        return self

    def _distances(self, X):
        X = np.asarray(X, float)
        # ||a-b||² = ||a||² + ||b||² - 2a·b,避免三重循环
        xx = np.sum(X ** 2, 1)[:, None]
        yy = np.sum(self.X_ ** 2, 1)[None, :]
        return np.sqrt(np.maximum(xx + yy - 2 * X @ self.X_.T, 0.0))

    def predict(self, X):
        d = self._distances(X)
        nn = np.argsort(d, axis=1)[:, : self.k]
        labels = self.y_[nn]
        # 多数投票
        out = np.empty(len(labels), dtype=self.y_.dtype)
        for i, row in enumerate(labels):
            vals, counts = np.unique(row, return_counts=True)
            out[i] = vals[np.argmax(counts)]
        return out
