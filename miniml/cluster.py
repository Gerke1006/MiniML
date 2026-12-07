"""miniml.cluster:K-Means(k-means++ 初始化)。"""

from __future__ import annotations

import numpy as np


class KMeans:
    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-6, seed: int | None = None):
        self.k = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0

    def _init_centers(self, X, rng):
        """k-means++:按到已选中心最近距离的平方的概率依次选取中心。"""
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.k):
            d = np.min([(np.sum((X - c) ** 2, 1)) for c in centers], axis=0)
            probs = d / d.sum() if d.sum() > 0 else np.full(len(X), 1 / len(X))
            centers.append(X[rng.choice(len(X), p=probs)])
        return np.array(centers)

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        self.centers_ = self._init_centers(X, rng)
        for _ in range(self.max_iter):
            d = ((X[:, None, :] - self.centers_[None, :, :]) ** 2).sum(-1)
            labels = np.argmin(d, axis=1)
            new_centers = np.array([
                X[labels == j].mean(0) if np.any(labels == j) else self.centers_[j]
                for j in range(self.k)
            ])
            shift = np.sum((new_centers - self.centers_) ** 2)
            self.centers_ = new_centers
            if shift < self.tol:
                break
        d = ((X[:, None, :] - self.centers_[None, :, :]) ** 2).sum(-1)
        self.labels_ = np.argmin(d, axis=1)
        self.inertia_ = float(d.min(axis=1).sum())
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        d = ((X[:, None, :] - self.centers_[None, :, :]) ** 2).sum(-1)
        return np.argmin(d, axis=1)
