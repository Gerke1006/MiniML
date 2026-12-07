"""miniml.tree:CART 决策树(基尼系数 + 最优二分切分)。"""

from __future__ import annotations

import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value=None, feature=None, threshold=None, left=None, right=None):
        self.value = value
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


def _gini(y: np.ndarray) -> float:
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return float(1 - np.sum(p ** 2))


class DecisionTreeClassifier:
    def __init__(self, max_depth: int = 8, min_samples_split: int = 5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: _Node | None = None

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            vals, counts = np.unique(y, return_counts=True)
            return _Node(value=vals[np.argmax(counts)])

        best_gain, best = -np.inf, None
        parent = _gini(y)
        n = len(y)
        for j in range(X.shape[1]):
            col = X[:, j]
            thresholds = np.unique(col)
            thresholds = (thresholds[:-1] + thresholds[1:]) / 2 if len(thresholds) > 1 else thresholds
            for t in thresholds:
                mask = col <= t
                nl, nr = mask.sum(), n - mask.sum()
                if nl == 0 or nr == 0:
                    continue
                gain = parent - nl / n * _gini(y[mask]) - nr / n * _gini(y[~mask])
                if gain > best_gain:
                    best_gain, best = gain, (j, t)

        if best is None or best_gain <= 1e-12:
            vals, counts = np.unique(y, return_counts=True)
            return _Node(value=vals[np.argmax(counts)])

        j, t = best
        mask = X[:, j] <= t
        return _Node(
            feature=j,
            threshold=t,
            left=self._grow(X[mask], y[mask], depth + 1),
            right=self._grow(X[~mask], y[~mask], depth + 1),
        )

    def predict(self, X):
        X = np.asarray(X, float)

        def walk(node, x):
            while node.value is None:
                node = node.left if x[node.feature] <= node.threshold else node.right
            return node.value

        return np.array([walk(self.root, x) for x in X])
