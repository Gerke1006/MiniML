"""miniml.linear:线性回归与逻辑回归(两种解法:正规方程 / 梯度下降)。"""

from __future__ import annotations

import numpy as np


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((X.shape[0], 1))])


class LinearRegression:
    """y = Xw + b。method="normal" 用正规方程 (XᵀX)⁻¹Xᵀy;method="sgd" 用小批量梯度下降。"""

    def __init__(self, method: str = "normal", lr: float = 0.01, epochs: int = 1000, batch_size: int = 32):
        self.method, self.lr, self.epochs, self.batch_size = method, lr, epochs, batch_size
        self.w: np.ndarray | None = None

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).reshape(-1, 1)
        Xb = _add_bias(X)
        if self.method == "normal":
            # 正规方程;加微小岭正则保证数值稳定
            A = Xb.T @ Xb + 1e-8 * np.eye(Xb.shape[1])
            self.w = np.linalg.solve(A, Xb.T @ y)
        else:
            rng = np.random.default_rng(0)
            w = rng.standard_normal((Xb.shape[1], 1)) * 0.01
            n = Xb.shape[0]
            for _ in range(self.epochs):
                order = rng.permutation(n)
                for i in range(0, n, self.batch_size):
                    b = order[i:i + self.batch_size]
                    grad = 2 / len(b) * Xb[b].T @ (Xb[b] @ w - y[b])
                    w -= self.lr * grad
            self.w = w
        return self

    def predict(self, X):
        return (_add_bias(np.asarray(X, float)) @ self.w).reshape(-1)


class LogisticRegression:
    """二分类/多分类(softmax)逻辑回归,带 L2 正则,梯度下降训练。"""

    def __init__(self, lr: float = 0.1, epochs: int = 2000, C: float = 1.0, batch_size: int = 64):
        self.lr, self.epochs, self.C, self.batch_size = lr, epochs, C, batch_size
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        rng = np.random.default_rng(0)
        n, d = X.shape
        # one-hot 编码(支持二分类与多分类)
        label_idx = np.searchsorted(self.classes_, y)
        Y = np.eye(k)[label_idx]
        self.W = rng.standard_normal((d, k)) * 0.01
        self.b = np.zeros(k)
        lam = 1.0 / self.C / n
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for i in range(0, n, self.batch_size):
                bidx = order[i:i + self.batch_size]
                Xb, Yb = X[bidx], Y[bidx]
                logits = Xb @ self.W + self.b
                probs = np.exp(logits - logits.max(1, keepdims=True))
                probs /= probs.sum(1, keepdims=True)
                m = len(bidx)
                dlog = (probs - Yb) / m
                self.W -= self.lr * (Xb.T @ dlog + lam * self.W)
                self.b -= self.lr * dlog.sum(0)
        return self

    def predict_proba(self, X):
        logits = np.asarray(X, float) @ self.W + self.b
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
