"""miniml.nn:基于 autograd 的多层感知机(MLP)。

包含:Linear 层、MLPClassifier、交叉熵损失、有限差分梯度检查。
"""

from __future__ import annotations

import numpy as np

from .autograd import Tensor
from .optim import Adam


class Linear:
    """y = xWᵀ + b,Xavier 初始化。"""

    def __init__(self, in_features: int, out_features: int, seed: int | None = None):
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.W = Tensor(rng.uniform(-limit, limit, (out_features, in_features)), requires_grad=True)
        self.b = Tensor(np.zeros(out_features), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W.swapaxes(-1, -2) + self.b

    def parameters(self):
        return [self.W, self.b]


def cross_entropy(logits: Tensor, y: np.ndarray) -> Tensor:
    """数值稳定的交叉熵:logsumexp 技巧。logits (n,k),y 为整数标签。"""
    m = logits.data.max(axis=-1, keepdims=True)
    shifted = logits - m  # 减去常数不影响 argmin/梯度结构
    exp_sum = shifted.exp().sum(axis=-1)  # (n,)
    n = logits.data.shape[0]
    rows = np.arange(n)
    per_sample = exp_sum.log() - shifted[rows, y]
    return per_sample.mean()


class MLPClassifier:
    """纯 NumPy 自动微分实现的多层感知机分类器。"""

    def __init__(self, hidden_sizes=(64, 32), activation="relu", seed: int = 0):
        self.hidden_sizes = tuple(hidden_sizes)
        self.activation = activation
        self.seed = seed
        self.layers: list[Linear] | None = None

    def _build(self, d_in: int, n_classes: int):
        sizes = [d_in, *self.hidden_sizes, n_classes]
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], seed=self.seed + i))

    def forward(self, x: np.ndarray) -> Tensor:
        t = Tensor(np.asarray(x, float), requires_grad=False)
        for i, layer in enumerate(self.layers):
            t = layer(t)
            if i < len(self.layers) - 1:
                t = t.relu() if self.activation == "relu" else t.tanh()
        return t

    def fit(self, X, y, epochs: int = 200, batch_size: int = 32, lr: float = 1e-2, verbose: bool = False):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        label_idx = np.searchsorted(self.classes_, y)
        if self.layers is None:
            self._build(X.shape[1], len(self.classes_))
        opt = Adam([p for l in self.layers for p in l.parameters()], lr=lr)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        self.loss_curve_ = []
        for epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                b = order[i:i + batch_size]
                logits = self.forward(X[b])
                loss = cross_entropy(logits, label_idx[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            self.loss_curve_.append(epoch_loss / max(1, n // batch_size))
            if verbose and epoch % 20 == 0:
                print(f"epoch {epoch:4d}  loss {self.loss_curve_[-1]:.4f}")
        return self

    def predict(self, X):
        logits = self.forward(X)
        return self.classes_[np.argmax(logits.data, axis=1)]

    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]


def gradient_check(model: MLPClassifier, X, y, eps: float = 1e-5, n_samples: int = 5) -> float:
    """有限差分梯度检查:返回解析梯度与数值梯度的最大相对误差(应 < 1e-3)。"""
    X = np.asarray(X, float)
    y = np.asarray(y)
    label_idx = np.searchsorted(model.classes_, y)
    params = model.parameters()
    # 解析梯度
    logits = model.forward(X)
    loss = cross_entropy(logits, label_idx)
    for p in params:
        p.grad = None
    loss.backward()
    analytic = [p.grad.copy() for p in params]

    max_err = 0.0
    rng = np.random.default_rng(0)
    for p, a in zip(params, analytic):
        flat_p, flat_a = p.data.reshape(-1), a.reshape(-1)
        check_idx = rng.choice(len(flat_p), size=min(n_samples, len(flat_p)), replace=False)
        for i in check_idx:
            orig = flat_p[i]
            flat_p[i] = orig + eps
            lp = cross_entropy(model.forward(X), label_idx).item()
            flat_p[i] = orig - eps
            lm = cross_entropy(model.forward(X), label_idx).item()
            flat_p[i] = orig
            numeric = (lp - lm) / (2 * eps)
            denom = max(abs(numeric), abs(flat_a[i]), 1e-8)
            max_err = max(max_err, abs(numeric - flat_a[i]) / denom)
    return max_err
