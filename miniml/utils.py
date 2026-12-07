"""miniml.utils:数据划分与常用指标。"""

from __future__ import annotations

import numpy as np


def train_test_split(*arrays, test_size: float = 0.2, shuffle: bool = True, seed: int | None = None):
    """按样本维度切分数据集,返回 (train..., test...) 交错排列。"""
    n = arrays[0].shape[0]
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    split = int(n * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    out = []
    for a in arrays:
        out.extend([a[train_idx], a[test_idx]])
    return tuple(out)


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def mse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)
