"""MLP 与梯度检查测试。"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split as sk_split

from miniml import MLPClassifier, accuracy, gradient_check


def test_gradient_check():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 6))
    y = (X[:, 0] > 0).astype(int)
    model = MLPClassifier(hidden_sizes=(8,))
    model.classes_ = np.array([0, 1])
    model._build(6, 2)
    err = gradient_check(model, X, y)
    assert err < 1e-3, f"gradient check error too large: {err}"


def test_mlp_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    model = MLPClassifier(hidden_sizes=(16,), seed=1).fit(X, y, epochs=400, lr=0.05)
    assert accuracy(y, model.predict(X)) == 1.0


def test_mlp_digits():
    digits = load_digits()
    X, y = digits.data, digits.target
    X = X / 16.0
    Xtr, Xte, ytr, yte = sk_split(X, y, random_state=0, stratify=y)
    model = MLPClassifier(hidden_sizes=(64,), seed=0).fit(Xtr, ytr, epochs=150, lr=0.01, batch_size=32)
    assert accuracy(yte, model.predict(Xte)) > 0.9
