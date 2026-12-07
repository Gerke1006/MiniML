"""基准实验:MiniML vs scikit-learn 的精度对比。

证明"从零实现"不是玩具:在相同数据上,自研实现与工业级库精度基本持平。
运行: python experiments/benchmark_vs_sklearn.py
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, make_blobs
from sklearn.linear_model import LogisticRegression as SKLogistic
from sklearn.linear_model import LinearRegression as SKLinear
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier as SKKNN
from sklearn.tree import DecisionTreeClassifier as SKTree

from miniml import (
    KMeans,
    KNeighborsClassifier,
    DecisionTreeClassifier,
    LinearRegression,
    LogisticRegression,
    MLPClassifier,
    accuracy,
    mse,
)

rng = np.random.default_rng(0)
Xr, yr = make_blobs(n_samples=300, centers=2, n_features=4, random_state=0)
Xr = Xr.astype(float)
yreg = rng.standard_normal(300) * Xr[:, 0] + 2

rows = []

# 回归
Xtr, Xte, ttr, tte = train_test_split(Xr, yreg, random_state=0)
rows.append(("LinearRegression (MSE)",
             mse(tte, LinearRegression().fit(Xtr, ttr).predict(Xte)),
             mse(tte, SKLinear().fit(Xtr, ttr).predict(Xte))))

# 分类
for name, data, ours, theirs in [
    ("LogisticRegression (Iris)", load_iris(),
     lambda a, b: LogisticRegression(lr=0.5, epochs=1500).fit(a, b).predict,
     lambda a, b: SKLogistic(max_iter=2000).fit(a, b).predict),
    ("KNN (Iris)", load_iris(),
     lambda a, b: KNeighborsClassifier(5).fit(a, b).predict,
     lambda a, b: SKKNN(5).fit(a, b).predict),
    ("DecisionTree (Iris)", load_iris(),
     lambda a, b: DecisionTreeClassifier(6).fit(a, b).predict,
     lambda a, b: SKTree(max_depth=6, random_state=0).fit(a, b).predict),
    ("MLP (Digits)", load_digits(),
     lambda a, b: MLPClassifier((128, 64), seed=0).fit(a, b, epochs=200, lr=0.01).predict,
     None),
]:
    d = data
    X, y = d.data, d.target
    if name.startswith("MLP"):
        X = X / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0, stratify=y)
    ours_acc = accuracy(yte, ours(Xtr, ytr)(Xte))
    theirs_acc = accuracy(yte, theirs(Xtr, ytr)(Xte)) if theirs else float("nan")
    rows.append((name + " acc", ours_acc, theirs_acc))

print(f"{'模型':32s} {'MiniML':>10s} {'sklearn':>10s}")
print("-" * 54)
for name, a, b in rows:
    print(f"{name:32s} {a:>10.4f} {b:>10.4f}")
