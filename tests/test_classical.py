"""经典模型与 scikit-learn 的行为一致性测试。"""

import numpy as np
from sklearn.cluster import KMeans as SKKMeans
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LinearRegression as SKLinear
from sklearn.model_selection import train_test_split as sk_split

from miniml import (
    KMeans,
    KNeighborsClassifier,
    DecisionTreeClassifier,
    LinearRegression,
    LogisticRegression,
    accuracy,
    r2_score,
)


def test_linear_regression_vs_sklearn():
    X, y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=0)
    Xtr, Xte, ytr, yte = sk_split(X, y, random_state=0)
    ours = LinearRegression().fit(Xtr, ytr)
    theirs = SKLinear().fit(Xtr, ytr)
    assert r2_score(yte, ours.predict(Xte)) > 0.9
    assert np.allclose(ours.predict(Xte), theirs.predict(Xte), atol=1e-6)


def test_logistic_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    Xtr, Xte, ytr, yte = sk_split(X, y, random_state=0, stratify=y)
    model = LogisticRegression(lr=0.5, epochs=1500, batch_size=32).fit(Xtr, ytr)
    assert accuracy(yte, model.predict(Xte)) > 0.9


def test_knn_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    Xtr, Xte, ytr, yte = sk_split(X, y, random_state=0, stratify=y)
    model = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
    assert accuracy(yte, model.predict(Xte)) > 0.9


def test_tree_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    Xtr, Xte, ytr, yte = sk_split(X, y, random_state=0, stratify=y)
    model = DecisionTreeClassifier(max_depth=6).fit(Xtr, ytr)
    assert accuracy(yte, model.predict(Xte)) > 0.9


def test_kmeans_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [8, 8], [0, 8]])
    X = np.vstack([rng.standard_normal((100, 2)) + c for c in centers])
    km = KMeans(n_clusters=3, seed=0).fit(X)
    assert len(np.unique(km.labels_)) == 3
    # 与 sklearn 的 inertia 量级一致
    sk = SKKMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    assert abs(km.inertia_ - sk.inertia_) / sk.inertia_ < 0.1
