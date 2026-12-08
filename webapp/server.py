"""MiniML Studio 后端:基于 FastAPI 的在线机器学习实验平台。

接口:
- GET  /api/datasets            内置数据集列表
- POST /api/upload              上传 CSV(自动识别特征列/标签列)
- POST /api/train               训练模型,返回指标、loss 曲线、2D 决策边界网格
- GET  /                        前端页面

全部模型调用均来自 miniml(纯 NumPy 从零实现),本服务不含任何深度学习框架。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from sklearn.datasets import load_digits, load_iris

from miniml import (
    KMeans,
    KNeighborsClassifier,
    DecisionTreeClassifier,
    LogisticRegression,
    MLPClassifier,
    accuracy,
    train_test_split,
)

app = FastAPI(title="MiniML Studio")

STATIC = Path(__file__).resolve().parent / "static"

# 会话内缓存上传的数据: token -> (X, y, name)
_UPLOADS: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

BUILTIN = {
    "iris": ("Iris 鸢尾花 (4维/3类)", 0),
    "digits": ("Digits 手写数字 8x8 (64维/10类)", 1),
}


def _load_builtin(key: str):
    if key == "iris":
        d = load_iris()
        X, y = d.data, d.target.astype(int)
    elif key == "digits":
        d = load_digits()
        X, y = d.data / 16.0, d.target.astype(int)
    else:
        raise HTTPException(404, "未知数据集")
    return X, y, BUILTIN[key][0]


def _parse_csv(raw: bytes):
    try:
        text = raw.decode("utf-8-sig")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < 5:
            raise ValueError("行数太少")
        header = lines[0].split(",")
        has_header = any(not _is_float(c) for c in header)
        rows = [ln.split(",") for ln in (lines[1:] if has_header else lines)]
        data = np.array([[float(v) for v in r] for r in rows])
    except Exception as e:
        raise HTTPException(400, f"CSV 解析失败: {e}")
    if data.shape[1] < 2:
        raise HTTPException(400, "至少需要两列(特征+标签)")
    y = data[:, -1].astype(int)
    X = data[:, :-1]
    if len(np.unique(y)) < 2:
        raise HTTPException(400, "标签列类别数不足 2")
    return X, y, header[0] if has_header else "uploaded.csv"


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return (Xtr - mu) / sd, (Xte - mu) / sd


@app.get("/api/datasets")
def datasets():
    return {
        "builtin": [
            {"id": k, "name": v[0], "kind": "classification"} for k, v in BUILTIN.items()
        ]
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    X, y, name = _parse_csv(await file.read())
    token = f"u{np.random.default_rng().integers(0, 2**48):012x}"
    _UPLOADS[token] = (X, y, file.filename or name)
    return {
        "token": token,
        "name": file.filename,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "classes": sorted(int(c) for c in np.unique(y)),
    }


@app.post("/api/train")
async def train(payload: dict):
    src = payload.get("dataset", "iris")
    model_name = payload.get("model", "logistic")
    params = payload.get("params", {})

    if src in BUILTIN:
        X, y, dname = _load_builtin(src)
    elif src in _UPLOADS:
        X, y, dname = _UPLOADS[src]
    else:
        raise HTTPException(404, "数据集不存在,请重新上传")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, seed=0)
    Xtr_s, Xte_s = _std(Xtr, Xte)
    n_classes = len(np.unique(y))

    # ---- 训练 ----
    curve: list[float] = []
    if model_name == "logistic":
        model = LogisticRegression(
            lr=float(params.get("lr", 0.1)), epochs=int(params.get("epochs", 800))
        ).fit(Xtr_s, ytr)
        y_pred = model.predict(Xte_s)
    elif model_name == "knn":
        k = int(params.get("k", 5))
        model = KNeighborsClassifier(n_neighbors=k).fit(Xtr_s, ytr)
        y_pred = model.predict(Xte_s)
    elif model_name == "tree":
        depth = int(params.get("depth", 6))
        model = DecisionTreeClassifier(max_depth=depth).fit(Xtr, ytr)
        y_pred = model.predict(Xte)
    elif model_name == "mlp":
        h = params.get("hidden", [64, 32])
        hidden = [int(v) for v in (h.split(",") if isinstance(h, str) else h)]
        model = MLPClassifier(hidden_sizes=tuple(hidden), seed=0).fit(
            Xtr_s, ytr, epochs=int(params.get("epochs", 120)), lr=float(params.get("lr", 0.01)), batch_size=32
        )
        y_pred = model.predict(Xte_s)
        curve = [round(float(v), 4) for v in model.loss_curve_[:: max(1, len(model.loss_curve_) // 60)]]
    elif model_name == "kmeans":
        km = KMeans(n_clusters=int(params.get("clusters", n_classes)), seed=0).fit(Xtr_s)
        y_pred = km.predict(Xte_s)
        # 聚类无标签评估:用簇大小分布 + inertia
        return {
            "model": model_name,
            "dataset": dname,
            "metrics": {"inertia": round(km.inertia_, 2), "clusters": int(km.k)},
            "curve": [],
            "confusion": [],
            "boundary": _boundary_2d(lambda a: km.predict(a), Xtr_s, ytr, n_classes, cluster=True),
            "scatter": _scatter(Xtr_s, ytr),
        }
    else:
        raise HTTPException(400, f"未知模型 {model_name}")

    acc = accuracy(yte, y_pred)
    # 混淆矩阵
    conf = np.zeros((n_classes, n_classes), int)
    labels = sorted(int(c) for c in np.unique(y))
    pos = {c: i for i, c in enumerate(labels)}
    for t, p in zip(yte, y_pred):
        conf[pos[int(t)], pos[int(p)]] += 1

    Xtr_eval = Xtr if model_name == "tree" else Xtr_s
    return {
        "model": model_name,
        "dataset": dname,
        "metrics": {
            "accuracy": round(float(acc), 4),
            "train_acc": round(float(accuracy(ytr, model.predict(Xtr_eval))), 4),
            "n_test": int(len(yte)),
        },
        "curve": curve,
        "confusion": {"labels": labels, "matrix": conf.tolist()},
        "boundary": _boundary_2d(model.predict, Xtr_eval, ytr, n_classes),
        "scatter": _scatter(Xtr_eval, ytr),
    }


def _pca2(X: np.ndarray) -> np.ndarray:
    """把任意维数据投影到前 2 个主成分(纯 NumPy SVD)。"""
    Xc = X - X.mean(0)
    if Xc.shape[1] <= 2:
        return Xc
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def _scatter(X, y):
    P = _pca2(X)
    return {"points": [[round(float(a), 3), round(float(b), 3), int(c)] for a, b, c in zip(P[:, 0], P[:, 1], y)]}


def _boundary_2d(predict_fn, X, y, n_classes, cluster: bool = False):
    """在 PCA 2D 平面上画决策边界:训练一个 2D 输入→模型输入的映射不可行,
    因此直接在原始空间用前两主成分网格反投影预测。"""
    P = _pca2(X)
    lo, hi = P.min(0) - 0.5, P.max(0) + 0.5
    Vt = _basis(X)
    mu = X.mean(0)
    grid = 40
    us = np.linspace(lo[0], hi[0], grid)
    vs = np.linspace(lo[1], hi[1], grid)
    U, V = np.meshgrid(us, vs)
    pts2 = np.stack([U.ravel(), V.ravel()], 1)
    pts = pts2 @ Vt.T + mu  # 反投影回原始空间
    pred = predict_fn(pts)
    Z = pred.reshape(grid, grid).astype(int)
    out = {
        "u": [lo[0], hi[0]],
        "v": [lo[1], hi[1]],
        "grid": grid,
        "z": Z.tolist(),
        "cluster": cluster,
    }
    return out


def _basis(X):
    Xc = X - X.mean(0)
    if Xc.shape[1] <= 2:
        return np.eye(Xc.shape[1])[:, :2]
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:2].T


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")
