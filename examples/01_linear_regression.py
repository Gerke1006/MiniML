"""示例 1:线性回归——正规方程 vs 梯度下降。"""

import numpy as np

from miniml import LinearRegression, r2_score, train_test_split

rng = np.random.default_rng(0)
X = rng.uniform(-5, 5, (200, 3))
true_w = np.array([1.5, -2.0, 0.5])
y = X @ true_w + 3.0 + rng.standard_normal(200) * 0.5

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, seed=0)

for method in ("normal", "sgd"):
    model = LinearRegression(method=method, lr=0.05, epochs=2000).fit(Xtr, ytr)
    print(f"[{method:6s}] R^2 = {r2_score(yte, model.predict(Xte)):.4f}")
print("真实权重:", true_w, " 正规方程解:", LinearRegression().fit(Xtr, ytr).w.reshape(-1))
