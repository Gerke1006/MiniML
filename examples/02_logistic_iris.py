"""示例 2:softmax 逻辑回归做 Iris 三分类。"""

import numpy as np
from sklearn.datasets import load_iris

from miniml import LogisticRegression, accuracy, train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X = (X - X.mean(0)) / X.std(0)  # 标准化帮助梯度下降收敛
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, seed=0)

model = LogisticRegression(lr=0.5, epochs=1500).fit(Xtr, ytr)
print(f"测试集准确率: {accuracy(yte, model.predict(Xte)):.2%}")
print("预测样例:", model.predict(Xte[:10]))
print("真实标签:", yte[:10])
