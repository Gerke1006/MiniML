"""示例 4:用自研 autograd 训练 MLP 做手写数字识别(8x8 digits)。"""

import numpy as np
from sklearn.datasets import load_digits

from miniml import MLPClassifier, accuracy, gradient_check, train_test_split

digits = load_digits()
X, y = digits.data / 16.0, digits.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, seed=0)

model = MLPClassifier(hidden_sizes=(128, 64), seed=0)
# 先做梯度检查,证明反向传播实现正确
model.classes_ = np.unique(ytr)
model._build(64, 10)
print(f"梯度检查最大相对误差: {gradient_check(model, Xtr[:16], ytr[:16]):.2e}")

model = MLPClassifier(hidden_sizes=(128, 64), seed=0).fit(
    Xtr, ytr, epochs=200, lr=0.01, batch_size=32, verbose=True
)
print(f"测试集准确率: {accuracy(yte, model.predict(Xte)):.2%}")
