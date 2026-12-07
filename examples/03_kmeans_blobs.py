"""示例 3:K-Means 聚类 + k-means++ 初始化。"""

import numpy as np
from sklearn.datasets import make_blobs

from miniml import KMeans

X, y_true = make_blobs(n_samples=600, centers=4, cluster_std=0.8, random_state=42)
km = KMeans(n_clusters=4, seed=0).fit(X)
print(f"inertia = {km.inertia_:.1f}")
print("各簇大小:", np.bincount(km.labels_))
print("簇中心:\n", np.round(km.centers_, 2))
