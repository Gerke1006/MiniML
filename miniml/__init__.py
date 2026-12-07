"""MiniML:纯 NumPy 从零实现的机器学习库——从线性回归到 mini GPT。"""

from .autograd import Tensor
from .cluster import KMeans
from .linear import LinearRegression, LogisticRegression
from .neighbors import KNeighborsClassifier
from .nn import Linear, MLPClassifier, cross_entropy, gradient_check
from .optim import SGD, Adam, Momentum
from .transformer import CharTokenizer, GPT, GPTConfig, fit_char
from .tree import DecisionTreeClassifier
from .utils import accuracy, mse, r2_score, train_test_split

__version__ = "0.1.0"

__all__ = [
    "Tensor",
    "LinearRegression",
    "LogisticRegression",
    "KNeighborsClassifier",
    "DecisionTreeClassifier",
    "KMeans",
    "Linear",
    "MLPClassifier",
    "cross_entropy",
    "gradient_check",
    "SGD",
    "Momentum",
    "Adam",
    "GPT",
    "GPTConfig",
    "CharTokenizer",
    "fit_char",
    "train_test_split",
    "accuracy",
    "mse",
    "r2_score",
]
