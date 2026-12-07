"""autograd 引擎的有限差分梯度检查。"""

import numpy as np

from miniml.autograd import Tensor


def numerical_grad(fn, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        mi = it.multi_index
        orig = x[mi]
        x[mi] = orig + eps
        f1 = fn()
        x[mi] = orig - eps
        f2 = fn()
        x[mi] = orig
        g[mi] = (f1 - f2) / (2 * eps)
        it.iternext()
    return g


def rel_err(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-8)


def test_add_mul_matmul():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 3))
    b = rng.standard_normal((3, 5))
    ta = Tensor(a, requires_grad=True)
    tb = Tensor(b, requires_grad=True)
    out = (ta @ tb).relu().sum() * 2.0 + ta.sum() * 0.1
    out.backward()

    def f():
        return np.maximum(a @ b, 0).sum() * 2 + a.sum() * 0.1

    # 数值梯度针对 a
    ga_num = np.zeros_like(a)
    eps = 1e-6
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            orig = a[i, j]
            a[i, j] = orig + eps
            f1 = f()
            a[i, j] = orig - eps
            f2 = f()
            a[i, j] = orig
            ga_num[i, j] = (f1 - f2) / (2 * eps)
    assert rel_err(ta.grad, ga_num) < 1e-4


def test_broadcast_grad():
    x = np.random.default_rng(1).standard_normal((3, 4))
    b = np.zeros(4)
    tx = Tensor(x, requires_grad=True)
    tb = Tensor(b, requires_grad=True)
    y = (tx + tb).exp().sum()
    y.backward()
    assert tb.grad.shape == (4,)
    assert rel_err(tb.grad, np.exp(x).sum(0)) < 1e-6


def test_getitem_scatter():
    # embedding 查表:重复索引的梯度必须累加
    E = np.random.default_rng(2).standard_normal((5, 3))
    idx = np.array([1, 1, 3])
    tE = Tensor(E, requires_grad=True)
    out = tE[idx].sum()
    out.backward()
    expected = np.zeros_like(E)
    expected[1] = 2
    expected[3] = 1
    assert np.allclose(tE.grad, expected)


def test_softmax_grad():
    x = np.random.default_rng(3).standard_normal((2, 5))
    tx = Tensor(x, requires_grad=True)
    y = tx.softmax().log()[:, 0].sum()
    y.backward()

    def f():
        e = np.exp(x - x.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        return np.log(p[:, 0]).sum()

    assert rel_err(tx.grad, numerical_grad(f, x)) < 1e-4


def test_pow_grad():
    x = np.abs(np.random.default_rng(4).standard_normal((3, 3))) + 0.5
    tx = Tensor(x, requires_grad=True)
    y = (tx ** 1.5).sum()
    y.backward()
    assert rel_err(tx.grad, 1.5 * x ** 0.5) < 1e-6
