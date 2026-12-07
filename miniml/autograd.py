"""miniml.autograd
==================

一个极简的张量自动微分引擎(reverse-mode autodiff),仅依赖 NumPy。

设计思路与 PyTorch / micrograd 相同:
- 每次算子运算都会记录一个 ``_backward`` 闭包与前驱节点 ``_prev``;
- 由此构成计算图(DAG);
- ``Tensor.backward()`` 对计算图做拓扑排序,再从根节点反向传播梯度。

这是整个库的"承上启下"模块:向上支撑 ``nn`` 与 ``transformer``,
向下把 NumPy 广播、矩阵乘、链式法则等基础知识串起来。
"""

from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """把广播产生的梯度还原回原张量形状(对多出来的轴求和、对长度为 1 的轴 squeeze)。"""
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _rg(*ts) -> bool:
    """算子输出的 requires_grad:任一输入需要梯度则为 True(micrograd 风格)。"""
    return any(t.requires_grad for t in ts if isinstance(t, Tensor))


class Tensor:
    """携带梯度的 ndarray 包装。"""

    __slots__ = ("data", "grad", "_backward", "_prev", "requires_grad")

    def __init__(self, data, requires_grad: bool = False):
        self.data = np.asarray(data, dtype=np.float64 if requires_grad else None)
        self.grad: np.ndarray | None = None
        self.requires_grad = bool(requires_grad)
        self._backward = None
        self._prev: set[Tensor] = set()

    # ---------- 反向传播 ----------
    def backward(self, root_grad: np.ndarray | None = None) -> None:
        """从当前节点(通常是标量 loss)出发反向传播梯度。"""
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(v: Tensor) -> None:
            if id(v) in visited:
                return
            visited.add(id(v))
            for p in v._prev:
                build(p)
            topo.append(v)

        build(self)
        if root_grad is None:
            root_grad = np.ones_like(self.data)
        self.grad = root_grad
        for v in reversed(topo):
            if v._backward is not None:
                v._backward()

    def zero_grad(self) -> None:
        self.grad = None

    def _add_grad(self, g: np.ndarray) -> None:
        self.grad = g if self.grad is None else self.grad + g

    # ---------- 算子 ----------
    def __add__(self, other):
        other_t = other if isinstance(other, Tensor) else None
        o = other.data if other_t is not None else np.asarray(other)
        out = Tensor(self.data + o, requires_grad=_rg(self, other))

        def _b():
            g = out.grad
            if self.requires_grad:
                self._add_grad(_unbroadcast(g, self.data.shape))
            if other_t is not None and other_t.requires_grad:
                other_t._add_grad(_unbroadcast(g, other_t.data.shape))

        out._backward = _b
        out._prev = {self, other_t} if other_t is not None else {self}
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self.__add__(other * -1 if isinstance(other, Tensor) else -np.asarray(other))

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __neg__(self):
        return self * -1.0

    def __mul__(self, other):
        other_t = other if isinstance(other, Tensor) else None
        o = other.data if other_t is not None else np.asarray(other)
        out = Tensor(self.data * o, requires_grad=_rg(self, other))

        def _b():
            g = out.grad
            if self.requires_grad:
                self._add_grad(_unbroadcast(g * o, self.data.shape))
            if other_t is not None and other_t.requires_grad:
                other_t._add_grad(_unbroadcast(g * self.data, other_t.data.shape))

        out._backward = _b
        out._prev = {self, other_t} if other_t is not None else {self}
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __matmul__(self, other):
        other_t = other if isinstance(other, Tensor) else None
        o = other.data if other_t is not None else np.asarray(other)
        out = Tensor(self.data @ o, requires_grad=_rg(self, other))

        def _b():
            g = out.grad
            if self.requires_grad:
                # 共享权重跨 batch 广播时,需把梯度 unbroadcast 回原形状
                self._add_grad(_unbroadcast(g @ np.swapaxes(o, -1, -2), self.data.shape))
            if other_t is not None and other_t.requires_grad:
                other_t._add_grad(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, other_t.data.shape))

        out._backward = _b
        out._prev = {self, other_t} if other_t is not None else {self}
        return out

    def __truediv__(self, other):
        return self * (other ** -1 if isinstance(other, Tensor) else np.asarray(other) ** -1)

    def __pow__(self, p):
        out = Tensor(self.data ** p, requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad * p * self.data ** (p - 1))

        out._backward = _b
        out._prev = {self}
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad * out.data)

        out._backward = _b
        out._prev = {self}
        return out

    def log(self):
        out = Tensor(np.log(self.data), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad / self.data)

        out._backward = _b
        out._prev = {self}
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad * (self.data > 0))

        out._backward = _b
        out._prev = {self}
        return out

    def tanh(self):
        out = Tensor(np.tanh(self.data), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad * (1.0 - out.data ** 2))

        out._backward = _b
        out._prev = {self}
        return out

    def softmax(self, axis: int = -1):
        m = self.data.max(axis=axis, keepdims=True)
        e = np.exp(self.data - m)
        out = Tensor(e / e.sum(axis=axis, keepdims=True), requires_grad=_rg(self))
        s = out.data

        def _b():
            if self.requires_grad:
                g = out.grad
                gs = g * s
                self._add_grad(gs - s * gs.sum(axis=axis, keepdims=True))

        out._backward = _b
        out._prev = {self}
        return out

    def sum(self, axis=None, keepdims: bool = False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                g = out.grad
                if axis is None or keepdims:
                    sg = np.broadcast_to(g, self.data.shape)
                else:
                    ax = axis if isinstance(axis, int) else max(axis)
                    if ax < 0:
                        ax = self.data.ndim + ax
                    shape = list(self.data.shape)
                    shape[ax] = 1
                    sg = np.broadcast_to(g.reshape(shape), self.data.shape)
                self._add_grad(np.array(sg))

        out._backward = _b
        out._prev = {self}
        return out

    def mean(self, axis=None, keepdims: bool = False):
        n = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int)
            else int(np.prod([self.data.shape[a] for a in axis]))
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        orig = self.data.shape
        out = Tensor(self.data.reshape(shape), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(out.grad.reshape(orig))

        out._backward = _b
        out._prev = {self}
        return out

    def swapaxes(self, a, b):
        out = Tensor(np.swapaxes(self.data, a, b), requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                self._add_grad(_unbroadcast(np.swapaxes(out.grad, a, b), self.data.shape))

        out._backward = _b
        out._prev = {self}
        return out

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], requires_grad=_rg(self))

        def _b():
            if self.requires_grad:
                g = np.zeros_like(self.data)
                # np.add.at 保证重复索引(如 embedding 查表)的梯度正确累加
                np.add.at(g, idx, out.grad)
                self._add_grad(g)

        out._backward = _b
        out._prev = {self}
        return out

    # ---------- 工具 ----------
    def item(self) -> float:
        return float(self.data)

    def detach(self) -> np.ndarray:
        return self.data

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"


def randn(*shape, scale: float = 1.0, requires_grad: bool = True, seed: int | None = None) -> Tensor:
    rng = np.random.default_rng(seed)
    return Tensor(rng.standard_normal(shape) * scale, requires_grad=requires_grad)


def zeros(*shape, requires_grad: bool = True) -> Tensor:
    return Tensor(np.zeros(shape), requires_grad=requires_grad)
