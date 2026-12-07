"""miniml.transformer:字符级 mini GPT(Decoder-only Transformer),纯 NumPy autograd 实现。

结构对应原论文 "Attention Is All You Need" 与 GPT-2:
    Embedding + Positional Encoding
    → N × [ LayerNorm → Causal Multi-Head Attention → 残差
           LayerNorm → FFN(4d) → 残差 ]
    → LayerNorm → LM Head → softmax 交叉熵
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autograd import Tensor
from .nn import Linear, cross_entropy
from .optim import Adam


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.0  # 纯演示,不实现 dropout


class LayerNorm:
    def __init__(self, dim: int, eps: float = 1e-5):
        self.g = Tensor(np.ones(dim), requires_grad=True)
        self.b = Tensor(np.zeros(dim), requires_grad=True)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc * (var + self.eps) ** -0.5 * self.g + self.b

    def parameters(self):
        return [self.g, self.b]


class CausalSelfAttention:
    def __init__(self, cfg: GPTConfig, seed: int = 0):
        assert cfg.d_model % cfg.n_head == 0
        self.qkv = Linear(cfg.d_model, 3 * cfg.d_model, seed=seed)
        self.proj = Linear(cfg.d_model, cfg.d_model, seed=seed + 1)
        self.n_head = cfg.n_head
        self.dh = cfg.d_model // cfg.n_head
        # 因果掩码:上三角置 -inf,保证位置 t 只能看到 <= t 的 token
        mask = np.triu(np.full((cfg.block_size, cfg.block_size), -np.inf), k=1)
        self.mask = mask

    def __call__(self, x: Tensor) -> Tensor:
        B, T, d = x.data.shape
        qkv = self.qkv(x)  # (B,T,3d)
        q = qkv[:, :, :d].reshape(B, T, self.n_head, self.dh).swapaxes(1, 2)
        k = qkv[:, :, d:2 * d].reshape(B, T, self.n_head, self.dh).swapaxes(1, 2)
        v = qkv[:, :, 2 * d:].reshape(B, T, self.n_head, self.dh).swapaxes(1, 2)
        att = (q @ k.swapaxes(-1, -2)) * (1.0 / np.sqrt(self.dh)) + self.mask[:T, :T]
        att = att.softmax(axis=-1)
        y = (att @ v).swapaxes(1, 2).reshape(B, T, d)
        return self.proj(y)

    def parameters(self):
        return self.qkv.parameters() + self.proj.parameters()


class FeedForward:
    def __init__(self, cfg: GPTConfig, seed: int = 0):
        self.fc1 = Linear(cfg.d_model, 4 * cfg.d_model, seed=seed)
        self.fc2 = Linear(4 * cfg.d_model, cfg.d_model, seed=seed + 1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.fc2(self.fc1(x).relu())

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters()


class TransformerBlock:
    def __init__(self, cfg: GPTConfig, seed: int = 0):
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg, seed=seed)
        self.ln2 = LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg, seed=seed + 2)

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

    def parameters(self):
        return self.ln1.parameters() + self.attn.parameters() + self.ln2.parameters() + self.ffn.parameters()


class GPT:
    def __init__(self, cfg: GPTConfig, seed: int = 0):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.wte = Tensor(rng.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.02, requires_grad=True)
        self.wpe = Tensor(rng.standard_normal((cfg.block_size, cfg.d_model)) * 0.02, requires_grad=True)
        self.blocks = [TransformerBlock(cfg, seed=seed * 100 + i) for i in range(cfg.n_layer)]
        self.lnf = LayerNorm(cfg.d_model)
        self.head = Linear(cfg.d_model, cfg.vocab_size, seed=seed + 7)
        # 权重共享(GPT-2 风格):embedding 与输出投影共用
        self.head.W = self.wte

    def forward(self, idx: np.ndarray) -> Tensor:
        """idx: (B,T) 整数 token → logits (B,T,V)。"""
        B, T = idx.shape
        x = self.wte[idx] + self.wpe[:T]
        for block in self.blocks:
            x = block(x)
        return self.head(self.lnf(x))

    def loss(self, idx: np.ndarray, targets: np.ndarray) -> Tensor:
        logits = self.forward(idx)
        return cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1))

    def parameters(self):
        params = [self.wte, self.wpe]
        for b in self.blocks:
            params += b.parameters()
        params += self.lnf.parameters() + [self.head.b]
        return params

    def generate(self, prompt: str, tokenizer, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_k: int = 40, seed: int = 0) -> str:
        """自回归采样生成。"""
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt)
        ctx = np.array([ids], dtype=np.int64)
        for _ in range(max_new_tokens):
            ctx_cond = ctx[:, -self.cfg.block_size:]
            logits = self.forward(ctx_cond)[:, -1, :] / temperature
            logits = logits.data[0]
            k = min(top_k, len(logits)) if top_k else 0
            if k:
                cutoff = np.sort(logits)[-k]
                logits = np.where(logits >= cutoff, logits, -np.inf)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            nxt = rng.choice(self.cfg.vocab_size, p=p)
            ctx = np.concatenate([ctx, np.array([[nxt]])], axis=1)
        return tokenizer.decode(ctx[0].tolist())


def fit_char(model: GPT, data: np.ndarray, steps: int = 2000, batch_size: int = 32,
             lr: float = 3e-3, log_every: int = 200, seed: int = 0):
    """在 token 序列 data (N,) 上训练字符级语言模型,返回 loss 曲线。"""
    rng = np.random.default_rng(seed)
    opt = Adam(model.parameters(), lr=lr)
    T = model.cfg.block_size
    curve = []
    for step in range(steps):
        ix = rng.integers(0, len(data) - T - 1, batch_size)
        idx = np.stack([data[i:i + T] for i in ix])
        targets = np.stack([data[i + 1:i + T + 1] for i in ix])
        loss = model.loss(idx, targets)
        opt.zero_grad()
        loss.backward()
        # 梯度裁剪,训练更稳
        for p in model.parameters():
            if p.grad is not None:
                np.clip(p.grad, -1.0, 1.0, out=p.grad)
        opt.step()
        curve.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")
    return curve


class CharTokenizer:
    """最朴素的字符表分词器:每个字符一个 token。"""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.vsize = len(self.chars)
        self.c2i = {c: i for i, c in enumerate(self.chars)}
        self.i2c = {i: c for c, i in self.c2i.items()}

    def encode(self, s: str, errors: str = "ignore") -> list[int]:
        return [self.c2i[c] for c in s if c in self.c2i or errors == "raise"]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.i2c[i] for i in ids)
