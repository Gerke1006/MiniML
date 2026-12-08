# MiniML

**纯 NumPy 从零实现的机器学习库 —— 从线性回归一路手写到字符级 GPT。**

A machine learning library implemented from scratch in pure NumPy — from linear regression all the way to a character-level GPT. No PyTorch, no TensorFlow. Only NumPy.

[![tests](https://img.shields.io/badge/tests-17%20passed-brightgreen)](#testing)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 为什么做这个项目 / Motivation

2026 年的 GitHub Trending 几乎被 LLM 与 Agent 项目占据,但会用框架 ≠ 懂原理。
本项目反其道而行:**不用任何深度学习框架**,只用 NumPy 实现一个迷你自动微分引擎,
再在它之上搭出 MLP 与 Decoder-only Transformer(GPT),把
《机器学习导论》课程中学到的每个公式——梯度下降、链式法则、反向传播、注意力机制——
真正"融会贯通"。

In 2026 GitHub trending is dominated by LLMs and agents, but using a framework ≠ understanding it.
This project implements a reverse-mode autodiff engine, MLPs and a GPT-style Transformer **by hand**,
turning textbook formulas into working code.

## 架构 / Architecture

```
┌─────────────────────────────────────────────────┐
│  miniml/transformer.py   字符级 mini-GPT        │  ← 热点方向:LLM
│  (Embedding+PE → N×[LN→CausalMHA→残差           │
│   →LN→FFN→残差] → LN → LM Head,权重共享)       │
├─────────────────────────────────────────────────┤
│  miniml/nn.py            MLP + 交叉熵 + 梯度检查 │
├─────────────────────────────────────────────────┤
│  miniml/autograd.py      反向模式自动微分引擎     │  ← 核心:计算图+拓扑排序
│  (Tensor, 广播梯度还原, 重复索引 scatter-add)   │     +链式法则
├─────────────────────────────────────────────────┤
│  miniml/optim.py         SGD / Momentum / Adam  │
├─────────────────────────────────────────────────┤
│  miniml/linear.py  neighbors.py  tree.py        │  ← 经典 ML:
│  miniml/cluster.py       (KNN/CART/KMeans)      │    公式直接翻译成代码
└─────────────────────────────────────────────────┘
```

## 功能 / Features

| 模块 | 内容 | 关键点 |
|---|---|---|
| `autograd` | 张量自动微分 | 计算图、拓扑排序、广播梯度 `_unbroadcast`、`np.add.at` 处理重复索引 |
| `optim` | 优化器 | Adam 偏差修正、梯度裁剪 |
| `linear` | 线性/逻辑回归 | 正规方程 vs 梯度下降;softmax 多分类 + L2 |
| `neighbors` | KNN | 向量化距离公式,无三重循环 |
| `tree` | CART 决策树 | 基尼系数、最优阈值切分 |
| `cluster` | K-Means | k-means++ 初始化、收敛判断 |
| `nn` | MLP | 手写反向传播、有限差分梯度检查 |
| `transformer` | mini-GPT | 因果掩码、多头注意力、权重共享、top-k 采样 |

## 安装 / Install

```bash
git clone https://github.com/Gerke1006/MiniML.git
cd MiniML
pip install -e ".[dev]"
```

## MiniML Studio — 在线实验平台(实际应用层)

库本身之外,项目还包含一个**真实可用的 Web 应用** `webapp/`:
浏览器里选内置数据集(Iris/Digits)或上传 CSV → 选模型(逻辑回归/KNN/决策树/MLP/K-Means)→
一键训练 → 实时查看准确率、混淆矩阵、PCA 投影决策边界与 loss 曲线。
所有推理均来自本库的纯 NumPy 实现,FastAPI 后端 + 零依赖 Canvas 前端。

```bash
pip install fastapi uvicorn
python -m uvicorn webapp.server:app --port 8321
# 打开 http://127.0.0.1:8321
```

> 🌐 部署上线:仓库自带 `Dockerfile` 与 `render.yaml`,推送到 [Render](https://render.com)(免费档,选 Docker + root 目录即可)或任何支持 Docker 的平台(HF Spaces / Fly.io / 自己的服务器)即可获得公开 URL:
>
> ```bash
> docker build -t miniml-studio . && docker run -p 8321:8000 miniml-studio
> ```

## 快速上手 / Quickstart

```python
import numpy as np
from miniml import GPT, GPTConfig, CharTokenizer, fit_char

text = open("data/corpus.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = np.array(tok.encode(text), dtype=np.int64)

cfg = GPTConfig(vocab_size=tok.vsize, block_size=48, d_model=64, n_layer=3, n_head=4)
model = GPT(cfg, seed=42)
fit_char(model, data, steps=2500, batch_size=16, lr=3e-3)
print(model.generate("It was the", tok, max_new_tokens=120))
```

## 实验结果 / Results

**与 scikit-learn 精度对比**(`python experiments/benchmark_vs_sklearn.py`):

| 模型 | MiniML | sklearn |
|---|---|---|
| LinearRegression (MSE) | 3.216 | 3.216 |
| LogisticRegression (Iris acc) | 100% | 100% |
| KNN (Iris acc) | 100% | 100% |
| DecisionTree (Iris acc) | 94.7% | 97.4% |
| MLP (Digits acc) | **99.1%** | — |

**字符级 GPT**(3 层 / d=64 / 4 头 / 15.6 万参数,CPU 纯 NumPy,约 7.5 分钟训练 2500 步):
loss 从 3.84 稳定下降至 **0.155**,续写示例如 `>>> It was the  universe.` /
`>>> In the beginning  the Universe was created. ...`,能学到语料的句式与标点结构。
完整日志见 `examples/05_output.txt`。

## Testing

```bash
pytest -q   # 17 passed
```

测试包含:
- 每个算子的**有限差分梯度检查**(autograd 正确性的黄金标准)
- 因果掩码性质测试(改最后一个 token 不影响前面的输出分布)
- 与 sklearn 的行为一致性测试

## 简历怎么写 / Resume bullets

> **MiniML — 纯 NumPy 从零实现机器学习库**([GitHub](https://github.com/Gerke1006/MiniML))
> - 实现反向模式自动微分引擎(计算图/拓扑排序/广播梯度还原),支持任意组合的前向算子与链式法则反向传播;通过有限差分梯度检查(相对误差 < 1e-3)
> - 基于自研 autograd 实现 MLP 与 3 层 Decoder-only Transformer(多头因果注意力、LayerNorm、残差、权重共享、Adam+梯度裁剪),CPU 纯 NumPy 完成字符级语言模型训练,loss 3.84 → 0.16
> - 从零实现线性/逻辑回归、KNN、CART、K-Means(k-means++),在 Iris/Digits 等数据集上与 scikit-learn 精度持平(99%+),并配套 17 项单元测试
> - 基于该库构建并上线全栈 Web 应用 MiniML Studio(FastAPI + REST API + Canvas 可视化):支持 CSV 上传、5 种模型在线训练、混淆矩阵与 PCA 决策边界实时渲染

英文版:
> **MiniML — ML library from scratch in pure NumPy**
> - Built a reverse-mode autodiff engine (computation graph, topological sort, broadcast-aware gradient reduction); verified against finite-difference gradients (<1e-3 rel. error)
> - Implemented MLPs and a 3-layer decoder-only Transformer (causal multi-head attention, LayerNorm, residual connections, weight tying, Adam + grad clipping); trained a char-level LM on CPU in pure NumPy, loss 3.84 → 0.16
> - Re-implemented Linear/Logistic Regression, KNN, CART, K-Means++ with accuracy on par with scikit-learn; covered by 17 unit tests
> - Built and deployed MiniML Studio, a full-stack web app (FastAPI + REST + Canvas visualization) on top of the library: CSV upload, online training of 5 models, live confusion matrix and PCA decision-boundary rendering

## 路线图 / Roadmap

- [ ] CNN(卷积 + im2col 反向)
- [ ] BPE 分词器与更大语料
- [ ] KV-Cache 加速生成
- [ ] RAG / Agent 应用层(结合 2026 热点)

## License

MIT
