"""示例 5:字符级 mini GPT 训练与文本生成。

模型规模刻意很小(CPU 上几分钟内完成),重点演示完整的
Transformer 训练流程:embedding → N×block → LM head → 交叉熵 → Adam。
"""

import time
from pathlib import Path

import numpy as np

from miniml import CharTokenizer, GPT, GPTConfig, fit_char

text = Path(__file__).resolve().parents[1].joinpath("data", "corpus.txt").read_text(encoding="utf-8")
tok = CharTokenizer(text)
data = np.array(tok.encode(text), dtype=np.int64)
print(f"语料 {len(text)} 字符,词表 {tok.vsize}")

cfg = GPTConfig(vocab_size=tok.vsize, block_size=64, d_model=128, n_layer=4, n_head=4)
model = GPT(cfg, seed=42)
n_params = sum(int(np.prod(p.data.shape)) for p in model.parameters())
print(f"参数量: {n_params:,}")

t0 = time.time()
curve = fit_char(model, data, steps=3000, batch_size=32, lr=3e-3, log_every=500, seed=0)
print(f"训练耗时 {time.time() - t0:.1f}s, loss: {curve[0]:.3f} → {np.mean(curve[-100:]):.3f}")

for prompt in ("It was the", "The ships", "In the beginning"):
    print("\n>>>", prompt, model.generate(prompt, tok, max_new_tokens=120, temperature=0.7, seed=1)[len(prompt):])
