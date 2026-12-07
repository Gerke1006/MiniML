"""mini GPT 的形状、前向与训练收敛测试。"""

import numpy as np

from miniml import CharTokenizer, GPT, GPTConfig, fit_char

TEXT = "the quick brown fox jumps over the lazy dog. " * 20


def make_model(seed=0):
    tok = CharTokenizer(TEXT)
    cfg = GPTConfig(vocab_size=tok.vsize, block_size=16, d_model=32, n_layer=2, n_head=2)
    return GPT(cfg, seed=seed), tok


def test_forward_shape():
    model, tok = make_model()
    idx = np.array([tok.encode(TEXT[:16])])
    logits = model.forward(idx)
    assert logits.data.shape == (1, 16, tok.vsize)


def test_causal_mask():
    # 因果性:改变最后一个 token 不应影响前面位置的输出分布
    model, tok = make_model(seed=1)
    a = np.array([tok.encode(TEXT[:12])])
    b = a.copy()
    b[0, -1] = (b[0, -1] + 1) % tok.vsize
    la = model.forward(a).data[0]
    lb = model.forward(b).data[0]
    assert np.allclose(la[:-1], lb[:-1], atol=1e-10)


def test_training_reduces_loss():
    model, tok = make_model(seed=2)
    data = np.array(tok.encode(TEXT), dtype=np.int64)
    curve = fit_char(model, data, steps=300, batch_size=16, lr=1e-2, log_every=0, seed=0)
    assert np.mean(curve[-30:]) < np.mean(curve[:30]) * 0.8


def test_generate():
    model, tok = make_model(seed=3)
    out = model.generate("the", tok, max_new_tokens=10, temperature=0.8)
    assert out.startswith("the")
    assert len(out) == 13
