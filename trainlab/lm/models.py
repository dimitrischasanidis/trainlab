"""Byte-level language models in three families and four sizes.

Every model maps tokens (B, T) to next-byte logits (B, T, 256) and is causal:
the logits at position t depend only on tokens 0..t (checked in the tests).

    transformer   pre-LayerNorm decoder; attention uses PyTorch's fused kernel
    lstm          stacked LSTM (cuDNN on a GPU)
    tcn           residual stack of dilated causal convolutions

Within a size class the three families have about the same number of
parameters (within 10%), so that a difference between them is a difference of
kind, not of size:

    xs  ~0.1 M    for smoke tests
    s   ~1.5 M
    m   ~6 M
    l   ~25 M
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256

LM_ARCHITECTURES: Dict[str, str] = {"transformer": "Transformer", "lstm": "LSTM", "tcn": "Causal CNN"}

# (width, depth) per family and size; chosen for matched parameter counts.
LM_SIZES: Dict[str, Dict[str, Dict[str, int]]] = {
    "xs": {"transformer": dict(d=64, layers=2, heads=4), "lstm": dict(hidden=84, layers=2), "tcn": dict(channels=58, blocks=6)},
    "s": {"transformer": dict(d=160, layers=5, heads=4), "lstm": dict(hidden=308, layers=2), "tcn": dict(channels=178, blocks=8)},
    "m": {"transformer": dict(d=256, layers=8, heads=8), "lstm": dict(hidden=628, layers=2), "tcn": dict(channels=364, blocks=8)},
    "l": {"transformer": dict(d=512, layers=8, heads=8), "lstm": dict(hidden=1256, layers=2), "tcn": dict(channels=726, blocks=8)},
}


class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TransformerLM(nn.Module):
    def __init__(self, ctx: int, d: int, layers: int, heads: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos[: idx.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


class LSTMLM(nn.Module):
    def __init__(self, ctx: int, hidden: int, layers: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True)
        self.ln_f = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, VOCAB, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.tok(idx))
        return self.head(self.ln_f(out))


class _CausalConv(nn.Module):
    """Conv1d over (B, T, C) that pads on the left only, so position t never sees t+1."""

    def __init__(self, channels: int, dilation: int, kernel: int = 3):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        # LayerNorm acts on the channel axis at each time step; a norm over time would leak the future.
        self.ln1, self.ln2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.c1, self.c2 = _CausalConv(channels, dilation), _CausalConv(channels, dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.gelu(self.ln1(x)))
        return x + self.c2(F.gelu(self.ln2(h)))


class TCNLM(nn.Module):
    def __init__(self, ctx: int, channels: int, blocks: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, channels)
        self.blocks = nn.ModuleList([_TCNBlock(channels, 2**i) for i in range(blocks)])
        self.ln_f = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, VOCAB, bias=False)
        self.receptive_field = 1 + sum(4 * 2**i for i in range(blocks))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def build_lm(arch: str, size: str, ctx: int, seed: int = 0, init: str = "family") -> nn.Module:
    """Build a language model whose initial weights depend only on ``seed``.

    ``init="family"`` uses each family's conventional start: N(0, 0.02^2)
    matrices for the transformer, PyTorch's defaults for the LSTM and the
    causal CNN. ``init="small"`` gives all three the transformer's scheme. The
    CPU experiments found the starting point to matter a great deal, so it is
    exposed as an experimental factor.
    """
    if arch not in LM_ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}; choose from {sorted(LM_ARCHITECTURES)}")
    if size not in LM_SIZES:
        raise ValueError(f"unknown size {size!r}; choose from {sorted(LM_SIZES)}")
    if init not in ("family", "small"):
        raise ValueError("init must be 'family' or 'small'")
    cfg = LM_SIZES[size][arch]
    state = torch.random.get_rng_state()
    torch.manual_seed(104_729 * (seed + 1))
    try:
        model = {"transformer": TransformerLM, "lstm": LSTMLM, "tcn": TCNLM}[arch](ctx, **cfg)
        if init == "small" or arch == "transformer":
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.02)
                    elif "ln" in name and name.endswith("weight"):
                        p.fill_(1.0)
                    else:
                        p.zero_()
    finally:
        torch.random.set_rng_state(state)
    return model
