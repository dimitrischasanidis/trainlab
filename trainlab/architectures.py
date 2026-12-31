"""Control architectures.

Everything else in this repository holds the network fixed. This file exists
for the one experiment that must not: to claim that the training procedure
matters more than the architecture, the architecture has to be varied too
(docs/THEORY.md section 9, scripts/run_grid.py).

All networks map a token sequence (B, T) to logits (B, vocab) and are sized to
about the same parameter count as the reference transformer, so that a
difference between them is a difference of *kind*, not of size.

    transformer      the reference network of model.py (2 layers, width 64)
    transformer-1l   one layer, width 88: same family, shallower and wider
    mlp              embeddings of the two operands, concatenated, two hidden layers
    gru              a gated recurrent network read left to right

The recurrent cell is written out with linear layers so that second
derivatives are available, as in model.py.
"""
from __future__ import annotations

from typing import Callable, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ModelConfig, build_model
from .tasks import Task


class MLPNet(nn.Module):
    """No attention, no recurrence: looks only at the operand positions."""

    def __init__(self, vocab_size: int, d_embed: int = 64, hidden: int = 240):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_embed)
        self.fc1 = nn.Linear(2 * d_embed, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.tok(idx[:, 0]), self.tok(idx[:, 2])], dim=-1)
        return self.head(F.gelu(self.fc2(F.gelu(self.fc1(x)))))


class GRUNet(nn.Module):
    """A single-layer GRU over the token sequence; the last state is classified."""

    def __init__(self, vocab_size: int, d_embed: int = 64, hidden: int = 148):
        super().__init__()
        self.hidden = hidden
        self.tok = nn.Embedding(vocab_size, d_embed)
        self.x2h = nn.Linear(d_embed, 3 * hidden)
        self.h2h = nn.Linear(hidden, 3 * hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        emb = self.tok(idx)
        h = emb.new_zeros(idx.shape[0], self.hidden)
        for t in range(idx.shape[1]):
            xr, xz, xn = self.x2h(emb[:, t]).chunk(3, dim=-1)
            hr, hz, hn = self.h2h(h).chunk(3, dim=-1)
            r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
            n = torch.tanh(xn + r * hn)
            h = (1.0 - z) * n + z * h
        return self.head(h)


def _seeded(make: Callable[[], nn.Module], seed: int) -> nn.Module:
    """Build with PyTorch's default initialisation, made a function of ``seed`` only."""
    state = torch.random.get_rng_state()
    torch.manual_seed(7_919 * (seed + 1))
    try:
        return make()
    finally:
        torch.random.set_rng_state(state)


def _small_init(model: nn.Module, seed: int) -> nn.Module:
    """The transformer's initialisation applied to another network: N(0, 0.02^2) matrices, zero biases."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02, generator=g)
            else:
                p.zero_()
    return model


ARCHITECTURES: Dict[str, str] = {
    "transformer": "Transformer, 2 layers",
    "transformer-1l": "Transformer, 1 layer",
    "mlp": "MLP",
    "gru": "GRU",
    # The same two networks started from the transformer's small initialisation.
    # Not new architectures: a control for how much of an "architecture effect" is the starting point.
    "mlp-small-init": "MLP, small init",
    "gru-small-init": "GRU, small init",
}


def build_architecture(name: str, task: Task, seed: int = 0) -> nn.Module:
    """Build architecture ``name`` for ``task``; the weights depend only on ``seed``.

    The transformers use the initialisation of ``model.build_model``; the MLP
    and the GRU use PyTorch's defaults, which is what each family is normally
    trained from.
    """
    if name == "transformer":
        return build_model(task.model_config(), seed=seed)
    if name == "transformer-1l":
        return build_model(ModelConfig(task.vocab_size, task.seq_len, d_model=88, n_layer=1, n_head=4), seed=seed)
    if name == "mlp":
        return _seeded(lambda: MLPNet(task.vocab_size), seed)
    if name == "gru":
        return _seeded(lambda: GRUNet(task.vocab_size), seed)
    if name == "mlp-small-init":
        return _small_init(MLPNet(task.vocab_size), seed)
    if name == "gru-small-init":
        return _small_init(GRUNet(task.vocab_size), seed)
    raise ValueError(f"unknown architecture {name!r}; choose from {sorted(ARCHITECTURES)}")
