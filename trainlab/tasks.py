"""Synthetic tasks with known ground truth.

The default task is modular arithmetic: given the sequence ``a  op  b  =``
predict ``(a op b) mod p``. It is the standard small problem on which the same
network either memorises its training set or learns the rule, depending only
on how it is trained. That makes it a clean instrument for this repository's
question.

Two knobs make it harder in ways that training procedures react to:

* ``train_frac``: how much of the p*p table is seen.
* ``label_noise``: fraction of training labels replaced by a wrong answer.
  Validation labels carry the same noise (model selection must not see clean
  labels). Test labels are always clean.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import ModelConfig

_OPS = {
    "add": lambda a, b, p: (a + b) % p,
    "sub": lambda a, b, p: (a - b) % p,
    "mul": lambda a, b, p: (a * b) % p,
    "quad": lambda a, b, p: (a * a + a * b + b * b) % p,
}


@dataclass
class Task:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    train_is_noisy: torch.Tensor  # bool mask over training examples
    y_train_clean: torch.Tensor
    vocab_size: int
    seq_len: int
    num_classes: int

    @property
    def n_train(self) -> int:
        return self.x_train.shape[0]

    def model_config(self, **overrides) -> ModelConfig:
        return ModelConfig(vocab_size=self.vocab_size, seq_len=self.seq_len, **overrides)


def _corrupt(y: torch.Tensor, frac: float, num_classes: int, g: torch.Generator):
    """Replace a ``frac`` share of labels with a uniformly random *different* label."""
    n = y.shape[0]
    k = int(round(frac * n))
    mask = torch.zeros(n, dtype=torch.bool)
    if k == 0:
        return y.clone(), mask
    idx = torch.randperm(n, generator=g)[:k]
    shift = torch.randint(1, num_classes, (k,), generator=g)
    y_noisy = y.clone()
    y_noisy[idx] = (y[idx] + shift) % num_classes
    mask[idx] = True
    return y_noisy, mask


def modular_arithmetic(
    p: int = 53,
    op: str = "add",
    train_frac: float = 0.4,
    val_frac: float = 0.1,
    label_noise: float = 0.0,
    seed: int = 0,
) -> Task:
    """Build the modular-arithmetic task.

    The p*p table is split at random into train / validation / test with
    fractions ``train_frac`` / ``val_frac`` / remainder.
    """
    if op not in _OPS:
        raise ValueError(f"unknown op {op!r}; choose from {sorted(_OPS)}")
    if not 0 < train_frac + val_frac < 1:
        raise ValueError("train_frac + val_frac must lie in (0, 1)")
    g = torch.Generator().manual_seed(seed)
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    op_tok, eq_tok = p, p + 1
    x = torch.stack([a, torch.full_like(a, op_tok), b, torch.full_like(a, eq_tok)], dim=1)
    y = _OPS[op](a, b, p)

    n = x.shape[0]
    perm = torch.randperm(n, generator=g)
    n_tr, n_va = int(train_frac * n), int(val_frac * n)
    tr, va, te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

    y_tr, noisy = _corrupt(y[tr], label_noise, p, g)
    y_va, _ = _corrupt(y[va], label_noise, p, g)
    return Task(
        name=f"mod{p}-{op}-train{train_frac:g}-noise{label_noise:g}",
        x_train=x[tr],
        y_train=y_tr,
        x_val=x[va],
        y_val=y_va,
        x_test=x[te],
        y_test=y[te],
        train_is_noisy=noisy,
        y_train_clean=y[tr],
        vocab_size=p + 2,
        seq_len=4,
        num_classes=p,
    )


def full_table_task(p: int = 53, op: str = "add") -> Task:
    """The whole input domain as the training set (and as validation and test).

    Nothing is held out, so this task says nothing about generalisation. It is
    used to obtain *witnesses*: a network that fits the full table shows that
    its architecture can represent the rule (docs/THEORY.md 8.1, 9.3).
    """
    if op not in _OPS:
        raise ValueError(f"unknown op {op!r}; choose from {sorted(_OPS)}")
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    x = torch.stack([a, torch.full_like(a, p), b, torch.full_like(a, p + 1)], dim=1)
    y = _OPS[op](a, b, p)
    return Task(
        name=f"mod{p}-{op}-full-table",
        x_train=x, y_train=y, x_val=x, y_val=y, x_test=x, y_test=y,
        train_is_noisy=torch.zeros(x.shape[0], dtype=torch.bool), y_train_clean=y,
        vocab_size=p + 2, seq_len=4, num_classes=p,
    )  # fmt: skip
