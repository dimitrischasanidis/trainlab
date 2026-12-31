"""Objectives: what the training procedure asks the network to minimise.

All functions return per-example values of shape (B,) so that samplers can
re-weight them. Formulas and gradients are derived in docs/THEORY.md section 4.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def per_example_ce(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy against the target (1 - eps) * onehot(y) + eps / K."""
    return F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)


def per_example_kd(student_logits: torch.Tensor, teacher_logits: torch.Tensor, tau: float) -> torch.Tensor:
    """Distillation loss tau^2 * KL(p_T^tau || p_S^tau), per example.

    The tau^2 factor keeps the gradient O(1) as tau grows (THEORY 4.3).
    """
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    pt = F.softmax(teacher_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
    return (tau * tau) * (pt * (log_pt - log_ps)).sum(dim=-1)


@torch.no_grad()
def last_layer_grad_norm(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """||softmax(z) - onehot(y)||_2: the norm of d(loss)/d(logits).

    It upper-bounds each example's full gradient norm up to the Jacobian norm
    and comes for free from the forward pass (THEORY 3.5). The importance
    sampler uses it as its score.
    """
    p = F.softmax(logits, dim=-1)
    p[torch.arange(p.shape[0]), y] -= 1.0
    return p.norm(dim=-1)
