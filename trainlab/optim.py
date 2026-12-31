"""Update rules: how a gradient becomes a parameter change.

The rules are implemented from scratch (rather than through ``torch.optim``)
for two reasons: the code then reads line-for-line like the formulas in
docs/THEORY.md section 1, and the update *direction* u_t is exposed, which the
hypergradient learning-rate rule (section 6) needs.

Every rule has the form

    theta_{t+1} = theta_t - eta_t * (u_t + wd * theta_t)

with decoupled weight decay applied to matrices and embeddings only.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence

import torch

Tensors = Sequence[torch.Tensor]


class UpdateRule:
    def __init__(self, params: Iterable[torch.Tensor], lr: float, weight_decay: float = 0.0):
        self.params: List[torch.Tensor] = list(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0
        self.last_direction: Optional[List[torch.Tensor]] = None

    def _direction(self, grads: Tensors) -> List[torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def step(self, grads: Tensors, lr: Optional[float] = None) -> float:
        """Apply one update with step size ``lr`` (defaults to ``self.lr``)."""
        self.t += 1
        lr = self.lr if lr is None else lr
        u = self._direction(grads)
        if self.weight_decay:
            u = [d + self.weight_decay * p if p.ndim >= 2 else d for d, p in zip(u, self.params)]
        for p, d in zip(self.params, u):
            p.add_(d, alpha=-lr)
        self.last_direction = u
        return lr


class SGD(UpdateRule):
    """Heavy-ball momentum: v <- mu v + g,  u = v  (Nesterov: u = g + mu v)."""

    def __init__(self, params, lr, momentum: float = 0.9, nesterov: bool = False, weight_decay: float = 0.0):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.nesterov = nesterov
        self.v = [torch.zeros_like(p) for p in self.params]

    def _direction(self, grads):
        out = []
        for v, g in zip(self.v, grads):
            v.mul_(self.momentum).add_(g)
            out.append(g + self.momentum * v if self.nesterov else v.clone())
        return out


class AdamW(UpdateRule):
    """Adam with bias correction and decoupled weight decay.

        m <- b1 m + (1 - b1) g            m_hat = m / (1 - b1^t)
        v <- b2 v + (1 - b2) g*g          v_hat = v / (1 - b2^t)
        u  = m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, params, lr, betas=(0.9, 0.98), eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, lr, weight_decay)
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def _direction(self, grads):
        c1 = 1.0 - self.b1**self.t
        c2 = 1.0 - self.b2**self.t
        out = []
        for m, v, g in zip(self.m, self.v, grads):
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            out.append((m / c1) / ((v / c2).sqrt() + self.eps))
        return out


class HypergradientLR:
    """Online learning-rate adaptation by gradient descent on the learning rate.

    With theta_t = theta_{t-1} - eta * u_{t-1}, the derivative of the current
    loss with respect to the step size just used is

        d f(theta_t) / d eta = - <grad f(theta_t), u_{t-1}>      (THEORY 6.1)

    ``additive``        eta <- eta + kappa * <g_t, u_{t-1}>          (exact rule)
    ``multiplicative``  eta <- eta * exp(kappa * cos(g_t, u_{t-1}))  (scale-free)

    Both move eta in the direction of the negative hypergradient, so they share
    fixed points. ``kappa = 0`` disables adaptation.
    """

    def __init__(self, lr: float, kappa: float = 0.0, mode: str = "multiplicative", max_ratio: float = 100.0):
        if mode not in ("additive", "multiplicative"):
            raise ValueError(mode)
        self.lr = lr
        self.kappa = kappa
        self.mode = mode
        self._lo, self._hi = lr / max_ratio, lr * max_ratio

    @torch.no_grad()
    def update(self, grads: Tensors, last_direction: Optional[Tensors]) -> float:
        if self.kappa == 0.0 or last_direction is None:
            return self.lr
        dot = sum(float((g * u).sum()) for g, u in zip(grads, last_direction))
        gn = un = 0.0
        if self.mode != "additive":
            gn = math.sqrt(sum(float((g * g).sum()) for g in grads))
            un = math.sqrt(sum(float((u * u).sum()) for u in last_direction))
        return self.update_from_stats(dot, gn, un)

    def update_from_stats(self, dot: float, grad_norm: float, direction_norm: float) -> float:
        """The same update from precomputed <g, u>, ||g|| and ||u||.

        Lets a GPU training loop compute the three numbers in one device round
        trip instead of one per parameter tensor.
        """
        if self.kappa == 0.0:
            return self.lr
        if self.mode == "additive":
            self.lr = self.lr + self.kappa * dot
        else:
            cos = dot / (grad_norm * direction_norm + 1e-30)
            self.lr = self.lr * math.exp(self.kappa * cos)
        self.lr = min(self._hi, max(self._lo, self.lr))
        return self.lr


def build_update_rule(name: str, params, lr: float, weight_decay: float, momentum: float, betas) -> UpdateRule:
    if name == "sgd":
        return SGD(params, lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adamw":
        return AdamW(params, lr, betas=tuple(betas), weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}; choose 'sgd' or 'adamw'")


def global_norm(tensors: Tensors) -> float:
    return math.sqrt(sum(float((t * t).sum()) for t in tensors))
