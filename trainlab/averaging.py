"""Iterate averaging: which point of the trajectory is returned.

SGD with a constant step size does not converge; it hovers around a minimum
with variance proportional to the step size. Averaging the iterates removes
that noise floor without lowering the step size (docs/THEORY.md section 5).

* ``NoAverage``    return the last iterate.
* ``EMA``          exponential moving average, variance factor (5.3).
* ``TailAverage``  uniform average over the last part of the budget
                   (Polyak-Ruppert / SWA), variance sigma^2 / (h^2 k) (5.2).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch


class Averager:
    def update(self, params: Sequence[torch.Tensor], progress: float) -> None:
        pass

    def averaged(self) -> Optional[List[torch.Tensor]]:
        """Averaged parameters, or None to mean 'use the live parameters'."""
        return None


class NoAverage(Averager):
    pass


class EMA(Averager):
    def __init__(self, decay: float = 0.999):
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = decay
        self.t = 0
        self.avg: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def update(self, params, progress):
        self.t += 1
        if self.avg is None:
            self.avg = [p.detach().clone() for p in params]
            return
        # Ramp the decay so early averages are not dominated by the initial point.
        d = min(self.decay, (1.0 + self.t) / (10.0 + self.t))
        for a, p in zip(self.avg, params):
            a.mul_(d).add_(p.detach(), alpha=1.0 - d)

    def averaged(self):
        return self.avg


class TailAverage(Averager):
    def __init__(self, start: float = 0.75):
        if not 0.0 <= start < 1.0:
            raise ValueError("start must be in [0, 1)")
        self.start = start
        self.k = 0
        self.avg: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def update(self, params, progress):
        if progress < self.start:
            return
        self.k += 1
        if self.avg is None:
            self.avg = [p.detach().clone() for p in params]
            return
        for a, p in zip(self.avg, params):
            a.add_(p.detach() - a, alpha=1.0 / self.k)

    def averaged(self):
        return self.avg


def build_averager(name: str, ema_decay: float = 0.999, tail_start: float = 0.75) -> Averager:
    if name == "none":
        return NoAverage()
    if name == "ema":
        return EMA(ema_decay)
    if name == "tail":
        return TailAverage(tail_start)
    raise ValueError(f"unknown averaging {name!r}; choose 'none', 'ema' or 'tail'")
