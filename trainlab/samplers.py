"""Samplers: which examples are shown, and in what order.

A sampler returns indices and, optionally, per-example weights. The trainer
minimises mean(weights * loss). See docs/THEORY.md section 3.

* ``UniformSampler``     random reshuffling, the standard baseline.
* ``ImportanceSampler``  samples hard examples more often and re-weights by
  1 / (n p_i), which keeps the gradient estimator unbiased for any p with full
  support (3.1). The variance-optimal p is proportional to the per-example
  gradient norm (3.2); the cheap last-layer bound stands in for it (3.5), and a
  uniform mixture caps the weights at 1 / lambda (3.4).
* ``CurriculumSampler``  samples uniformly from the easiest fraction c(s) of
  the data, with c growing to 1. It is deliberately biased; the bias is at most
  2 G (1 - c) and vanishes once c = 1 (3.6, 3.7).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


class Sampler:
    def __init__(self, n: int, batch_size: int, generator: torch.Generator):
        self.n = n
        self.batch_size = min(batch_size, n)
        self.g = generator

    def sample(self, progress: float) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    def observe(self, idx: torch.Tensor, grad_norm: torch.Tensor, loss: torch.Tensor) -> None:
        """Receive fresh per-example statistics for the batch just processed."""

    def wants_rescore(self, progress: float) -> bool:
        """True if the sampler wants a (charged) forward pass over the whole training set."""
        return False

    def set_scores(self, grad_norm: torch.Tensor, loss: torch.Tensor) -> None:
        pass


class UniformSampler(Sampler):
    def __init__(self, n, batch_size, generator):
        super().__init__(n, batch_size, generator)
        self._perm = torch.randperm(n, generator=generator)
        self._ptr = 0

    def sample(self, progress):
        if self._ptr + self.batch_size > self.n:
            self._perm = torch.randperm(self.n, generator=self.g)
            self._ptr = 0
        idx = self._perm[self._ptr : self._ptr + self.batch_size]
        self._ptr += self.batch_size
        return idx, None


class ImportanceSampler(Sampler):
    def __init__(self, n, batch_size, generator, uniform_mix: float = 0.3):
        super().__init__(n, batch_size, generator)
        if not 0.0 < uniform_mix <= 1.0:
            raise ValueError("uniform_mix must be in (0, 1] so that every example keeps positive probability")
        self.uniform_mix = uniform_mix
        self.scores = torch.ones(n)

    def probabilities(self) -> torch.Tensor:
        q = self.scores / self.scores.sum()
        return (1.0 - self.uniform_mix) * q + self.uniform_mix / self.n

    def sample(self, progress):
        p = self.probabilities()
        idx = torch.multinomial(p, self.batch_size, replacement=True, generator=self.g)
        weights = 1.0 / (self.n * p[idx])
        return idx, weights

    def observe(self, idx, grad_norm, loss):
        self.scores[idx] = grad_norm.clamp_min(1e-8)

    def set_scores(self, grad_norm, loss):
        self.scores = grad_norm.clamp_min(1e-8).clone()


class CurriculumSampler(Sampler):
    """Easy-to-hard pacing on the current per-example loss.

    competence c(s) = min(1, start + (1 - start) * s / full_at)

    Difficulty is the model's own loss on each example ("self-paced"), refreshed
    by a full forward pass every ``rescore_every`` of the budget while c < 1.
    Those passes are charged to the budget.
    """

    def __init__(self, n, batch_size, generator, start: float = 0.3, full_at: float = 0.5, rescore_every: float = 0.05):
        super().__init__(n, batch_size, generator)
        if not 0.0 < start <= 1.0 or full_at <= 0.0:
            raise ValueError("need 0 < start <= 1 and full_at > 0")
        self.start, self.full_at, self.rescore_every = start, full_at, rescore_every
        self.difficulty = torch.zeros(n)
        self._next_rescore = 0.0

    def competence(self, progress: float) -> float:
        return min(1.0, self.start + (1.0 - self.start) * progress / self.full_at)

    def sample(self, progress):
        m = math.ceil(self.competence(progress) * self.n)
        if m >= self.n:
            return torch.randint(self.n, (self.batch_size,), generator=self.g), None
        pool = torch.topk(self.difficulty, m, largest=False).indices
        pick = torch.randint(m, (self.batch_size,), generator=self.g)
        return pool[pick], None

    def observe(self, idx, grad_norm, loss):
        self.difficulty[idx] = loss

    def wants_rescore(self, progress):
        if self.competence(progress) >= 1.0 or progress < self._next_rescore:
            return False
        self._next_rescore = progress + self.rescore_every
        return True

    def set_scores(self, grad_norm, loss):
        self.difficulty = loss.clone()


def build_sampler(name: str, n: int, batch_size: int, generator: torch.Generator, **kw) -> Sampler:
    if name == "uniform":
        return UniformSampler(n, batch_size, generator)
    if name == "importance":
        return ImportanceSampler(n, batch_size, generator, uniform_mix=kw.get("uniform_mix", 0.3))
    if name == "curriculum":
        return CurriculumSampler(
            n, batch_size, generator, start=kw.get("start", 0.3), full_at=kw.get("full_at", 0.5)
        )
    raise ValueError(f"unknown sampler {name!r}; choose 'uniform', 'importance' or 'curriculum'")
