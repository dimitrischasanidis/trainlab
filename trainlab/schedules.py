"""Learning-rate schedules as functions of budget progress s in [0, 1].

Each schedule returns a multiplier m(s) applied to the recipe's base learning
rate. See docs/THEORY.md section 2 for the formulas and for why warm-up is
tied to the stability threshold eta < 2 / lambda_max.
"""
from __future__ import annotations

import math
from typing import Callable

Schedule = Callable[[float], float]


def _warm(s: float, warmup: float) -> float:
    return 1.0 if warmup <= 0 else min(1.0, s / warmup)


def constant(warmup: float = 0.0) -> Schedule:
    return lambda s: _warm(s, warmup)


def warmup_cosine(warmup: float = 0.05, floor: float = 0.0) -> Schedule:
    """Linear warm-up to 1, then half-cosine decay to ``floor``."""

    def m(s: float) -> float:
        if s < warmup:
            return _warm(s, warmup)
        u = (s - warmup) / max(1e-12, 1.0 - warmup)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, u)))

    return m


def warmup_linear(warmup: float = 0.05, floor: float = 0.0) -> Schedule:
    """Linear warm-up to 1, then linear decay to ``floor``."""

    def m(s: float) -> float:
        if s < warmup:
            return _warm(s, warmup)
        u = (s - warmup) / max(1e-12, 1.0 - warmup)
        return floor + (1.0 - floor) * (1.0 - min(1.0, u))

    return m


def inverse_sqrt(warmup: float = 0.05) -> Schedule:
    """Linear warm-up to 1, then m(s) = sqrt(warmup / s)."""
    w = max(warmup, 1e-6)

    def m(s: float) -> float:
        return _warm(s, w) if s < w else math.sqrt(w / s)

    return m


SCHEDULES = {
    "constant": constant,
    "cosine": warmup_cosine,
    "linear": warmup_linear,
    "inverse_sqrt": inverse_sqrt,
}


def build_schedule(name: str, warmup: float) -> Schedule:
    if name not in SCHEDULES:
        raise ValueError(f"unknown schedule {name!r}; choose from {sorted(SCHEDULES)}")
    return SCHEDULES[name](warmup=warmup)
