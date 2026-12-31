"""Compute accounting.

Training procedures differ in what one "step" costs: sharpness-aware
minimisation needs two gradient evaluations per step, distillation adds a
teacher forward pass, a curriculum re-scores the dataset. Comparing recipes at
an equal number of steps would hide those costs, so every recipe is given the
same budget in a hardware-independent unit:

    1 unit = one forward + backward pass on one example ("example-gradient").

A forward-only pass is charged ``FORWARD_COST`` units. The usual rule of thumb
is that the backward pass costs about twice the forward pass, hence 1/3.

Schedules, curricula and averaging windows are indexed by the *fraction of
budget spent*, never by the step count, so they span the same amount of
compute for every recipe.
"""
from __future__ import annotations

FORWARD_COST = 1.0 / 3.0


class Budget:
    def __init__(self, total: float):
        if total <= 0:
            raise ValueError("budget must be positive")
        self.total = float(total)
        self.spent = 0.0

    def charge_grad(self, n_examples: int, passes: int = 1) -> None:
        self.spent += float(n_examples) * passes

    def charge_forward(self, n_examples: int) -> None:
        self.spent += float(n_examples) * FORWARD_COST

    @property
    def fraction(self) -> float:
        return min(1.0, self.spent / self.total)

    @property
    def exhausted(self) -> bool:
        return self.spent >= self.total
