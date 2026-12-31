"""Searching over training procedures.

If the way we train is the bottleneck, the training procedure itself should be
optimised. ``successive_halving`` does that under a fixed compute budget: start
many recipes on a small budget, keep the best 1/r, give the survivors r times
more, repeat. Budget and survival guarantees are in docs/THEORY.md 6.3 and 6.4.

Selection uses the *validation* split only. The test split is never looked at
during the search.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

from .recipe import Recipe
from .trainer import Trainer


def num_rungs(n: int, reduction: int) -> int:
    """Smallest J with reduction**J >= n."""
    j, cap = 0, 1
    while cap < n:
        cap *= reduction
        j += 1
    return j


def halving_budget(n: int, max_budget: float, reduction: int = 2) -> float:
    """Total compute of successive halving with resumed runs.

    Equals R * (1 + J * (1 - 1/r)) when n = r**J (THEORY 6.3).
    """
    J = num_rungs(n, reduction)
    total, prev = 0.0, 0.0
    for j in range(J + 1):
        alive = math.ceil(n / reduction**j)
        b = max_budget * float(reduction) ** (j - J)
        total += alive * (b - prev)
        prev = b
    return total


@dataclass
class SearchResult:
    best: Recipe
    best_trainer: Trainer
    rungs: List[Dict] = field(default_factory=list)
    total_spent: float = 0.0


def successive_halving(
    recipes: Sequence[Recipe],
    make_trainer: Callable[[Recipe], Trainer],
    max_budget: float,
    reduction: int = 2,
    metric: str = "val_acc",
    higher_is_better: bool = True,
    log: Callable[[str], None] | None = None,
) -> SearchResult:
    """Run successive halving over ``recipes``.

    ``make_trainer(recipe)`` must return a Trainer whose total budget is
    ``max_budget``; schedules are therefore laid out over the full budget and
    early rungs see their beginning.
    """
    if reduction < 2:
        raise ValueError("reduction must be >= 2")
    n = len(recipes)
    J = num_rungs(n, reduction)
    trainers: Dict[int, Trainer] = {i: make_trainer(r) for i, r in enumerate(recipes)}
    alive = list(range(n))
    rungs = []
    for j in range(J + 1):
        b = max_budget * float(reduction) ** (j - J)
        scored: List[Tuple[float, int]] = []
        for i in alive:
            rec = trainers[i].run(until=b)
            score = rec[metric]
            if score != score:  # NaN: a diverged run ranks last
                score = -math.inf if higher_is_better else math.inf
            scored.append((score, i))
        scored.sort(key=lambda t: t[0], reverse=higher_is_better)
        keep = 1 if j == J else max(1, math.ceil(n / reduction ** (j + 1)))
        rungs.append(
            {
                "rung": j,
                "budget_each": b,
                "scores": [(recipes[i].name, s) for s, i in scored],
                "kept": [recipes[i].name for _, i in scored[:keep]],
            }
        )
        if log:
            log(f"rung {j}: {len(alive)} recipes at budget {b:,.0f}; best {scored[0][0]:.4f} ({recipes[scored[0][1]].name})")
        alive = [i for _, i in scored[:keep]]
    best = alive[0]
    total = sum(t.budget.spent for t in trainers.values())
    return SearchResult(best=recipes[best], best_trainer=trainers[best], rungs=rungs, total_spent=total)
