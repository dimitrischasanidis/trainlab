"""A Recipe is a complete, declarative description of a training procedure.

The architecture is not in here on purpose. A recipe is the product of five
independent choices plus one meta-choice:

    objective  x  data order  x  update rule  x  schedule  x  averaging   (+ online LR adaptation)

Two recipes run on the same task, seed and budget differ *only* in how the
frozen network is trained.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from .budget import FORWARD_COST


@dataclass(frozen=True)
class Recipe:
    name: str = "recipe"

    # --- update rule (THEORY 1)
    optimizer: str = "adamw"  # "sgd" | "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9  # sgd only
    betas: Tuple[float, float] = (0.9, 0.98)  # adamw only
    batch_size: int = 256
    grad_clip: float = 0.0  # global-norm clip; 0 = off

    # --- schedule (THEORY 2)
    schedule: str = "constant"  # "constant" | "cosine" | "linear" | "inverse_sqrt"
    warmup: float = 0.0  # fraction of the budget

    # --- objective (THEORY 4)
    label_smoothing: float = 0.0
    sam_rho: float = 0.0  # sharpness-aware radius; 0 = off; costs 2 gradients per step
    distill_alpha: float = 0.0  # weight of self-distillation from an EMA teacher; 0 = off
    distill_tau: float = 2.0
    distill_ema: float = 0.99

    # --- data order (THEORY 3)
    sampler: str = "uniform"  # "uniform" | "importance" | "curriculum"
    uniform_mix: float = 0.3  # importance: defensive mixture weight lambda
    curriculum_start: float = 0.3  # curriculum: initial fraction of data
    curriculum_full_at: float = 0.5  # curriculum: budget fraction at which all data is in play

    # --- which iterate is returned (THEORY 5)
    averaging: str = "none"  # "none" | "ema" | "tail"
    ema_decay: float = 0.999
    tail_start: float = 0.75

    # --- online learning-rate adaptation (THEORY 6)
    hypergrad: float = 0.0  # kappa of the multiplicative hypergradient rule; 0 = off

    def but(self, name: str | None = None, **changes: Any) -> "Recipe":
        """A copy with some fields changed: ``base.but('with-sam', sam_rho=0.05)``."""
        if name is not None:
            changes["name"] = name
        return dataclasses.replace(self, **changes)

    def cost_per_step(self) -> float:
        """Budget units charged per optimisation step (excluding curriculum re-scoring)."""
        cost = self.batch_size * (2.0 if self.sam_rho > 0 else 1.0)
        if self.distill_alpha > 0:
            cost += self.batch_size * FORWARD_COST
        return cost

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def diff(self, other: "Recipe") -> Dict[str, Tuple[Any, Any]]:
        """Fields (other than the name) on which two recipes differ."""
        a, b = self.to_dict(), other.to_dict()
        return {k: (a[k], b[k]) for k in a if k != "name" and a[k] != b[k]}


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def sample_recipes(n: int, seed: int = 0) -> List[Recipe]:
    """Draw ``n`` random recipes from a broad space of training procedures.

    This is the search space used by ``trainlab.search.successive_halving``.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        opt = rng.choice(["adamw", "adamw", "adamw", "sgd"])
        lr = _log_uniform(rng, 3e-4, 1e-2) if opt == "adamw" else _log_uniform(rng, 1e-2, 1.0)
        wd = rng.choice([0.0, _log_uniform(rng, 1e-2, 2.0), _log_uniform(rng, 1e-2, 2.0)])
        if opt == "sgd":
            wd = min(wd, 1e-2)  # lr * wd must stay well below 1
        out.append(
            Recipe(
                name=f"sampled-{i:02d}",
                optimizer=opt,
                lr=lr,
                weight_decay=wd,
                batch_size=rng.choice([64, 128, 256, 512]),
                schedule=rng.choice(["constant", "cosine", "linear"]),
                warmup=rng.choice([0.0, 0.05, 0.1]),
                label_smoothing=rng.choice([0.0, 0.0, 0.1, 0.2]),
                sam_rho=rng.choice([0.0, 0.0, 0.0, 0.05, 0.1]),
                distill_alpha=rng.choice([0.0, 0.0, 0.0, 0.5]),
                sampler=rng.choice(["uniform", "uniform", "importance", "curriculum"]),
                averaging=rng.choice(["none", "ema", "tail"]),
                hypergrad=rng.choice([0.0, 0.0, 0.0, 0.02]),
            )
        )
    return out
