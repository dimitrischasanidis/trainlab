"""What to run: recipes, presets and run specifications for the GPU experiments.

Budgets are counted in *token-gradients*: one forward and backward pass on one
byte position. As in the CPU experiments, costlier recipes are charged more
per step (SAM twice, distillation 4/3) and therefore take fewer steps.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from ..recipe import Recipe

BASE_BUDGET = 100_000_000  # token-gradients for a "1.0" run: about 1.1 passes over enwik8's training split

# The anchor is the standard recipe for small language models. Every other recipe is one change away.
BASE = Recipe("base", optimizer="adamw", lr=1e-3, weight_decay=0.1, batch_size=64, grad_clip=1.0, schedule="cosine", warmup=0.02)

LM_RECIPES: Dict[str, Tuple[Recipe, str]] = {
    r.name: (r, label)
    for r, label in [
        (BASE, "base: AdamW, cosine, decay 0.1"),
        (BASE.but("lr3e-3", lr=3e-3), "base, step size x3"),
        (BASE.but("lr3e-4", lr=3e-4), "base, step size /3"),
        (BASE.but("constant", schedule="constant", warmup=0.0), "base, constant step, no warm-up"),
        (BASE.but("nowd", weight_decay=0.0), "base, no weight decay"),
        (BASE.but("wd1", weight_decay=1.0), "base, weight decay x10"),
        (BASE.but("sgd", optimizer="sgd", lr=0.1, weight_decay=1e-4), "SGD + momentum, cosine"),
        (BASE.but("smooth", label_smoothing=0.1), "base + label smoothing"),
        (BASE.but("ema", averaging="ema"), "base + EMA of weights"),
        (BASE.but("sam", sam_rho=0.05), "base + SAM"),
        (BASE.but("distill", distill_alpha=0.5), "base + self-distillation"),
        (BASE.but("hypergrad", hypergrad=0.02), "base + hypergradient LR"),
    ]
}

ALL = list(LM_RECIPES)
UNIVERSAL = ["base", "lr3e-3", "lr3e-4", "constant", "nowd", "sgd"]  # choices every training run has to make
FAMILIES = ["transformer", "lstm", "tcn"]

PRESETS: Dict[str, dict] = {
    # A few minutes: exercises every code path on the card before anything long is started.
    "smoke": dict(archs=FAMILIES, sizes=["xs"], recipes=["base", "sgd", "sam", "ema", "distill", "hypergrad"], budgets=[0.02], seeds=[0], ctx=128),
    # The benchmark and the architecture x recipe grid at one size.
    "core": dict(archs=FAMILIES, sizes=["m"], recipes=ALL, budgets=[1.0], seeds=[0, 1], ctx=256),
    # Does the picture change with model size and with compute?
    "scale": dict(archs=FAMILIES, sizes=["s", "m", "l"], recipes=UNIVERSAL, budgets=[0.25, 1.0], seeds=[0, 1], ctx=256),
    # A third point on the compute axis: four times the long budget, on the small models.
    "long": dict(archs=FAMILIES, sizes=["s"], recipes=UNIVERSAL, budgets=[4.0], seeds=[0, 1], ctx=256),
    # The same at the medium size (about half a day on a 24 GB workstation card).
    "long-m": dict(archs=FAMILIES, sizes=["m"], recipes=UNIVERSAL, budgets=[4.0], seeds=[0, 1], ctx=256),
    # Starting-weights control: the LSTM and the causal CNN from the transformer's initialisation.
    # (The transformer is not repeated: its usual start already is that initialisation.)
    "init": dict(archs=["lstm", "tcn"], sizes=["m"], recipes=UNIVERSAL, budgets=[1.0], seeds=[0, 1], ctx=256, init="small"),
    # Tiny end-to-end run used by the test-suite on a CPU.
    "ci": dict(archs=["transformer", "lstm"], sizes=["xs"], recipes=["base", "sgd"], budgets=[0.0002, 0.0004], seeds=[0, 1], ctx=32),
    "ci-init": dict(archs=["lstm"], sizes=["xs"], recipes=["base", "sgd"], budgets=[0.0004], seeds=[0, 1], ctx=32, init="small"),
}


@dataclass(frozen=True)
class RunSpec:
    arch: str
    size: str
    recipe: str
    budget: float  # token-gradients
    seed: int
    ctx: int
    init: str = "family"

    @property
    def key(self) -> str:
        return f"{self.arch}|{self.size}|{self.recipe}|{self.budget:.0f}|{self.seed}|{self.ctx}|{self.init}"

    def to_dict(self) -> dict:
        return {"arch": self.arch, "size": self.size, "recipe": self.recipe, "budget": self.budget, "seed": self.seed, "ctx": self.ctx, "init": self.init, "key": self.key}


_SIZE_ORDER = {"xs": 0, "s": 1, "m": 2, "l": 3}


def expand_preset(name: str, budget_scale: float = 1.0, init: str = "family") -> List[RunSpec]:
    """All runs of a preset, cheapest first so that results accumulate early."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    p = PRESETS[name]
    init = p.get("init", init)  # a preset that is about the starting weights fixes them itself
    specs = [
        RunSpec(a, s, r, b * BASE_BUDGET * budget_scale, seed, p["ctx"], init)
        for s in p["sizes"]
        for b in p["budgets"]
        for a in p["archs"]
        for r in p["recipes"]
        for seed in p["seeds"]
    ]
    return sorted(specs, key=lambda x: (_SIZE_ORDER[x.size], x.budget))


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def sample_lm_recipes(n: int, seed: int = 0) -> List[Recipe]:
    """Random recipes for the language-modelling search (uniform sampling only)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        opt = rng.choice(["adamw", "adamw", "adamw", "sgd"])
        out.append(
            Recipe(
                name=f"sampled-{i:02d}",
                optimizer=opt,
                lr=_log_uniform(rng, 1e-4, 1e-2) if opt == "adamw" else _log_uniform(rng, 1e-2, 1.0),
                weight_decay=rng.choice([0.0, _log_uniform(rng, 1e-3, 1.0)]) if opt == "adamw" else rng.choice([0.0, 1e-4]),
                batch_size=rng.choice([32, 64, 128]),
                grad_clip=rng.choice([0.0, 1.0]),
                schedule=rng.choice(["constant", "cosine", "linear"]),
                warmup=rng.choice([0.0, 0.02, 0.05]),
                label_smoothing=rng.choice([0.0, 0.0, 0.1]),
                sam_rho=rng.choice([0.0, 0.0, 0.0, 0.05]),
                distill_alpha=rng.choice([0.0, 0.0, 0.0, 0.5]),
                averaging=rng.choice(["none", "ema"]),
                hypergrad=rng.choice([0.0, 0.0, 0.0, 0.02]),
            )
        )
    return out


def recipe_by_name(name: str) -> Recipe:
    if name not in LM_RECIPES:
        raise ValueError(f"unknown recipe {name!r}; choose from {sorted(LM_RECIPES)}")
    return LM_RECIPES[name][0]


def count_runs(names: Iterable[str]) -> int:
    return len({s.key for n in names for s in expand_preset(n)})
