"""Analysis of an architecture x recipe grid (docs/THEORY.md section 9).

``two_way_decomposition`` splits the variation of a balanced grid of results
y[architecture, recipe, seed] into four orthogonal parts: architecture,
recipe, their interaction, and seed-to-seed noise (Proposition 9.1). Raw
shares favour whichever factor has more levels, so each share is also reported
with its chance expectation removed (Proposition 9.2).
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def two_way_decomposition(y: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Decompose a balanced grid ``y`` of shape (A, R, S).

    Returns, for each source in ("architecture", "recipe", "interaction",
    "seed"): its degrees of freedom ``df``, sum of squares ``ss``, raw share
    ``share`` = ss / ss_total, and ``corrected`` = (ss - df * MS_seed) / ss_total,
    clipped at zero (the seed row has no correction). ``total`` holds ss_total.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 3 or min(y.shape) < 2:
        raise ValueError("need a balanced grid of shape (A, R, S) with at least 2 levels each")
    A, R, S = y.shape
    grand = y.mean()
    by_a = y.mean(axis=(1, 2))
    by_r = y.mean(axis=(0, 2))
    cell = y.mean(axis=2)
    ss = {
        "architecture": R * S * np.sum((by_a - grand) ** 2),
        "recipe": A * S * np.sum((by_r - grand) ** 2),
        "interaction": S * np.sum((cell - by_a[:, None] - by_r[None, :] + grand) ** 2),
        "seed": np.sum((y - cell[:, :, None]) ** 2),
    }
    df = {
        "architecture": A - 1,
        "recipe": R - 1,
        "interaction": (A - 1) * (R - 1),
        "seed": A * R * (S - 1),
    }
    total = float(np.sum((y - grand) ** 2))
    ms_seed = ss["seed"] / df["seed"]
    out: Dict[str, Dict[str, float]] = {}
    for k in ss:
        share = float(ss[k] / total) if total > 0 else 0.0
        if k == "seed":
            corrected = share
        else:
            corrected = float(max(0.0, ss[k] - df[k] * ms_seed) / total) if total > 0 else 0.0
        out[k] = {"df": int(df[k]), "ss": float(ss[k]), "share": share, "corrected": corrected, "chance_share": df[k] / (A * R * S - 1)}
    out["total"] = {"df": A * R * S - 1, "ss": total, "share": 1.0, "corrected": 1.0, "chance_share": 1.0}
    return out


def tuned_comparison(val: np.ndarray, test: np.ndarray) -> Dict[str, object]:
    """Compare architectures after tuning the recipe, and recipes within an architecture.

    ``val`` and ``test`` have shape (A, R, S). For each architecture the recipe
    with the best mean *validation* score is selected; its mean test score is
    the architecture's tuned result. The test split is never used to select.
    """
    val, test = np.asarray(val, float), np.asarray(test, float)
    val_mean, test_mean = val.mean(axis=2), test.mean(axis=2)
    pick = val_mean.argmax(axis=1)
    tuned = test_mean[np.arange(test.shape[0]), pick]
    return {
        "selected_recipe": pick.tolist(),
        "tuned_test": tuned.tolist(),
        "worst_test": test_mean.min(axis=1).tolist(),
        "recipe_spread_within_architecture": (tuned - test_mean.min(axis=1)).tolist(),
        "architecture_spread_at_tuned_recipe": float(tuned.max() - tuned.min()),
        "architecture_spread_at_fixed_recipe": (test_mean.max(axis=0) - test_mean.min(axis=0)).tolist(),
    }
