"""Step 4: turn <out>/runs.jsonl into <out>/LM_RESULTS.md and two charts.

Works on whatever runs are present, so it can be used while a preset is still
running. Scores are test bits per byte (lower is better); a diverged run counts
as 8.0, the score of a uniform guess.

    python scripts/gpu/make_lm_report.py --out results_gpu
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from trainlab.analysis import two_way_decomposition  # noqa: E402
from trainlab.lm import LM_ARCHITECTURES, LM_RECIPES  # noqa: E402

SIZE_ORDER = ["xs", "s", "m", "l"]
ARCH_ORDER = list(LM_ARCHITECTURES)
BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#ffffff"
RAMP = ["#ffffff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def load_runs(path: pathlib.Path) -> list:
    runs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            runs[r["key"]] = r  # a repeated key keeps the latest line
    return list(runs.values())


def cells(runs: list) -> dict:
    """Group runs into experiments: one per (size, budget, context, init)."""
    out = defaultdict(list)
    for r in runs:
        out[(r["size"], round(r["budget"]), r["ctx"], r["init"])].append(r)
    return dict(sorted(out.items(), key=lambda kv: (SIZE_ORDER.index(kv[0][0]), kv[0][1])))


def grid(cell_runs: list, only=None):
    """Complete sub-grid of a cell: arrays val[A, R, S] and test[A, R, S], or None.

    ``only`` restricts the grid to those recipes (used to compare cells on a common set).
    """
    by = defaultdict(dict)
    for r in cell_runs:
        by[(r["arch"], r["recipe"])][r["seed"]] = r
    archs = [a for a in ARCH_ORDER if any(k[0] == a for k in by)]
    recipes = [n for n in LM_RECIPES if all((a, n) in by for a in archs) and (only is None or n in only)]
    if len(archs) < 2 or len(recipes) < 2:
        return None
    seeds = sorted(set.intersection(*[set(by[(a, n)]) for a in archs for n in recipes]))
    if len(seeds) < 2:
        return None
    val = np.array([[[by[(a, n)][s]["val_bpb"] for s in seeds] for n in recipes] for a in archs])
    test = np.array([[[by[(a, n)][s]["test_bpb"] for s in seeds] for n in recipes] for a in archs])
    params = {a: by[(a, recipes[0])][seeds[0]]["parameters"] for a in archs}
    diverged = sum(by[(a, n)][s]["diverged"] for a in archs for n in recipes for s in seeds)
    return {"archs": archs, "recipes": recipes, "seeds": seeds, "val": val, "test": test, "params": params, "diverged": diverged}


def tuned(g) -> dict:
    """Per architecture: the recipe with the best mean validation score, and what it scores on test."""
    vm, tm = g["val"].mean(axis=2), g["test"].mean(axis=2)
    pick = vm.argmin(axis=1)
    best = tm[np.arange(len(g["archs"])), pick]
    return {
        "pick": pick.tolist(),
        "tuned": best,
        "worst": tm.max(axis=1),
        "recipe_spread": tm.max(axis=1) - best,
        "recipe_spread_median": float(np.median(tm.max(axis=1) - best)),
        "arch_spread": float(best.max() - best.min()),
        "arch_spread_fixed": tm.max(axis=0) - tm.min(axis=0),
    }


def cell_title(key) -> str:
    size, budget, ctx, init = key
    return f"size {size}, {budget / 1e6:g}M token-gradients" + ("" if init == "family" else f", {init} init")


def heatmap(grids: dict, out: pathlib.Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    if not grids:
        return False
    # the experiment with the most recipes; ties go to the larger model and budget
    key = max(grids, key=lambda k: (len(grids[k]["recipes"]), SIZE_ORDER.index(k[0]), k[1]))
    g = grids[key]
    mean = g["test"].mean(axis=2).T  # recipes x architectures
    lo, hi = float(mean.min()), float(mean.max())
    cmap = LinearSegmentedColormap.from_list("blue_seq", RAMP)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    height = max(3.0, 0.42 * mean.shape[0] + 2.0)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * mean.shape[1] + 4.2), height))
    fig.patch.set_facecolor(SURFACE)
    shade = (hi - mean) / (hi - lo) if hi > lo else np.zeros_like(mean)  # lower bits/byte = darker
    ax.pcolormesh(shade, cmap=cmap, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            ax.text(j + 0.5, i + 0.5, f"{mean[i, j]:.2f}", ha="center", va="center", fontsize=9.5, color=SURFACE if shade[i, j] >= 0.55 else INK)
    ax.set_xlim(0, mean.shape[1])
    ax.set_ylim(mean.shape[0], 0)
    ax.set_xticks([j + 0.5 for j in range(mean.shape[1])])
    ax.set_xticklabels([LM_ARCHITECTURES[a] for a in g["archs"]], color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(mean.shape[0])])
    ax.set_yticklabels([LM_RECIPES[n][1] for n in g["recipes"]], color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # Title block positioned in inches from the top, so it does not collide on short figures.
    fig.text(0.01, 1 - 0.30 / height, "Test bits per byte for every architecture and recipe", ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 1 - 0.58 / height, f"S{cell_title(key)[1:]}. Mean of {len(g['seeds'])} seeds. Lower is better; darker is better.", ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.80 / height))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return True


def scale_chart(grids: dict, out: pathlib.Path) -> bool:
    """Spread across recipes and across architectures as the model grows, one panel per budget."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_budget = defaultdict(dict)
    for (size, budget, ctx, init), g in grids.items():
        if init == "family":
            by_budget[budget][size] = g
    by_budget = {b: v for b, v in by_budget.items() if len(v) >= 2}
    if not by_budget:
        return False
    budgets = sorted(by_budget)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.9 * len(budgets) + 0.8, 4.3), sharey=True)
    axes = [axes] if len(budgets) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    top = 0.0
    for ax, b in zip(axes, budgets):
        sizes = [s for s in SIZE_ORDER if s in by_budget[b]]
        ts = [tuned(by_budget[b][s]) for s in sizes]
        series = [
            ("recipes, within one architecture (median of the architectures)", BLUE, [t["recipe_spread_median"] for t in ts]),
            ("architectures, each with its best recipe", ORANGE, [t["arch_spread"] for t in ts]),
        ]
        x = list(range(len(sizes)))
        for k, (name, colour, ys) in enumerate(series):
            other = series[1 - k][2]
            ax.plot(x, ys, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=name, zorder=3)
            for xi, yi, yo in zip(x, ys, other):
                above = yi >= yo  # the higher point is labelled above its marker, the lower one below
                ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 9 if above else -16), ha="center", color=INK, fontsize=9)
            top = max(top, max(ys))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n{st.mean(by_budget[b][s]['params'].values()) / 1e6:.1f}M" for s in sizes], color=INK2)
        ax.set_xlim(-0.35, len(sizes) - 0.65)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, colors=INK2)
        ax.set_title(f"{b / 1e6:g}M token-gradients", loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    for ax in axes:
        ax.set_ylim(0, top * 1.22 + 1e-9)
    axes[0].set_ylabel("spread in test bits per byte", color=INK2)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, ncol=1, labelcolor=INK)
    fig.suptitle("How far apart are recipes, and how far apart are architectures?", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.91, "Worst minus best mean test score, over the recipes run in every cell. Model size (parameters) on the horizontal axis.", ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return True


def budget_chart(grids: dict, out: pathlib.Path) -> bool:
    """The same two spreads along the compute axis, one panel per model size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_size = defaultdict(dict)
    for (size, budget, ctx, init), g in grids.items():
        if init == "family":
            by_size[size][budget] = g
    by_size = {s_: v for s_, v in by_size.items() if len(v) >= 2}
    if not by_size:
        return False
    sizes = [s_ for s_ in SIZE_ORDER if s_ in by_size]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.4 * len(sizes) + 0.8, 4.3), sharey=True)
    axes = [axes] if len(sizes) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    top = 0.0
    for ax, size in zip(axes, sizes):
        budgets = sorted(by_size[size])
        ts = [tuned(by_size[size][b]) for b in budgets]
        series = [
            ("recipes, within one architecture (median of the architectures)", BLUE, [t["recipe_spread_median"] for t in ts]),
            ("architectures, each with its best recipe", ORANGE, [t["arch_spread"] for t in ts]),
        ]
        x = list(range(len(budgets)))
        for k, (name, colour, ys) in enumerate(series):
            other = series[1 - k][2]
            ax.plot(x, ys, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=name, zorder=3)
            for xi, yi, yo in zip(x, ys, other):
                ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 9 if yi >= yo else -16), ha="center", color=INK, fontsize=9)
            top = max(top, max(ys))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b / 1e6:g}M" for b in budgets], color=INK2)
        ax.set_xlim(-0.35, len(budgets) - 0.65)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, colors=INK2)
        params = st.mean(next(iter(by_size[size].values()))["params"].values()) / 1e6
        ax.set_title(f"size {size}: {params:.1f}M parameters", loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    for ax in axes:
        ax.set_ylim(0, top * 1.22 + 1e-9)
    axes[0].set_ylabel("spread in test bits per byte", color=INK2)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, ncol=1, labelcolor=INK)
    fig.suptitle("Recipes and architectures as compute grows", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.91, "Worst minus best mean test score, over the recipes run in every cell. Compute budget (token-gradients) on the horizontal axis.", ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return True


def init_section(all_cells: dict) -> list:
    """Starting-weights control: runs made with ``init='small'`` against their default-start twins."""
    md = []
    for key, small_runs in all_cells.items():
        size, budget, ctx, init = key
        fam_key = (size, budget, ctx, "family")
        if init != "small" or fam_key not in all_cells:
            continue
        small_archs = [a for a in ARCH_ORDER if any(r["arch"] == a for r in small_runs)]
        recipes = [n for n in LM_RECIPES if all(any(r["arch"] == a and r["recipe"] == n for r in small_runs) for a in small_archs)]
        fam_runs = all_cells[fam_key]
        g_fam = grid(fam_runs, only=recipes)
        # "Same start": the transformer as usual (its usual start is the small one), the others from the small start.
        g_same = grid([r for r in fam_runs if r["arch"] == "transformer"] + small_runs, only=recipes)
        if g_fam is None or g_same is None:
            continue
        t_fam, t_same = tuned(g_fam), tuned(g_same)
        d_fam, d_same = two_way_decomposition(g_fam["test"]), two_way_decomposition(g_same["test"])
        md += [
            f"### S{cell_title(fam_key)[1:]}",
            "",
            f"Recipes: {', '.join('`' + n + '`' for n in g_same['recipes'])}. *Default start*: each family from its usual "
            "initialisation. *Same start*: every network from the transformer's initialisation (which is the transformer's default).",
            "",
            "| Architecture | Default start: mean over recipes | best recipe | Same start: mean over recipes | best recipe |",
            "|---|---:|---:|---:|---:|",
        ]
        for a in small_archs:
            if a not in g_fam["archs"] or a not in g_same["archs"]:
                continue
            i, j = g_fam["archs"].index(a), g_same["archs"].index(a)
            md.append(
                f"| {LM_ARCHITECTURES[a]} | {g_fam['test'][i].mean():.3f} | {t_fam['tuned'][i]:.3f} (`{g_fam['recipes'][t_fam['pick'][i]]}`) | "
                f"{g_same['test'][j].mean():.3f} | {t_same['tuned'][j]:.3f} (`{g_same['recipes'][t_same['pick'][j]]}`) |"
            )
        md += [
            "",
            "| | Default start | Same start |",
            "|---|---:|---:|",
            f"| Architecture spread, each with its best recipe | {t_fam['arch_spread']:.3f} | {t_same['arch_spread']:.3f} |",
            f"| Recipe spread, median of the architectures | {t_fam['recipe_spread_median']:.3f} | {t_same['recipe_spread_median']:.3f} |",
            f"| Share of variation: architecture | {100 * d_fam['architecture']['share']:.0f}% | {100 * d_same['architecture']['share']:.0f}% |",
            f"| Share of variation: recipe | {100 * d_fam['recipe']['share']:.0f}% | {100 * d_same['recipe']['share']:.0f}% |",
            f"| Share of variation: interaction | {100 * d_fam['interaction']['share']:.0f}% | {100 * d_same['interaction']['share']:.0f}% |",
            "",
        ]
    if md:
        md = [
            "## Starting-weights control",
            "",
            "On the CPU task much of the apparent architecture effect was the starting point. Here the LSTM and the causal CNN "
            "are re-trained from the transformer's initialisation (small random matrices, zero biases) with everything else unchanged.",
            "",
        ] + md
    return md


def search_section(out: pathlib.Path, grids: dict) -> list:
    searches = [json.loads(p.read_text()) for p in sorted(out.glob("search_*.json"))]
    searches = [s_ for s_ in searches if "confirm" in s_]
    if not searches:
        return []
    md = [
        "## Recipes found by search",
        "",
        "Every architecture gets the same automatic search (successive halving over the same sampled recipes, selected on "
        "validation), and the winner is re-trained from scratch on fresh seeds. *Hand-written* is the best of the "
        "hand-written recipes for the same model and budget, also selected on validation.",
        "",
        "| Architecture | Size | Budget | Search cost (full runs) | Changes from the base recipe | Found by search | Hand-written |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    groups = defaultdict(list)
    for s_ in searches:
        key = (s_["size"], round(s_["max_budget"]), s_.get("ctx", 256), "family")
        hand = None
        if key in grids and s_["arch"] in grids[key]["archs"]:
            hand = float(tuned(grids[key])["tuned"][grids[key]["archs"].index(s_["arch"])])
        found = st.mean(s_["confirm"]["test_bpb"])
        diff = ", ".join(f"{k}={v[1]:.3g}" if isinstance(v[1], float) else f"{k}={v[1]}" for k, v in s_["winner_diff_from_base"].items())
        md.append(
            f"| {LM_ARCHITECTURES[s_['arch']]} | {s_['size']} | {s_['max_budget'] / 1e6:g}M | {s_['total_spent'] / s_['max_budget']:.2f} | "
            f"`{diff}` | **{found:.3f}** | {'n/a' if hand is None else f'{hand:.3f}'} |"
        )
        groups[key].append((found, hand))
    md.append("")
    for key, rows in groups.items():
        if len(rows) >= 2:
            found = [f for f, _ in rows]
            line = f"* S{cell_title(key)[1:]}: spread across architectures after the search **{max(found) - min(found):.3f}**"
            if all(h is not None for _, h in rows):
                hand = [h for _, h in rows]
                line += f"; with the best hand-written recipes {max(hand) - min(hand):.3f}"
            md.append(line + ".")
    md.append("")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_gpu")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    runs = load_runs(out / "runs.jsonl")
    if not runs:
        raise SystemExit("no runs found")
    env = runs[-1].get("env", {})
    all_cells = cells(runs)
    grids = {k: g for k, v in all_cells.items() if (g := grid(v)) is not None}

    md = [
        "# Language-modelling results",
        "",
        "Generated by `scripts/gpu/make_lm_report.py`. Do not edit by hand.",
        "",
        f"**Setup.** {len(runs)} runs on `{runs[-1].get('data', '?')}` (byte-level, context {runs[-1]['ctx']}), "
        + ", ".join(f"{k}: {v}" for k, v in env.items())
        + f". Scores are test bits per byte; lower is better. {sum(r['diverged'] for r in runs)} runs diverged and are scored 8.0 "
        "(a uniform guess). Recipes are selected on validation, never on test. Budgets count token-gradients, "
        "so recipes that cost more per step take fewer steps.",
        "",
    ]
    if heatmap(grids, out / "lm_grid.png"):
        md += ["![Grid](lm_grid.png)", ""]
    # Cells are only comparable on recipes that every one of them ran.
    # Cells from a non-default start have their own section (init_section) and are left out of the cross-cell tables.
    usual = {k: g for k, g in grids.items() if k[3] == "family"}
    common = [n for n in LM_RECIPES if all(n in g["recipes"] for g in usual.values())] if usual else []
    cgrids = {k: g for k, v in all_cells.items() if k in usual and (g := grid(v, only=common)) is not None}
    if scale_chart(cgrids, out / "lm_scale.png"):
        md += ["![Scale](lm_scale.png)", ""]
    if budget_chart(cgrids, out / "lm_budget.png"):
        md += ["![Budget](lm_budget.png)", ""]

    names = {"architecture": "Architecture", "recipe": "Recipe", "interaction": "Architecture x recipe", "seed": "Seed (noise)"}
    summary_rows = []
    for key, g in grids.items():
        t = tuned(g)
        d = two_way_decomposition(g["test"])
        tm = g["test"].mean(axis=2)
        md += [
            f"## S{cell_title(key)[1:]}",
            "",
            f"{len(g['archs'])} architectures x {len(g['recipes'])} recipes x {len(g['seeds'])} seeds"
            + (f"; {g['diverged']} diverged" if g["diverged"] else "")
            + ". Parameters: "
            + ", ".join(f"{LM_ARCHITECTURES[a]} {g['params'][a] / 1e6:.2f}M" for a in g["archs"])
            + ".",
            "",
            "| Recipe | " + " | ".join(LM_ARCHITECTURES[a] for a in g["archs"]) + " |",
            "|---|" + "---:|" * len(g["archs"]),
        ]
        for j, n in enumerate(g["recipes"]):
            md.append(f"| {LM_RECIPES[n][1]} (`{n}`) | " + " | ".join(f"{tm[i, j]:.3f}" for i in range(len(g["archs"]))) + " |")
        md += [
            "",
            "| Architecture | Best recipe (by validation) | Test with it | Test with its worst recipe | Recipe spread |",
            "|---|---|---:|---:|---:|",
        ]
        for i, a in enumerate(g["archs"]):
            md.append(f"| {LM_ARCHITECTURES[a]} | `{g['recipes'][t['pick'][i]]}` | **{t['tuned'][i]:.3f}** | {t['worst'][i]:.3f} | {t['recipe_spread'][i]:.3f} |")
        md += [
            "",
            f"* Spread across architectures, each with its best recipe: **{t['arch_spread']:.3f}** bits per byte.",
            f"* Spread across recipes within one architecture: {t['recipe_spread'].min():.3f} to {t['recipe_spread'].max():.3f}.",
            f"* Spread across architectures at one fixed recipe: median {float(np.median(t['arch_spread_fixed'])):.3f}, largest {float(t['arch_spread_fixed'].max()):.3f}.",
            "",
            "| Source of variation (THEORY 9.1, 9.2) | Share | Share with seed noise removed | Expected from noise alone |",
            "|---|---:|---:|---:|",
        ]
        for k in ("architecture", "recipe", "interaction", "seed"):
            corr = f"{100 * d[k]['corrected']:.1f}%" if k != "seed" else "n/a"
            md.append(f"| {names[k]} | **{100 * d[k]['share']:.1f}%** | {corr} | {100 * d[k]['chance_share']:.1f}% |")
        gap = np.abs(g["test"].max(axis=2) - g["test"].min(axis=2))
        i, j = np.unravel_index(int(gap.argmax()), gap.shape)
        md += [
            "",
            f"Largest difference between seeds: {gap[i, j]:.3f} ({LM_ARCHITECTURES[g['archs'][i]]}, `{g['recipes'][j]}`); median {float(np.median(gap)):.3f}."
            + (" One unstable combination dominates this table; read the spreads above in preference to the shares." if d["seed"]["share"] > 0.05 else ""),
            "",
        ]
        if key in cgrids:
            summary_rows.append((key, cgrids[key], tuned(cgrids[key]), two_way_decomposition(cgrids[key]["test"])))

    if len(summary_rows) > 1:
        archs0 = summary_rows[0][1]["archs"]
        md += [
            "## Across sizes and budgets",
            "",
            "Does the recipe matter less as the model or the budget grows? Does the architecture? "
            f"To keep the cells comparable this section uses only the {len(common)} recipes run in every cell: "
            + ", ".join(f"`{n}`" for n in common)
            + ". Spreads are worst minus best mean test score in bits per byte.",
            "",
            "| Size | Budget | Recipe spread: " + " | ".join(LM_ARCHITECTURES[a] for a in archs0) + " | median | Architecture spread (tuned) | Share: architecture | recipe | interaction | seed |",
            "|---|---:|" + "---:|" * (len(archs0) + 6),
        ]
        for key, g, t, d in summary_rows:
            md.append(
                f"| {key[0]}{'' if key[3] == 'family' else ' (' + key[3] + ' init)'} ({st.mean(g['params'].values()) / 1e6:.1f}M) | {key[1] / 1e6:g}M | "
                + " | ".join(f"{v:.3f}" for v in t["recipe_spread"])
                + f" | **{t['recipe_spread_median']:.3f}** | **{t['arch_spread']:.3f}** | {100 * d['architecture']['share']:.0f}% | {100 * d['recipe']['share']:.0f}% | "
                f"{100 * d['interaction']['share']:.0f}% | {100 * d['seed']['share']:.0f}% |"
            )
        md += [
            "",
            "Best score of each architecture (recipe selected on validation among the common recipes), by size and budget:",
            "",
            "| Size | Budget | " + " | ".join(LM_ARCHITECTURES[a] for a in archs0) + " |",
            "|---|---:|" + "---:|" * len(archs0),
        ]
        for key, g, t, d in summary_rows:
            best = int(np.argmin(t["tuned"]))
            md.append(
                f"| {key[0]} ({st.mean(g['params'].values()) / 1e6:.1f}M) | {key[1] / 1e6:g}M | "
                + " | ".join((f"**{v:.3f}**" if i == best else f"{v:.3f}") + f" (`{g['recipes'][t['pick'][i]]}`)" for i, v in enumerate(t["tuned"]))
                + " |"
            )
        md.append("")

    # More compute as a witness: the same network, recipe and seed at a larger budget (THEORY 8.1).
    by_cfg = defaultdict(dict)
    for r in runs:
        by_cfg[(r["arch"], r["size"], r["recipe"], r["seed"], r["ctx"], r["init"])][round(r["budget"])] = r["test_bpb"]
    gains = defaultdict(list)
    for (arch, size, *_), per_budget in by_cfg.items():
        ordered = sorted(per_budget)
        for lo, hi in zip(ordered, ordered[1:]):  # each budget against the next larger one
            gains[(arch, size, lo, hi)].append(per_budget[lo] - per_budget[hi])
    if gains:
        md += [
            "## What more compute buys",
            "",
            "The same network, recipe and seed trained with a larger budget is a witness for the smaller one "
            "(Proposition 8.1): the difference is a lower bound on how much of the smaller run's error is training gap.",
            "",
            "| Architecture | Size | Budgets compared | Mean gain (bits per byte) | Runs |",
            "|---|---|---|---:|---:|",
        ]
        for (arch, size, lo, hi), v in sorted(gains.items(), key=lambda kv: (SIZE_ORDER.index(kv[0][1]), kv[0][0], kv[0][2])):
            md.append(f"| {LM_ARCHITECTURES[arch]} | {size} | {lo / 1e6:g}M -> {hi / 1e6:g}M | {st.mean(v):.3f} | {len(v)} |")
        md.append("")

    md += init_section(all_cells)
    md += search_section(out, grids)

    (out / "LM_RESULTS.md").write_text("\n".join(md))
    print(f"wrote {out / 'LM_RESULTS.md'} ({len(grids)} complete grids from {len(runs)} runs)")


if __name__ == "__main__":
    main()
