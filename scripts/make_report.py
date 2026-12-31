"""Turn results/*.json into results/RESULTS.md and results/benchmark.png.

    python scripts/make_report.py
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
TASK_TITLES = {"clean": "Clean labels", "noisy": "10% of training labels wrong"}

# Chart tokens: one hue for magnitude, text in text inks, recessive grid.
BLUE, INK, INK2, GRID, SURFACE = "#257de0", "#191919", "#666666", "#e6e6e6", "#ffffff"


def load():
    out = {}
    for key in TASK_TITLES:
        path = RES / f"benchmark_{key}.json"
        if path.exists():
            out[key] = json.loads(path.read_text())
    return out


def by_recipe(data):
    """Ordered dict: recipe name -> (label, list of runs)."""
    rows = {}
    for run in data["runs"]:
        rows.setdefault(run["recipe"], (run["label"], []))[1].append(run)
    return rows


def _mean(runs, *path):
    vals = []
    for r in runs:
        v = r
        for k in path:
            v = v[k]
        vals.append(v)
    return st.mean(vals), min(vals), max(vals)


def hoeffding(m: int, delta: float = 0.05) -> float:
    return math.sqrt(math.log(2 / delta) / (2 * m))


def table(data) -> str:
    rows = by_recipe(data)
    lines = [
        "| Recipe | Test acc. (mean) | min - max | Val acc. | Train acc. | Wrong labels memorised | Steps | lambda_max | tr(H) | Dist. from init |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (label, runs) in rows.items():
        t, lo, hi = _mean(runs, "final", "test_acc")
        v, _, _ = _mean(runs, "final", "val_acc")
        tr, _, _ = _mean(runs, "final", "train_acc")
        mem, _, _ = _mean(runs, "final", "noise_memorised")
        steps, _, _ = _mean(runs, "final", "step")
        lam = st.median(r["diagnostics"]["lambda_max"] for r in runs)
        trh = st.median(r["diagnostics"]["hessian_trace"] for r in runs)
        dist, _, _ = _mean(runs, "diagnostics", "dist_from_init")
        mem_s = f"{100 * mem:.0f}%" if data["task_args"]["label_noise"] > 0 else "n/a"
        lines.append(
            f"| {label} (`{name}`) | **{100 * t:.1f}%** | {100 * lo:.1f} - {100 * hi:.1f} | {100 * v:.1f}% | "
            f"{100 * tr:.1f}% | {mem_s} | {steps:.0f} | {lam:.3g} | {trh:.3g} | {dist:.1f} |"
        )
    return "\n".join(lines)


def spread(data):
    rows = by_recipe(data)
    means = {name: _mean(runs, "final", "test_acc")[0] for name, (_, runs) in rows.items()}
    best, worst = max(means, key=means.get), min(means, key=means.get)
    return best, means[best], worst, means[worst]


def spearman(xs, ys) -> float:
    """Rank correlation (average ranks for ties)."""

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def diagnostics_note(data) -> str:
    runs = data["runs"]
    acc = [r["final"]["test_acc"] for r in runs]
    parts = []
    for key, name in (("lambda_max", "lambda_max"), ("hessian_trace", "tr(H)"), ("dist_from_init", "distance from init")):
        parts.append(f"{name}: {spearman([r['diagnostics'][key] for r in runs], acc):+.2f}")
    return (
        f"Spearman rank correlation with test accuracy across all {len(runs)} runs: " + "; ".join(parts) + ". "
        "A positive value means larger goes with better generalisation."
    )


def chart(all_data) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in TASK_TITLES if k in all_data]
    names = list(by_recipe(all_data[keys[0]]).keys())
    labels = {n: by_recipe(all_data[keys[0]])[n][0] for n in names}
    n = len(names)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(keys), figsize=(5.4 * len(keys) + 1.6, 0.36 * n + 1.9), sharey=True)
    axes = [axes] if len(keys) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    y = list(range(n))[::-1]
    for ax, key in zip(axes, keys):
        rows = by_recipe(all_data[key])
        ax.set_facecolor(SURFACE)
        means = []
        for yi, name in zip(y, names):
            runs = rows.get(name, (None, []))[1]
            if not runs:
                means.append(None)
                continue
            vals = [100 * r["final"]["test_acc"] for r in runs]
            m = st.mean(vals)
            means.append(m)
            ax.barh(yi, m, height=0.56, color=BLUE, zorder=2)
            ax.scatter(vals, [yi] * len(vals), s=26, color=INK, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.text(113, yi, f"{m:.0f}%", ha="right", va="center", color=INK, fontsize=10)
        if "wd" in names and means[names.index("wd")] is not None:
            ref = means[names.index("wd")]
            ax.axvline(ref, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2.5)
            right = ref > 50
            ax.text(ref + (-1.5 if right else 1.5), n - 0.35, f"wd anchor {ref:.0f}%", ha="right" if right else "left", va="bottom", color=INK2, fontsize=8.5)
        ax.set_xlim(0, 114)
        ax.set_ylim(-0.6, n + 0.1)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], color=INK2)
        ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(TASK_TITLES[key], loc="left", color=INK, fontsize=11, fontweight="bold", pad=14)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([labels[nm] for nm in names], color=INK)
    d = all_data[keys[0]]
    fig.suptitle(
        "Same network, same compute. Only the training recipe differs.",
        x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.01, 0.925 if n > 10 else 0.9,
        f"Test accuracy after {d['budget'] / 1000:.0f}k example-gradients. Bar: mean of {len(d['seeds'])} seeds. Dots: individual seeds.",
        ha="left", color=INK2, fontsize=9.5,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RES / "benchmark.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def certificate_section(all_data) -> str:
    path = RES / "certificate.json"
    if not path.exists():
        return ""
    c = json.loads(path.read_text())
    md = [
        "## Certificate: the architecture can represent the rule exactly",
        "",
        "`scripts/run_certificate.py` writes weights for the benchmark network by hand (no data, no training; "
        "`trainlab/planted.py`, theory section 8) and evaluates them on every input of the task.",
        "",
        f"* Inputs checked: **all {c['check']['inputs']}**. Errors: **{c['check']['errors']}**. "
        f"Smallest gap between the correct logit and the runner-up: {c['check']['min_logit_gap']:.1f}.",
        f"* Frequencies {c['freqs']}, margin {c['margin']:.3f}. Proven bound on the logit deviation: "
        f"{c['logit_error_bound']:.4f}; measured: {c['measured_logit_deviation']:.4f}.",
        f"* The witness uses {c['nonzero_parameters']:,} non-zero parameters out of {c['parameters']:,}. Its weight norm is "
        f"{c['weight_norm']:.0f}, against {c['init_weight_norm']:.0f} for a random initialisation.",
        "",
        "Consequence (Corollary 8.6): the approximation error of this architecture on this task is exactly zero. "
        "Every point of test error in the tables above is training gap; none of it is architecture.",
        "",
        "### Exact training gaps",
        "",
        "Proposition 8.2 splits each gap into the part another procedure has already recovered with the same data "
        "and compute, and the part no procedure in this repository has recovered yet.",
        "",
    ]
    for key, data in all_data.items():
        rows = by_recipe(data)
        errs = {name: 1 - _mean(runs, "final", "test_acc")[0] for name, (_, runs) in rows.items()}
        best_name, best_err = min(errs.items(), key=lambda kv: kv[1])
        sp = RES / "search.json"
        if sp.exists():
            sr = json.loads(sp.read_text())
            if sr["task"] == data["task"] and "confirm" in sr and 1 - st.mean(sr["confirm"]["test_acc"]) < best_err:
                best_name, best_err = "the searched recipe", 1 - st.mean(sr["confirm"]["test_acc"])
        md += [
            f"**{TASK_TITLES[key]}.** Best procedure so far: {best_name if ' ' in best_name else '`' + best_name + '`'} "
            f"({100 * best_err:.1f}% error).",
            "",
            "| Recipe | Training gap (= test error) | Attributable to the procedure | Not yet attributed |",
            "|---|---:|---:|---:|",
        ]
        for name, (label, _) in rows.items():
            md.append(f"| {label} | {100 * errs[name]:.1f} | {100 * max(0.0, errs[name] - best_err):.1f} | {100 * min(errs[name], best_err):.1f} |")
        md.append("")
    md.append("All figures are percentage points of test accuracy, means over seeds.")
    md.append("")

    sp = RES / "stability.json"
    if sp.exists():
        rows = json.loads(sp.read_text())
        md += [
            "### Placed exactly on the solution",
            "",
            f"Each update rule starts at the witness, where the training loss is zero to machine precision, and takes "
            f"{rows[0]['steps']} steps on the clean task. Errors are counted over all {rows[0]['inputs']} inputs after every step.",
            "",
            "| Update rule | Loss at the witness | Largest batch loss afterwards | at step | Most inputs misclassified | Misclassified at the end |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md.append(
                f"| {r['label']} | {r['loss_at_witness']:.1g} | {r['max_batch_loss']:.3g} | {r['step_of_max_loss'] + 1} | "
                f"{r['max_errors']} | {r['errors_at_end']} |"
            )
        md += [
            "",
            f"At the witness the largest coordinate of the training-loss gradient is {rows[0]['max_grad_coordinate_at_witness']:.1e}. "
            "Adam divides every coordinate by its own magnitude plus an epsilon of 1e-8 (Proposition 1.7), so the largest "
            "coordinates still move by a sizeable fraction of the full step size, and the error that creates is rescaled the same way in the next "
            "steps. The network is thrown off an exact solution it was placed on, then relearns it. SGD, whose step is "
            "proportional to the gradient, does not move.",
            "",
        ]

    basin = [json.loads(q.read_text()) for q in sorted(RES.glob("basin_*.json"))]
    if basin:
        md += [
            "### Can training find its way back?",
            "",
            "Start from witness + s x (a random initialisation), train on the clean task with the full benchmark budget. "
            "s = 0 is the exact solution; larger s destroys more of its function, although the witness's own weights "
            "(norm 361 against 19 for the added noise at s = 1) are still present underneath. "
            "For reference, from a purely random start the same "
            "recipes end at "
            + " and ".join(
                f"{100 * _mean(by_recipe(all_data['clean'])[n][1], 'final', 'test_acc')[0]:.0f}% (`{n}`)"
                for n in ("plain", "wd")
                if "clean" in all_data and n in by_recipe(all_data["clean"])
            )
            + ".",
            "",
            "| Recipe | Damage s | Test acc. at start | Test acc. after training | min - max |",
            "|---|---:|---:|---:|---:|",
        ]
        for b in basin:
            groups = {}
            for r in b["runs"]:
                groups.setdefault((r["recipe"], r["damage"]), []).append(r)
            for (name, s_), runs in groups.items():
                start = st.mean(r["start_test_acc"] for r in runs)
                fin = [r["final_test_acc"] for r in runs]
                md.append(f"| `{name}` | {s_:g} | {100 * start:.0f}% | **{100 * st.mean(fin):.1f}%** | {100 * min(fin):.1f} - {100 * max(fin):.1f} |")
        md.append("")
    return "\n".join(md)


GRID_ARCHS = ["transformer", "transformer-1l", "mlp", "gru"]
RAMP = ["#ffffff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


SAME_INIT_ARCHS = ["transformer", "transformer-1l", "mlp-small-init", "gru-small-init"]
CHART_ARCHS = ["transformer", "transformer-1l", "mlp", "mlp-small-init", "gru", "gru-small-init"]


def load_grid(all_data, key, wanted=None):
    """Arrays val[A, R, S], test[A, R, S] for the wanted architectures whose cells are all present."""
    wanted = GRID_ARCHS if wanted is None else wanted
    import numpy as np

    from trainlab.architectures import ARCHITECTURES

    path = RES / f"grid_{key}.json"
    if key not in all_data or not path.exists():
        return None
    bench, grid = all_data[key], json.loads(path.read_text())
    extra = RES / f"grid_init_{key}.json"
    if extra.exists():
        more = json.loads(extra.read_text())
        grid = {"runs": grid["runs"] + more["runs"], "parameters": dict(grid["parameters"], **more["parameters"])}
    recipes = list(by_recipe(bench).keys())
    labels = [by_recipe(bench)[n][0] for n in recipes]
    seeds = sorted(bench["seeds"])
    cells, zero_err = {}, {}
    for run in bench["runs"]:
        cells[("transformer", run["recipe"], run["seed"])] = (run["final"]["val_acc"], run["final"]["test_acc"])
    for run in grid["runs"]:
        cells[(run["arch"], run["recipe"], run["seed"])] = (run["final"]["val_acc"], run["final"]["test_acc"])
        zero_err[run["arch"]] = zero_err.get(run["arch"], 0) + (run["errors_on_all_inputs"] == 0)
    archs = [a for a in wanted if all((a, r, sd) in cells for r in recipes for sd in seeds)]
    if len(archs) < 2:
        return None
    val = np.array([[[cells[(a, r, sd)][0] for sd in seeds] for r in recipes] for a in archs])
    test = np.array([[[cells[(a, r, sd)][1] for sd in seeds] for r in recipes] for a in archs])
    params = dict(grid["parameters"], transformer=bench["model"]["parameters"])
    return {
        "archs": archs, "arch_labels": [ARCHITECTURES[a] for a in archs], "recipes": recipes, "labels": labels,
        "val": val, "test": test, "params": params, "zero_err": zero_err, "n_runs_per_arch": len(recipes) * len(seeds),
    }  # fmt: skip


def grid_chart(grids) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue_seq", RAMP)
    keys = list(grids)
    n_r = len(grids[keys[0]]["recipes"])
    n_a = max(len(g["archs"]) for g in grids.values())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(keys), figsize=(1.25 * n_a * len(keys) + 2.6, 0.4 * n_r + 2.4), sharey=True)
    axes = [axes] if len(keys) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    for ax, key in zip(axes, keys):
        g = grids[key]
        mean = 100 * g["test"].mean(axis=2).T  # rows: recipes, columns: architectures
        ax.pcolormesh(mean, cmap=cmap, vmin=0, vmax=100, edgecolors=SURFACE, linewidth=2)
        for i in range(mean.shape[0]):
            for j in range(mean.shape[1]):
                ax.text(j + 0.5, i + 0.5, f"{mean[i, j]:.0f}", ha="center", va="center", fontsize=9.5,
                        color=SURFACE if mean[i, j] >= 55 else INK)  # fmt: skip
        ax.set_xlim(0, mean.shape[1])
        ax.set_ylim(mean.shape[0], 0)
        ax.set_xticks([j + 0.5 for j in range(mean.shape[1])])
        ax.set_xticklabels([lab.replace(", ", "\n") for lab in g["arch_labels"]], color=INK, fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(TASK_TITLES[key], loc="left", color=INK, fontsize=11, fontweight="bold", pad=34)
    g0 = grids[keys[0]]
    axes[0].set_yticks([i + 0.5 for i in range(n_r)])
    axes[0].set_yticklabels(g0["labels"], color=INK)
    fig.suptitle("Test accuracy (%) for every architecture and every recipe", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.935, "Rows: training recipes. Columns: networks of about the same size. Mean of 3 seeds, equal compute. Darker is higher.",
             ha="left", color=INK2, fontsize=9.5)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "grid.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def grid_section(all_data) -> str:
    from trainlab.analysis import tuned_comparison, two_way_decomposition

    grids = {k: g for k in TASK_TITLES if (g := load_grid(all_data, k)) is not None}
    if not grids:
        return ""
    grid_chart({k: g for k in TASK_TITLES if (g := load_grid(all_data, k, CHART_ARCHS)) is not None})
    same_init = {k: g for k in TASK_TITLES if (g := load_grid(all_data, k, SAME_INIT_ARCHS)) is not None and len(g["archs"]) == 4}
    g0 = next(iter(grids.values()))
    md = [
        "## Architecture against recipe",
        "",
        f"`scripts/run_grid.py` trains {len(g0['archs'])} architectures of about the same size "
        "(" + ", ".join(f"{lab}: {g0['params'][a]:,} parameters" for a, lab in zip(g0["archs"], g0["arch_labels"])) + ") "
        f"with all {len(g0['recipes'])} benchmark recipes, on the same data, seeds and budget. "
        "The reference transformer's column is the benchmark above.",
        "",
        "![Grid](grid.png)",
        "",
    ]
    names = {"architecture": "Architecture", "recipe": "Recipe", "interaction": "Architecture x recipe", "seed": "Seed (noise)"}
    for key, g in grids.items():
        d = two_way_decomposition(g["test"])
        t = tuned_comparison(g["val"], g["test"])
        d2 = two_way_decomposition(same_init[key]["test"]) if key in same_init else None
        md += [
            f"### {TASK_TITLES[key]}",
            "",
            "Where the variation in test accuracy comes from (Proposition 9.1). *Default start*: each family from its "
            "usual initialisation. *Same start*: the MLP and the GRU from the transformer's initialisation instead, so "
            "that all four networks begin the same way. In brackets: the share after removing what seed noise alone "
            "would contribute (Proposition 9.2).",
            "",
            "| Source | Levels | Share, default start | Share, same start | Expected from noise alone |",
            "|---|---:|---:|---:|---:|",
        ]
        levels = {"architecture": len(g["archs"]), "recipe": len(g["recipes"]), "interaction": len(g["archs"]) * len(g["recipes"]), "seed": g["test"].shape[2]}
        for k in ("architecture", "recipe", "interaction", "seed"):
            def cell(dd):
                if dd is None:
                    return "not run"
                return f"**{100 * dd[k]['share']:.1f}%**" + (f" ({100 * dd[k]['corrected']:.1f}%)" if k != "seed" else "")
            md.append(f"| {names[k]} | {levels[k]} | {cell(d)} | {cell(d2)} | {100 * d[k]['chance_share']:.1f}% |")
        if key in same_init:
            g2 = same_init[key]
            t2 = tuned_comparison(g2["val"], g2["test"])
            md += [
                "",
                "The same two networks from the two starting points (mean test accuracy over all 14 recipes, and with the "
                "recipe selected on validation):",
                "",
                "| Network | Default start: mean | best recipe | Same start: mean | best recipe |",
                "|---|---:|---:|---:|---:|",
            ]
            for a, a2, lab in (("mlp", "mlp-small-init", "MLP"), ("gru", "gru-small-init", "GRU")):
                i, j = g["archs"].index(a), g2["archs"].index(a2)
                md.append(
                    f"| {lab} | {100 * g['test'][i].mean():.1f}% | {100 * t['tuned_test'][i]:.1f}% (`{g['recipes'][t['selected_recipe'][i]]}`) | "
                    f"{100 * g2['test'][j].mean():.1f}% | {100 * t2['tuned_test'][j]:.1f}% (`{g2['recipes'][t2['selected_recipe'][j]]}`) |"
                )
        md += [
            "",
            "Each architecture, default start, with its recipe tuned (selected on validation accuracy, reported on test):",
            "",
            "| Architecture | Best recipe (by validation) | Test acc. with it | Test acc. with its worst recipe | Recipe spread | Runs with 0 errors on all inputs |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for i, (a, lab) in enumerate(zip(g["archs"], g["arch_labels"])):
            if a == "transformer":
                wit = "hand-built witness"
            else:
                wit = f"{g['zero_err'].get(a, 0)} of {g['n_runs_per_arch']}"
            md.append(
                f"| {lab} | `{g['recipes'][t['selected_recipe'][i]]}` | **{100 * t['tuned_test'][i]:.1f}%** | "
                f"{100 * t['worst_test'][i]:.1f}% | {100 * t['recipe_spread_within_architecture'][i]:.1f} | {wit} |"
            )
        fixed = sorted(t["architecture_spread_at_fixed_recipe"])
        spreads = sorted(t["recipe_spread_within_architecture"])
        md += [
            "",
            f"* Spread across architectures once each has its tuned recipe: **{100 * t['architecture_spread_at_tuned_recipe']:.1f} points**.",
            f"* Spread across recipes within one architecture: between **{100 * spreads[0]:.1f}** and **{100 * spreads[-1]:.1f} points**.",
            f"* Spread across architectures at one fixed recipe: median {100 * st.median(fixed):.1f} points, largest {100 * fixed[-1]:.1f}.",
            "",
        ]
    md += witness_and_search_tables(grids)
    return "\n".join(md)


def _search_result(key, arch):
    path = RES / ("search.json" if (key, arch) == ("noisy", "transformer") else f"search_{key}_{arch}.json")
    return json.loads(path.read_text()) if path.exists() else None


def witness_and_search_tables(grids) -> list:
    from trainlab.architectures import ARCHITECTURES

    md = []
    path = RES / "witnesses.json"
    if path.exists():
        rows = json.loads(path.read_text())
        md += [
            "### Can each architecture represent the rule?",
            "",
            "Each architecture is trained on the *whole* table with plain AdamW until it makes no error on any input. "
            "Such a network is a witness (Proposition 8.1): its architecture has zero approximation error on this task, "
            "so by Proposition 9.3 every difference in the grid above is a difference in what training finds, "
            "not in what the architecture can express.",
            "",
            "| Architecture | Parameters | Errors on all inputs | Compute used (example-gradients) |",
            "|---|---:|---:|---:|",
        ]
        for r in rows:
            md.append(f"| {ARCHITECTURES[r['arch']]} | {r['parameters']:,} | **{r['errors_on_all_inputs']}** of {r['inputs']} | {r['budget_used']:,.0f} |")
        md.append("")

    blocks = []
    for key, g in grids.items():
        found = [(a, lab, sr) for a, lab in zip(g["archs"], g["arch_labels"]) if (sr := _search_result(key, a)) and "confirm" in sr]
        if len(found) < 2:
            continue
        blocks += [
            f"**{TASK_TITLES[key]}**",
            "",
            "| Architecture | Recipe found by search | Test acc. (3 fresh seeds) | min - max | Best of the 14 hand-written |",
            "|---|---|---:|---:|---:|",
        ]
        t_hand = 100 * g["test"].mean(axis=2).max(axis=1)
        tuned = []
        for a, lab, sr in found:
            accs = [100 * v for v in sr["confirm"]["test_acc"]]
            tuned.append(st.mean(accs))
            diff = ", ".join(f"{k}={v[1]:.3g}" if isinstance(v[1], float) else f"{k}={v[1]}" for k, v in sr["winner_diff_from_plain"].items())
            blocks.append(f"| {lab} | `{diff}` | **{st.mean(accs):.1f}%** | {min(accs):.1f} - {max(accs):.1f} | {t_hand[g['archs'].index(a)]:.1f}% |")
        blocks += ["", f"Spread across architectures after the search: **{max(tuned) - min(tuned):.1f} points**.", ""]
    if blocks:
        md += [
            "### Each architecture tuned by the same automatic search",
            "",
            "The 14 hand-written recipes were written with the transformer in mind. To give every architecture the same "
            "chance, the same successive-halving search over the same 16 sampled recipes (about three full-run budgets) is "
            "run for each one, selecting on validation accuracy; the winner is then re-trained on three seeds.",
            "",
        ] + blocks
    return md


def search_section() -> str:
    path = RES / "search.json"
    if not path.exists():
        return ""
    s = json.loads(path.read_text())
    lines = [
        "## Searching over recipes",
        "",
        f"Successive halving over {s['n_recipes']} randomly sampled recipes on the noisy task "
        f"(`scripts/run_search.py`). Selection used validation accuracy only (validation labels carry the same noise).",
        "",
        f"* Compute used by the search: **{s['total_spent'] / s['max_budget']:.2f}x** one full run "
        f"(training all {s['n_recipes']} in full would cost {s['n_recipes']}x; Proposition 6.3 predicts "
        f"{s['predicted_spent'] / s['max_budget']:.2f}x).",
        f"* Winner: `{s['winner']['name']}`. It differs from the plain anchor in: "
        + ", ".join(f"`{k}={v[1]:.3g}`" if isinstance(v[1], float) else f"`{k}={v[1]}`" for k, v in s["winner_diff_from_plain"].items())
        + ".",
    ]
    if "confirm" in s:
        accs = [100 * a for a in s["confirm"]["test_acc"]]
        lines.append(
            f"* Re-run from scratch at the full budget on {len(accs)} seeds: test accuracy "
            f"**{st.mean(accs):.1f}%** (min {min(accs):.1f}, max {max(accs):.1f})."
        )
    lines += ["", "| Rung | Budget each | Recipes | Best validation acc. | Kept |", "|---:|---:|---:|---:|---|"]
    for r in s["rungs"]:
        lines.append(
            f"| {r['rung']} | {r['budget_each']:,.0f} | {len(r['scores'])} | {100 * r['scores'][0][1]:.1f}% | "
            + ", ".join(f"`{k}`" for k in r["kept"])
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    all_data = load()
    if not all_data:
        raise SystemExit("no results found; run scripts/run_benchmark.py first")
    first = next(iter(all_data.values()))
    md = [
        "# Results",
        "",
        "Generated by `scripts/make_report.py` from the JSON files in this folder. Do not edit by hand.",
        "",
        f"**Setup.** One network for every row: a {first['model']['n_layer']}-layer, "
        f"{first['model']['d_model']}-wide decoder-only transformer with {first['model']['parameters']:,} parameters. "
        f"Same initialisation per seed, same data split, and the same budget of {first['budget']:,.0f} "
        f"example-gradients per run ({len(first['seeds'])} seeds). Only the training recipe changes. "
        "Costlier recipes get fewer steps: the *Steps* column shows it.",
        "",
        "![Benchmark](benchmark.png)",
        "",
    ]
    for key, data in all_data.items():
        best, b, worst, w = spread(data)
        eps = hoeffding(data["n_test"])
        md += [
            f"## {TASK_TITLES[key]}",
            "",
            f"Task `{data['task']}`: {data['n_train']} training, {data['n_val']} validation, {data['n_test']} test examples.",
            "",
            table(data),
            "",
            f"**Recipe spread: {100 * (b - w):.1f} points** of test accuracy between `{best}` ({100 * b:.1f}%) and "
            f"`{worst}` ({100 * w:.1f}%). By Corollary 0.2 of the theory document this is a lower bound on what the worse "
            f"recipe loses to training alone on this task. Each single test estimate is within {100 * eps:.1f} points of "
            "its population value with probability 95% (Hoeffding).",
            "",
            "*lambda_max* and *tr(H)* are the top eigenvalue and trace of the training-loss Hessian at the returned "
            "weights (median over seeds). *Dist. from init* is the Euclidean distance travelled from initialisation. "
            + diagnostics_note(data),
            "",
        ]
    md.append(search_section())
    md.append(certificate_section(all_data))
    md.append(grid_section(all_data))
    (RES / "RESULTS.md").write_text("\n".join(md))
    chart(all_data)
    print(f"wrote {RES / 'RESULTS.md'} and {RES / 'benchmark.png'}")


if __name__ == "__main__":
    main()
