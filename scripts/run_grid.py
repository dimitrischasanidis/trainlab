"""Architecture x recipe grid: the control experiment for the hypothesis.

The benchmark varies the recipe on one network. This script varies the network
too: every control architecture in trainlab/architectures.py is trained with
every benchmark recipe, at the benchmark budget, on the same data and seeds.
The reference transformer's column is taken from results/benchmark_<task>.json.

For each run the final network is also checked on *every* input of the task.
A run with zero errors is a witness (THEORY 8.1): it proves that its
architecture can represent the rule exactly.

    python scripts/run_grid.py --task clean
    python scripts/run_grid.py --task noisy
    python scripts/run_grid.py --witnesses
    # control: the MLP and the GRU started from the transformer's initialisation
    python scripts/run_grid.py --task clean --name grid_init --archs mlp-small-init gru-small-init
    python scripts/run_grid.py --task noisy --name grid_init --archs mlp-small-init gru-small-init
    python scripts/make_report.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from run_benchmark import BUDGET, RECIPES, TASKS  # noqa: E402

from trainlab import Trainer, exhaustive_check, modular_arithmetic, num_parameters  # noqa: E402
from trainlab.architectures import ARCHITECTURES  # noqa: E402

CONTROL = ["mlp", "gru", "transformer-1l"]


def witnesses(out_dir: str, threads: int) -> None:
    """Fit the whole table with each architecture. Zero errors = a witness of representability."""
    from run_benchmark import PLAIN

    from trainlab import full_table_task

    torch.set_num_threads(threads)
    p = TASKS["clean"]["p"]
    task = full_table_task(p)
    rows = []
    for arch in ARCHITECTURES:
        t0 = time.time()
        tr = Trainer(PLAIN, task, BUDGET, seed=0, arch=arch)
        errors, spent = None, 0.0
        while not tr.budget.exhausted:
            tr.run(until=tr.budget.spent + BUDGET / 24, n_evals=24)
            errors = exhaustive_check(tr.model, p)["errors"]
            spent = tr.budget.spent
            if errors == 0:
                break
        rows.append({"arch": arch, "recipe": PLAIN.name, "errors_on_all_inputs": errors, "inputs": p * p, "budget_used": spent, "parameters": num_parameters(tr.model)})
        print(f"witness {arch:14s} errors {errors} of {p * p} after {spent:,.0f} example-gradients  {time.time() - t0:.0f}s", flush=True)
    (pathlib.Path(out_dir) / "witnesses.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS))
    ap.add_argument("--witnesses", action="store_true", help="fit the full table with every architecture instead")
    ap.add_argument("--archs", nargs="+", choices=sorted(ARCHITECTURES), default=CONTROL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", default="grid", help="output file prefix: results/<name>_<task>.json")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    if args.witnesses:
        witnesses(args.out, args.threads)
        return
    if args.task is None:
        ap.error("--task is required unless --witnesses is given")
    torch.set_num_threads(args.threads)

    task = modular_arithmetic(**TASKS[args.task])
    p = TASKS[args.task]["p"]
    out_path = pathlib.Path(args.out) / f"{args.name}_{args.task}.json"
    result = {"task": task.name, "budget": args.budget, "seeds": args.seeds, "parameters": {}, "runs": []}
    for arch in args.archs:
        for recipe, label in RECIPES:
            for seed in args.seeds:
                t0 = time.time()
                tr = Trainer(recipe, task, args.budget, seed=seed, arch=arch)
                result["parameters"][arch] = num_parameters(tr.model)
                final = tr.run(n_evals=12)
                check = exhaustive_check(tr.final_model(), p)
                result["runs"].append(
                    {
                        "arch": arch,
                        "recipe": recipe.name,
                        "label": label,
                        "seed": seed,
                        "final": final,
                        "errors_on_all_inputs": check["errors"],
                        "history": [{"budget": h["budget"], "test_acc": h["test_acc"]} for h in tr.history],
                        "seconds": time.time() - t0,
                    }
                )
                print(
                    f"{args.task:5s} {arch:14s} {recipe.name:14s} seed {seed}  train {final['train_acc']:.3f}  "
                    f"val {final['val_acc']:.3f}  test {final['test_acc']:.3f}  errors/all {check['errors']:4d}  {time.time() - t0:4.0f}s",
                    flush=True,
                )
                out_path.write_text(json.dumps(result, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
