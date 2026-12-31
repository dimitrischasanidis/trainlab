"""Search over training procedures with successive halving.

Samples random recipes from ``trainlab.recipe.sample_recipes``, runs successive
halving on the noisy task using validation accuracy, then re-trains the winner
from scratch on several seeds to confirm it.

    python scripts/run_search.py
    python scripts/run_search.py --task clean --arch gru     # tune another architecture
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

from run_benchmark import BUDGET, PLAIN, TASKS  # noqa: E402

from trainlab import Trainer, halving_budget, modular_arithmetic, sample_recipes, successive_halving  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), default="noisy")
    ap.add_argument("--n", type=int, default=16, help="number of sampled recipes")
    ap.add_argument("--budget", type=float, default=BUDGET, help="budget of one full run")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arch", default="transformer", help="architecture to tune (see trainlab/architectures.py)")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    task = modular_arithmetic(**TASKS[args.task])
    recipes = sample_recipes(args.n, seed=args.sample_seed)
    t0 = time.time()
    res = successive_halving(
        recipes, lambda r: Trainer(r, task, args.budget, seed=0, arch=args.arch), args.budget, reduction=2, metric="val_acc", log=print
    )
    print(f"search done in {time.time() - t0:.0f}s; winner {res.best.name}: {res.best.diff(PLAIN)}")

    out = {
        "task": task.name,
        "arch": args.arch,
        "n_recipes": args.n,
        "max_budget": args.budget,
        "total_spent": res.total_spent,
        "predicted_spent": halving_budget(args.n, args.budget, 2),
        "rungs": res.rungs,
        "winner": res.best.to_dict(),
        "winner_diff_from_plain": {k: list(v) for k, v in PLAIN.diff(res.best).items()},
        "search_run_final": res.best_trainer.history[-1],
    }
    if args.confirm_seeds:
        accs = []
        for seed in args.confirm_seeds:
            tr = Trainer(res.best, task, args.budget, seed=seed, arch=args.arch)
            final = tr.run()
            accs.append(final["test_acc"])
            print(f"confirm seed {seed}: val {final['val_acc']:.3f} test {final['test_acc']:.3f}")
        out["confirm"] = {"seeds": args.confirm_seeds, "test_acc": accs}
    # The reference network on the noisy task keeps its original file name.
    default = args.arch == "transformer" and args.task == "noisy"
    path = pathlib.Path(args.out) / ("search.json" if default else f"search_{args.task}_{args.arch}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
