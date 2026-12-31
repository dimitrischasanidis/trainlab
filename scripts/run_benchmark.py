"""The benchmark: one frozen architecture, many training procedures, equal compute.

Every recipe below trains the *same* network (same architecture, same
initialisation per seed, same data split) for the same budget of
example-gradients. Recipes are one-change ablations around two anchors:

    plain  = AdamW, constant step, no weight decay, uniform sampling, last iterate
    wd     = plain + decoupled weight decay 1.0

The list was fixed before the runs reported in results/ were made, and every
recipe is reported, including the ones that hurt.

    python scripts/run_benchmark.py --task clean
    python scripts/run_benchmark.py --task noisy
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

from trainlab import Recipe, Trainer, modular_arithmetic, num_parameters  # noqa: E402

BUDGET = 256 * 3000  # example-gradients per run

TASKS = {
    "clean": dict(p=53, op="add", train_frac=0.4, val_frac=0.1, label_noise=0.0, seed=0),
    "noisy": dict(p=53, op="add", train_frac=0.5, val_frac=0.1, label_noise=0.1, seed=0),
}

PLAIN = Recipe("plain", optimizer="adamw", lr=1e-3, batch_size=256)
WD = PLAIN.but("wd", weight_decay=1.0)

RECIPES = [
    (PLAIN, "AdamW, plain"),
    (PLAIN.but("sgd", optimizer="sgd", lr=0.1), "SGD + momentum"),
    (PLAIN.but("plain+sam", sam_rho=0.05), "plain + SAM"),
    (WD, "plain + weight decay  (= wd)"),
    (WD.but("wd3", weight_decay=3.0), "wd, decay x3"),
    (WD.but("wd+cosine", schedule="cosine", warmup=0.05), "wd + cosine schedule"),
    (WD.but("wd+smooth", label_smoothing=0.1), "wd + label smoothing"),
    (WD.but("wd+sam", sam_rho=0.05), "wd + SAM"),
    (WD.but("wd+ema", averaging="ema"), "wd + EMA of weights"),
    (WD.but("wd+tail", averaging="tail"), "wd + tail averaging"),
    (WD.but("wd+importance", sampler="importance"), "wd + importance sampling"),
    (WD.but("wd+curriculum", sampler="curriculum"), "wd + curriculum"),
    (WD.but("wd+distill", distill_alpha=0.5), "wd + self-distillation"),
    (WD.but("wd+hypergrad", hypergrad=0.02), "wd + hypergradient LR"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="run only these recipe names")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    task = modular_arithmetic(**TASKS[args.task])
    out_path = pathlib.Path(args.out) / f"benchmark_{args.task}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "task": task.name,
        "task_args": TASKS[args.task],
        "budget": args.budget,
        "seeds": args.seeds,
        "n_train": task.n_train,
        "n_val": int(task.x_val.shape[0]),
        "n_test": int(task.x_test.shape[0]),
        "model": None,
        "runs": [],
    }
    for recipe, label in RECIPES:
        if args.only and recipe.name not in args.only:
            continue
        for seed in args.seeds:
            t0 = time.time()
            tr = Trainer(recipe, task, args.budget, seed=seed)
            if result["model"] is None:
                cfg = tr.model_cfg
                result["model"] = {
                    "d_model": cfg.d_model,
                    "n_layer": cfg.n_layer,
                    "n_head": cfg.n_head,
                    "parameters": num_parameters(tr.model),
                }
            final = tr.run(n_evals=24)
            diag = tr.diagnose()
            result["runs"].append(
                {
                    "recipe": recipe.name,
                    "label": label,
                    "seed": seed,
                    "config": recipe.to_dict(),
                    "final": final,
                    "diagnostics": diag,
                    "history": [
                        {k: h[k] for k in ("budget", "train_acc", "val_acc", "test_acc", "noise_memorised", "lr")}
                        for h in tr.history
                    ],
                    "seconds": time.time() - t0,
                }
            )
            print(
                f"{args.task:5s} {recipe.name:14s} seed {seed}  steps {final['step']:5d}  "
                f"train {final['train_acc']:.3f}  val {final['val_acc']:.3f}  test {final['test_acc']:.3f}  "
                f"lam_max {diag['lambda_max']:9.3g}  {time.time() - t0:5.0f}s",
                flush=True,
            )
            out_path.write_text(json.dumps(result, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
