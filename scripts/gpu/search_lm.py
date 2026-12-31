"""Search over training recipes for one language model (successive halving).

Samples random recipes (trainlab/lm/plans.py), keeps the better half at each
rung on validation bits per byte, then re-trains the winner from scratch on
fresh seeds and reports its test score. Costs about three full-run budgets
plus the confirmation runs.

    python scripts/gpu/search_lm.py --arch transformer lstm tcn --size m    # the same search for each
    python scripts/gpu/search_lm.py --arch lstm --size m --n 32

Every architecture gets the same candidate recipes and the same search budget.
An architecture whose result file already exists is skipped (use --force to redo it).
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from trainlab import halving_budget, successive_halving  # noqa: E402
from trainlab.lm import LM_ARCHITECTURES, LM_SIZES, LMTrainer, configure_backend, environment, load_corpus, pick_device  # noqa: E402
from trainlab.lm.plans import BASE, BASE_BUDGET, sample_lm_recipes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, nargs="+", choices=sorted(LM_ARCHITECTURES))
    ap.add_argument("--force", action="store_true", help="search again even if a result file exists")
    ap.add_argument("--size", default="m", choices=sorted(LM_SIZES))
    ap.add_argument("--n", type=int, default=16, help="number of sampled recipes")
    ap.add_argument("--budget-scale", type=float, default=1.0)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--data", default="enwik8")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--max-bytes", type=int, default=None)
    ap.add_argument("--out", default="results_gpu")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "off"])
    ap.add_argument("--micro-batch", type=int, default=0)
    args = ap.parse_args()

    device = pick_device(args.device)
    configure_backend()
    corpus = load_corpus(args.data, args.data_dir, device=device, max_bytes=args.max_bytes)
    budget = BASE_BUDGET * args.budget_scale
    recipes = sample_lm_recipes(args.n, seed=args.sample_seed)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch in args.arch:
        path = out_dir / f"search_{arch}_{args.size}.json"
        if path.exists() and not args.force:
            print(f"{path} exists; skipping {arch} (use --force to search again)")
            continue

        def make(recipe, seed=0, arch=arch):
            return LMTrainer(recipe, corpus, arch=arch, size=args.size, ctx=args.ctx, total_budget=budget, seed=seed, amp=args.amp, micro_batch=args.micro_batch)

        print(f"=== searching {args.n} recipes for {arch} {args.size}, budget {budget / 1e6:g}M token-gradients per full run", flush=True)
        t0 = time.time()
        res = successive_halving(recipes, make, budget, reduction=2, metric="val_bpb", higher_is_better=False, log=lambda m: print(m, flush=True))
        print(f"search done in {(time.time() - t0) / 60:.1f} min; winner {res.best.name}: {BASE.diff(res.best)}", flush=True)
        out = {
            "arch": arch,
            "size": args.size,
            "ctx": args.ctx,
            "data": corpus.name,
            "env": environment(device),
            "n_recipes": args.n,
            "max_budget": budget,
            "total_spent": res.total_spent,
            "predicted_spent": halving_budget(args.n, budget, 2),
            "rungs": res.rungs,
            "winner": res.best.to_dict(),
            "winner_diff_from_base": {k: list(v) for k, v in BASE.diff(res.best).items()},
        }
        del res
        if args.confirm_seeds:
            scores = []
            for seed in args.confirm_seeds:
                tr = make(recipes[[r.name for r in recipes].index(out["winner"]["name"])], seed)
                tr.run()
                s = tr.summary()
                scores.append(s["test_bpb"])
                print(f"confirm seed {seed}: val {s['val_bpb']:.3f} test {s['test_bpb']:.3f} bits/byte", flush=True)
                del tr
            out["confirm"] = {"seeds": args.confirm_seeds, "test_bpb": scores}
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        path.write_text(json.dumps(out, indent=1, default=lambda o: None))
        print(f"wrote {path}", flush=True)

if __name__ == "__main__":
    main()
