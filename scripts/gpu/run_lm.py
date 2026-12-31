"""Step 3: run a preset of language-modelling experiments. Safe to interrupt and resume.

Every finished run is appended as one JSON line to <out>/runs.jsonl. Starting
the same command again skips what is already there, so a long preset can be
stopped with Ctrl-C (or survive a crash) and continued later.

    python scripts/gpu/run_lm.py --preset smoke            # minutes; do this first
    python scripts/gpu/run_lm.py --preset core             # recipes x architectures at one size
    python scripts/gpu/run_lm.py --preset scale            # three sizes, two budgets
    python scripts/gpu/run_lm.py --preset core --dry-run   # list the runs without training
    python scripts/gpu/make_lm_report.py

Presets are defined in trainlab/lm/plans.py. ``--budget-scale 0.5`` halves
every budget (those are then different runs from the unscaled ones).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from trainlab.lm import OutOfMemoryError, LM_RECIPES, PRESETS, LMTrainer, configure_backend, environment, expand_preset, load_corpus, pick_device  # noqa: E402


def load_done(path: pathlib.Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    return done


def _clean(obj):
    """JSON has no NaN or infinity; store them as null."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", nargs="+", required=True, choices=sorted(PRESETS))
    ap.add_argument("--data", default="enwik8", help="enwik8 | tinystories | synthetic | path to a text file")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--max-bytes", type=int, default=None, help="use only the first N bytes of the corpus")
    ap.add_argument("--out", default="results_gpu")
    ap.add_argument("--budget-scale", type=float, default=1.0)
    ap.add_argument("--init", default="family", choices=["family", "small"], help="starting weights (see trainlab/lm/models.py)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "off"])
    ap.add_argument("--micro-batch", type=int, default=0, help="split each batch into chunks of this many sequences to save memory")
    ap.add_argument("--compile", action="store_true", help="use torch.compile (longer start-up, usually faster steps)")
    ap.add_argument("--eval-tokens", type=int, default=400_000)
    ap.add_argument("--test-tokens", type=int, default=2_000_000)
    ap.add_argument("--only-arch", nargs="*", help="restrict to these architectures")
    ap.add_argument("--only-size", nargs="*", help="restrict to these sizes")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    specs, seen = [], set()
    for name in args.preset:
        for s in expand_preset(name, args.budget_scale, args.init):
            if s.key in seen or (args.only_arch and s.arch not in args.only_arch) or (args.only_size and s.size not in args.only_size):
                continue
            seen.add(s.key)
            specs.append(s)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    done = load_done(runs_path)
    todo = [s for s in specs if s.key not in done]
    print(f"{len(specs)} runs in {args.preset}; {len(specs) - len(todo)} already in {runs_path}; {len(todo)} to do")
    if args.dry_run:
        for s in todo:
            print(f"  {s.arch:11s} {s.size:2s} {s.recipe:9s} budget {s.budget / 1e6:8.2f}M tokens  seed {s.seed}")
        return 0
    if not todo:
        return 0

    device = pick_device(args.device)
    configure_backend()
    env = environment(device)
    print(" | ".join(f"{k}: {v}" for k, v in env.items()))
    corpus = load_corpus(args.data, args.data_dir, device=device, max_bytes=args.max_bytes)
    print(f"corpus {corpus.name}: {corpus.train.numel():,} training bytes, {corpus.val.numel():,} validation, {corpus.test.numel():,} test")

    speed: dict = {}
    failures = 0
    t_start = time.time()
    try:
        for i, s in enumerate(todo):
            recipe, label = LM_RECIPES[s.recipe]
            remaining = sum(x.budget / speed[(x.arch, x.size)] for x in todo[i:] if (x.arch, x.size) in speed)
            unknown = sum(1 for x in todo[i:] if (x.arch, x.size) not in speed)
            eta = f"about {remaining / 3600:.1f} h left" + (f" (+{unknown} runs not yet timed)" if unknown else "")
            print(f"[{i + 1}/{len(todo)}] {s.arch} {s.size} {s.recipe} budget {s.budget / 1e6:.2f}M seed {s.seed}   {eta}", flush=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            try:
                tr = LMTrainer(
                    recipe, corpus, arch=s.arch, size=s.size, ctx=s.ctx, total_budget=s.budget, seed=s.seed,
                    amp=args.amp, micro_batch=args.micro_batch, compile_model=args.compile, eval_tokens=args.eval_tokens, init=s.init,
                )  # fmt: skip
                tr.run()
                summary = tr.summary(args.test_tokens)
            except OutOfMemoryError:
                failures += 1
                print("    OUT OF MEMORY: skipped. Rerun with --micro-batch 32 (or 16) to fit this model.", flush=True)
                with open(out_dir / "failures.jsonl", "a") as f:
                    f.write(json.dumps(dict(s.to_dict(), error="out of memory")) + "\n")
                tr = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            record = dict(
                s.to_dict(), label=label, config=recipe.to_dict(), data=corpus.name, env=env, seconds=time.time() - t0,
                history=tr.history, **summary,
            )  # fmt: skip
            with open(runs_path, "a") as f:
                f.write(json.dumps(_clean(record)) + "\n")
            if summary["tokens_per_s"] == summary["tokens_per_s"]:
                speed[(s.arch, s.size)] = summary["tokens_per_s"]
            flag = "  DIVERGED (scored as 8.0)" if summary["diverged"] else ""
            print(f"    val {summary['val_bpb']:.3f}  test {summary['test_bpb']:.3f} bits/byte   {summary['steps']} steps   {summary['tokens_per_s']:,.0f} tokens/s   {time.time() - t0:.0f}s{flag}", flush=True)
            del tr
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    except KeyboardInterrupt:
        print("\ninterrupted; finished runs are saved. Run the same command again to continue.")
        return 130
    print(f"done in {(time.time() - t_start) / 3600:.2f} h; {failures} runs failed. Next: python scripts/gpu/make_lm_report.py --out {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
