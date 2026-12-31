"""Step 2: measure throughput and memory on this card and say how long each preset will take.

Trains every (architecture, size) pair of the requested presets for a few
dozen steps on a generated corpus (no download), then turns the measured
tokens per second into hours per preset.

    python scripts/gpu/estimate.py --preset core scale
    python scripts/gpu/estimate.py --preset scale --hours 8     # what --budget-scale fits in 8 hours?
"""
from __future__ import annotations

import argparse
import gc
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from trainlab.lm import OutOfMemoryError, LM_RECIPES, PRESETS, LMTrainer, configure_backend, environment, expand_preset, pick_device, synthetic_corpus  # noqa: E402

EVAL_OVERHEAD = 1.03  # evaluation passes and bookkeeping on top of pure training time
# A short burst overstates sustained speed. Over the 270 runs of the core and scale presets on an
# RTX PRO 4000 Blackwell SFF, long runs trained at 0.77 to 0.83 of the speed a 30-step burst had
# measured, for every architecture and size. The estimate allows for that.
SUSTAINED = 1.25


def measure(corpus, arch: str, size: str, ctx: int, args) -> dict:
    recipe = LM_RECIPES["base"][0]
    steps_warm, steps_timed = 5, args.steps
    tr = LMTrainer(recipe, corpus, arch=arch, size=size, ctx=ctx, total_budget=1e12, amp=args.amp, micro_batch=args.micro_batch, compile_model=args.compile)
    if corpus.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(steps_warm):
        tr.step()
    tr._sync()
    t0 = time.perf_counter()
    done = 0
    while done < steps_timed or time.perf_counter() - t0 < args.seconds:  # at least this many steps and seconds
        tr.step()
        done += 1
        if done % 10 == 0:
            tr._sync()
    tr._sync()
    dt = time.perf_counter() - t0
    steps_timed = done
    out = {
        "tokens_per_s": steps_timed * recipe.batch_size * ctx / dt,
        "parameters": tr.n_params,
        "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if corpus.device.type == "cuda" else float("nan"),
        "amp": "bf16" if tr.amp else "off",
    }
    del tr
    gc.collect()
    if corpus.device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", nargs="+", default=["core", "scale"], choices=sorted(PRESETS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "off"])
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=30, help="minimum timed steps per configuration")
    ap.add_argument("--seconds", type=float, default=10.0, help="minimum timed seconds per configuration")
    ap.add_argument("--hours", type=float, default=None, help="report the --budget-scale that fits this many hours")
    args = ap.parse_args()

    device = pick_device(args.device)
    configure_backend()
    env = environment(device)
    print(" | ".join(f"{k}: {v}" for k, v in env.items()))
    corpus = synthetic_corpus(2_000_000, device=device)

    specs = {name: expand_preset(name) for name in args.preset}
    pairs = sorted({(s.arch, s.size, s.ctx) for ss in specs.values() for s in ss}, key=lambda t: (["xs", "s", "m", "l"].index(t[1]), t[0]))
    speed = {}
    print(f"\n{'architecture':12s} {'size':4s} {'parameters':>11s} {'precision':>9s} {'tokens/s':>12s} {'peak memory':>12s}")
    vram = env.get("vram_gb")
    for arch, size, ctx in pairs:
        try:
            m = measure(corpus, arch, size, ctx, args)
        except OutOfMemoryError:
            print(f"{arch:12s} {size:4s}  OUT OF MEMORY at batch 64; rerun with --micro-batch 32 (or 16)")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        speed[(arch, size, ctx)] = m["tokens_per_s"]
        note = "  <- close to the card's limit; consider --micro-batch 32" if (vram and m["peak_gb"] > 0.85 * vram) else ""
        print(f"{arch:12s} {size:4s} {m['parameters']:>11,d} {m['amp']:>9s} {m['tokens_per_s']:>12,.0f} {m['peak_gb']:>9.1f} GB{note}")

    print()
    done_keys: set = set()
    for name, ss in specs.items():
        fresh = [s for s in ss if s.key not in done_keys]  # presets share runs; count each once
        done_keys.update(s.key for s in ss)
        missing = [s for s in fresh if (s.arch, s.size, s.ctx) not in speed]
        seconds = sum(s.budget / speed[(s.arch, s.size, s.ctx)] for s in fresh if (s.arch, s.size, s.ctx) in speed) * EVAL_OVERHEAD * SUSTAINED
        line = f"preset {name:6s} {len(fresh):4d} runs not counted above   about {seconds / 3600:6.1f} hours"
        if missing:
            line += f"   ({len(missing)} runs not estimated: out of memory)"
        print(line)
        if args.hours and seconds > 0:
            print(f"              to fit {args.hours:g} hours use  --budget-scale {args.hours * 3600 / seconds:.2f}")
    print(f"\nHours include a x{SUSTAINED:g} allowance: long runs are slower than the short burst timed above.")
    print("Budgets are in token-gradients, so every recipe of a given model takes about the same wall-clock time.")
    print("Next:  python scripts/gpu/run_lm.py --preset smoke   then   --preset core   then   --preset scale")


if __name__ == "__main__":
    main()
