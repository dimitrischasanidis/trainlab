"""Step 1 on a new machine: is the GPU usable, and does every code path run on it?

Prints the environment, checks that the installed PyTorch build supports the
card, and trains each model family for a few steps with the settings the real
runs use. Needs no dataset. Takes well under a minute.

    python scripts/gpu/check_gpu.py
"""
from __future__ import annotations

import pathlib
import sys
import traceback

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from trainlab.lm import LM_ARCHITECTURES, LM_RECIPES, LMTrainer, configure_backend, environment, synthetic_corpus  # noqa: E402


def main() -> int:
    print(f"PyTorch {torch.__version__}")
    if not torch.cuda.is_available():
        print(
            "\nFAIL  no CUDA device is available to PyTorch.\n"
            "      Install a CUDA build, for example:  pip install torch\n"
            "      (on Linux x86-64 the default wheel includes CUDA; on Windows use the command from\n"
            "       https://pytorch.org/get-started/locally/ ), and update the NVIDIA driver."
        )
        return 1
    device = torch.device("cuda")
    env = environment(device)
    print(f"GPU       {env['gpu']}  ({env['vram_gb']} GB, compute capability {env['capability']})")
    print(f"CUDA      {env['cuda']} (the version this PyTorch build was compiled with)")

    ok = True
    major = int(env["capability"].split(".")[0])
    cuda_version = tuple(int(x) for x in (env["cuda"] or "0.0").split(".")[:2])
    if major >= 12 and cuda_version < (12, 8):
        ok = False
        print(
            "\nFAIL  this card is a Blackwell-generation GPU, which needs a PyTorch build made with CUDA 12.8 or newer\n"
            f"      (PyTorch 2.7 or later). This build uses CUDA {env['cuda']}. Reinstall PyTorch from\n"
            "      https://pytorch.org/get-started/locally/ choosing CUDA 12.8 or newer."
        )
    archs = torch.cuda.get_arch_list()
    if archs and f"sm_{major}{env['capability'].split('.')[1]}" not in archs:
        print(f"NOTE  this build lists kernels for {archs}; it does not list sm_{major}{env['capability'].split('.')[1]}.")

    configure_backend()
    corpus = synthetic_corpus(400_000, device=device)
    print("\nTraining each family for 30 steps (size xs, context 128):")
    for arch in LM_ARCHITECTURES:
        for recipe_name in ("base", "sam", "distill", "hypergrad", "ema", "sgd"):
            recipe = LM_RECIPES[recipe_name][0]
            try:
                tr = LMTrainer(recipe, corpus, arch=arch, size="xs", ctx=128, total_budget=64 * 128 * 30 * (2 if recipe.sam_rho else 1), eval_tokens=50_000)
                before = tr.evaluate()["bpb"]
                tr.run(n_evals=2)
                s = tr.summary(50_000)
                verdict = "PASS" if (s["val_bpb"] < before and not s["diverged"]) else "WARN (loss did not fall)"
                print(f"  {verdict:5s} {arch:11s} {recipe_name:9s} precision {s['amp']:4s}  {before:.2f} -> {s['val_bpb']:.2f} bits/byte   {s['tokens_per_s']:>10,.0f} tokens/s")
            except Exception:  # noqa: BLE001 - report every failure and keep going
                ok = False
                print(f"  FAIL  {arch:11s} {recipe_name:9s}")
                traceback.print_exc()
    print()
    if ok:
        print("All checks ran. Next:  python scripts/gpu/estimate.py --preset core scale")
    else:
        print("Some checks failed; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
