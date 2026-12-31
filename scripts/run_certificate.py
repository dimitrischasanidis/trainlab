"""The certificate, and what training does near the certified solution.

Part 1 (``--part certificate``) builds the hand-constructed solution of
trainlab/planted.py inside the frozen architecture and checks it on every
input. No data and no training are involved. Because the witness has zero
error, the approximation error of the architecture is zero and each
benchmark run's test error *is* its training gap (THEORY 8.1, 8.6).

Part 2 (``--part stability``) places each update rule exactly on the witness
and records what its first steps do to it.

Part 3 (``--part basin``) asks whether a recipe can find its way back to the
solution: it starts training from the witness plus s times a random
initialisation, for several damage levels s, on the clean benchmark task.

    python scripts/run_certificate.py --part certificate
    python scripts/run_certificate.py --part stability
    python scripts/run_certificate.py --part basin --recipes plain
    python scripts/run_certificate.py --part basin --recipes wd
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

from run_benchmark import BUDGET, PLAIN, TASKS, WD  # noqa: E402

from trainlab import Trainer, build_model, exhaustive_check, fourier_solution, full_table, modular_arithmetic  # noqa: E402
from trainlab.diagnostics import flatten  # noqa: E402
from trainlab.planted import logit_error_bound, readout  # noqa: E402

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
DAMAGE = [0.0, 0.1, 0.2, 0.5, 1.0]
RECIPES = {"plain": PLAIN, "wd": WD}


def certificate() -> None:
    p = TASKS["clean"]["p"]
    task = modular_arithmetic(**TASKS["clean"])
    cfg = task.model_config()
    witness = fourier_solution(cfg, p)
    info = witness.planted
    check = exhaustive_check(witness, p)

    # Measured deviation of the logits from the ideal Fourier readout, against the proven bound E.
    x, y = full_table(p)
    with torch.no_grad():
        logits = witness(x)
    s = torch.tensor(readout(info["freqs"], p), dtype=torch.float32)
    ideal = s[(y[:, None] - torch.arange(p)[None, :]) % p]
    per_input_scale = (logits[:, :p] * ideal).sum(1, keepdim=True) / (ideal * ideal).sum(1, keepdim=True)
    deviation = float((logits[:, :p] / per_input_scale - ideal).abs().max())

    flat = flatten([q.detach() for q in witness.parameters()])
    init = flatten([q.detach() for q in build_model(cfg, 0).parameters()])
    out = {
        "p": p,
        "model": {"d_model": cfg.d_model, "n_layer": cfg.n_layer, "n_head": cfg.n_head},
        "freqs": list(info["freqs"]),
        "margin": info["margin"],
        "eps": info["eps"],
        "logit_error_bound": logit_error_bound(len(info["freqs"]), info["eps"]),
        "measured_logit_deviation": deviation,
        "check": check,
        "nonzero_parameters": int((flat != 0).sum()),
        "parameters": int(flat.numel()),
        "weight_norm": float(flat.norm()),
        "init_weight_norm": float(init.norm()),
        "distance_from_init_seed0": float((flat - init).norm()),
    }
    RES.mkdir(exist_ok=True)
    (RES / "certificate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if check["errors"] != 0:
        raise SystemExit("the witness is not exact: certificate FAILED")
    print(f"certificate holds: 0 errors on all {check['inputs']} inputs")


def stability(steps: int = 60) -> None:
    """Place each update rule exactly on the witness and watch the first steps."""
    torch.set_num_threads(1)
    task = modular_arithmetic(**TASKS["clean"])
    p = TASKS["clean"]["p"]
    planted = fourier_solution(task.model_config(), p).state_dict()
    rows = []
    for recipe, label in ((PLAIN, "AdamW, plain"), (WD, "AdamW + weight decay"), (PLAIN.but("sgd", optimizer="sgd", lr=0.1), "SGD + momentum")):
        tr = Trainer(recipe, task, recipe.batch_size * steps, seed=0, init_state=planted)
        full_loss = torch.nn.functional.cross_entropy(tr.model(task.x_train), task.y_train)
        grad = flatten(torch.autograd.grad(full_loss, tr.params))
        losses, errors = [], []
        for _ in range(steps):
            losses.append(tr.step()["loss"])
            errors.append(exhaustive_check(tr.model, p)["errors"])
        rows.append(
            {
                "recipe": recipe.name,
                "label": label,
                "steps": steps,
                "loss_at_witness": losses[0],
                "max_grad_coordinate_at_witness": grad.abs().max().item(),
                "max_batch_loss": max(losses),
                "step_of_max_loss": losses.index(max(losses)),
                "errors_after_first_step": errors[0],
                "max_errors": max(errors),
                "errors_at_end": errors[-1],
                "inputs": p * p,
            }
        )
        print(rows[-1], flush=True)
    (RES / "stability.json").write_text(json.dumps(rows, indent=1))


def basin(recipe_names, seeds, threads) -> None:
    torch.set_num_threads(threads)
    task = modular_arithmetic(**TASKS["clean"])
    p = TASKS["clean"]["p"]
    cfg = task.model_config()
    planted = fourier_solution(cfg, p).state_dict()
    for name in recipe_names:
        recipe, runs = RECIPES[name], []
        for s in DAMAGE:
            for seed in seeds:
                t0 = time.time()
                init = build_model(cfg, seed).state_dict()
                start = {k: planted[k] + s * init[k] for k in init}
                tr = Trainer(recipe, task, BUDGET, seed=seed, init_state=start)
                first = tr.evaluate()
                final = tr.run(n_evals=24)
                runs.append(
                    {
                        "recipe": name,
                        "damage": s,
                        "seed": seed,
                        "start_test_acc": first["test_acc"],
                        "start_train_acc": first["train_acc"],
                        "final_test_acc": final["test_acc"],
                        "final_train_acc": final["train_acc"],
                        "final_all_inputs_acc": exhaustive_check(tr.final_model(), p)["accuracy"],
                        "history": [{"budget": h["budget"], "test_acc": h["test_acc"]} for h in tr.history],
                    }
                )
                print(
                    f"{name:5s} damage {s:<4} seed {seed}  start {first['test_acc']:.3f} -> final {final['test_acc']:.3f} "
                    f"(train {final['train_acc']:.3f})  {time.time() - t0:.0f}s",
                    flush=True,
                )
                (RES / f"basin_{name}.json").write_text(json.dumps({"budget": BUDGET, "runs": runs}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["certificate", "stability", "basin"], required=True)
    ap.add_argument("--recipes", nargs="+", choices=sorted(RECIPES), default=sorted(RECIPES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if args.part == "certificate":
        certificate()
    elif args.part == "stability":
        stability()
    else:
        basin(args.recipes, args.seeds, args.threads)


if __name__ == "__main__":
    main()
