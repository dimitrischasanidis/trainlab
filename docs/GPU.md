# Running the scale experiments on a GPU

The CPU experiments in this repository use a task small enough to enumerate. The open question
they leave is whether the picture survives at scale: on a real language-modelling task, with
models from about one to twenty-five million parameters, does the training recipe still move
the result as much, and does the architecture? `trainlab/lm` and `scripts/gpu` answer that on
a single GPU.

**Status.** This code was written on a machine without a GPU and then run on an NVIDIA RTX PRO
4000 Blackwell SFF (PyTorch 2.16, CUDA 13.2): the `smoke`, `core` and `scale` presets, 270 runs
in 22.3 hours, then the three follow-up steps below (60 runs and three recipe searches, 9.1
hours), no failures and no diverged runs. The results are in
[`results_gpu/LM_RESULTS.md`](../results_gpu/LM_RESULTS.md) and summarised in the README. On a
different card, `scripts/gpu/check_gpu.py` still comes first: it exercises every code path
before anything long is started.

## The card

The scripts were sized for an NVIDIA RTX PRO 4000 Blackwell (24 GB). Two things follow:

* **PyTorch build.** Blackwell-generation cards need a PyTorch build made with CUDA 12.8 or
  newer, which means PyTorch 2.7 or later. `check_gpu.py` verifies this and tells you what to
  install if it is not the case.
* **Memory.** The largest model here (25.7M parameters, batch 64, context 256) peaked at 3.8 GB
  on that card. `estimate.py` measures the real peak, and `--micro-batch` lowers it without
  changing any recipe.
* **Time.** Measured sustained speeds were about 0.92M tokens per second for the 1.7M-parameter
  transformer and LSTM, 0.27 to 0.37M at 6.5M parameters and 0.085 to 0.126M at 25.7M. That is
  about 20% below what a short burst measures, which `estimate.py` now allows for.

Any CUDA card with 8 GB or more should run the same scripts, more slowly.

## Setup

On Linux, one script does it all: it creates a virtual environment in `.venv`, installs
PyTorch, numpy, matplotlib, pytest and this package into it, runs a short self-test and then
the GPU check. It needs Python 3.11 or newer (3.14 works), uses no `sudo` and installs nothing
system-wide.

```bash
git clone https://github.com/dimitrischasanidis/trainlab && cd trainlab
bash scripts/gpu/setup.sh
source .venv/bin/activate
```

By hand, or on Windows:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch                                      # Linux. On Windows take the command for
                                                       # CUDA 12.8+ from pytorch.org/get-started/locally
pip install -e ".[dev]"
pytest tests/test_lm.py                                # about 40 s, CPU only
```

## Four steps

```bash
# 1. Is the card usable, and does every code path run on it?  (under a minute, no download)
python scripts/gpu/check_gpu.py

# 2. How fast is this card, how much memory is used, how long will each preset take?
python scripts/gpu/estimate.py --preset core scale
python scripts/gpu/estimate.py --preset scale --hours 8     # which --budget-scale fits in 8 hours

# 3. Run. Safe to stop with Ctrl-C and restart with the same command.
python scripts/gpu/run_lm.py --preset smoke     # minutes; downloads enwik8 (36 MB) on first use
python scripts/gpu/run_lm.py --preset core
python scripts/gpu/run_lm.py --preset scale

# 4. Report (also works while step 3 is still running).
python scripts/gpu/make_lm_report.py
```

Results go to `results_gpu/`: `runs.jsonl` (one line per finished run, with its full learning
curve), `LM_RESULTS.md`, `lm_grid.png`, `lm_scale.png` and `lm_budget.png`.

## Follow-up experiments

Three controls that the first two presets leave open. One command runs them back to back and
rebuilds the report; it is resumable in the same way (finished runs and finished searches are
skipped), and logs to `followup.log`:

```bash
bash scripts/gpu/run_followup.sh                # search, init, long: about 9 to 10 hours on an RTX PRO 4000
bash scripts/gpu/run_followup.sh search init    # or only some of them
```

| Step | What runs | What it answers | Time on an RTX PRO 4000 |
|---|---|---|---:|
| `search` | The same successive-halving search (16 sampled recipes, about 3 full runs) for each architecture at size `m`, then the winner re-trained on 2 fresh seeds | Does the architecture gap survive when every architecture gets the same tuning effort, rather than a hand-written list? | about 1.5 h |
| `init` | LSTM and CNN at size `m`, 6 universal recipes, 2 seeds, started from the transformer's initialisation (24 runs) | How much of the architecture gap is the starting point? (On the CPU task it was a large part.) | about 2.5 h |
| `long` | 6 universal recipes x 3 architectures x 2 seeds at size `s` with a 400M budget (36 runs) | Does the trend from 25M to 100M continue: recipes mattering less, architecture more? | about 5.5 h |
| `long-m` (not run by default) | The same at size `m` | The same question for a larger model | about 13 h |

The steps by hand, if you prefer:

```bash
python scripts/gpu/search_lm.py --arch transformer lstm tcn --size m
python scripts/gpu/run_lm.py --preset init
python scripts/gpu/run_lm.py --preset long
python scripts/gpu/make_lm_report.py
```

The report gains a chart of both spreads against compute (`lm_budget.png`), a
"Starting-weights control" section and a "Recipes found by search" section that compares each
searched recipe with the best hand-written one for the same model and budget.

## What the presets contain

The task is next-byte prediction on enwik8 (the first 100 MB of an English Wikipedia dump),
split 90 / 5 / 5 into training, validation and test. The score is test bits per byte; lower is
better; a uniform guess scores 8.0.

Three architecture families, size-matched within 10% at sizes `s`, `m` and `l`:

| Size | Parameters | Transformer | LSTM | Causal CNN |
|---|---:|---|---|---|
| `xs` | 0.15M | width 64, 2 layers | 84 units, 2 layers | 58 channels, 6 blocks |
| `s` | 1.7M | width 160, 5 layers | 308 units, 2 layers | 178 channels, 8 blocks |
| `m` | 6.5M | width 256, 8 layers | 628 units, 2 layers | 364 channels, 8 blocks |
| `l` | 25.7M | width 512, 8 layers | 1256 units, 2 layers | 726 channels, 8 blocks |

Twelve recipes, each one change away from a standard base (AdamW, step size 1e-3, weight decay
0.1, 2% warm-up, cosine schedule, gradient clipping, batch 64): step size x3 and /3, constant
step, no weight decay, weight decay x10, SGD with momentum, label smoothing, EMA of weights,
SAM, self-distillation, hypergradient step size. Three of them vary the step size, so that no
architecture is stuck with a step size chosen for another one.

| Preset | Runs | What it is for |
|---|---:|---|
| `smoke` | 18 | Every code path on the real data, at toy size. Run this first. |
| `core` | 72 | All 12 recipes x 3 architectures x 2 seeds at size `m`: the benchmark and the architecture x recipe grid at scale. |
| `scale` | 216 | 6 universal recipes x 3 architectures x sizes `s`, `m`, `l` x two budgets x 2 seeds: how the spreads change with model size and with compute. Shares 36 runs with `core`. |
| `long` | 36 | The 6 universal recipes at size `s` with four times the base budget (400M). `long-m` is the same at size `m`. |
| `init` | 24 | LSTM and CNN at size `m`, 6 universal recipes, started from the transformer's initialisation. |

One budget unit is 100M token-gradients (about 1.1 passes over the training split); the
`scale` preset also runs a quarter of that. A token-gradient is one forward and backward pass
on one byte position. As everywhere in this repository, recipes that cost more per step are
charged more and take fewer steps, so every recipe of a given model takes about the same
wall-clock time. `estimate.py` turns that into hours for your card; `--budget-scale` shrinks
or grows every budget.

## What is measured, and which results apply

The report computes, for each model size and budget:

* **Recipe spread within an architecture**: worst minus best mean test score over recipes. By
  Corollary 0.2 this is a lower bound on the training gap of the worst recipe, now in bits per
  byte.
* **Architecture spread at tuned recipes**: each architecture gets the recipe with its best
  validation score; the spread of their test scores is what is left for the architecture to
  explain once each is trained as well as this recipe list allows.
* **Shares of variation** due to architecture, recipe, their interaction and seed noise
  (Propositions 9.1 and 9.2).
* **What more compute buys**: the same run at four times the budget is a witness for the
  smaller run (Proposition 8.1).

and then puts the sizes side by side. The question the `scale` preset is built to answer: as
the model and the budget grow, do recipes converge (spread shrinking towards zero) and does the
architecture's share grow or shrink? On the CPU task the architecture explained more of the
variation than the recipe did; this is the test of whether that holds on a real task.

What cannot be done here: there is no exact solution to write down for enwik8, so the
approximation error of an architecture cannot be certified to be zero as it was for modular
addition. Only lower bounds on the training gap are available.

## Options worth knowing

| Option | Effect |
|---|---|
| `--budget-scale 0.5` | Halve every budget. Scaled runs are stored as different runs from unscaled ones. |
| `--micro-batch 32` | Compute each batch in chunks of 32 sequences and add the gradients. Same recipe, less memory, slightly slower. Use it if a run reports out of memory. |
| `--init small` | Start the LSTM and the causal CNN from the transformer's initialisation instead of their usual one. The CPU experiments found the starting point to matter a great deal; this reruns a preset with that factor changed. |
| `--compile` | Use `torch.compile`. Longer start-up, usually faster steps. Not available on every platform. |
| `--amp off` | Disable mixed precision. By default the transformer and the CNN use bfloat16 autocast and the LSTM runs in float32. If mixed precision fails on the first step the run falls back to float32 and says so. |
| `--data tinystories` | Use the first 300 MB of TinyStories instead of enwik8. `--data path/to/file` uses any file as raw bytes. |
| `--only-arch`, `--only-size` | Run part of a preset. |
| `--dry-run` | List the runs that would be done. |

## Limits

* Two seeds per cell is enough to see large effects and to estimate seed noise, not to rank
  recipes that are close.
* The budgets are small by the standards of the enwik8 literature. Scores will be well above
  published results for models of these sizes; the comparisons between cells are the point,
  not the absolute numbers.
* The 400M budget has been run at size `s` only (`long-m` is the same at size `m`), so the
  point where the recipe spread falls below the architecture spread rests on one model size.
* The recipe search is small: 16 candidates. In the runs so far it picked the same recipe for
  all three architectures and lost to the hand-written list, so it is a weak test of "equal
  tuning effort".
* GPU arithmetic is not bit-reproducible across runs the way the CPU experiments are. Seeds
  fix the initial weights and the sampling, not the last bits of every sum.
* Importance sampling and the curriculum are not available for language modelling here (they
  keep a per-example table, which does not fit a stream of windows). The Hessian diagnostics
  are also CPU-task only.
