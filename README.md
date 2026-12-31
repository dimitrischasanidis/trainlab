# trainlab

**Hold the architecture fixed. Make the training procedure the variable.**

## Summary

### The hypothesis

Network architectures are not what limits neural networks; the way we train them is. That is
two claims:

* **(a)** the network can already represent the solution, so the error comes from training;
* **(b)** how you train matters more than which architecture you pick.

### What we tried

1. **One frozen network, many training recipes.** A 107k-parameter transformer on modular
   addition, from the same initial weights, with 14 training recipes at equal compute and an
   automatic search over recipes. ([Results](#results))
2. **A proof of capacity.** Weights for the same frozen network written by hand, with no data
   and no training, that answer all 2,809 possible inputs correctly.
   ([The certificate](#the-certificate))
3. **Architecture against recipe.** Four same-size architectures (transformer, shallower
   transformer, MLP, GRU) crossed with the 14 recipes, with a control for starting weights.
   ([Architecture against recipe](#architecture-against-recipe))
4. **The same comparison at scale.** 330 language-modelling runs on enwik8 on one GPU:
   transformer, LSTM and causal CNN at 1.7M, 6.5M and 25.7M parameters and up to three compute
   budgets. ([Results at scale](#results-at-scale))
5. **Three controls at scale.** A budget sixteen times the shortest, the same starting weights
   for every architecture, and the same automatic recipe search for every architecture.
   ([Three controls](#three-controls))

### What we concluded

* **(a) holds on the toy task, and is proved there.** The frozen network scores anywhere from
  16% to 100% test accuracy on the clean task, and 15% to 85% with noisy labels (94% with a
  searched recipe), depending only on the recipe. The hand-built weights show that its
  approximation error is exactly zero, so all of that error is caused by training.
* **(b) does not hold in general.** On the toy task the architecture is the largest source of
  variation in test accuracy (about half of it, against 13 to 15% for the recipe), even though
  all four architectures can represent the rule exactly.
* **(b) depends on compute.** On enwik8 the recipe dominates when training is short (72% of
  the variation, against 13% for the architecture) and the architecture dominates when it is
  long (73% against 23%, at the one model size run that long).
* **The architecture gap is robust.** Once open it stays at about 0.25 bits per byte. Neither
  the same starting weights nor the same recipe search closes it.
* **Training choices still matter.** A bad recipe can cost more than a model size class, and
  the best recipe differs from one architecture to the next.

In one line: capacity was not the bottleneck where it could be checked, but "training matters
more than architecture" is true only when compute is scarce.

### What this cannot settle

Whether the gap that remains at scale is capacity or a training method not yet tried: no exact
solution for enwik8 can be written down, so nothing certifies it. The evidence at scale is one
dataset, small models, and one model size at the longest budget; the equal-search control was
weak, because the search picked the same recipe for every architecture. More under
[What this does and does not show](#what-this-does-and-does-not-show).

![Benchmark](results/benchmark.png)

## What is in the repository

`trainlab` is a small research system built to work on the hypothesis directly. It contains

* one **frozen network** (a small decoder-only transformer) that no experiment may change;
* a **training procedure decomposed into independent parts**: objective, data order, update
  rule, schedule, weight averaging, online learning-rate adaptation;
* a **compute budget** that makes procedures with different per-step costs comparable;
* a **search** over training procedures (successive halving);
* **diagnostics** that measure the quantities the theory talks about;
* a **certificate**: a hand-constructed exact solution inside the frozen network, which proves
  what the architecture can represent independently of any training run;
* **control architectures** and a **GPU suite** for the architecture-against-recipe comparison
  on a toy task and on enwik8;
* a **theory document** with every formula the code uses and a full proof of every claim:
  [`docs/THEORY.md`](docs/THEORY.md) (typeset: [`docs/THEORY.pdf`](docs/THEORY.pdf));
* **tests** that check each theorem numerically and each component mechanically.

## How it is organised

A training procedure is a `Recipe`: a declarative object with no architecture in it.

| Part of the procedure | Options | Code | Theory |
|---|---|---|---|
| Update rule | SGD + momentum, AdamW with decoupled weight decay | `trainlab/optim.py` | section 1 |
| Schedule | constant, cosine, linear, inverse-sqrt, each with warm-up | `trainlab/schedules.py` | section 2 |
| Data order | uniform, importance sampling, self-paced curriculum | `trainlab/samplers.py` | section 3 |
| Objective | cross-entropy, label smoothing, sharpness-aware minimisation (SAM), self-distillation | `trainlab/objectives.py` | section 4 |
| Returned iterate | last, exponential moving average, tail average | `trainlab/averaging.py` | section 5 |
| Online adaptation | hypergradient learning rate | `trainlab/optim.py` | section 6 |
| Search over recipes | successive halving on validation accuracy | `trainlab/search.py` | section 6 |
| Diagnostics | top Hessian eigenvalue, Hessian trace, gradient noise scale, SAM sharpness, distance from initialisation | `trainlab/diagnostics.py` | sections 1, 4, 7 |
| Certificate | hand-constructed Fourier solution, exhaustive check over the whole input domain | `trainlab/planted.py` | section 8 |
| Control experiment | other architectures of matched size; decomposition of an architecture x recipe grid | `trainlab/architectures.py`, `trainlab/analysis.py` | section 9 |

Three rules keep comparisons honest:

1. **The architecture is a constant.** `trainlab/model.py` is the reference network. For a
   given seed every recipe starts from the same initial weights and sees the same data split.
   (The one exception is the control experiment, which varies the architecture on purpose.)
2. **Equal compute, not equal steps.** Budgets are counted in *example-gradients* (one
   forward and backward pass on one example). SAM pays for its second gradient, distillation
   for its teacher pass, a curriculum for its scoring passes. Schedules and averaging windows
   are indexed by the fraction of budget spent, so a costlier recipe gets fewer steps over the
   same schedule.
3. **Selection never sees the test set.** Search uses a validation split whose labels carry
   the same noise as the training labels. Test labels are always clean.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                        # 74 tests, about 1 min on a laptop CPU

python scripts/run_benchmark.py --task clean  # about 40 min on one CPU core
python scripts/run_benchmark.py --task noisy
python scripts/run_search.py
python scripts/run_certificate.py --part certificate   # seconds: build and check the witness
python scripts/run_certificate.py --part stability
python scripts/run_certificate.py --part basin         # about 30 min
python scripts/run_grid.py --task clean                # architecture x recipe grid, about 1 h per task
python scripts/run_grid.py --witnesses
python scripts/make_report.py                 # writes results/RESULTS.md and the chart
python scripts/build_theory_pdf.py            # needs pandoc and pdflatex
```

```python
from trainlab import Recipe, Trainer, modular_arithmetic

task = modular_arithmetic(p=53, train_frac=0.4)          # predict (a + b) mod 53
plain = Recipe("plain", optimizer="adamw", lr=1e-3)      # no architecture in here
decay = plain.but("decay", weight_decay=1.0)             # one change

for recipe in (plain, decay):
    trainer = Trainer(recipe, task, total_budget=256 * 3000, seed=0)
    final = trainer.run()
    print(recipe.name, final["test_acc"], trainer.diagnose()["lambda_max"])
```

Searching over procedures instead of hand-picking one:

```python
from trainlab import sample_recipes, successive_halving

budget = 256 * 3000
result = successive_halving(
    sample_recipes(16, seed=0),
    lambda recipe: Trainer(recipe, task, budget, seed=0),
    max_budget=budget,
)
print(result.best, result.total_spent / budget)           # about 3 full runs, not 16
```

## The mathematics

[`docs/THEORY.md`](docs/THEORY.md) is self-contained: 47 numbered results, each with a proof.
Results that the code implements name the function, and 39 of them name a test in
`tests/test_theory.py` that checks the statement numerically.

| Section | Main results |
|---|---|
| 0. The claim | Error decomposition; a measured gap between two recipes on a frozen architecture is a lower bound on the training gap |
| 1. Update rules | Descent lemma; stability threshold `eta < 2 / lambda_max`; convergence of SGD with biased gradients; noise-optimal step size and the noise scale; Adam bias correction; coupled versus decoupled weight decay |
| 2. Schedules | Decaying steps remove the constant-step noise floor |
| 3. Data order | Importance sampling is unbiased for any full-support distribution; the variance-optimal distribution is proportional to per-example gradient norm; the gain equals the variance of those norms; defensive mixing; the bias of a curriculum and why a curriculum that ends still converges |
| 4. Objectives | Cross-entropy and distillation gradients; label smoothing as distillation from a uniform teacher; SAM as a gradient-norm penalty up to curvature, and as a top-eigenvalue penalty at critical points; convergence of SAM |
| 5. Averaging | Noise floor of the last iterate; tail averaging reaches variance `sigma^2 / (h^2 k)` independent of the step size; exact variance of an exponential moving average |
| 6. Learning the procedure | The hypergradient of the step size; on a quadratic it finds the line-search step; cost and survival guarantee of successive halving |
| 7. Generalisation | Change of measure; Hoeffding's lemma; a PAC-Bayes bound; its specialisation to flatness and distance from initialisation; Hutchinson's estimator |
| 8. Certificate | Witness bound; splitting the training gap; Fourier readout; multiplying with GELU; a constructed network that computes modular addition exactly; the computer-checked certificate |
| 9. Architecture against recipe | Orthogonal decomposition of a balanced grid; what noise alone contributes and how to remove it; an architecture effect is representation plus trainability |
| 10. Limits | What the results above do not establish |

## Results

Full tables, the search log and diagnostics: [`results/RESULTS.md`](results/RESULTS.md).
Raw per-run histories: `results/*.json`.

Setup: predict `(a + b) mod 53` from 40% (clean task) or 50% (noisy task) of the table.
Every run gets 768,000 example-gradients; three seeds per recipe; 14 hand-written recipes
fixed before the reported runs, all of them reported.

| Recipe (one change from its anchor) | Clean labels | 10% wrong labels |
|---|---:|---:|
| AdamW, plain | 18.9% | 18.0% |
| SGD + momentum | 53.6% | 36.8% |
| plain + SAM | 28.8% | 28.4% |
| **plain + weight decay (the `wd` anchor)** | **100.0%** | 75.2% |
| wd, decay x3 | 100.0% | **84.7%** |
| wd + cosine schedule | 45.0% | 40.9% |
| wd + label smoothing | 99.5% | 68.7% |
| wd + SAM | 62.8% | 47.5% |
| wd + EMA of weights | 98.5% | 75.6% |
| wd + tail averaging | 94.4% | 73.9% |
| wd + importance sampling | 92.8% | 77.2% |
| wd + curriculum | 21.5% | 23.0% |
| wd + self-distillation | 33.5% | 36.0% |
| wd + hypergradient learning rate | 15.5% | 15.2% |
| *found by search (noisy task only)* | | ***93.9%*** |

Mean test accuracy over three seeds. Seed-to-seed ranges are wide on the noisy task (for
example 60 to 91 for the `wd` anchor); see the full table before comparing neighbouring rows.

What the numbers say:

* **The spread is the result.** 84.5 points on the clean task and 69.5 on the noisy one,
  with nothing but the training procedure changing. Every plain-anchor run fits its training
  set perfectly, so these are differences in *which* solution training selects, not in
  whether it optimises.
* **One component dominates here.** Decoupled weight decay moves this network from
  memorising (19%) to the exact rule (100%). On the noisy task it lifts test accuracy from
  18% to 75%, and to 85% with three times the decay, even though in most seeds the network
  still ends up reproducing the wrong training labels.
* **Most add-ons did not help at equal compute.** A cosine schedule, SAM, a curriculum,
  self-distillation and the hypergradient rule all lowered accuracy at this budget. Some of
  the reasons are visible in the accounting: SAM gets half the steps and distillation three
  quarters. A likely reason for the cosine schedule is that it spends the later part of the
  budget at small steps, while generalisation on this task arrives late. More budget could
  change these rows; the claim is only about this budget.
* **Searching the procedure found a better one than any hand-written recipe.** Successive halving over 16 random
  recipes used 3.00 full-run budgets (as Proposition 6.3 predicts) and returned a recipe
  (higher step size, batch 64, mild decay, warm-up, EMA) that scores 93.9% on the noisy task
  when re-run on three seeds (92.0 to 95.3), against 84.7% for the best hand-written recipe.
  The search space includes step size and batch size, which the hand-written list held fixed.
* **Flatness did not predict generalisation.** The solutions that generalise are the sharper
  ones: the rank correlation between the top Hessian eigenvalue and test accuracy is +0.37
  (clean) and +0.26 (noisy) across 42 runs each. Memorising runs push the training loss
  towards zero, where curvature vanishes. Section 10 of the theory document explains why this does not
  contradict the PAC-Bayes bound and why raw sharpness should not be used as a score.

Runs are deterministic: with the same PyTorch build and `--threads 1`, re-running a recipe
reproduces the stored numbers exactly (checked for one entry with torch 2.16 on CPU).

## The certificate

The benchmark shows that recipes differ. It cannot show how much of the remaining error is the
architecture's fault. The certificate does, for this task.

**1. The solution exists.** `fourier_solution` writes down weights for the benchmark network:
tokens are embedded as sines and cosines, two attention heads move the operands to the last
position, the MLP multiplies them using the even part of GELU as a squaring device, and the
output layer reads off `(a + b) mod 53`. Theory section 8 proves why this works; the script then
checks the concrete network on all 2,809 inputs: **0 errors**. It uses 2,316 of the network's
107,392 parameters.

**2. So the gaps are exact.** With zero approximation error, a recipe's test error *is* its
training gap. Plain AdamW loses 81.1 points on the clean task, all of it to training, and all of
it certified to be the recipe's fault, because another recipe reaches 100% from the same data
and compute. On the noisy task plain AdamW loses 82.0 points: at least 75.9 are the recipe's
fault, and 6.1 are not yet attributed (no procedure here does better than 93.9%).

**3. Adam leaves an exact solution it is placed on.** Started at the witness, where the
training loss is zero to machine precision, AdamW raises the batch loss to 7.9 within three
steps and misclassifies up to 1,622 of the 2,809 inputs before relearning the rule. SGD does not
move. The cause is the update rule's geometry: Adam rescales each gradient coordinate by its
own size, so a gradient of about 1e-8 still produces steps of noticeable size (Proposition 1.7).

**4. Where training starts decides where it ends.** Plain AdamW ends at 19% from a standard
random start. Started from the witness with random noise added, it ends at 99.6% or better, even
when the noise has already pushed the starting accuracy down to 5%. Same recipe, same data,
same compute. (The witness's weights are much larger than the added noise, so its structure is
still present underneath; this is evidence about reachability, not a general basin measurement.)

What this establishes: for this network and this task the approximation term is exactly
zero, so whatever error a recipe makes is training gap. Here the hypothesis is a theorem.

## Architecture against recipe

Everything above varies the recipe on one network. To claim that the recipe matters more than
the architecture, the architecture has to vary too. `scripts/run_grid.py` trains four networks
of about 105,000 parameters each (the reference transformer, a 1-layer transformer, an MLP, a
GRU) with all 14 recipes, on the same data, seeds and budget.

![Grid](results/grid.png)

**1. All four can represent the rule.** Trained on the whole table, each reaches zero errors
on all 2,809 inputs. So every difference in the chart is a difference in what training
*finds*, not in what the network can express (Proposition 9.3).

**2. Even so, the architecture is the largest source of variation.** Splitting the variation
in test accuracy (Proposition 9.1):

| Source | Clean labels | 10% wrong labels |
|---|---:|---:|
| Architecture | 49% | 56% |
| Recipe | 15% | 13% |
| Architecture x recipe | 29% | 27% |
| Seed noise | 6% | 4% |

The GRU drives this: it never exceeds 2% test accuracy under any of the 14 recipes, nor under
the recipe found by the automatic search.

**3. Part of that is the starting point, which is a training choice.** The transformers start
from small random weights; the MLP and GRU were started from PyTorch's defaults. Started from
the transformer's initialisation instead, the GRU's best result on the clean task goes from 2%
to 54%. With all four networks started the same way, the architecture's share is 39% (clean)
and 60% (noisy), against 33% and 21% for the recipe. The architecture is still the larger one.

**4. Where a network generalises at all, the recipe decides how well, and the right recipe
depends on the network.** Within each of the two transformers and the MLP, recipes move test
accuracy by 57 to 100 points. Tuned by the same automatic search, those three land together:
99.8 to 100% on the clean task and 89 to 94% on the noisy one. The hypergradient recipe is the
worst of the 14 for both transformers and the best for the MLP.

**What this means for the hypothesis.** Two different claims were bundled together:

* *The architecture's capacity is not the bottleneck.* Supported, and on this task proved: all
  four networks can represent the rule, and all error is training gap.
* *The recipe matters more than the architecture.* Not supported here. Which solutions training
  finds depends on the architecture at least as much as on the recipe, and the two interact.

The version of the hypothesis that survives is: the bottleneck is what training finds, and
that is a joint property of architecture, starting point and recipe.

## Running at scale on a GPU

The experiments above fit on a CPU because the task is tiny. Whether the picture holds on a
real task is the open step, and it needs a GPU. `trainlab/lm` and `scripts/gpu` run the same
comparisons on byte-level language modelling (enwik8) with transformers, LSTMs and causal
CNNs from 1.7M to 25.7M parameters, at two compute budgets. They were sized for a 24 GB card.
The outcome is in the next section.

```bash
bash scripts/gpu/setup.sh                             # Linux: virtual environment + all requirements + checks
source .venv/bin/activate
python scripts/gpu/check_gpu.py                       # is the card usable; every code path, under a minute
python scripts/gpu/estimate.py --preset core scale    # measured speed and memory -> hours per preset
python scripts/gpu/run_lm.py --preset smoke           # minutes
python scripts/gpu/run_lm.py --preset core            # 12 recipes x 3 architectures x 2 seeds
python scripts/gpu/run_lm.py --preset scale           # 3 sizes x 2 budgets
python scripts/gpu/make_lm_report.py                  # results_gpu/LM_RESULTS.md and charts
```

Runs are appended to `results_gpu/runs.jsonl` as they finish; stopping and restarting the same
command continues where it left off. Full instructions, the presets and the options are in
[`docs/GPU.md`](docs/GPU.md).

The suite has been run in full on an RTX PRO 4000 Blackwell SFF: 270 runs in 22.3 hours for
the two main presets, then three follow-up controls (60 runs and three recipe searches, 9.1
hours), with no failed or diverged run. On another card, `check_gpu.py` exercises every code
path first.

```bash
bash scripts/gpu/run_followup.sh    # search, init, long, then the report
```

| Step | Question |
|---|---|
| `search` | Does the architecture gap survive when every architecture gets the same automatic recipe search? |
| `init` | How much of the gap is the starting weights? LSTM and CNN re-trained from the transformer's initialisation. |
| `long` | Does the trend continue at a third budget, 400M token-gradients (size `s`)? |

## Results at scale

Byte-level language modelling on enwik8, scored in test bits per byte (lower is better).
Three architecture families, size-matched at 1.7M, 6.5M and 25.7M parameters; two seeds; two
budgets (25M and 100M token-gradients), and a third (400M) for the smallest models. Full tables: [`results_gpu/LM_RESULTS.md`](results_gpu/LM_RESULTS.md);
raw runs with learning curves: `results_gpu/runs.jsonl`.

![Scale](results_gpu/lm_scale.png)

| Model size | Budget | Recipe spread (median of the architectures) | Architecture spread (each with its best recipe) | Best: transformer / LSTM / CNN |
|---|---:|---:|---:|---|
| 1.7M | 25M | 0.55 | 0.16 | 1.99 / **1.91** / 2.07 |
| 1.7M | 100M | 0.33 | 0.25 | **1.63** / 1.76 / 1.88 |
| 1.7M | 400M | 0.16 | 0.25 | **1.53** / 1.68 / 1.78 |
| 6.5M | 25M | 0.57 | 0.18 | 1.97 / **1.79** / 1.96 |
| 6.5M | 100M | 0.35 | 0.25 | **1.51** / 1.64 / 1.77 |
| 25.7M | 25M | 0.56 | 0.18 | 1.73 / 1.73 / 1.91 |
| 25.7M | 100M | 0.38 | 0.25 | **1.46** / 1.57 / 1.71 |

Spreads are worst minus best mean test score over the six recipes run in every cell (base, step
size x3 and /3, constant step, no weight decay, SGD).

* **Recipes converge with compute; architectures diverge.** Four times the budget lowers the
  recipe spread from about 0.56 to 0.35 and raises the architecture spread from about 0.17 to
  0.25. Both numbers are nearly the same at all three model sizes. In shares of variation
  (Proposition 9.1), at 1.7M and 6.5M parameters the recipe goes from 72% to 53-58% and the
  architecture from 12-13% to 35-37%.
* **What is left of the recipe spread is mostly bad choices.** SGD and a step size three times
  too small account for most of it. With all twelve recipes at 6.5M parameters and the long
  budget, architecture and recipe each explain about 41-42% of the variation.
* **No add-on beat the base recipe for the transformer.** EMA of weights and removing weight
  decay change nothing (1.56 to 1.57); label smoothing, SAM and self-distillation are worse
  (1.63 to 1.70). The only change that helps is a larger step size (1.51).
* **The best recipe is architecture-specific, again.** The hypergradient step size is among
  the worst recipes for the transformer (1.80) and the best for the LSTM (1.63) and the causal
  CNN (1.76), repeating the CPU result. A step size three times larger is the best common
  recipe at the two smaller sizes and wrecks the 25.7M transformer (3.63 at the short budget,
  2.57 and 1.93 on two seeds at the long one).
* **The winner depends on the budget.** At the short budget the LSTM is ahead of or level with
  the transformer at every size; at the long one the transformer wins everywhere. Extra compute
  is worth 0.52 to 0.59 bits per byte to the transformer and 0.21 to 0.25 to the other two.
* **Architecture outweighs a sixteen-fold change in size here.** At the long budget the 25.7M
  LSTM (1.57) is only slightly ahead of the 1.7M transformer (1.63), and the 25.7M causal CNN
  (1.71) is behind it.
* **A bad recipe still costs a size class.** SGD on the 6.5M transformer (1.87) is worse than
  the base recipe on the 1.7M transformer (1.71).
* **Weight decay, decisive on the toy task, is irrelevant here**: each example is seen about
  once, so there is nothing to overfit.

Seed noise is negligible (a median difference of 0.002 to 0.007 between seeds), with one
exception: the 25.7M transformer with the larger step size, whose two seeds differ by 0.63 and
dominate that cell's variance decomposition. Spreads, not shares, are the reliable numbers for
the largest models.

### Three controls

![Budget](results_gpu/lm_budget.png)

**A third budget.** At 1.7M parameters, 400M token-gradients (about 4.4 passes over the data):

| Budget | Recipe spread: transformer / LSTM / CNN | median | Architecture spread | Share of variation: architecture | recipe |
|---:|---|---:|---:|---:|---:|
| 25M | 0.91 / 0.55 / 0.34 | 0.55 | 0.16 | 13% | 72% |
| 100M | 0.33 / 0.36 / 0.20 | 0.33 | 0.25 | 35% | 58% |
| 400M | 0.16 / 0.21 / 0.10 | 0.16 | 0.25 | 73% | 23% |

The recipe spread keeps falling, and its median drops below the architecture spread between
100M and 400M; at 400M it is below for all three architectures (the causal CNN's already was
at 100M). The architecture spread does not keep rising: it is 0.254 at
100M and 0.250 at 400M. The second fourfold increase in compute is worth about the same to
all three (0.17 transformer, 0.14 LSTM, 0.14 CNN), where the first was worth 0.59 to the
transformer and 0.25 to the others. A step size three times larger is still the best of the
six recipes for all three. One cell is noisy: the transformer with SGD, 1.65 and 1.72 on its
two seeds.

**The same starting weights.** LSTM and causal CNN at 6.5M parameters and 100M, re-trained from
the transformer's initialisation:

| | Usual start | Transformer's start |
|---|---:|---:|
| LSTM, best recipe | 1.636 | 1.636 |
| Causal CNN, best recipe | 1.769 | 1.768 |
| Architecture spread, each with its best recipe | 0.255 | 0.254 |
| LSTM, mean over the six recipes | 1.767 | 1.898 |
| Causal CNN, mean over the six recipes | 1.845 | 1.841 |

With a good recipe the starting point makes no difference, so it explains none of the
architecture gap here; on the CPU task it explained a large part. It does make the LSTM less
forgiving: SGD goes from 2.01 to 2.59 and the small step size from 1.85 to 1.99, which moves
variation from "architecture" (37% to 22%) into "interaction" (9% to 30%).

**The same search for every architecture.** Successive halving over the same 16 sampled recipes,
costing 3.0 full runs per architecture, at 6.5M parameters and 100M; the winner re-trained on
two fresh seeds:

| | Found by search | Best of the 12 hand-written recipes |
|---|---:|---:|
| Transformer | 1.599 | 1.514 |
| LSTM | 1.711 | 1.632 |
| Causal CNN | 1.824 | 1.764 |
| Spread across architectures | 0.225 | 0.250 |

The order and the size of the gap are unchanged. This control is weaker than it looks: the
search chose the *same* recipe for all three (step size 2e-3, constant schedule, no weight
decay, batch 32, SAM, EMA of weights), and that recipe is worse than the best hand-written one
everywhere, by 0.06 to 0.09. Sixteen random candidates did not tune anything per architecture,
so what it shows is that one more recipe ranks the architectures the same way. Unlike on the
CPU task, the search did not pay for itself here.

**Reading for the hypothesis.** On this task the claim "the recipe matters more than the
architecture" holds when compute is short and fails when it is not: at the longest budget the
architecture explains about three times as much of the variation as the recipe. Neither the
starting weights nor an equal search budget closes the gap between architectures. What is
supported is narrower: a poor recipe can cost more than a model size class; that cost shrinks
with compute; and the architecture gap, having opened, stays at about 0.25 bits per byte.
Nothing here certifies approximation error, since no exact solution for enwik8 can be written
down, so these runs cannot say whether the remaining gap is capacity or a training method not
yet tried.

## What this does and does not show

* It shows that on these tasks a single frozen network lands anywhere between near-chance and
  near-perfect test accuracy depending only on how it is trained, at equal compute. That is a
  certified lower bound on the *training gap* for this network and task (Corollary 0.2).
* For modular addition the approximation error is now proved to be zero (the certificate), so
  on this task the whole error is training gap.
* The control experiment does not support the claim that the recipe matters more than the
  architecture. Four architectures and fourteen recipes are small samples of either, the GRU
  alone drives much of the architecture effect, and its recipes were not tuned for it beyond
  one 16-candidate search, so the shares are indicative, not definitive.
* At scale the evidence is three architectures and one dataset, with budgets far below what
  the enwik8 literature uses. The crossover (recipe spread falling below architecture spread)
  rests on one model size, since the longest budget was run only at 1.7M parameters; at the
  two larger sizes there are two points on the compute axis. The equal-search control used 16
  candidates and found the same recipe for every architecture, so "equal tuning effort" has
  been tested only weakly. The starting-weights control covers one size and one budget.
* It does not show the hypothesis in general. The task is small, synthetic and exactly
  representable, and the network has about 10^5 parameters. For tasks with no known exact
  solution a witness can only give a lower bound. A larger study would have to vary scale and
  task family, and compare the recipe spread with the spread across architectures at a fixed
  recipe.
* The witness proves the solution exists, not that it is the one training finds. Its weights
  are about nineteen times larger than a random initialisation's and far from every trained
  solution.
* Several widely used techniques made things *worse* here at this budget. They are reported
  rather than dropped, because the point of the system is to measure, not to advertise.
* Three seeds per recipe is enough to see large effects and not enough to rank close ones.

## Repository layout

```
trainlab/
  model.py         the frozen architecture
  tasks.py         modular arithmetic with optional label noise
  budget.py        compute accounting in example-gradients
  recipe.py        Recipe: a declarative training procedure; the search space
  optim.py         SGD, AdamW, hypergradient learning rate
  schedules.py     learning-rate schedules indexed by budget
  samplers.py      uniform, importance, curriculum
  objectives.py    cross-entropy, label smoothing, distillation, sampler score
  averaging.py     EMA and tail averaging
  diagnostics.py   Hessian eigenvalue and trace, noise scale, SAM sharpness
  planted.py       the hand-constructed exact solution and the exhaustive check
  architectures.py control architectures (MLP, GRU, 1-layer transformer) for the grid
  analysis.py      decomposition of an architecture x recipe grid
  lm/              GPU-scale language modelling: byte corpora, three model families in
                   four sizes, device-aware trainer, experiment presets
  trainer.py       the resumable training loop
  search.py        successive halving
scripts/           benchmark, search, certificate, grid, report and PDF builders
scripts/gpu/       setup.sh, check_gpu, estimate, run_lm (resumable), search_lm, make_lm_report,
                   run_followup.sh (the three follow-up controls)
tests/             test_theory.py (one test per theorem), test_components.py
docs/              THEORY.md, THEORY.pdf and GPU.md
results/           measured results, chart, raw JSON
```
