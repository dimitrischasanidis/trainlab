"""Tests of the GPU language-modelling suite, run on the CPU with tiny settings.

These check the logic (causality, accounting, determinism, resumability, the
report). They cannot exercise the CUDA-only paths: bfloat16 autocast, the
cuDNN LSTM, device-side generators and memory statistics. ``scripts/gpu/check_gpu.py``
is the test for those, to be run on the card itself.
"""
import json
import math
import pathlib
import subprocess
import sys

import pytest
import torch

from trainlab import halving_budget, successive_halving
from trainlab.diagnostics import flatten
from trainlab.lm import LM_ARCHITECTURES, LM_RECIPES, LM_SIZES, PRESETS, LMTrainer, build_lm, expand_preset, synthetic_corpus
from trainlab.lm.plans import BASE, UNIVERSAL, sample_lm_recipes
from trainlab.optim import HypergradientLR

ROOT = pathlib.Path(__file__).resolve().parents[1]
TINY = BASE.but("tiny", batch_size=8)


@pytest.fixture(scope="module")
def corpus():
    return synthetic_corpus(120_000)


def _n(model):
    return sum(p.numel() for p in model.parameters())


def test_models_are_causal():
    for arch in LM_ARCHITECTURES:
        model = build_lm(arch, "xs", 96, seed=0)
        x = torch.randint(0, 256, (3, 96))
        x2 = x.clone()
        x2[:, 50:] = torch.randint(0, 256, (3, 46))
        with torch.no_grad():
            a, b = model(x), model(x2)
        assert a.shape == (3, 96, 256)
        assert torch.equal(a[:, :50], b[:, :50]), f"{arch} looks at future tokens"
        assert not torch.equal(a[:, 50:], b[:, 50:])


def test_families_are_size_matched():
    for size in ("s", "m", "l"):
        counts = [_n(build_lm(arch, size, 256)) for arch in LM_ARCHITECTURES]
        assert max(counts) / min(counts) < 1.10, (size, counts)
    assert 1.2e6 < _n(build_lm("transformer", "s", 256)) < 2.0e6
    assert 5e6 < _n(build_lm("transformer", "m", 256)) < 8e6
    assert 20e6 < _n(build_lm("transformer", "l", 256)) < 30e6
    # the causal CNN must see the whole context it is given
    assert build_lm("tcn", "s", 256).receptive_field >= 256


def test_models_are_a_function_of_the_seed():
    for arch in LM_ARCHITECTURES:
        a, b, c = (flatten(list(build_lm(arch, "xs", 32, seed=s).parameters())) for s in (0, 0, 1))
        assert torch.equal(a, b) and not torch.equal(a, c)
    family, small = build_lm("lstm", "xs", 32, init="family"), build_lm("lstm", "xs", 32, init="small")
    assert small.tok.weight.std().item() < 0.05 < family.tok.weight.std().item()
    with pytest.raises(ValueError):
        build_lm("resnet", "xs", 32)
    with pytest.raises(ValueError):
        build_lm("lstm", "xxl", 32)


def test_corpus_splits_and_sampling(corpus):
    n = corpus.train.numel() + corpus.val.numel() + corpus.test.numel()
    assert n == 120_000 and corpus.train.numel() == 108_000 and corpus.val.numel() == 6_000
    g = torch.Generator().manual_seed(0)
    x, y = corpus.sample(16, 40, g)
    assert x.shape == y.shape == (16, 40) and x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])  # targets are the inputs shifted by one byte
    again = corpus.sample(16, 40, torch.Generator().manual_seed(0))
    assert torch.equal(x, again[0])

    batches = list(corpus.eval_batches("val", 40, max_tokens=2000, batch=16))
    assert sum(b[0].numel() for b in batches) <= 2000
    first = torch.cat([b[0] for b in batches])
    second = torch.cat([b[0] for b in corpus.eval_batches("val", 40, max_tokens=2000, batch=16)])
    assert torch.equal(first, second)  # deterministic
    assert first.shape == (2000 // 40, 40)
    full = list(corpus.eval_batches("test", 40, max_tokens=10**9))  # asking for more than exists returns what fits
    assert sum(b[0].shape[0] for b in full) == (corpus.test.numel() - 1) // 40
    with pytest.raises(ValueError):
        type(corpus)(torch.zeros(100, dtype=torch.uint8), "too small")


def test_token_budget_accounting(corpus):
    ctx, B = 24, TINY.batch_size
    for recipe, cost in ((TINY, 1.0), (TINY.but(sam_rho=0.05), 2.0), (TINY.but(distill_alpha=0.5), 1.0 + 1.0 / 3.0)):
        tr = LMTrainer(recipe, corpus, arch="transformer", size="xs", ctx=ctx, total_budget=1e9, eval_tokens=2000)
        tr.step()
        assert math.isclose(tr.budget.spent, B * ctx * cost)
    with pytest.raises(ValueError):
        LMTrainer(TINY.but(sampler="importance"), corpus, size="xs", ctx=ctx)
    assert not LMTrainer(TINY, corpus, size="xs", ctx=ctx).amp  # mixed precision is CUDA-only


@pytest.mark.parametrize("arch", list(LM_ARCHITECTURES))
def test_every_family_learns(corpus, arch):
    tr = LMTrainer(TINY.but(lr=3e-3), corpus, arch=arch, size="xs", ctx=32, total_budget=8 * 32 * 120, eval_tokens=4000)
    before = tr.evaluate()["bpb"]
    last = tr.run(n_evals=3)
    s = tr.summary(test_tokens=4000)
    assert 7.5 < before < 9.0  # an untrained model is close to a uniform guess (8 bits per byte)
    assert s["val_bpb"] < before - 1.0 and s["test_bpb"] < before - 1.0
    assert not s["diverged"] and s["steps"] == 120 and len(tr.history) == 3
    assert last["val_bpb"] == tr.history[-1]["val_bpb"] and s["parameters"] == _n(tr.model)


def test_micro_batches_give_the_same_gradient(corpus):
    full = LMTrainer(TINY, corpus, arch="transformer", size="xs", ctx=24, total_budget=1e9)
    split = LMTrainer(TINY, corpus, arch="transformer", size="xs", ctx=24, total_budget=1e9, micro_batch=3)
    x, y = corpus.sample(8, 24, torch.Generator().manual_seed(1))
    l1, g1 = full._loss_and_grads(x, y, 0.0, None)
    l2, g2 = split._loss_and_grads(x, y, 0.0, None)
    assert math.isclose(l1.item(), l2.item(), rel_tol=1e-5)
    assert torch.allclose(flatten(g1), flatten(g2), atol=1e-6, rtol=1e-4)


def test_runs_are_deterministic_and_resumable(corpus):
    recipe = TINY.but(averaging="ema", hypergrad=0.02)
    budget = 8 * 24 * 40

    def weights(tr):
        return flatten([p.detach() for p in tr.model.parameters()])

    one = LMTrainer(recipe, corpus, arch="lstm", size="xs", ctx=24, total_budget=budget, seed=3, eval_tokens=2000)
    one.run(n_evals=4)
    staged = LMTrainer(recipe, corpus, arch="lstm", size="xs", ctx=24, total_budget=budget, seed=3, eval_tokens=2000)
    staged.run(until=budget / 4, n_evals=4)
    staged.run(until=budget / 2, n_evals=4)
    staged.run(n_evals=4)
    assert torch.equal(weights(one), weights(staged))
    other = LMTrainer(recipe, corpus, arch="lstm", size="xs", ctx=24, total_budget=budget, seed=4, eval_tokens=2000)
    other.run(n_evals=4)
    assert not torch.equal(weights(one), weights(other))
    assert not torch.equal(weights(one), flatten([p.detach() for p in one.final_model().parameters()]))  # EMA is returned


def test_a_diverged_run_is_scored_as_a_uniform_guess(corpus):
    wild = TINY.but(optimizer="sgd", lr=1e9, grad_clip=0.0, schedule="constant", warmup=0.0, weight_decay=0.0)
    tr = LMTrainer(wild, corpus, arch="transformer", size="xs", ctx=24, total_budget=8 * 24 * 120, eval_tokens=2000)
    tr.run(n_evals=2)
    s = tr.summary(test_tokens=2000)
    assert s["diverged"] and s["val_bpb"] == 8.0 and s["test_bpb"] == 8.0
    assert s["steps"] < 120  # it stops early instead of burning the budget


def test_hypergradient_from_precomputed_statistics():
    g = [torch.tensor([1.0, -2.0, 0.5]), torch.tensor([[0.3], [0.1]])]
    u = [torch.tensor([0.5, -1.0, 2.0]), torch.tensor([[1.0], [-4.0]])]
    for mode in ("additive", "multiplicative"):
        a, b = HypergradientLR(0.01, 0.1, mode), HypergradientLR(0.01, 0.1, mode)
        dot = sum(float((x * y).sum()) for x, y in zip(g, u))
        gn = math.sqrt(sum(float((x * x).sum()) for x in g))
        un = math.sqrt(sum(float((x * x).sum()) for x in u))
        assert a.update(g, u) == b.update_from_stats(dot, gn, un)
    assert HypergradientLR(0.01, 0.0).update_from_stats(1.0, 1.0, 1.0) == 0.01


def test_search_drives_the_language_model_trainer(corpus):
    recipes = [TINY.but("ok", lr=3e-3), TINY.but("slow", lr=1e-6), TINY.but("also-ok", lr=2e-3), TINY.but("frozen", lr=1e-7)]
    R = 8 * 24 * 60
    res = successive_halving(
        recipes, lambda r: LMTrainer(r, corpus, arch="transformer", size="xs", ctx=24, total_budget=R, eval_tokens=2000),
        R, reduction=2, metric="val_bpb", higher_is_better=False,
    )  # fmt: skip
    assert res.best.name in ("ok", "also-ok")
    assert halving_budget(4, R, 2) <= res.total_spent <= halving_budget(4, R, 2) * 1.2


def test_plans():
    assert set(UNIVERSAL) <= set(LM_RECIPES) and LM_RECIPES["base"][0] == BASE
    for name in PRESETS:
        specs = expand_preset(name)
        assert len({s.key for s in specs}) == len(specs)
        assert all(s.arch in LM_ARCHITECTURES and s.size in LM_SIZES and s.recipe in LM_RECIPES for s in specs)
    assert len(expand_preset("core")) == 72 and len(expand_preset("scale")) == 216
    long_ = expand_preset("long")
    assert len(long_) == 36 and {s.size for s in long_} == {"s"} and all(s.budget == 4 * expand_preset("core")[0].budget for s in long_)
    init = expand_preset("init")
    assert len(init) == 24 and {s.init for s in init} == {"small"} and {s.arch for s in init} == {"lstm", "tcn"}
    assert not ({s.key for s in init} | {s.key for s in long_}) & (core_keys := {s.key for s in expand_preset("core")} | {s.key for s in expand_preset("scale")})
    core, scale = {s.key for s in expand_preset("core")}, {s.key for s in expand_preset("scale")}
    assert len(core & scale) == 3 * len(UNIVERSAL) * 2  # shared runs are trained once
    half = expand_preset("core", budget_scale=0.5)
    assert all(math.isclose(a.budget, 0.5 * b.budget) for a, b in zip(half, expand_preset("core")))
    sizes = [s.size for s in expand_preset("scale")]
    assert sizes == sorted(sizes, key=["xs", "s", "m", "l"].index)  # cheapest first
    sampled = sample_lm_recipes(12, seed=0)
    assert len({r.name for r in sampled}) == 12 and all(r.sampler == "uniform" for r in sampled)


def _script(*args, cwd=None):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd or ROOT)


def test_runner_resumes_and_report_builds(tmp_path):
    run = ROOT / "scripts" / "gpu" / "run_lm.py"
    common = ["--preset", "ci", "--data", "synthetic", "--out", tmp_path, "--device", "cpu", "--eval-tokens", "3000", "--test-tokens", "6000"]

    dry = _script(run, *common, "--dry-run")
    assert dry.returncode == 0 and "16 to do" in dry.stdout and not (tmp_path / "runs.jsonl").exists()

    part = _script(run, *common, "--only-arch", "lstm")
    assert part.returncode == 0, part.stderr
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 8 and all(json.loads(x)["arch"] == "lstm" for x in lines)

    rest = _script(run, *common)  # picks up where the first call stopped
    assert rest.returncode == 0, rest.stderr
    assert "8 already in" in rest.stdout
    records = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 16 and len({r["key"] for r in records}) == 16
    assert all(0 < r["test_bpb"] <= 8.0 and r["history"] and r["env"]["device"] == "cpu" for r in records)

    again = _script(run, *common)
    assert again.returncode == 0 and "0 to do" in again.stdout

    # the starting-weights control: its preset fixes init="small" itself and adds only the new runs
    init = _script(run, *[("ci-init" if a == "ci" else a) for a in common])
    assert init.returncode == 0, init.stderr
    records = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert len(records) == 20 and sum(r["init"] == "small" for r in records) == 4

    # the same search for two architectures; a second call skips what is done
    search = ROOT / "scripts" / "gpu" / "search_lm.py"
    sargs = ["--arch", "transformer", "lstm", "--size", "xs", "--n", "4", "--budget-scale", "0.0004", "--ctx", "32",
             "--data", "synthetic", "--device", "cpu", "--confirm-seeds", "0", "--out", tmp_path]  # fmt: skip
    first = _script(search, *sargs)
    assert first.returncode == 0, first.stderr
    found = json.loads((tmp_path / "search_lstm_xs.json").read_text())
    assert found["arch"] == "lstm" and found["n_recipes"] == 4 and len(found["confirm"]["test_bpb"]) == 1
    assert 2.0 <= found["total_spent"] / found["max_budget"] <= 2.6  # R (1 + J (1 - 1/r)) = 2R for four recipes
    second = _script(search, *sargs)
    assert second.returncode == 0 and second.stdout.count("skipping") == 2

    report = _script(ROOT / "scripts" / "gpu" / "make_lm_report.py", "--out", tmp_path)
    assert report.returncode == 0, report.stderr
    text = (tmp_path / "LM_RESULTS.md").read_text()
    for needle in ("Source of variation", "Best recipe (by validation)", "Across sizes and budgets", "What more compute buys",
                   "Starting-weights control", "Same start", "Recipes found by search", "spread across architectures after the search"):  # fmt: skip
        assert needle in text, needle
    assert (tmp_path / "lm_grid.png").stat().st_size > 5000 and (tmp_path / "lm_budget.png").stat().st_size > 5000
    # the small-start cell has its own section and must not appear as a row of the cross-cell tables
    across = text[text.index("## Across sizes and budgets"):text.index("## What more compute buys")]
    assert "small init" not in across


def test_gpu_scripts_fail_clearly_without_a_gpu():
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    check = _script(ROOT / "scripts" / "gpu" / "check_gpu.py")
    assert check.returncode == 1 and "no CUDA device" in check.stdout
    est = _script(ROOT / "scripts" / "gpu" / "estimate.py", "--preset", "ci", "--device", "cpu", "--steps", "2", "--seconds", "0")
    assert est.returncode == 0, est.stderr
    assert "tokens/s" in est.stdout and "preset ci" in est.stdout


@pytest.mark.parametrize("arch", ["transformer", "tcn"])
def test_mixed_precision_code_path(corpus, arch):
    """The bfloat16 branch of the loop, driven by the CPU's autocast since no GPU is present here."""

    class CpuAutocast(LMTrainer):
        def _autocast(self):
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

    for recipe in (TINY.but(lr=3e-3), TINY.but(lr=3e-3, sam_rho=0.05, distill_alpha=0.5, hypergrad=0.02, averaging="ema")):
        tr = CpuAutocast(recipe, corpus, arch=arch, size="xs", ctx=32, total_budget=8 * 32 * 60, eval_tokens=3000)
        tr.amp = True
        before = tr.evaluate()["bpb"]
        tr.run(n_evals=2)
        s = tr.summary(test_tokens=3000)
        assert s["amp"] == "bf16" and not s["diverged"] and s["val_bpb"] < before - 0.5
        assert all(p.dtype == torch.float32 for p in tr.model.parameters())  # weights stay in full precision
