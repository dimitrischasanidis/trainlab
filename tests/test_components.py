"""Tests of the framework itself: accounting, determinism, fairness, plumbing."""
import math

import pytest
import torch

from trainlab import (
    FORWARD_COST,
    Budget,
    Recipe,
    Trainer,
    build_model,
    halving_budget,
    modular_arithmetic,
    sample_recipes,
    successive_halving,
)
from trainlab.diagnostics import flatten
from trainlab.samplers import UniformSampler


@pytest.fixture(scope="module")
def task():
    return modular_arithmetic(p=11, train_frac=0.5, val_frac=0.2, label_noise=0.1, seed=0)


def _weights(trainer):
    return flatten([p.detach() for p in trainer.model.parameters()])


def test_task_splits_and_noise(task):
    n = 11 * 11
    assert task.n_train == int(0.5 * n) and task.x_val.shape[0] == int(0.2 * n)
    assert task.n_train + task.x_val.shape[0] + task.x_test.shape[0] == n
    rows = torch.cat([task.x_train, task.x_val, task.x_test])
    assert len({(int(a), int(b)) for a, _, b, _ in rows}) == n  # disjoint and complete
    assert int(task.train_is_noisy.sum()) == round(0.1 * task.n_train)
    changed = task.y_train != task.y_train_clean
    assert torch.equal(changed, task.train_is_noisy)  # every corrupted label really differs
    a, b = task.x_test[:, 0], task.x_test[:, 2]
    assert torch.equal(task.y_test, (a + b) % 11)  # test labels are clean
    assert modular_arithmetic(p=11, seed=3).x_train.equal(modular_arithmetic(p=11, seed=3).x_train)


def test_model_is_a_fixed_function_of_the_seed(task):
    cfg = task.model_config()
    a, b, c = build_model(cfg, seed=0), build_model(cfg, seed=0), build_model(cfg, seed=1)
    fa, fb, fc = (flatten(list(m.parameters())) for m in (a, b, c))
    assert torch.equal(fa, fb) and not torch.equal(fa, fc)
    assert a(task.x_train[:5]).shape == (5, task.vocab_size)


def test_every_recipe_starts_from_the_same_point(task):
    r1 = Recipe("a", optimizer="sgd", lr=0.1)
    r2 = Recipe("b", sam_rho=0.1, sampler="importance", averaging="ema", distill_alpha=0.5)
    t1, t2 = Trainer(r1, task, 1000, seed=4), Trainer(r2, task, 1000, seed=4)
    assert torch.equal(_weights(t1), _weights(t2))
    assert t1.evaluate() == t2.evaluate()


def test_budget_accounting(task):
    B = 16
    plain = Trainer(Recipe("p", batch_size=B), task, 10_000)
    plain.step()
    assert plain.budget.spent == B

    sam = Trainer(Recipe("s", batch_size=B, sam_rho=0.05), task, 10_000)
    sam.step()
    assert sam.budget.spent == 2 * B

    kd = Trainer(Recipe("d", batch_size=B, distill_alpha=0.5), task, 10_000)
    kd.step()
    assert math.isclose(kd.budget.spent, B * (1 + FORWARD_COST))

    for tr in (plain, sam, kd):  # Recipe.cost_per_step agrees with what the trainer charges
        assert math.isclose(tr.recipe.cost_per_step(), tr.budget.spent)

    cur = Trainer(Recipe("c", batch_size=B, sampler="curriculum"), task, 10_000)
    cur.step()  # first step triggers a charged scoring pass over the training set
    assert math.isclose(cur.budget.spent, B + task.n_train * FORWARD_COST)

    b = Budget(100)
    b.charge_grad(60)
    assert not b.exhausted and math.isclose(b.fraction, 0.6)
    b.charge_grad(60)
    assert b.exhausted and b.fraction == 1.0


def test_equal_budget_means_fewer_steps_for_costlier_recipes(task):
    budget = 16 * 40
    plain = Trainer(Recipe("p", batch_size=16), task, budget)
    sam = Trainer(Recipe("s", batch_size=16, sam_rho=0.05), task, budget)
    plain.run(n_evals=2)
    sam.run(n_evals=2)
    assert plain.step_count == 40 and sam.step_count == 20
    assert plain.budget.spent == sam.budget.spent == budget


def test_runs_are_deterministic_and_resumable(task):
    rec = Recipe("r", lr=3e-3, weight_decay=0.1, batch_size=16, schedule="cosine", warmup=0.1, averaging="ema")
    budget = 16 * 60
    one = Trainer(rec, task, budget, seed=1)
    one.run()
    again = Trainer(rec, task, budget, seed=1)
    again.run()
    assert torch.equal(_weights(one), _weights(again))

    staged = Trainer(rec, task, budget, seed=1)
    staged.run(until=budget / 4)
    staged.run(until=budget / 2)
    staged.run()
    assert torch.equal(_weights(one), _weights(staged))
    assert one.history[-1]["test_acc"] == staged.history[-1]["test_acc"]

    other_seed = Trainer(rec, task, budget, seed=2)
    other_seed.run()
    assert not torch.equal(_weights(one), _weights(other_seed))


def test_schedule_is_indexed_by_budget_not_steps(task):
    budget = 16 * 40
    for rec in (
        Recipe("p", batch_size=16, schedule="cosine", warmup=0.1),
        Recipe("s", batch_size=16, schedule="cosine", warmup=0.1, sam_rho=0.05),
    ):
        tr = Trainer(rec, task, budget)
        lrs = []
        while not tr.budget.exhausted:
            lrs.append(tr.step()["lr"])
        assert max(lrs) > 0.9 * rec.lr and lrs[-1] < 0.05 * rec.lr  # full schedule traversed either way


def test_averaging_changes_the_returned_model(task):
    budget = 16 * 50
    for name in ("ema", "tail"):
        tr = Trainer(Recipe(name, lr=3e-3, batch_size=16, averaging=name, tail_start=0.5), task, budget)
        tr.run()
        live = _weights(tr)
        returned = flatten([p.detach() for p in tr.final_model().parameters()])
        assert not torch.equal(live, returned)
        assert tr.evaluate(averaged=False) != tr.evaluate(averaged=True)
    none = Trainer(Recipe("none", batch_size=16), task, budget)
    none.run()
    assert none.final_model() is none.model


def test_uniform_sampler_visits_each_example_once_per_epoch():
    s = UniformSampler(64, 16, torch.Generator().manual_seed(0))
    seen = torch.cat([s.sample(0.0)[0] for _ in range(4)])
    assert sorted(seen.tolist()) == list(range(64))


def test_importance_sampler_prefers_high_scores_and_reports_it(task):
    tr = Trainer(Recipe("is", batch_size=16, sampler="importance", lr=3e-3), task, 16 * 150)
    tr.run()
    scores = tr.sampler.scores
    assert scores.max() > 2 * scores.min()  # scores have spread once the model fits some examples
    assert 0.0 <= tr.history[-1]["noisy_share_sampled"] <= 1.0


def test_training_learns(task):
    tr = Trainer(Recipe("fit", lr=3e-3, batch_size=32), task, 32 * 400)
    first = tr.evaluate()
    last = tr.run()
    assert last["train_loss"] < 0.5 * first["train_loss"]
    assert last["train_acc"] > 0.8


def test_every_component_runs_together(task):
    rec = Recipe(
        "all",
        lr=3e-3,
        weight_decay=0.1,
        batch_size=16,
        grad_clip=1.0,
        schedule="linear",
        warmup=0.1,
        label_smoothing=0.1,
        sam_rho=0.05,
        distill_alpha=0.5,
        sampler="importance",
        averaging="tail",
        hypergrad=0.02,
    )
    tr = Trainer(rec, task, 3000)
    out = tr.run(n_evals=4)
    assert all(math.isfinite(v) for v in out.values() if isinstance(v, float))
    diag = tr.diagnose(power_iters=5, trace_samples=2)
    assert set(diag) >= {"lambda_max", "hessian_trace", "sam_sharpness", "b_noise", "dist_from_init"}
    # b_noise is +inf when the gradient-norm estimate is not positive (no signal left)
    assert all(math.isfinite(v) for k, v in diag.items() if k != "b_noise")
    assert diag["dist_from_init"] > 0


def test_recipe_helpers():
    base = Recipe("base")
    sam = base.but("sam", sam_rho=0.1)
    assert sam.name == "sam" and base.sam_rho == 0.0
    assert base.diff(sam) == {"sam_rho": (0.0, 0.1)}
    pool = sample_recipes(20, seed=0)
    assert len(pool) == 20 and len({r.name for r in pool}) == 20
    assert pool == sample_recipes(20, seed=0)
    with pytest.raises(ValueError):
        Trainer(Recipe("bad", optimizer="nope"), modular_arithmetic(p=5), 10)


def test_successive_halving_end_to_end(task):
    recipes = [
        Recipe("good", lr=3e-3, batch_size=16),
        Recipe("tiny-lr", lr=1e-6, batch_size=16),
        Recipe("sgd-tiny", optimizer="sgd", lr=1e-5, batch_size=16),
        Recipe("also-good", lr=2e-3, batch_size=16),
    ]
    R = 16 * 200
    res = successive_halving(recipes, lambda r: Trainer(r, task, R, seed=0), R, reduction=2, metric="train_acc")
    assert res.best.name in ("good", "also-good")
    assert [len(r["scores"]) for r in res.rungs] == [4, 2, 1]
    # resumed runs: the total is the halving budget, up to one overshooting step per run per rung
    assert halving_budget(4, R, 2) <= res.total_spent <= halving_budget(4, R, 2) + 16 * 4 * 3
    assert res.best_trainer.budget.spent >= R


def test_trainer_can_start_from_given_weights(task):
    from trainlab import exhaustive_check, fourier_solution

    clean = modular_arithmetic(p=11, train_frac=0.5, val_frac=0.2, label_noise=0.0, seed=0)
    witness = fourier_solution(clean.model_config(), 11)
    sgd = Recipe("from-witness", optimizer="sgd", lr=0.1, batch_size=16)
    tr = Trainer(sgd, clean, 16 * 20, seed=0, init_state=witness.state_dict())
    assert tr.evaluate()["test_acc"] == 1.0
    tr.run(n_evals=2)
    assert exhaustive_check(tr.model, 11)["errors"] == 0  # SGD: a vanishing gradient means a vanishing step
    assert tr.diagnose(power_iters=2, trace_samples=1)["dist_from_init"] < 1e-3

    # Adam rescales that vanishing gradient to full-size steps (THEORY 1.7) and leaves the solution.
    adam = Trainer(Recipe("adam", batch_size=16), clean, 16 * 5, seed=0, init_state=witness.state_dict())
    adam.run(n_evals=1)
    assert exhaustive_check(adam.model, 11)["errors"] > 0


def test_control_architectures(task):
    from trainlab import num_parameters
    from trainlab.architectures import ARCHITECTURES, build_architecture

    big = modular_arithmetic(p=53, train_frac=0.4)
    reference = num_parameters(build_architecture("transformer", big, 0))
    for name in ARCHITECTURES:
        a, b, c = (build_architecture(name, big, s) for s in (0, 0, 1))
        fa, fb, fc = (flatten(list(m.parameters())) for m in (a, b, c))
        assert torch.equal(fa, fb) and not torch.equal(fa, fc)  # a function of the seed only
        assert a(big.x_train[:7]).shape == (7, big.vocab_size)
        assert abs(num_parameters(a) - reference) < 0.05 * reference  # matched size
    # the small-init variants are the same networks from a different starting point
    default, small = build_architecture("gru", big, 0), build_architecture("gru-small-init", big, 0)
    assert [p.shape for p in default.parameters()] == [p.shape for p in small.parameters()]
    assert small.tok.weight.std().item() < 0.05 < default.tok.weight.std().item()
    with pytest.raises(ValueError):
        build_architecture("resnet", big, 0)

    for name in ("mlp", "gru", "transformer-1l"):  # the whole pipeline runs, second derivatives included
        tr = Trainer(Recipe(name, lr=3e-3, batch_size=16, sam_rho=0.05, averaging="ema"), task, 16 * 40, seed=0, arch=name)
        first = tr.evaluate()["train_loss"]
        assert tr.run(n_evals=2)["train_loss"] < first
        diag = tr.diagnose(power_iters=3, trace_samples=1)
        assert math.isfinite(diag["lambda_max"]) and math.isfinite(diag["hessian_trace"])


def test_full_table_task_gives_a_witness():
    from trainlab import exhaustive_check, full_table_task

    t = full_table_task(11)
    assert t.n_train == 121 and torch.equal(t.x_train, t.x_test) and not bool(t.train_is_noisy.any())
    tr = Trainer(Recipe("fit", lr=3e-3, batch_size=32), t, 32 * 600, seed=0, arch="mlp")
    tr.run(n_evals=2)
    assert exhaustive_check(tr.model, 11)["errors"] == 0  # the MLP can represent the rule on this domain
