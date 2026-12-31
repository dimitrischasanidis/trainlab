"""The training loop: composes a Recipe's parts under a compute budget.

The loop is resumable: ``run(until=b)`` advances to a cumulative budget ``b``
and can be called again with a larger value. Successive halving relies on that.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from .averaging import build_averager
from .budget import Budget
from .diagnostics import (
    flatten,
    gradient_noise_scale,
    hutchinson_trace,
    sam_sharpness,
    top_hessian_eigenvalue,
)
from .model import ModelConfig, build_model
from .objectives import last_layer_grad_norm, per_example_ce, per_example_kd
from .optim import HypergradientLR, build_update_rule, global_norm
from .recipe import Recipe
from .samplers import build_sampler
from .schedules import build_schedule
from .tasks import Task

DISTILL_RAMP = 0.2  # distillation weight ramps up linearly over this fraction of the budget


class Trainer:
    def __init__(
        self,
        recipe: Recipe,
        task: Task,
        total_budget: float,
        model_cfg: Optional[ModelConfig] = None,
        seed: int = 0,
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        arch: str = "transformer",
    ):
        self.recipe = recipe
        self.task = task
        self.seed = seed
        self.model_cfg = model_cfg or task.model_config()
        self.arch = arch
        if arch == "transformer":
            self.model = build_model(self.model_cfg, seed=seed)
        else:  # a control architecture (THEORY section 9); model_cfg does not apply
            from .architectures import build_architecture

            self.model = build_architecture(arch, task, seed=seed)
        if init_state is not None:
            # Start from given weights instead of the seed's initialisation
            # (used to train from a planted or partially planted solution).
            self.model.load_state_dict(init_state)
        self.params = list(self.model.parameters())
        self._init_flat = flatten([p.detach().clone() for p in self.params])
        self.budget = Budget(total_budget)

        g = torch.Generator().manual_seed(1_000_003 * (seed + 1))
        self.sampler = build_sampler(
            recipe.sampler,
            task.n_train,
            recipe.batch_size,
            g,
            uniform_mix=recipe.uniform_mix,
            start=recipe.curriculum_start,
            full_at=recipe.curriculum_full_at,
        )
        self.rule = build_update_rule(
            recipe.optimizer, self.params, recipe.lr, recipe.weight_decay, recipe.momentum, recipe.betas
        )
        self.hyper = HypergradientLR(recipe.lr, recipe.hypergrad)
        self.schedule = build_schedule(recipe.schedule, recipe.warmup)
        self.averager = build_averager(recipe.averaging, recipe.ema_decay, recipe.tail_start)

        self.teacher = copy.deepcopy(self.model) if recipe.distill_alpha > 0 else None
        if self.teacher is not None:
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self._eval_model = copy.deepcopy(self.model)

        self.step_count = 0
        self.history: List[Dict[str, Any]] = []
        self._next_eval = 0.0
        self._last_lr = recipe.lr
        self._noisy_seen = 0
        self._seen = 0

    # ------------------------------------------------------------------ training

    def step(self) -> Dict[str, float]:
        r = self.recipe
        s = self.budget.fraction
        if self.sampler.wants_rescore(s):
            self._rescore()

        idx, w = self.sampler.sample(s)
        x, y = self.task.x_train[idx], self.task.y_train[idx]
        B = idx.shape[0]

        t_logits, alpha = None, 0.0
        if self.teacher is not None:
            with torch.no_grad():
                t_logits = self.teacher(x)
            self.budget.charge_forward(B)
            alpha = r.distill_alpha * min(1.0, s / DISTILL_RAMP)

        def objective():
            logits = self.model(x)
            ce = per_example_ce(logits, y, r.label_smoothing)
            per_ex = ce
            if t_logits is not None:
                per_ex = (1.0 - alpha) * ce + alpha * per_example_kd(logits, t_logits, r.distill_tau)
            loss = per_ex.mean() if w is None else (w * per_ex).mean()
            return loss, logits, ce

        loss, logits, ce = objective()
        grads = torch.autograd.grad(loss, self.params)
        self.budget.charge_grad(B)

        if r.sam_rho > 0:
            # Ascend to the (first-order) worst point in the rho-ball, take the
            # gradient there, come back. THEORY 4.5.
            norm = global_norm(grads)
            if norm > 0:
                scale = r.sam_rho / norm
                with torch.no_grad():
                    for p, g_ in zip(self.params, grads):
                        p.add_(g_, alpha=scale)
                loss_adv, _, _ = objective()
                grads_adv = torch.autograd.grad(loss_adv, self.params)
                with torch.no_grad():
                    for p, g_ in zip(self.params, grads):
                        p.sub_(g_, alpha=scale)
                self.budget.charge_grad(B)
                grads = grads_adv

        if r.grad_clip > 0:
            norm = global_norm(grads)
            if norm > r.grad_clip:
                grads = [g_ * (r.grad_clip / norm) for g_ in grads]

        # The update descends f + (wd/2)||theta||^2, so the hypergradient is taken
        # of that regularised objective (THEORY 6.1).
        hyper_grads = grads
        if r.hypergrad > 0 and r.weight_decay > 0:
            hyper_grads = [
                g_ + r.weight_decay * p.detach() if p.ndim >= 2 else g_ for g_, p in zip(grads, self.params)
            ]
        base_lr = self.hyper.update(hyper_grads, self.rule.last_direction)
        lr = base_lr * self.schedule(s)
        self.rule.step(grads, lr)
        self._last_lr = lr

        self.averager.update(self.params, self.budget.fraction)
        if self.teacher is not None:
            with torch.no_grad():
                for tp, p in zip(self.teacher.parameters(), self.params):
                    tp.mul_(r.distill_ema).add_(p, alpha=1.0 - r.distill_ema)

        logits = logits.detach()
        self.sampler.observe(idx, last_layer_grad_norm(logits, y), ce.detach())
        self._noisy_seen += int(self.task.train_is_noisy[idx].sum())
        self._seen += B
        self.step_count += 1
        return {"loss": loss.item(), "lr": lr}

    @torch.no_grad()
    def _rescore(self) -> None:
        """Forward pass over the whole training set for the sampler; charged to the budget."""
        logits = self.model(self.task.x_train)
        loss = per_example_ce(logits, self.task.y_train)
        self.sampler.set_scores(last_layer_grad_norm(logits, self.task.y_train), loss)
        self.budget.charge_forward(self.task.n_train)

    def run(self, until: Optional[float] = None, n_evals: int = 20) -> Dict[str, Any]:
        """Train until the cumulative budget reaches ``until`` (default: all of it).

        Evaluates on a grid of ``n_evals`` evenly spaced budget points and once
        at the end. Returns the final record.
        """
        until = self.budget.total if until is None else min(until, self.budget.total)
        every = self.budget.total / n_evals
        if not self.history:
            self._record()
            self._next_eval = every
        while self.budget.spent < until:
            self.step()
            if self.budget.spent >= self._next_eval:
                self._record()
                self._next_eval += every
        if self.history[-1]["step"] != self.step_count:
            self._record()
        return self.history[-1]

    # ---------------------------------------------------------------- evaluation

    def final_model(self, averaged: bool = True) -> torch.nn.Module:
        """The network this recipe returns: averaged weights if the recipe averages."""
        avg = self.averager.averaged() if averaged else None
        if avg is None:
            return self.model
        with torch.no_grad():
            for ep, a in zip(self._eval_model.parameters(), avg):
                ep.copy_(a)
        return self._eval_model

    @torch.no_grad()
    def evaluate(self, averaged: bool = True) -> Dict[str, float]:
        model, t = self.final_model(averaged), self.task
        out: Dict[str, float] = {}
        for split, x, y in (("train", t.x_train, t.y_train), ("val", t.x_val, t.y_val), ("test", t.x_test, t.y_test)):
            logits = model(x)
            out[f"{split}_loss"] = float(F.cross_entropy(logits, y))
            out[f"{split}_acc"] = float((logits.argmax(-1) == y).float().mean())
            if split == "train":
                pred = logits.argmax(-1)
                out["train_clean_acc"] = float((pred == t.y_train_clean).float().mean())
                noisy = t.train_is_noisy
                # Share of corrupted training labels the network reproduces: memorisation.
                out["noise_memorised"] = float((pred[noisy] == y[noisy]).float().mean()) if noisy.any() else 0.0
        return out

    def _record(self) -> None:
        rec: Dict[str, Any] = {
            "budget": self.budget.spent,
            "step": self.step_count,
            "lr": self._last_lr,
            "noisy_share_sampled": self._noisy_seen / self._seen if self._seen else 0.0,
        }
        rec.update(self.evaluate())
        self.history.append(rec)

    def diagnose(self, rho: float = 0.05, power_iters: int = 20, trace_samples: int = 8) -> Dict[str, float]:
        """Curvature and noise measurements at the returned solution (not charged)."""
        model, t = self.final_model(), self.task
        params = list(model.parameters())

        def train_loss():
            return F.cross_entropy(model(t.x_train), t.y_train)

        def grad_fn(idx):
            loss = F.cross_entropy(model(t.x_train[idx]), t.y_train[idx])
            return flatten(torch.autograd.grad(loss, params))

        g = torch.Generator().manual_seed(self.seed)
        b = self.recipe.batch_size
        b_small, b_big = max(2, b // 8), max(16, b)
        out = {
            "lambda_max": top_hessian_eigenvalue(train_loss, params, iters=power_iters, seed=self.seed),
            "hessian_trace": hutchinson_trace(train_loss, params, n_samples=trace_samples, seed=self.seed),
            "sam_sharpness": sam_sharpness(train_loss, params, rho),
        }
        out.update(gradient_noise_scale(grad_fn, t.n_train, b_small, b_big, n_draws=8, generator=g))
        out["dist_from_init"] = (flatten([p.detach() for p in params]) - self._init_flat).norm().item()
        return out
