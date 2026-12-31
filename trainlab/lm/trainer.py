"""Training loop for language models on a GPU (or, slowly, a CPU).

It composes the same parts as ``trainlab.trainer.Trainer``: a ``Recipe``, the
update rules of ``trainlab.optim``, budget-indexed schedules, averaging, SAM,
self-distillation and the hypergradient rule. Differences:

* the unit of compute is the token-gradient (one forward + backward pass on
  one byte position);
* batches are random windows of a ``ByteCorpus`` drawn on the device;
* mixed precision (bfloat16 autocast) is used on CUDA where it is safe;
* a batch can be split into micro-batches whose gradients are accumulated, to
  fit a large model in memory without changing the recipe;
* device round trips are kept out of the inner loop.

The loop is resumable through ``run(until=...)`` and exposes ``history`` and
``budget`` like the CPU trainer, so ``trainlab.search.successive_halving``
works on it unchanged.
"""
from __future__ import annotations

import contextlib
import copy
import math
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..averaging import build_averager
from ..budget import Budget
from ..objectives import per_example_kd
from ..optim import HypergradientLR, build_update_rule
from ..recipe import Recipe
from ..schedules import build_schedule
from .data import VOCAB, ByteCorpus
from .models import build_lm
from .runtime import OutOfMemoryError

DISTILL_RAMP = 0.2
LN2 = math.log(2.0)
UNIFORM_BPB = 8.0  # a model that predicts all 256 bytes equally scores exactly 8 bits per byte


def configure_backend() -> None:
    """Settings that are safe speed-ups on recent NVIDIA cards (TF32 matmul, cuDNN autotuning)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def _sq_norm(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum of squares as a 0-dim tensor on the device (no host round trip)."""
    return torch.stack([(t.detach().float() ** 2).sum() for t in tensors]).sum()


class LMTrainer:
    def __init__(
        self,
        recipe: Recipe,
        corpus: ByteCorpus,
        arch: str = "transformer",
        size: str = "s",
        ctx: int = 256,
        total_budget: float = 1e6,
        seed: int = 0,
        amp: str = "auto",
        micro_batch: int = 0,
        compile_model: bool = False,
        eval_tokens: int = 400_000,
        init: str = "family",
    ):
        if recipe.sampler != "uniform":
            raise ValueError("language-model training samples windows uniformly; importance and curriculum sampling are not available")
        if amp not in ("auto", "bf16", "off"):
            raise ValueError("amp must be 'auto', 'bf16' or 'off'")
        self.recipe, self.corpus, self.arch, self.size, self.ctx, self.seed = recipe, corpus, arch, size, ctx, seed
        self.device = corpus.device
        self.micro_batch = int(micro_batch)
        self.eval_tokens = eval_tokens

        self.model = build_lm(arch, size, ctx, seed=seed, init=init).to(self.device)
        self._flatten_rnn(self.model)
        self.params: List[torch.Tensor] = list(self.model.parameters())
        self.n_params = sum(p.numel() for p in self.params)
        self._forward = torch.compile(self.model) if compile_model else self.model

        # bfloat16 autocast needs no gradient scaler. The cuDNN LSTM is kept in float32.
        on_cuda = self.device.type == "cuda"
        self.amp = on_cuda and (amp == "bf16" or (amp == "auto" and arch != "lstm"))

        self.budget = Budget(total_budget)
        self.gen = torch.Generator(device=self.device).manual_seed(1_000_003 * (seed + 1))
        self.rule = build_update_rule(recipe.optimizer, self.params, recipe.lr, recipe.weight_decay, recipe.momentum, recipe.betas)
        self.hyper = HypergradientLR(recipe.lr, recipe.hypergrad)
        self.schedule = build_schedule(recipe.schedule, recipe.warmup)
        self.averager = build_averager(recipe.averaging, recipe.ema_decay, recipe.tail_start)

        self.teacher = None
        if recipe.distill_alpha > 0:
            self.teacher = copy.deepcopy(self.model)
            self._flatten_rnn(self.teacher)
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self._eval_model = copy.deepcopy(self.model)
        self._flatten_rnn(self._eval_model)

        self.step_count = 0
        self.diverged = False
        self.history: List[Dict[str, Any]] = []
        self._next_eval = 0.0
        self._last_lr = recipe.lr
        self._recent: List[torch.Tensor] = []
        self._clock = time.perf_counter()
        self._tokens_at_clock = 0.0
        self.tokens_per_s = float("nan")

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _flatten_rnn(model: nn.Module) -> None:
        for m in model.modules():
            if isinstance(m, nn.RNNBase):
                m.flatten_parameters()

    def _autocast(self):
        if self.amp:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _loss_and_grads(self, x: torch.Tensor, y: torch.Tensor, alpha: float, teacher_cache: Optional[list]):
        """Mean objective over the batch and its gradient, accumulated over micro-batches."""
        r, B = self.recipe, x.shape[0]
        mb = self.micro_batch if 0 < self.micro_batch < B else B
        grads: Optional[List[torch.Tensor]] = None
        total = torch.zeros((), device=self.device)
        for k, i in enumerate(range(0, B, mb)):
            xc, yc = x[i : i + mb], y[i : i + mb]
            with self._autocast():
                logits = self._forward(xc)
                if alpha > 0 and teacher_cache is not None and len(teacher_cache) <= k:
                    with torch.no_grad():
                        teacher_cache.append(self.teacher(xc).float())
            logits = logits.float().reshape(-1, VOCAB)
            loss = F.cross_entropy(logits, yc.reshape(-1), label_smoothing=r.label_smoothing)
            if alpha > 0:
                kd = per_example_kd(logits, teacher_cache[k].reshape(-1, VOCAB), r.distill_tau).mean()
                loss = (1.0 - alpha) * loss + alpha * kd
            g = torch.autograd.grad(loss, self.params)
            w = xc.shape[0] / B
            if grads is None:
                grads = [gi if w == 1.0 else gi * w for gi in g]
            else:
                grads = [a + gi * w for a, gi in zip(grads, g)]
            total = total + loss.detach() * w
        return total, grads

    # ----------------------------------------------------------------- training

    def step(self) -> None:
        if self.amp and self.step_count == 0:
            try:
                self._step()
            except OutOfMemoryError:
                raise
            except RuntimeError as err:  # an operator without bfloat16 support: fall back once, loudly
                warnings.warn(f"mixed precision failed ({err}); continuing in float32")
                self.amp = False
                self._step()
        else:
            self._step()

    def _step(self) -> None:
        r = self.recipe
        s = self.budget.fraction
        B = r.batch_size
        tokens = B * self.ctx
        x, y = self.corpus.sample(B, self.ctx, self.gen)

        alpha, cache = 0.0, None
        if self.teacher is not None:
            alpha, cache = r.distill_alpha * min(1.0, s / DISTILL_RAMP), []
            self.budget.charge_forward(tokens)

        loss, grads = self._loss_and_grads(x, y, alpha, cache)
        self.budget.charge_grad(tokens)

        if r.sam_rho > 0:
            scale = r.sam_rho / (_sq_norm(grads).sqrt() + 1e-12)
            with torch.no_grad():
                for p, g in zip(self.params, grads):
                    p.add_(g * scale)
            _, grads_adv = self._loss_and_grads(x, y, alpha, cache)
            with torch.no_grad():
                for p, g in zip(self.params, grads):
                    p.sub_(g * scale)
            self.budget.charge_grad(tokens)
            grads = grads_adv

        if r.grad_clip > 0:
            factor = torch.clamp(r.grad_clip / (_sq_norm(grads).sqrt() + 1e-12), max=1.0)
            grads = [g * factor for g in grads]

        base_lr = self.hyper.lr
        if r.hypergrad > 0 and self.rule.last_direction is not None:
            hg = grads
            if r.weight_decay > 0:  # hypergradient of the regularised objective, as in the CPU trainer
                hg = [g + r.weight_decay * p.detach() if p.ndim >= 2 else g for g, p in zip(grads, self.params)]
            last = self.rule.last_direction
            dot = torch.stack([(g * u).sum() for g, u in zip(hg, last)]).sum()
            dot, g2, u2 = torch.stack([dot.float(), _sq_norm(hg), _sq_norm(last)]).tolist()  # one round trip
            if math.isfinite(dot) and math.isfinite(g2) and math.isfinite(u2):
                base_lr = self.hyper.update_from_stats(dot, math.sqrt(g2), math.sqrt(u2))

        lr = base_lr * self.schedule(s)
        self.rule.step(grads, lr)
        self._last_lr = lr

        self.averager.update(self.params, self.budget.fraction)
        if self.teacher is not None:
            with torch.no_grad():
                for tp, p in zip(self.teacher.parameters(), self.params):
                    tp.mul_(r.distill_ema).add_(p, alpha=1.0 - r.distill_ema)

        self._recent.append(loss)
        self.step_count += 1
        if self.step_count % 50 == 0 and not bool(torch.isfinite(loss)):
            self.diverged = True

    def run(self, until: Optional[float] = None, n_evals: int = 12) -> Dict[str, Any]:
        """Train until the cumulative budget reaches ``until`` (default: all of it)."""
        until = self.budget.total if until is None else min(until, self.budget.total)
        every = self.budget.total / n_evals
        if not self.history:
            self._next_eval = every
            self._sync()
            self._clock, self._tokens_at_clock = time.perf_counter(), self.budget.spent
        while self.budget.spent < until and not self.diverged:
            self.step()
            if self.budget.spent >= self._next_eval:
                self._record()
                self._next_eval += every
        if not self.history or self.history[-1]["step"] != self.step_count:
            self._record()
        return self.history[-1]

    # --------------------------------------------------------------- evaluation

    def final_model(self) -> nn.Module:
        avg = self.averager.averaged()
        if avg is None:
            return self.model
        with torch.no_grad():
            for ep, a in zip(self._eval_model.parameters(), avg):
                ep.copy_(a)
        return self._eval_model

    @torch.no_grad()
    def evaluate(self, split: str = "val", max_tokens: Optional[int] = None) -> Dict[str, float]:
        """Mean next-byte loss on a held-out split, in nats and in bits per byte."""
        model = self.final_model()
        nats = torch.zeros((), device=self.device, dtype=torch.float64)
        count = 0
        for x, y in self.corpus.eval_batches(split, self.ctx, max_tokens or self.eval_tokens):
            with self._autocast():
                logits = model(x)
            nats += F.cross_entropy(logits.float().reshape(-1, VOCAB), y.reshape(-1), reduction="sum").double()
            count += y.numel()
        loss = nats.item() / max(count, 1)
        if not math.isfinite(loss):
            loss = float("nan")
        return {"loss": loss, "bpb": loss / LN2, "tokens": count}

    def _record(self) -> None:
        self._sync()
        now = time.perf_counter()
        if self.budget.spent > self._tokens_at_clock and now > self._clock:
            self.tokens_per_s = (self.budget.spent - self._tokens_at_clock) / (now - self._clock)
        train_loss = torch.stack(self._recent).mean().item() if self._recent else float("nan")
        self._recent = []
        if not math.isfinite(train_loss):
            self.diverged = True
        val = self.evaluate("val")
        if not math.isfinite(val["bpb"]):
            self.diverged = True
        self.history.append(
            {
                "budget": self.budget.spent,
                "step": self.step_count,
                "lr": self._last_lr,
                "train_bpb": train_loss / LN2,
                "val_bpb": val["bpb"],
                "tokens_per_s": self.tokens_per_s,
                "diverged": self.diverged,
            }
        )
        self._sync()
        self._clock, self._tokens_at_clock = time.perf_counter(), self.budget.spent

    def summary(self, test_tokens: int = 2_000_000) -> Dict[str, Any]:
        """Final numbers for a finished run. A diverged run is scored as a uniform guess."""
        val = self.evaluate("val")["bpb"]
        test = self.evaluate("test", test_tokens)["bpb"]
        bad = self.diverged or not (math.isfinite(val) and math.isfinite(test))
        out = {
            "val_bpb": UNIFORM_BPB if bad else min(val, UNIFORM_BPB),
            "test_bpb": UNIFORM_BPB if bad else min(test, UNIFORM_BPB),
            "diverged": bad,
            "steps": self.step_count,
            "tokens_charged": self.budget.spent,
            "parameters": self.n_params,
            "tokens_per_s": self.tokens_per_s,
            "amp": "bf16" if self.amp else "off",
        }
        if self.device.type == "cuda":
            out["peak_memory_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        return out
