"""Diagnostics: measurements that connect a training run to the theory.

Each quantity here appears in a bound in docs/THEORY.md:

* top Hessian eigenvalue  -> stability threshold eta < 2 / lambda_max  (1.2)
                             and the sharpness SAM penalises            (4.7)
* Hessian trace           -> the flatness term of the PAC-Bayes bound  (7.4)
* gradient noise scale    -> the noise-optimal step and batch size     (1.5)
* SAM sharpness           -> f(theta + eps_hat) - f(theta)             (4.6)

None of these are charged to the training budget; they are instruments, not
part of the procedure under test.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence

import torch

LossFn = Callable[[], torch.Tensor]
Params = Sequence[torch.Tensor]


def flatten(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def hvp(loss_fn: LossFn, params: Params, vec: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """Hessian-vector product by double back-propagation."""
    grads = torch.autograd.grad(loss_fn(), params, create_graph=True)
    dot = sum((g * v).sum() for g, v in zip(grads, vec))
    return [h.detach() for h in torch.autograd.grad(dot, params)]


def top_hessian_eigenvalue(loss_fn: LossFn, params: Params, iters: int = 20, seed: int = 0) -> float:
    """Largest-magnitude Hessian eigenvalue by power iteration (Rayleigh quotient)."""
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=g) for p in params]
    norm = math.sqrt(sum(float((x * x).sum()) for x in v))
    v = [x / norm for x in v]
    lam = 0.0
    for _ in range(iters):
        hv = hvp(loss_fn, params, v)
        lam = sum(float((h * x).sum()) for h, x in zip(hv, v))
        norm = math.sqrt(sum(float((h * h).sum()) for h in hv))
        if norm < 1e-30:
            return 0.0
        v = [h / norm for h in hv]
    return lam


def hutchinson_trace(loss_fn: LossFn, params: Params, n_samples: int = 8, seed: int = 0) -> float:
    """Unbiased estimate of tr(H): mean of v^T H v over Rademacher v (THEORY 7.5)."""
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_samples):
        v = [torch.randint(0, 2, p.shape, generator=g).to(p.dtype) * 2.0 - 1.0 for p in params]
        hv = hvp(loss_fn, params, v)
        total += sum(float((h * x).sum()) for h, x in zip(hv, v))
    return total / n_samples


def sam_sharpness(loss_fn: LossFn, params: Params, rho: float) -> float:
    """f(theta + rho * g / ||g||) - f(theta): the first-order SAM sharpness."""
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params)
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if norm == 0.0:
        return 0.0
    with torch.no_grad():
        for p, g in zip(params, grads):
            p.add_(g, alpha=rho / norm)
        perturbed = float(loss_fn())
        for p, g in zip(params, grads):
            p.sub_(g, alpha=rho / norm)
    return perturbed - loss.item()


def gradient_noise_scale(
    grad_fn: Callable[[torch.Tensor], torch.Tensor],
    n: int,
    b_small: int,
    b_big: int,
    n_draws: int = 8,
    generator: torch.Generator | None = None,
) -> Dict[str, float]:
    """Estimate ||G||^2, tr(Sigma) and B_noise = tr(Sigma) / ||G||^2 (THEORY 1.5, 1.6).

    ``grad_fn(idx)`` returns the flat mean gradient over the examples ``idx``.
    Batches are drawn with replacement so that E||g_B||^2 = ||G||^2 + tr(Sigma)/B
    holds exactly; two batch sizes then give two equations in two unknowns.
    """
    if not 0 < b_small < b_big:
        raise ValueError("need 0 < b_small < b_big")
    sq_small = sq_big = 0.0
    for _ in range(n_draws):
        i_s = torch.randint(n, (b_small,), generator=generator)
        i_b = torch.randint(n, (b_big,), generator=generator)
        sq_small += float(grad_fn(i_s).pow(2).sum())
        sq_big += float(grad_fn(i_b).pow(2).sum())
    sq_small /= n_draws
    sq_big /= n_draws
    g2 = (b_big * sq_big - b_small * sq_small) / (b_big - b_small)
    tr_sigma = (sq_small - sq_big) / (1.0 / b_small - 1.0 / b_big)
    b_noise = tr_sigma / g2 if g2 > 0 else float("inf")
    return {"grad_sq_norm": g2, "tr_sigma": tr_sigma, "b_noise": b_noise}


def noise_optimal_lr(smoothness: float, b_noise: float, batch_size: int) -> float:
    """eta* = (1 / L) / (1 + B_noise / B)   (THEORY 1.5)."""
    return (1.0 / smoothness) / (1.0 + b_noise / batch_size)
