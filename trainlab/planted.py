"""A hand-constructed exact solution inside the frozen architecture.

``fourier_solution`` writes down weights for ``TinyTransformer`` that compute
(a + b) mod p for every input, with no training and no data. It is a *witness*:
its existence proves that the architecture can represent the rule, so whatever
error a trained copy of the same network makes is due to training
(docs/THEORY.md section 8).

How the circuit works, for frequencies w_k = 2 pi k / p, k in K:

  embedding   token a  ->  (cos w_k a, sin w_k a)              one pair per k
  attention   head 0 copies a's features, head 1 copies b's, to the last position
  MLP         multiplies them:  cos w_k(a+b) = cos.cos - sin.sin,
                                sin w_k(a+b) = sin.cos + cos.sin
              using the even part of GELU as a squaring device (Lemma 8.4)
  unembedding logit_c  ~  sum_k cos(w_k (a + b - c)),  largest at c = a + b (Lemma 8.3)

Every feature is stored as a (+v, -v) pair of coordinates. That keeps the
residual stream at mean zero and constant norm, so each LayerNorm is exactly a
fixed rescaling and the circuit can be analysed in closed form.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .model import ModelConfig, TinyTransformer

GELU_EVEN = math.sqrt(2.0 / math.pi)  # GELU(u) + GELU(-u) = GELU_EVEN * (u^2 - u^4/6 + ...)


# ----------------------------------------------------------------- the mathematics


def readout(freqs: Sequence[int], p: int) -> np.ndarray:
    """s_K(delta) = sum_k cos(2 pi k delta / p) for delta = 0..p-1."""
    delta = np.arange(p)
    return sum(np.cos(2 * np.pi * k * delta / p) for k in freqs)


def margin(freqs: Sequence[int], p: int) -> float:
    """mu_K = |K| - max_{delta != 0} s_K(delta): the gap that makes the argmax unique."""
    s = readout(freqs, p)
    return float(len(freqs) - s[1:].max())


def best_frequencies(p: int, m: int) -> Tuple[int, ...]:
    """The m frequencies in 1..(p-1)/2 with the largest margin (exhaustive search)."""
    candidates = range(1, (p - 1) // 2 + 1)
    return max(itertools.combinations(candidates, m), key=lambda K: margin(K, p))


def product_error_bound(eps: float) -> float:
    """|Pi_eps(X, Y) - X Y| <= 2 eps^2 / 3 for |X|, |Y| <= 1 and eps <= 1/2 (Lemma 8.4)."""
    return 2.0 * eps * eps / 3.0


def logit_error_bound(m: int, eps: float) -> float:
    """Bound E on |z_c / S - s_K(a + b - c)| under exact attention (Theorem 8.5)."""
    return m * 2.0 * product_error_bound(eps) * math.sqrt(2.0)


def even_gelu_product(x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Pi_eps(X, Y) = [g(eps (X+Y)) - g(eps (X-Y))] / (4 sqrt(2/pi) eps^2),  g(u) = GELU(u) + GELU(-u)."""

    def g(u):
        return F.gelu(u) + F.gelu(-u)

    return (g(eps * (x + y)) - g(eps * (x - y))) / (4.0 * GELU_EVEN * eps * eps)


# ------------------------------------------------------------------ the construction


def max_frequencies(cfg: ModelConfig, p: int) -> int:
    """How many frequencies fit: 12m + 8 residual dims, 2m per head, 16m hidden units."""
    hd = cfg.d_model // cfg.n_head
    return min((p - 1) // 2, (cfg.d_model - 8) // 12, hd // 2, (cfg.mlp_ratio * cfg.d_model) // 16)


def fourier_solution(
    cfg: ModelConfig,
    p: int,
    freqs: Optional[Sequence[int]] = None,
    eps: float = 0.1,
    logit_gap: float = 20.0,
    attn_logit: float = 40.0,
) -> TinyTransformer:
    """Weights for ``TinyTransformer`` that compute (a + b) mod p on every input.

    ``eps`` is the input scale of the squaring device (smaller = more accurate
    products, larger weights). ``logit_gap`` is the guaranteed gap between the
    correct logit and every other one, which also drives the cross-entropy to
    about ``p * exp(-logit_gap)``.
    """
    if cfg.vocab_size != p + 2 or cfg.seq_len != 4:
        raise ValueError("config does not match the modular-arithmetic task for this p")
    if cfg.n_head < 2 or cfg.n_layer < 1:
        raise ValueError("the construction needs at least one layer with two heads")
    m_max = max_frequencies(cfg, p)
    if freqs is None:
        freqs = best_frequencies(p, min(4, m_max))
    freqs = tuple(freqs)
    m = len(freqs)
    if m < 1 or m > m_max:
        raise ValueError(f"need between 1 and {m_max} frequencies for this configuration")
    mu, err = margin(freqs, p), logit_error_bound(m, eps)
    if not (eps <= 0.5 and 2 * err < mu):
        raise ValueError(f"eps={eps} too large: need 2E = {2 * err:.3f} below the margin {mu:.3f}")

    d, hd, n_ln = cfg.d_model, cfg.d_model // cfg.n_head, 1e-5
    w = [2 * math.pi * k / p for k in freqs]

    # Residual layout. Each block of 4m dims holds [cos+, cos-, sin+, sin-], m dims each.
    def block(start):
        return {name: list(range(start + i * m, start + (i + 1) * m)) for i, name in enumerate(("c+", "c-", "s+", "s-"))}

    T, A, C = block(0), block(4 * m), block(8 * m)  # token (and later b), copy of a, result
    marker = {j: (12 * m + 2 * j, 12 * m + 2 * j + 1) for j in range(4)}  # one (+, -) pair per position

    model = TinyTransformer(cfg)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            prm.zero_()
            if prm.ndim == 1 and name.endswith("weight"):  # LayerNorm gains
                prm.fill_(1.0)

        # Embeddings: number tokens carry Fourier features, positions carry a marker.
        for a in range(p):
            for i, wk in enumerate(w):
                c, s = math.cos(wk * a), math.sin(wk * a)
                model.tok.weight[a, T["c+"][i]], model.tok.weight[a, T["c-"][i]] = c, -c
                model.tok.weight[a, T["s+"][i]], model.tok.weight[a, T["s-"][i]] = s, -s
        for j in range(4):
            model.pos[j, marker[j][0]], model.pos[j, marker[j][1]] = 1.0, -1.0

        # LayerNorm scales (mean is exactly zero by the pairing; std is input-independent).
        sigma_num = math.sqrt((2 * m + 2) / d + n_ln)  # positions 0 and 2: features + marker
        sigma_eq = math.sqrt(2 / d + n_ln)  # position 3 before attention: marker only
        sigma_mlp = math.sqrt((2 + 4 * m) / d + n_ln)  # position 3 after attention: marker + a + b
        sigma_out = math.sqrt((2 + 6 * m) / d + n_ln)  # ... + result (nominal)

        blk = model.blocks[0]
        qkv, proj = blk.attn.qkv.weight, blk.attn.proj.weight
        # Query (from the "=" position marker) times key (position marker 0 or 2) = attn_logit.
        gain = math.sqrt(attn_logit * math.sqrt(hd) * sigma_eq * sigma_num)
        for head, src_pos in ((0, 0), (1, 2)):
            qkv[head * hd, marker[3][0]] = gain
            qkv[d + head * hd, marker[src_pos][0]] = gain
            dest = A if head == 0 else T
            for i in range(m):
                for part, off in (("c", 0), ("s", m)):
                    v = 2 * d + head * hd + off + i
                    qkv[v, T[part + "+"][i]] = sigma_num  # value = cos / sin of the attended token
                    proj[dest[part + "+"][i], head * hd + off + i] = 1.0
                    proj[dest[part + "-"][i], head * hd + off + i] = -1.0

        # MLP: four products per frequency, four hidden units per product.
        fc1, fc2 = blk.fc1.weight, blk.fc2.weight
        coef = 1.0 / (4.0 * GELU_EVEN * eps * eps)
        g1 = eps * sigma_mlp
        unit = 0
        for i in range(m):
            # (X from a, Y from b, output part, sign):  cos(a+b) = cc - ss,  sin(a+b) = sc + cs
            for xa, yb, out, sign in (("c", "c", "c", 1.0), ("s", "s", "c", -1.0), ("s", "c", "s", 1.0), ("c", "s", "s", 1.0)):
                X, Y = A[xa + "+"][i], T[yb + "+"][i]
                for sx, sy, s_out in ((1, 1, 1.0), (-1, -1, 1.0), (1, -1, -1.0), (-1, 1, -1.0)):
                    fc1[unit, X], fc1[unit, Y] = sx * g1, sy * g1
                    fc2[C[out + "+"][i], unit] = sign * s_out * coef
                    fc2[C[out + "-"][i], unit] = -sign * s_out * coef
                    unit += 1

        # Unembedding: logit_c = S * sum_k [c_hat cos(w_k c) + s_hat sin(w_k c)],  S = 2 lam / sigma_out.
        # Competitors: other residues (gap mu - 2E) and the two non-number tokens, whose logit is 0 (gap m - E).
        lam = 1.05 * logit_gap / min(mu - 2 * err, m - err) * sigma_out / 2.0
        for c in range(p):
            for i, wk in enumerate(w):
                cc, ss = lam * math.cos(wk * c), lam * math.sin(wk * c)
                model.head.weight[c, C["c+"][i]], model.head.weight[c, C["c-"][i]] = cc, -cc
                model.head.weight[c, C["s+"][i]], model.head.weight[c, C["s-"][i]] = ss, -ss
    model.planted = {"freqs": freqs, "margin": mu, "logit_error_bound": err, "scale": 2 * lam / sigma_out, "eps": eps}
    return model


# -------------------------------------------------------------------- certification


def full_table(p: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Every input of the task and its label: the whole (finite) input domain."""
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    x = torch.stack([a, torch.full_like(a, p), b, torch.full_like(a, p + 1)], dim=1)
    return x, (a + b) % p


@torch.no_grad()
def exhaustive_check(model: torch.nn.Module, p: int) -> Dict[str, float]:
    """Evaluate on all p*p inputs. With a finite domain this is a proof, not an estimate."""
    x, y = full_table(p)
    logits = model(x)
    correct = logits.gather(1, y[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, y[:, None], float("-inf"))
    return {
        "inputs": int(x.shape[0]),
        "errors": int((logits.argmax(-1) != y).sum()),
        "accuracy": float((logits.argmax(-1) == y).float().mean()),
        "min_logit_gap": float((correct - others.max(dim=1).values).min()),
        "max_loss": max(0.0, float(F.cross_entropy(logits, y, reduction="none").max())),
    }
