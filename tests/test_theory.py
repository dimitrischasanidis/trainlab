"""Numerical checks of the results in docs/THEORY.md.

One test per numbered result. A proof shows a statement is true; these tests
guard against a wrong statement, a typo in a formula, or code that drifted away
from the mathematics. Where a result is implemented in ``trainlab``, the test
exercises that implementation rather than a re-derivation.
"""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from trainlab import diagnostics, objectives, schedules
from trainlab.averaging import EMA, TailAverage
from trainlab.optim import SGD, AdamW, HypergradientLR
from trainlab.samplers import CurriculumSampler, ImportanceSampler
from trainlab.search import halving_budget, successive_halving

F64 = torch.float64


def _logistic_problem(rng, n=80, d=6):
    X = rng.normal(size=(n, d))
    y = rng.choice([-1.0, 1.0], size=n)
    L = np.linalg.eigvalsh(X.T @ X).max() / (4 * n)

    def f(w):
        return np.mean(np.log1p(np.exp(-y * (X @ w))))

    def grad(w):
        s = 1.0 / (1.0 + np.exp(y * (X @ w)))
        return -(X * (y * s)[:, None]).mean(axis=0)

    return f, grad, L


def _random_psd(rng, d, lo=0.5, hi=2.0):
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    lam = np.linspace(lo, hi, d)
    return q @ np.diag(lam) @ q.T, lam


# --------------------------------------------------------------------------- 1


def test_1_1_descent_lemma():
    rng = np.random.default_rng(0)
    f, grad, L = _logistic_problem(rng)
    for _ in range(200):
        x, y = rng.normal(size=6) * 3, rng.normal(size=6) * 3
        gap = f(y) - f(x) - grad(x) @ (y - x)
        assert abs(gap) <= 0.5 * L * np.sum((y - x) ** 2) + 1e-12


def test_1_2_gd_stability_threshold():
    rng = np.random.default_rng(1)
    H, lam = _random_psd(rng, 5)
    theta0 = rng.normal(size=5)

    def run(eta, steps=400):
        th = theta0.copy()
        for _ in range(steps):
            th = th - eta * (H @ th)
        return 0.5 * th @ H @ th

    f0 = 0.5 * theta0 @ H @ theta0
    assert run(1.95 / lam.max()) < 1e-6 * f0  # just inside the threshold: converges
    assert run(2.05 / lam.max()) > 1e3 * f0  # just outside: diverges


def test_1_3_biased_sgd_bound():
    rng = np.random.default_rng(2)
    d, T, trials, sigma = 8, 150, 4000, 1.5
    H, lam = _random_psd(rng, d)
    L = lam.max()
    eta = 0.7 / L
    bias = rng.normal(size=d) * 0.3
    theta = np.tile(rng.normal(size=d) * 2, (trials, 1))
    f0 = 0.5 * np.einsum("ti,ij,tj->t", theta, H, theta)[0]
    grad_sq = 0.0
    for _ in range(T):
        g_true = theta @ H
        grad_sq += np.mean(np.sum(g_true**2, axis=1))
        noise = rng.normal(size=(trials, d)) * sigma / math.sqrt(d)  # E||xi||^2 = sigma^2
        theta = theta - eta * (g_true + bias + noise)
    lhs = grad_sq / T
    rhs = 2 * f0 / (eta * T) + eta * L * sigma**2 + bias @ bias
    assert lhs <= rhs
    assert lhs > 0.05 * rhs  # and the bound is not absurdly loose here


def _synthetic_per_example_grads(rng, n=300, d=12):
    g = rng.normal(size=(n, d)) * rng.uniform(0.2, 3.0, size=(n, 1)) + rng.normal(size=d)
    G = g.mean(axis=0)
    tr_sigma = np.mean(np.sum((g - G) ** 2, axis=1))
    return g, G, tr_sigma


def test_1_5_noise_optimal_step():
    rng = np.random.default_rng(3)
    g, G, tr_sigma = _synthetic_per_example_grads(rng)
    n, B, L = g.shape[0], 16, 1.0
    G2 = G @ G
    b_noise = tr_sigma / G2

    # E||g_B||^2 = ||G||^2 + tr(Sigma)/B for batches drawn with replacement.
    idx = rng.integers(n, size=(40000, B))
    gb = g[idx].mean(axis=1)
    assert abs(np.mean(np.sum(gb**2, axis=1)) - (G2 + tr_sigma / B)) < 0.02 * (G2 + tr_sigma / B)

    # For f(theta) = mean_i 0.5||theta - c_i||^2 the Hessian is I, the descent
    # lemma is tight, and the expected decrease is exactly the quadratic in eta.
    def decrease(eta):
        return eta * G2 - 0.5 * L * eta**2 * (G2 + tr_sigma / B)

    eta_star = diagnostics.noise_optimal_lr(L, b_noise, B)
    assert math.isclose(eta_star, G2 / (L * (G2 + tr_sigma / B)), rel_tol=1e-12)
    assert math.isclose(decrease(eta_star), G2 / (2 * L) / (1 + b_noise / B), rel_tol=1e-12)
    for eta in np.linspace(0.2 * eta_star, 3 * eta_star, 50):
        assert decrease(eta) <= decrease(eta_star) + 1e-12
    mc = np.mean(eta_star * (gb @ G) - 0.5 * eta_star**2 * np.sum(gb**2, axis=1))
    assert abs(mc - decrease(eta_star)) < 0.05 * decrease(eta_star)


def test_1_6_noise_scale_estimator():
    rng = np.random.default_rng(4)
    g, G, tr_sigma = _synthetic_per_example_grads(rng)
    gt = torch.tensor(g)
    est = diagnostics.gradient_noise_scale(
        lambda idx: gt[idx].mean(dim=0), gt.shape[0], 4, 64, n_draws=20000, generator=torch.Generator().manual_seed(0)
    )
    assert abs(est["grad_sq_norm"] - G @ G) < 0.05 * (G @ G)
    assert abs(est["tr_sigma"] - tr_sigma) < 0.05 * tr_sigma
    assert abs(est["b_noise"] - tr_sigma / (G @ G)) < 0.08 * tr_sigma / (G @ G)


def test_1_7_adam_bias_correction_and_first_step():
    g = torch.tensor([[3.0, -0.002], [1e-4, -50.0]], dtype=F64)
    p = torch.zeros(2, 2, dtype=F64)
    opt = AdamW([p], lr=0.01, betas=(0.9, 0.98))
    opt.step([g])
    # (2) the first step moves every coordinate by lr, whatever the gradient scale
    assert torch.allclose(p, -0.01 * torch.sign(g), atol=1e-6)
    # (1) with a constant gradient the bias-corrected moments equal g and g^2 at every t
    for _ in range(30):
        opt.step([g])
        m_hat = opt.m[0] / (1 - opt.b1**opt.t)
        v_hat = opt.v[0] / (1 - opt.b2**opt.t)
        assert torch.allclose(m_hat, g, rtol=1e-10)
        assert torch.allclose(v_hat, g * g, rtol=1e-10)


def test_1_8_decoupled_weight_decay():
    torch.manual_seed(0)
    theta0 = torch.randn(4, 3, dtype=F64)
    g = torch.randn(4, 3, dtype=F64)
    eta, lam = 0.1, 0.3
    # plain SGD: decoupled decay == l2 penalty in the loss
    p = theta0.clone()
    SGD([p], lr=eta, momentum=0.0, weight_decay=lam).step([g])
    assert torch.allclose(p, theta0 - eta * (g + lam * theta0))
    assert torch.allclose(p, (1 - eta * lam) * theta0 - eta * g)
    # Adam: the two differ
    p_dec, p_l2 = theta0.clone(), theta0.clone()
    AdamW([p_dec], lr=eta, weight_decay=lam).step([g])
    AdamW([p_l2], lr=eta, weight_decay=0.0).step([g + lam * theta0])
    assert not torch.allclose(p_dec, p_l2, atol=1e-3)


# --------------------------------------------------------------------------- 2


def test_2_1_schedules():
    w = 0.1
    cos, lin, inv = schedules.warmup_cosine(w), schedules.warmup_linear(w), schedules.inverse_sqrt(w)
    for m in (cos, lin, inv):
        assert m(0.0) == 0.0 and math.isclose(m(w / 2), 0.5) and math.isclose(m(w), 1.0)
        vals = [m(s) for s in np.linspace(w, 1.0, 50)]
        assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))  # non-increasing after warm-up
    assert abs(cos(1.0)) < 1e-12 and abs(lin(1.0)) < 1e-12
    assert math.isclose(cos(w + (1 - w) / 2), 0.5) and math.isclose(inv(1.0), math.sqrt(w))
    assert schedules.constant()(0.37) == 1.0

    # Decaying steps beat the constant-step noise floor on a noisy quadratic.
    rng = np.random.default_rng(5)
    h, sigma, T, chains = 1.0, 1.0, 4000, 4000
    th_const = np.ones(chains)
    th_decay = np.ones(chains)
    for t in range(T):
        xi = rng.normal(size=chains) * sigma
        th_const = th_const - 0.5 * (h * th_const - xi)
        th_decay = th_decay - 0.5 / math.sqrt(t + 1) * (h * th_decay - xi)
    assert np.mean(th_decay**2) < 0.1 * np.mean(th_const**2)


# --------------------------------------------------------------------------- 3


def _is_variance(g, p):
    n = g.shape[0]
    gbar = g.mean(axis=0)
    est = g / (n * p[:, None])
    return np.sum(p * np.sum((est - gbar) ** 2, axis=1)), np.sum(p[:, None] * est, axis=0)


def test_3_1_importance_unbiased():
    rng = np.random.default_rng(6)
    g = rng.normal(size=(50, 7)) * rng.uniform(0.1, 5, size=(50, 1))
    p = rng.dirichlet(np.ones(50))
    var, mean = _is_variance(g, p)
    assert np.allclose(mean, g.mean(axis=0))
    a2 = np.sum(g**2, axis=1)
    assert math.isclose(var, np.sum(a2 / p) / 50**2 - np.sum(g.mean(axis=0) ** 2), rel_tol=1e-10)


def test_3_2_optimal_importance_distribution():
    rng = np.random.default_rng(7)
    g = rng.normal(size=(40, 5)) * rng.uniform(0.1, 5, size=(40, 1))
    a = np.linalg.norm(g, axis=1)
    p_star = a / a.sum()
    v_star, _ = _is_variance(g, p_star)
    assert math.isclose(v_star, a.mean() ** 2 - np.sum(g.mean(axis=0) ** 2), rel_tol=1e-10)
    for _ in range(500):
        v, _ = _is_variance(g, rng.dirichlet(np.ones(40) * rng.uniform(0.2, 5)))
        assert v >= v_star - 1e-12
    for _ in range(100):  # local perturbations of p* do not help either
        q = p_star * np.exp(rng.normal(size=40) * 0.05)
        assert _is_variance(g, q / q.sum())[0] >= v_star - 1e-12


def test_3_3_variance_gain():
    rng = np.random.default_rng(8)
    g = rng.normal(size=(60, 4)) * rng.uniform(0.1, 5, size=(60, 1))
    a = np.linalg.norm(g, axis=1)
    v_uniform, _ = _is_variance(g, np.full(60, 1 / 60))
    v_star, _ = _is_variance(g, a / a.sum())
    assert math.isclose(v_uniform - v_star, np.var(a), rel_tol=1e-9)
    # equal norms: nothing to gain
    g_eq = g / a[:, None]
    a_eq = np.linalg.norm(g_eq, axis=1)
    assert math.isclose(_is_variance(g_eq, np.full(60, 1 / 60))[0], _is_variance(g_eq, a_eq / a_eq.sum())[0])


def test_3_4_defensive_mixture():
    n, lam = 200, 0.25
    gen = torch.Generator().manual_seed(0)
    s = ImportanceSampler(n, 32, gen, uniform_mix=lam)
    scores = torch.rand(n, generator=gen) ** 8 + 1e-8  # deliberately extreme scores
    s.set_scores(scores, scores)
    p = s.probabilities().double().numpy()
    assert math.isclose(p.sum(), 1.0, rel_tol=1e-6)
    assert (1.0 / (n * p)).max() <= 1.0 / lam + 1e-9

    rng = np.random.default_rng(9)
    a2 = rng.uniform(0.1, 4, size=n) ** 2
    q = scores.double().numpy() / scores.double().numpy().sum()
    second = np.sum(a2 / p) / n**2
    assert second <= np.sum(a2 / q) / n**2 / (1 - lam) + 1e-12
    assert second <= np.mean(a2) / lam + 1e-12

    # the sampler's weighted mean is an unbiased estimate of the dataset mean
    values = torch.tensor(rng.normal(size=n) + 3.0)
    est = []
    for _ in range(4000):
        idx, w = s.sample(0.0)
        est.append(float((w.double() * values[idx]).mean()))
    assert abs(np.mean(est) - float(values.mean())) < 0.03


def test_3_5_logit_gradient():
    torch.manual_seed(1)
    z = torch.randn(9, 6, dtype=F64, requires_grad=True)
    y = torch.randint(0, 6, (9,))
    (grad,) = torch.autograd.grad(F.cross_entropy(z, y, reduction="sum"), z)
    expected = F.softmax(z, -1) - F.one_hot(y, 6)
    assert torch.allclose(grad, expected)
    assert torch.allclose(objectives.last_layer_grad_norm(z.detach(), y), expected.norm(dim=-1))

    # ||grad_theta loss|| <= ||J||_op * ||p - e_y|| on a small network
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 6)).double()
    x, label = torch.randn(4, dtype=F64), torch.tensor(2)
    params = list(net.parameters())
    logits = net(x)
    rows = [diagnostics.flatten(torch.autograd.grad(logits[k], params, retain_graph=True)) for k in range(6)]
    J = torch.stack(rows)  # (K, d)
    full = diagnostics.flatten(torch.autograd.grad(F.cross_entropy(logits[None], label[None]), params))
    resid = F.softmax(logits.detach(), -1) - F.one_hot(label, 6)
    assert torch.allclose(full, J.T @ resid)
    assert full.norm() <= torch.linalg.matrix_norm(J, 2) * resid.norm() + 1e-12


def test_3_6_curriculum_bias():
    rng = np.random.default_rng(10)
    n, m = 120, 45
    g = rng.normal(size=(n, 6)) * rng.uniform(0.1, 3, size=(n, 1))
    G = np.linalg.norm(g, axis=1).max()
    subset = rng.choice(n, size=m, replace=False)
    q = np.zeros(n)
    q[subset] = 1 / m
    tv = 0.5 * np.abs(q - 1 / n).sum()
    assert math.isclose(tv, 1 - m / n, rel_tol=1e-12)
    bias = np.linalg.norm(q @ g - g.mean(axis=0))
    assert bias <= 2 * G * tv + 1e-12

    # the sampler draws only from the easiest c(s) * n examples and ends unbiased
    s = CurriculumSampler(n, 64, torch.Generator().manual_seed(0), start=0.25, full_at=0.5)
    difficulty = torch.tensor(rng.permutation(n).astype(np.float32))
    s.set_scores(difficulty, difficulty)
    idx, w = s.sample(0.0)
    assert w is None and float(difficulty[idx].max()) < math.ceil(0.25 * n)
    assert math.isclose(s.competence(0.25), 0.625) and s.competence(0.5) == 1.0
    seen = torch.cat([s.sample(0.9)[0] for _ in range(50)])
    assert float(difficulty[seen].max()) > 0.9 * n  # everything is in play once c = 1


# --------------------------------------------------------------------------- 4


def test_4_2_label_smoothing_optimum():
    K, eps, y = 7, 0.1, 3
    gap = math.log(1 + K * (1 - eps) / eps)
    z = torch.zeros(1, K, dtype=F64)
    z[0, y] = gap
    z.requires_grad_(True)
    loss = F.cross_entropy(z, torch.tensor([y]), label_smoothing=eps)
    (grad,) = torch.autograd.grad(loss, z)
    assert grad.abs().max() < 1e-12  # stationary, hence (convexity) the minimiser
    # without smoothing the loss keeps falling as the gap grows
    losses = [float(F.cross_entropy(torch.eye(K, dtype=F64)[y][None] * c, torch.tensor([y]))) for c in (1, 5, 25)]
    assert losses[0] > losses[1] > losses[2] > 0


def test_4_3_distillation_gradient():
    torch.manual_seed(2)
    zs = torch.randn(5, 8, dtype=F64, requires_grad=True)
    zt = torch.randn(5, 8, dtype=F64)
    for tau in (0.5, 1.0, 4.0):
        (grad,) = torch.autograd.grad(objectives.per_example_kd(zs, zt, tau).sum(), zs)
        assert torch.allclose(grad, tau * (F.softmax(zs / tau, -1) - F.softmax(zt / tau, -1)))
    tau = 1e4
    (grad,) = torch.autograd.grad(objectives.per_example_kd(zs, zt, tau).sum(), zs)
    centred = (zs - zs.mean(-1, keepdim=True)) - (zt - zt.mean(-1, keepdim=True))
    assert torch.allclose(grad, centred.detach() / 8, atol=1e-3)


def test_4_4_smoothing_is_uniform_teacher():
    torch.manual_seed(3)
    z = torch.randn(6, 5, dtype=F64, requires_grad=True)
    y = torch.randint(0, 5, (6,))
    alpha = 0.2
    uniform_teacher = torch.zeros(6, 5, dtype=F64)
    mixed = (1 - alpha) * objectives.per_example_ce(z, y) + alpha * objectives.per_example_kd(z, uniform_teacher, 1.0)
    (g_kd,) = torch.autograd.grad(mixed.sum(), z)
    (g_ls,) = torch.autograd.grad(objectives.per_example_ce(z, y, label_smoothing=alpha).sum(), z)
    assert torch.allclose(g_kd, g_ls)


def test_4_5_sam_inner_max():
    rng = np.random.default_rng(11)
    g, rho = rng.normal(size=10), 0.3
    eps_hat = rho * g / np.linalg.norm(g)
    assert math.isclose(g @ eps_hat, rho * np.linalg.norm(g), rel_tol=1e-12)
    eps = rng.normal(size=(20000, 10))
    eps *= (rho * rng.uniform(size=(20000, 1)) ** 0.1) / np.linalg.norm(eps, axis=1, keepdims=True)
    assert (eps @ g).max() <= rho * np.linalg.norm(g) + 1e-12


def test_4_6_sam_sandwich():
    rng = np.random.default_rng(12)
    f, grad, L = _logistic_problem(rng)
    for rho in (0.05, 0.5, 2.0):
        for _ in range(20):
            th = rng.normal(size=6) * 2
            g = grad(th)
            first_order = f(th) + rho * np.linalg.norm(g)
            eps = rng.normal(size=(3000, 6))
            eps *= (rho * rng.uniform(size=(3000, 1)) ** (1 / 6)) / np.linalg.norm(eps, axis=1, keepdims=True)
            sampled_max = max(f(th + e) for e in eps[:300])
            at_eps_hat = f(th + rho * g / np.linalg.norm(g))
            # every point of the ball is below the upper bound ...
            assert sampled_max <= first_order + 0.5 * L * rho**2 + 1e-12
            # ... and the SAM point already reaches the lower bound
            assert at_eps_hat >= first_order - 0.5 * L * rho**2 - 1e-12


def test_4_7_sam_at_critical_point():
    rng = np.random.default_rng(13)
    for shift in (0.0, -3.0):  # a minimum-like and a fully concave critical point
        H, lam = _random_psd(rng, 6)
        H = H + shift * np.eye(6)
        lam_max = lam.max() + shift
        rho = 0.2
        target = 0.5 * rho**2 * max(lam_max, 0.0)
        eps = rng.normal(size=(20000, 6))
        eps *= (rho * rng.uniform(size=(20000, 1)) ** (1 / 6)) / np.linalg.norm(eps, axis=1, keepdims=True)
        vals = 0.5 * np.einsum("ti,ij,tj->t", eps, H, eps)
        assert vals.max() <= target + 1e-12
        if lam_max > 0:
            w, v = np.linalg.eigh(H)
            top = rho * v[:, -1]
            assert math.isclose(0.5 * top @ H @ top, target, rel_tol=1e-10)


# --------------------------------------------------------------------------- 5


def _stationary_chains(rng, eta, h, sigma, chains, steps):
    """Simulate theta <- (1 - eta h) theta + eta xi; returns array (steps, chains) after burn-in."""
    a = 1 - eta * h
    v = eta * sigma**2 / (h * (2 - eta * h))
    theta = rng.normal(size=chains) * math.sqrt(v)  # start in stationarity
    out = np.empty((steps, chains))
    for t in range(steps):
        out[t] = theta
        theta = a * theta + eta * sigma * rng.normal(size=chains)
    return out, a, v


def test_5_1_stationary_variance():
    rng = np.random.default_rng(14)
    for eta, h, sigma in ((0.1, 1.0, 1.0), (0.5, 2.0, 0.7), (1.5, 1.0, 1.0)):
        a, chains = 1 - eta * h, 100000
        theta = np.zeros(chains)
        for _ in range(400):
            theta = a * theta + eta * sigma * rng.normal(size=chains)
        v = eta * sigma**2 / (h * (2 - eta * h))
        assert abs(theta.var() - v) < 0.03 * v
        assert math.isclose(0.5 * h * v, eta * sigma**2 / (2 * (2 - eta * h)))


def test_5_2_tail_average_variance():
    rng = np.random.default_rng(15)
    h, sigma, k, chains = 1.0, 1.0, 200, 40000
    variances = {}
    for eta in (0.05, 0.5, 1.5):  # a in {0.95, 0.5, -0.5}
        xs, a, v = _stationary_chains(rng, eta, h, sigma, chains, k)
        avg = TailAverage(start=0.0)
        for t in range(k):
            avg.update([torch.from_numpy(xs[t])], progress=0.5)
        emp = float(avg.averaged()[0].var())
        exact = sigma**2 / (h**2 * k) - 2 * v * a * (1 - a**k) / (k**2 * (1 - a) ** 2)
        assert abs(emp - exact) < 0.04 * exact
        if a >= 0:
            assert exact <= sigma**2 / (h**2 * k)
        variances[eta] = (emp, v)
    # The last iterate's variance grows with eta; the average's barely moves.
    assert variances[1.5][1] > 50 * variances[0.05][1]
    assert variances[1.5][0] < 1.3 * variances[0.05][0]
    # the closed form of S_k used in the proof
    a, kk = 0.7, 9
    assert math.isclose(sum((kk - m) * a**m for m in range(1, kk)), a * (kk * (1 - a) - (1 - a**kk)) / (1 - a) ** 2)


def test_5_3_ema_variance():
    rng = np.random.default_rng(16)
    h, sigma, chains, steps = 1.0, 1.0, 40000, 1200
    for eta, beta in ((0.2, 0.9), (1.0, 0.95), (1.6, 0.9)):  # a in {0.8, 0, -0.6}
        xs, a, v = _stationary_chains(rng, eta, h, sigma, chains, steps)
        ema = EMA(decay=beta)
        for t in range(steps):
            ema.update([torch.from_numpy(xs[t])], progress=0.0)
        emp = float(ema.averaged()[0].var())
        exact = v * (1 - beta) / (1 + beta) * (1 + a * beta) / (1 - a * beta)
        assert abs(emp - exact) < 0.05 * exact


# --------------------------------------------------------------------------- 6


def test_6_1_hypergradient_is_derivative():
    torch.manual_seed(4)
    net = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.Tanh(), torch.nn.Linear(7, 1)).double()
    x, y = torch.randn(30, 5, dtype=F64), torch.randn(30, 1, dtype=F64)
    params = list(net.parameters())
    theta_prev = [p.detach().clone() for p in params]

    def loss():
        return F.mse_loss(net(x), y)

    u = [g.detach() for g in torch.autograd.grad(loss(), params)]

    def loss_after(eta):
        with torch.no_grad():
            for p, p0, d in zip(params, theta_prev, u):
                p.copy_(p0 - eta * d)
        return loss()

    eta, dh = 0.05, 1e-6
    numeric = (loss_after(eta + dh).item() - loss_after(eta - dh).item()) / (2 * dh)
    g_now = torch.autograd.grad(loss_after(eta), params)
    analytic = -sum(float((g * d).sum()) for g, d in zip(g_now, u))
    assert math.isclose(numeric, analytic, rel_tol=1e-5)


def test_6_2_hypergradient_quadratic():
    # Many dimensions: the hypergradient vanishes exactly at the line-search step.
    rng = np.random.default_rng(17)
    H, _ = _random_psd(rng, 6, 0.3, 4.0)
    theta = rng.normal(size=6)
    g = H @ theta
    eta_ls = (g @ g) / (g @ H @ g)

    def dphi(eta):
        return -(H @ (theta - eta * g)) @ g

    assert abs(dphi(eta_ls)) < 1e-12
    assert dphi(0.5 * eta_ls) < 0 < dphi(1.5 * eta_ls)

    # One dimension: the additive rule contracts |eta - 1/h| exactly as stated.
    h, kappa = 2.0, 0.02
    hyper = HypergradientLR(lr=0.05, kappa=kappa, mode="additive")
    theta_prev, eta = 1.0, hyper.lr
    for _ in range(200):
        u_prev = torch.tensor([h * theta_prev])
        theta_now = theta_prev - eta * float(u_prev)
        new_eta = hyper.update([torch.tensor([h * theta_now])], [u_prev])
        predicted = 1 / h + (eta - 1 / h) * (1 - kappa * h**3 * theta_prev**2)
        assert math.isclose(new_eta, predicted, rel_tol=1e-6, abs_tol=1e-9)
        assert abs(new_eta - 1 / h) <= abs(eta - 1 / h) + 1e-12
        eta, theta_prev = new_eta, 1.0  # restart from theta = 1 so the signal never dies out
    assert abs(eta - 1 / h) < 1e-3

    # The multiplicative rule moves the same way.
    for start, direction in ((0.1, 1), (0.9, -1)):
        hyper = HypergradientLR(lr=start, kappa=0.1, mode="multiplicative")
        u_prev = torch.tensor([h * 1.0])
        g_now = torch.tensor([h * (1.0 - start * h)])
        assert (hyper.update([g_now], [u_prev]) - start) * direction > 0


class _FakeBudget:
    def __init__(self):
        self.spent = 0.0


class _FakeTrainer:
    """A stand-in with a prescribed loss curve l(b) = nu + gamma(b) * wobble."""

    def __init__(self, nu, wobble, gamma):
        self.nu, self.wobble, self.gamma, self.budget = nu, wobble, gamma, _FakeBudget()

    def run(self, until):
        self.budget.spent = until
        return {"val_loss": self.nu + self.gamma(until) * self.wobble}


def test_6_3_halving_budget():
    R = 1000.0
    assert math.isclose(halving_budget(16, R, 2), 3 * R)
    for r, J in ((2, 5), (3, 3), (4, 2)):
        assert math.isclose(halving_budget(r**J, R, r), R * (1 + J * (1 - 1 / r)))

    class R_:  # minimal recipe stand-in
        def __init__(self, i):
            self.name = f"r{i}"

    recipes = [R_(i) for i in range(16)]
    res = successive_halving(
        recipes, lambda r: _FakeTrainer(float(r.name[1:]), 0.0, lambda b: 0.0), R, 2, "val_loss", higher_is_better=False
    )
    assert math.isclose(res.total_spent, 3 * R)
    assert res.best.name == "r0"


def test_6_4_halving_survival():
    class R_:
        def __init__(self, i):
            self.name = f"r{i}"

    rng = np.random.default_rng(18)
    n, R = 8, 800.0
    recipes = [R_(i) for i in range(n)]

    def gamma(b):
        return 20.0 / b  # shrinking envelope; first rung has b = 100, gamma = 0.2

    # Condition holds: every rival is more than 2*gamma(b) = 0.4 worse at the first rung.
    nus = [0.0] + [0.5 + 0.1 * i for i in range(1, n)]
    for _ in range(50):
        wob = rng.uniform(-1, 1, size=n)
        res = successive_halving(
            recipes, lambda r: _FakeTrainer(nus[int(r.name[1:])], wob[int(r.name[1:])], gamma), R, 2, "val_loss", False
        )
        assert res.best.name == "r0"

    # Condition fails: rivals within 2*gamma and an unlucky start. The best recipe is lost.
    nus = [0.0] + [0.05] * (n - 1)
    wob = np.array([1.0] + [-1.0] * (n - 1))
    res = successive_halving(
        recipes, lambda r: _FakeTrainer(nus[int(r.name[1:])], wob[int(r.name[1:])], gamma), R, 2, "val_loss", False
    )
    assert res.best.name != "r0"


# --------------------------------------------------------------------------- 7


def test_7_1_donsker_varadhan():
    rng = np.random.default_rng(19)
    for _ in range(200):
        k = 12
        P, Q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        phi = rng.normal(size=k) * 3
        kl = np.sum(Q * np.log(Q / P))
        assert Q @ phi <= kl + np.log(P @ np.exp(phi)) + 1e-12
        gibbs = P * np.exp(phi) / (P @ np.exp(phi))  # equality at the Gibbs measure
        assert math.isclose(gibbs @ phi, np.sum(gibbs * np.log(gibbs / P)) + np.log(P @ np.exp(phi)), rel_tol=1e-9)


def test_7_2_hoeffding_lemma():
    rng = np.random.default_rng(20)
    for _ in range(300):
        k = int(rng.integers(2, 8))
        support = np.sort(rng.uniform(-2, 3, size=k))
        prob = rng.dirichlet(np.ones(k))
        width = support[-1] - support[0]
        mean = prob @ support
        for s in (-6.0, -1.0, 0.3, 2.0, 8.0):
            mgf = prob @ np.exp(s * (support - mean))
            assert mgf <= math.exp(s**2 * width**2 / 8) * (1 + 1e-12)


def test_7_3_pac_bayes_bound():
    rng = np.random.default_rng(21)
    K, n, delta, trials = 50, 200, 0.05, 3000
    true_risk = rng.uniform(0.1, 0.6, size=K)
    prior = np.full(K, 1 / K)
    lam = math.sqrt(8 * n * math.log(K / delta))  # fixed before any data is drawn
    violations, slack = 0, []
    for _ in range(trials):
        emp = rng.binomial(n, true_risk) / n
        for Q in (
            np.eye(K)[emp.argmin()],  # point mass on the empirical-risk minimiser
            (lambda w: w / w.sum())(prior * np.exp(-lam * (emp - emp.min()))),  # Gibbs posterior
        ):
            support = Q > 0
            kl = np.sum(Q[support] * np.log(Q[support] / prior[support]))
            bound = Q @ emp + lam / (8 * n) + (kl + math.log(1 / delta)) / lam
            violations += (Q @ true_risk) > bound
            slack.append(bound - Q @ true_risk)
    assert violations / (2 * trials) <= delta
    assert np.mean(slack) < 0.25  # informative, not vacuous, in this small setting


def test_7_4_gaussian_kl_and_smoothing():
    torch.manual_seed(5)
    d, s = 6, 0.3
    mu0, mu1 = torch.randn(d, dtype=F64), torch.randn(d, dtype=F64)
    P = torch.distributions.MultivariateNormal(mu0, s**2 * torch.eye(d, dtype=F64))
    Q = torch.distributions.MultivariateNormal(mu1, s**2 * torch.eye(d, dtype=F64))
    kl = float(torch.distributions.kl_divergence(Q, P))
    assert math.isclose(kl, float((mu1 - mu0).pow(2).sum()) / (2 * s**2), rel_tol=1e-10)

    # E r(theta + eps) = r(theta) + s^2/2 tr(A) exactly for a quadratic (M = 0)
    A = torch.randn(d, d, dtype=F64)
    A = A + A.T
    b = torch.randn(d, dtype=F64)

    def r(x):
        return 0.5 * torch.einsum("...i,ij,...j->...", x, A, x) + x @ b

    eps = s * torch.randn(400000, d, dtype=F64)
    smoothed = float(r(mu1 + eps).mean())
    assert abs(smoothed - (float(r(mu1)) + 0.5 * s**2 * float(torch.trace(A)))) < 0.02
    # the moment bound used for the remainder
    assert float(eps.norm(dim=1).pow(3).mean()) <= s**3 * (d + 2) ** 1.5


def test_7_5_hutchinson_and_power_iteration():
    torch.manual_seed(6)
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)).double()
    x, y = torch.randn(40, 3, dtype=F64), torch.randn(40, 1, dtype=F64)
    params = list(net.parameters())
    sizes = [p.numel() for p in params]

    def loss():
        return F.mse_loss(net(x), y)

    def loss_flat(flat):
        chunks = torch.split(flat, sizes)
        w1, b1, w2, b2 = [c.reshape(p.shape) for c, p in zip(chunks, params)]
        return F.mse_loss(torch.tanh(x @ w1.T + b1) @ w2.T + b2, y)

    H = torch.autograd.functional.hessian(loss_flat, diagnostics.flatten([p.detach() for p in params]))
    eig = torch.linalg.eigvalsh(H)
    top = eig[eig.abs().argmax()]
    assert math.isclose(diagnostics.top_hessian_eigenvalue(loss, params, iters=300), float(top), rel_tol=1e-3)
    est = diagnostics.hutchinson_trace(loss, params, n_samples=3000)
    assert abs(est - float(torch.trace(H))) < 0.1 * abs(float(torch.trace(H)))

    # hvp agrees with the explicit Hessian
    v = [torch.randn(p.shape, dtype=F64) for p in params]
    hv = diagnostics.flatten(diagnostics.hvp(loss, params, v))
    assert torch.allclose(hv, H @ diagnostics.flatten(v), atol=1e-10)


# --------------------------------------------------------------------------- 8


def test_8_3_fourier_readout():
    from trainlab.planted import best_frequencies, margin, readout

    for p in (7, 11, 53, 97):
        for K in ((1,), (1, 2), tuple(range(1, (p - 1) // 2 + 1))):
            s = readout(K, p)
            assert math.isclose(s[0], len(K)) and margin(K, p) > 0
            a, b = 5, p - 2
            scores = [np.sum(np.cos(2 * np.pi * np.array(K) * (a + b - c) / p)) for c in range(p)]
            best = int(np.argmax(scores))
            assert best == (a + b) % p
            assert scores[best] - max(v for c, v in enumerate(scores) if c != best) >= margin(K, p) - 1e-9
    K = best_frequencies(53, 4)
    assert all(margin(K, 53) >= margin(other, 53) for other in ((1, 2, 3, 4), (3, 9, 14, 20), (5, 11, 17, 23)))
    # for a composite modulus the argument fails: a frequency sharing a factor has a second peak
    assert margin((3,), 9) < 1e-12


def test_8_4_gelu_product():
    from trainlab.planted import GELU_EVEN, even_gelu_product, product_error_bound

    u = torch.linspace(-1, 1, 2001, dtype=F64)
    g = F.gelu(u) + F.gelu(-u)
    assert torch.allclose(g, u * torch.erf(u / math.sqrt(2)), atol=1e-12)
    assert bool(((g / GELU_EVEN - u**2).abs() <= u**4 / 6 + 1e-12).all())
    grid = torch.linspace(-1, 1, 201, dtype=F64)
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    for eps in (0.5, 0.3, 0.1, 0.03):
        err = (even_gelu_product(X, Y, eps) - X * Y).abs().max()
        assert float(err) <= product_error_bound(eps)
        assert float(err) > 0.2 * product_error_bound(eps)  # the bound has the right order


def test_8_5_construction_error_bound():
    from trainlab import fourier_solution, full_table, modular_arithmetic
    from trainlab.planted import logit_error_bound, margin, readout

    for p, eps in ((11, 0.1), (53, 0.1), (53, 0.3)):
        cfg = modular_arithmetic(p=p).model_config()
        model = fourier_solution(cfg, p, eps=eps)
        K = model.planted["freqs"]
        E = logit_error_bound(len(K), eps)
        assert 2 * E < margin(K, p)
        x, y = full_table(p)
        with torch.no_grad():
            z = model(x).double()
        assert float(z[:, p:].abs().max()) == 0.0  # non-number classes have logit exactly 0
        s = torch.tensor(readout(K, p))
        ideal = s[(y[:, None] - torch.arange(p)[None, :]) % p]
        # S is the per-input positive scale of Theorem 8.5; recover it by least squares
        S = (z[:, :p] * ideal).sum(1, keepdim=True) / (ideal * ideal).sum(1, keepdim=True)
        assert bool((S > 0).all())
        assert float((z[:, :p] / S - ideal).abs().max()) <= E
    with pytest.raises(ValueError):  # eps too large for the margin: the theorem's condition is enforced
        fourier_solution(modular_arithmetic(p=97).model_config(), 97, freqs=(1, 2, 3, 4), eps=0.5)


def test_8_6_certificate():
    from trainlab import exhaustive_check, fourier_solution, modular_arithmetic, num_parameters

    task = modular_arithmetic(p=53, train_frac=0.4)
    witness = fourier_solution(task.model_config(), 53)  # the benchmark architecture, untouched
    assert num_parameters(witness) == 107392
    check = exhaustive_check(witness, 53)
    assert check["inputs"] == 53 * 53 and check["errors"] == 0 and check["accuracy"] == 1.0
    assert check["min_logit_gap"] >= 20.0
    assert witness.planted["freqs"] == (2, 12, 21, 26)
    for p in (7, 11, 97):  # the construction is general, not tuned to one modulus
        assert exhaustive_check(fourier_solution(modular_arithmetic(p=p).model_config(), p), p)["errors"] == 0
    # an untrained network is nowhere near: the check is not vacuous
    from trainlab import build_model

    assert exhaustive_check(build_model(task.model_config(), 0), 53)["accuracy"] < 0.1


# --------------------------------------------------------------------------- 9


def test_9_1_grid_decomposition():
    from trainlab.analysis import two_way_decomposition

    rng = np.random.default_rng(22)
    for shape in ((4, 14, 3), (2, 2, 2), (5, 3, 7)):
        y = rng.normal(size=shape) + rng.normal(size=(shape[0], 1, 1)) * 2 + rng.normal(size=(1, shape[1], 1))
        d = two_way_decomposition(y)
        parts = sum(d[k]["ss"] for k in ("architecture", "recipe", "interaction", "seed"))
        assert math.isclose(parts, d["total"]["ss"], rel_tol=1e-10)
        assert math.isclose(d["total"]["ss"], np.sum((y - y.mean()) ** 2), rel_tol=1e-10)
        assert sum(d[k]["df"] for k in ("architecture", "recipe", "interaction", "seed")) == y.size - 1
    # a grid that depends on the recipe only puts everything in the recipe term
    y = np.tile(rng.normal(size=(1, 6, 1)), (3, 1, 4))
    d = two_way_decomposition(y)
    assert math.isclose(d["recipe"]["share"], 1.0) and d["architecture"]["ss"] < 1e-20 and d["seed"]["ss"] < 1e-20
    # and an additive grid has no interaction
    y = rng.normal(size=(3, 1, 1)) + rng.normal(size=(1, 6, 1)) + np.zeros((3, 6, 4))
    assert two_way_decomposition(y)["interaction"]["ss"] < 1e-20


def test_9_2_noise_correction():
    from trainlab.analysis import two_way_decomposition

    rng = np.random.default_rng(23)
    A, R, S, trials = 4, 14, 3, 4000
    alpha = np.array([0.3, -0.1, -0.1, -0.1])[:, None]
    beta = rng.normal(size=(1, R)) * 0.2
    beta -= beta.mean()
    sigma = rng.uniform(0.05, 0.6, size=(A, R))  # unequal noise from cell to cell
    sbar2 = np.mean(sigma**2)
    acc = {k: [] for k in ("architecture", "recipe", "interaction", "seed")}
    corr = {k: [] for k in ("architecture", "recipe", "interaction")}
    total = []
    for _ in range(trials):
        y = (alpha + beta)[:, :, None] + sigma[:, :, None] * rng.normal(size=(A, R, S))
        d = two_way_decomposition(y)
        ms = d["seed"]["ss"] / d["seed"]["df"]
        for k in acc:
            acc[k].append(d[k]["ss"])
        for k in corr:
            corr[k].append(d[k]["ss"] - d[k]["df"] * ms)
        total.append(d["total"]["ss"])
    true = {"architecture": R * S * np.sum(alpha**2), "recipe": A * S * np.sum(beta**2), "interaction": 0.0}
    df = {"architecture": A - 1, "recipe": R - 1, "interaction": (A - 1) * (R - 1)}
    for k in corr:
        assert abs(np.mean(acc[k]) - (true[k] + df[k] * sbar2)) < 0.03 * (true[k] + df[k] * sbar2)  # the formula
        assert abs(np.mean(corr[k]) - true[k]) < 0.03 * max(true[k], 1.0)  # the correction is unbiased
    assert abs(np.mean(acc["seed"]) - A * R * (S - 1) * sbar2) < 0.02 * A * R * (S - 1) * sbar2
    # pure noise: each source gets its chance share df / (N - 1) on average
    shares = {k: [] for k in df}
    for _ in range(trials):
        d = two_way_decomposition(rng.normal(size=(A, R, S)))
        for k in df:
            shares[k].append(d[k]["ss"] / d["total"]["ss"])
            assert math.isclose(d[k]["chance_share"], df[k] / (A * R * S - 1))
    for k in df:
        assert abs(np.mean(shares[k]) - df[k] / (A * R * S - 1)) < 0.01


def test_9_3_architecture_effect_identity():
    from trainlab.analysis import tuned_comparison

    rng = np.random.default_rng(24)
    # the identity itself, on arbitrary numbers
    for _ in range(100):
        rf_a, rf_b, g_a, g_b = rng.uniform(0, 0.3, size=4)
        assert math.isclose((rf_a + g_a) - (rf_b + g_b), (rf_a - rf_b) + (g_a - g_b), abs_tol=1e-12)
    # selection uses validation only: a recipe that looks best on test but not on validation is not picked
    val = np.zeros((2, 3, 2))
    test = np.zeros((2, 3, 2))
    val[0, 1], test[0, 1], test[0, 2] = 0.9, 0.7, 0.95
    val[1, 0], test[1, 0] = 0.8, 0.6
    out = tuned_comparison(val, test)
    assert out["selected_recipe"] == [1, 0]
    assert np.allclose(out["tuned_test"], [0.7, 0.6])
    assert math.isclose(out["architecture_spread_at_tuned_recipe"], 0.1)
    assert np.allclose(out["recipe_spread_within_architecture"], [0.7, 0.6])
