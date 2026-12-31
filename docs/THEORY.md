# Theory: the mathematics of training procedures

This document states and proves every result the code relies on. Each result names the
code that implements it and the test that checks it numerically
(`tests/test_theory.py`). A typeset copy is in [`THEORY.pdf`](THEORY.pdf).

**Contents**

0. [The claim, stated precisely](#0-the-claim-stated-precisely)
1. [Update rules](#1-update-rules)
2. [Schedules](#2-schedules)
3. [Data order](#3-data-order)
4. [Objectives](#4-objectives)
5. [Iterate averaging](#5-iterate-averaging)
6. [Learning the procedure](#6-learning-the-procedure)
7. [Generalisation](#7-generalisation)
8. [A certificate: what the architecture can represent](#8-a-certificate-what-the-architecture-can-represent)
9. [Architecture against recipe](#9-architecture-against-recipe)
10. [What the theory does not say](#10-what-the-theory-does-not-say)
11. [References](#11-references)

**Notation.** Parameters $`\theta \in \mathbb{R}^d`$. Training set of $`n`$ examples with
per-example losses $`f_i`$ and training objective $`f(\theta) = \frac1n \sum_{i=1}^n f_i(\theta)`$.
$`\lVert\cdot\rVert`$ is the Euclidean norm and $`\langle\cdot,\cdot\rangle`$ its inner product.
A function $`f`$ is *$`L`$-smooth* if it is differentiable and
$`\lVert \nabla f(x) - \nabla f(y) \rVert \le L \lVert x - y \rVert`$ for all $`x, y`$.
$`\eta`$ is a step size, $`B`$ a batch size, $`\mathbb{E}`$ an expectation,
$`\mathcal{F}_t`$ the history of the run up to step $`t`$.

---

## 0. The claim, stated precisely

Let $`\mathcal{D}`$ be the data distribution over pairs $`(x, y)`$ and $`\ell`$ a loss. An
*architecture* is a parametric family $`\lbrace h_\theta : \theta \in \mathbb{R}^d \rbrace`$. Define

```math
R(\theta) = \mathbb{E}_{(x,y)\sim\mathcal{D}}\, \ell(h_\theta(x), y), \qquad
r(\theta) = \frac1n \sum_{i=1}^n \ell(h_\theta(x_i), y_i), \qquad
R_{\mathcal F} = \inf_\theta R(\theta), \qquad
R^\star = \inf_{h} \mathbb{E}\,\ell(h(x), y),
```

the population risk, the empirical risk on a sample $`S`$, the best risk the architecture can
represent, and the best risk of any predictor. A *training procedure* is a (possibly
randomised) map $`\mathcal{A} : (S, \theta_0, \text{budget}) \mapsto \hat\theta`$.

### Proposition 0.1 (error decomposition)

For any $`\hat\theta`$ and any reference point $`\theta^\circ`$,

```math
R(\hat\theta) - R^\star
= \underbrace{R_{\mathcal F} - R^\star}_{\text{approximation: architecture only}}
+ \underbrace{R(\hat\theta) - R_{\mathcal F}}_{\text{training gap}},
```

```math
R(\hat\theta) - R(\theta^\circ)
= \underbrace{R(\hat\theta) - r(\hat\theta)}_{\text{generalisation gap}}
+ \underbrace{r(\hat\theta) - r(\theta^\circ)}_{\text{optimisation gap}}
+ \underbrace{r(\theta^\circ) - R(\theta^\circ)}_{\text{sampling fluctuation}} .
```

*Proof.* Both right-hand sides telescope. $`\square`$

The architecture enters the first line only through $`R_{\mathcal F}`$. Everything else is
decided by $`\mathcal{A}`$: how well it optimises (second term of the second line) and which of
the many low-loss points it selects (first term). The hypothesis this repository is built
around is

> **(H)** For current networks the approximation term is small compared with the training gap.

### Corollary 0.2 (recipe spread lower-bounds the training gap)

Let $`\mathcal{A}`$ and $`\mathcal{A}'`$ be two training procedures applied to the same architecture,
with outputs $`\hat\theta`$ and $`\hat\theta'`$. Then

```math
R(\hat\theta) - R_{\mathcal F} \;\ge\; R(\hat\theta) - R(\hat\theta').
```

*Proof.* $`R(\hat\theta') \ge \inf_\theta R(\theta) = R_{\mathcal F}`$. $`\square`$

This is what the benchmark measures. $`R_{\mathcal F}`$ is unknown, but it is the same number for
every recipe because the architecture is frozen. So a measured test-risk difference between
two recipes is a certified lower bound on what the worse recipe loses *to training alone*,
up to test-set estimation error. With $`m`$ test examples and a loss in $`[0,1]`$, Hoeffding's
inequality gives each test estimate an error of at most $`\sqrt{\log(2/\delta)/(2m)}`$ with
probability $`1-\delta`$.

*Implemented in* `scripts/run_benchmark.py` (the "spread" line of the results).

---

## 1. Update rules

*Code:* `trainlab/optim.py`.

### Lemma 1.1 (descent lemma)

If $`f`$ is $`L`$-smooth then for all $`x, y`$

```math
\left| f(y) - f(x) - \langle \nabla f(x), y - x \rangle \right| \le \frac{L}{2} \lVert y - x \rVert^2 .
```

*Proof.* By the fundamental theorem of calculus along the segment from $`x`$ to $`y`$,

```math
f(y) - f(x) - \langle \nabla f(x), y-x \rangle
= \int_0^1 \langle \nabla f(x + t(y-x)) - \nabla f(x),\, y - x \rangle \, dt .
```

By Cauchy-Schwarz and smoothness the integrand is at most $`L t \lVert y-x \rVert^2`$ in absolute
value, and $`\int_0^1 L t\, dt = L/2`$. $`\square`$

*Checked by* `test_1_1_descent_lemma`.

### Proposition 1.2 (stability threshold of gradient descent)

Let $`f(\theta) = \frac12 \theta^\top H \theta`$ with $`H`$ symmetric positive semi-definite and
largest eigenvalue $`\lambda_{\max} > 0`$. Gradient descent
$`\theta_{t+1} = \theta_t - \eta \nabla f(\theta_t)`$ drives $`f(\theta_t) \to 0`$ from every
starting point if and only if $`0 < \eta < 2/\lambda_{\max}`$. If $`\eta > 2/\lambda_{\max}`$, then
$`f(\theta_t) \to \infty`$ from every starting point with a non-zero component along the top
eigenvector.

*Proof.* Write $`H = \sum_i \lambda_i v_i v_i^\top`$ with orthonormal $`v_i`$ and
$`c_i(t) = \langle v_i, \theta_t \rangle`$. Since $`\theta_{t+1} = (I - \eta H)\theta_t`$,

```math
c_i(t) = (1 - \eta\lambda_i)^t \, c_i(0), \qquad
f(\theta_t) = \frac12 \sum_i \lambda_i (1 - \eta\lambda_i)^{2t} c_i(0)^2 .
```

Terms with $`\lambda_i = 0`$ contribute nothing. For $`\lambda_i > 0`$ the factor
$`|1 - \eta\lambda_i|`$ is below 1 exactly when $`0 < \eta < 2/\lambda_i`$; this holds for all $`i`$
exactly when $`\eta < 2/\lambda_{\max}`$. If $`\eta > 2/\lambda_{\max}`$ then
$`|1 - \eta\lambda_{\max}| > 1`$ and the top term grows geometrically whenever its initial
coefficient is non-zero. $`\square`$

This is why `Trainer.diagnose` reports $`\lambda_{\max}`$: the step size is safe only below
$`2/\lambda_{\max}`$, and curvature is usually highest early in training, which is the
argument for warm-up (section 2).

*Checked by* `test_1_2_gd_stability_threshold`.

### Theorem 1.3 (stochastic gradient descent with biased gradients)

Let $`f`$ be $`L`$-smooth and bounded below by $`f^\star`$. Run
$`\theta_{t+1} = \theta_t - \eta\, g_t`$ where

```math
g_t = \nabla f(\theta_t) + b_t + \xi_t, \qquad
\mathbb{E}[\xi_t \mid \mathcal{F}_t] = 0, \qquad
\mathbb{E}[\lVert \xi_t \rVert^2 \mid \mathcal{F}_t] \le \sigma^2 ,
```

with the bias $`b_t`$ determined by $`\mathcal{F}_t`$. If $`0 < \eta \le 1/L`$ then

```math
\frac1T \sum_{t=0}^{T-1} \mathbb{E} \lVert \nabla f(\theta_t) \rVert^2
\;\le\; \frac{2\,(f(\theta_0) - f^\star)}{\eta T}
\;+\; \eta L \sigma^2
\;+\; \frac1T \sum_{t=0}^{T-1} \mathbb{E} \lVert b_t \rVert^2 .
```

*Proof.* Write $`\nabla_t = \nabla f(\theta_t)`$. Lemma 1.1 with $`y = \theta_{t+1}`$, $`x = \theta_t`$ gives

```math
f(\theta_{t+1}) \le f(\theta_t) - \eta \langle \nabla_t, g_t \rangle + \frac{L\eta^2}{2} \lVert g_t \rVert^2 .
```

Take the expectation conditional on $`\mathcal{F}_t`$. Because $`\xi_t`$ has conditional mean zero,
$`\mathbb{E}[g_t \mid \mathcal{F}_t] = \nabla_t + b_t`$ and
$`\mathbb{E}[\lVert g_t \rVert^2 \mid \mathcal{F}_t] = \lVert \nabla_t + b_t \rVert^2 + \mathbb{E}[\lVert \xi_t \rVert^2 \mid \mathcal{F}_t] \le \lVert \nabla_t + b_t \rVert^2 + \sigma^2`$. Using $`L\eta \le 1`$,

```math
\mathbb{E}[f(\theta_{t+1}) \mid \mathcal{F}_t]
\le f(\theta_t) + \frac{\eta}{2}\Big( \lVert \nabla_t + b_t \rVert^2 - 2\langle \nabla_t, \nabla_t + b_t \rangle \Big) + \frac{L\eta^2\sigma^2}{2}.
```

Expanding the square, $`\lVert \nabla_t + b_t \rVert^2 - 2\langle \nabla_t, \nabla_t + b_t\rangle = \lVert b_t \rVert^2 - \lVert \nabla_t \rVert^2`$. Hence

```math
\frac{\eta}{2} \lVert \nabla_t \rVert^2
\le f(\theta_t) - \mathbb{E}[f(\theta_{t+1}) \mid \mathcal{F}_t] + \frac{\eta}{2}\lVert b_t \rVert^2 + \frac{L\eta^2\sigma^2}{2}.
```

Take total expectations, sum over $`t = 0, \dots, T-1`$ (the $`f`$ terms telescope and
$`\mathbb{E} f(\theta_T) \ge f^\star`$), and divide by $`\eta T / 2`$. $`\square`$

The three terms are: forgetting the starting point, the noise floor, and the price of bias.
Sections 3 and 4 reuse this theorem by bounding $`b_t`$ for curricula and for
sharpness-aware training.

*Checked by* `test_1_3_biased_sgd_bound`.

### Corollary 1.4 (rate for unbiased SGD)

With $`b_t = 0`$, $`\Delta = f(\theta_0) - f^\star`$ and
$`\eta = \min\lbrace 1/L,\ \sqrt{2\Delta / (L T \sigma^2)} \rbrace`$,

```math
\min_{t < T} \mathbb{E} \lVert \nabla f(\theta_t) \rVert^2
\;\le\; \frac{2L\Delta}{T} + 2\sqrt{\frac{2 \Delta L \sigma^2}{T}} .
```

*Proof.* The minimum is at most the average, so Theorem 1.3 applies.
If $`\eta = \sqrt{2\Delta/(LT\sigma^2)}`$, both terms of the bound equal
$`\sqrt{2\Delta L\sigma^2/T}`$. If $`\eta = 1/L`$, then $`1/L \le \sqrt{2\Delta/(LT\sigma^2)}`$, that
is $`\sigma^2 \le 2L\Delta/T`$; the bound is $`2L\Delta/T + \sigma^2`$ and
$`\sigma^2 = \sqrt{\sigma^2 \cdot \sigma^2} \le \sqrt{2 \Delta L \sigma^2 / T}`$. $`\square`$

### Proposition 1.5 (noise-optimal step size and the noise scale)

Let $`G = \nabla f(\theta)`$ and let $`\Sigma`$ be the covariance of the per-example gradient
$`\nabla f_I(\theta)`$ for $`I`$ uniform on $`\lbrace 1..n \rbrace`$. Let $`g_B`$ be the mean gradient of a batch
of $`B`$ examples drawn independently with replacement. Define the *noise scale*
$`B_{\text{noise}} = \operatorname{tr}\Sigma / \lVert G \rVert^2`$. If $`f`$ is $`L`$-smooth, the guaranteed
expected decrease of one step,

```math
f(\theta) - \mathbb{E} f(\theta - \eta g_B) \;\ge\; \eta \lVert G \rVert^2 - \frac{L \eta^2}{2}\Big( \lVert G \rVert^2 + \frac{\operatorname{tr}\Sigma}{B} \Big),
```

is maximised at

```math
\eta^\star = \frac{1}{L} \cdot \frac{1}{1 + B_{\text{noise}}/B},
\qquad\text{where it equals}\qquad
\frac{\lVert G \rVert^2}{2L} \cdot \frac{1}{1 + B_{\text{noise}}/B}.
```

*Proof.* $`\mathbb{E} g_B = G`$, and since the $`B`$ draws are independent,
$`\mathbb{E} \lVert g_B - G \rVert^2 = \operatorname{tr}\Sigma / B`$, so
$`\mathbb{E}\lVert g_B \rVert^2 = \lVert G \rVert^2 + \operatorname{tr}\Sigma/B`$. Taking expectations in
Lemma 1.1 gives the displayed inequality. Its right-hand side is a concave quadratic
$`\eta a - \eta^2 c/2`$ with $`a = \lVert G \rVert^2`$ and $`c = L(\lVert G \rVert^2 + \operatorname{tr}\Sigma/B)`$,
maximised at $`\eta = a/c`$ with value $`a^2/(2c)`$. $`\square`$

Two readings. When $`B \ll B_{\text{noise}}`$, $`\eta^\star \approx B / (L B_{\text{noise}})`$: the
step size should scale linearly with the batch size. And the guaranteed decrease *per
example processed* is $`\frac{\lVert G \rVert^2}{2L} \cdot \frac{1}{B + B_{\text{noise}}}`$, which falls
once $`B`$ exceeds $`B_{\text{noise}}`$: larger batches then buy little.

*Implemented in* `diagnostics.noise_optimal_lr`. *Checked by* `test_1_5_noise_optimal_step`.

### Proposition 1.6 (estimating the noise scale from two batch sizes)

With the notation of 1.5 and batch sizes $`B_1 < B_2`$, the estimators

```math
\widehat{\lVert G \rVert^2} = \frac{B_2 \lVert g_{B_2} \rVert^2 - B_1 \lVert g_{B_1} \rVert^2}{B_2 - B_1},
\qquad
\widehat{\operatorname{tr}\Sigma} = \frac{\lVert g_{B_1} \rVert^2 - \lVert g_{B_2} \rVert^2}{1/B_1 - 1/B_2}
```

are unbiased for $`\lVert G \rVert^2`$ and $`\operatorname{tr}\Sigma`$.

*Proof.* Substitute $`\mathbb{E}\lVert g_B \rVert^2 = \lVert G \rVert^2 + \operatorname{tr}\Sigma/B`$ from the
proof of 1.5: the first numerator has expectation $`(B_2 - B_1)\lVert G \rVert^2`$ and the second
$`(1/B_1 - 1/B_2)\operatorname{tr}\Sigma`$. $`\square`$

*Implemented in* `diagnostics.gradient_noise_scale`. *Checked by* `test_1_6_noise_scale_estimator`.

### Proposition 1.7 (Adam: bias correction and the first step)

Adam keeps $`m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t`$ and
$`v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2`$ (coordinate-wise square), with $`m_0 = v_0 = 0`$,
and updates with $`u_t = \hat m_t / (\sqrt{\hat v_t} + \epsilon)`$ where
$`\hat m_t = m_t / (1-\beta_1^t)`$, $`\hat v_t = v_t/(1-\beta_2^t)`$.

1. If $`\mathbb{E} g_s = \bar g`$ for all $`s \le t`$ then $`\mathbb{E} \hat m_t = \bar g`$; likewise
   $`\mathbb{E}\hat v_t = \mathbb{E} g^2`$ when $`\mathbb{E} g_s^2`$ is constant in $`s`$.
2. The first update is $`u_1 = g_1 / (|g_1| + \epsilon)`$ coordinate-wise: each coordinate moves
   by (almost exactly) $`\eta`$, whatever the scale of the gradient.

*Proof.* Unrolling the recursion, $`m_t = (1-\beta_1)\sum_{s=1}^{t} \beta_1^{t-s} g_s`$, so
$`\mathbb{E} m_t = \bar g\,(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^j = \bar g\,(1-\beta_1^t)`$; divide by
$`1-\beta_1^t`$. The same computation applies to $`v_t`$. For (2), $`m_1 = (1-\beta_1) g_1`$ and
$`v_1 = (1-\beta_2) g_1^2`$, so $`\hat m_1 = g_1`$ and $`\hat v_1 = g_1^2`$. $`\square`$

Part 2 says Adam's first steps are sign steps of full size $`\eta`$ in every coordinate, the
second reason (with 1.2) for warm-up.

*Implemented in* `optim.AdamW`. *Checked by* `test_1_7_adam_bias_correction_and_first_step`.

### Proposition 1.8 (weight decay: coupled versus decoupled)

For plain SGD, an $`\ell_2`$ penalty $`\frac{\lambda}{2}\lVert\theta\rVert^2`$ added to the loss and
*decoupled* decay $`\theta \leftarrow (1 - \eta\lambda)\theta - \eta \nabla f(\theta)`$ are the same
update. For Adam they differ: a penalty inside the loss is divided by $`\sqrt{\hat v_t}`$
coordinate-wise, so coordinates with large gradients are regularised less.

*Proof.* $`\theta - \eta(\nabla f(\theta) + \lambda\theta) = (1-\eta\lambda)\theta - \eta\nabla f(\theta)`$.
For Adam, the penalised gradient $`g + \lambda\theta`$ enters $`\hat m`$ and is rescaled by
$`1/(\sqrt{\hat v}+\epsilon)`$, while the decoupled rule adds $`\lambda\theta`$ after the rescaling. $`\square`$

`trainlab` always uses the decoupled form,
$`\theta_{t+1} = \theta_t - \eta_t (u_t + \lambda\theta_t)`$, on matrices and embeddings.

*Checked by* `test_1_8_decoupled_weight_decay`.

---

## 2. Schedules

*Code:* `trainlab/schedules.py`. A schedule is a multiplier $`m(s)`$ of the base step size, where
$`s \in [0,1]`$ is the **fraction of the compute budget spent**, not the step count. A recipe
whose steps cost twice as much (section 4, SAM) therefore still traverses its whole schedule.
With warm-up fraction $`w`$ and $`u = (s - w)/(1 - w)`$:

```math
m_{\text{cosine}}(s) = \begin{cases} s/w & s < w \\ \tfrac12 (1 + \cos \pi u) & s \ge w \end{cases}
\qquad
m_{\text{linear}}(s) = \begin{cases} s/w & s < w \\ 1 - u & s \ge w \end{cases}
\qquad
m_{\text{inv-sqrt}}(s) = \begin{cases} s/w & s < w \\ \sqrt{w/s} & s \ge w \end{cases}
```

### Proposition 2.1 (decaying steps remove the noise floor)

Under the assumptions of Theorem 1.3 with $`b_t = 0`$ and step sizes $`\eta_t \le 1/L`$,

```math
\frac{\sum_{t<T} \eta_t\, \mathbb{E}\lVert \nabla f(\theta_t) \rVert^2}{\sum_{t<T} \eta_t}
\;\le\; \frac{2(f(\theta_0) - f^\star) + L\sigma^2 \sum_{t<T} \eta_t^2}{\sum_{t<T}\eta_t}.
```

The right-hand side tends to zero whenever $`\sum_t \eta_t = \infty`$ and
$`\sum_t \eta_t^2 / \sum_t \eta_t \to 0`$.

*Proof.* The per-step inequality in the proof of 1.3 holds with $`\eta_t`$ in place of $`\eta`$:
$`\frac{\eta_t}{2}\mathbb{E}\lVert\nabla_t\rVert^2 \le \mathbb{E} f(\theta_t) - \mathbb{E} f(\theta_{t+1}) + \frac{L\eta_t^2\sigma^2}{2}`$.
Sum over $`t`$ and divide by $`\frac12\sum_t \eta_t`$. $`\square`$

With a constant step the bound of 1.3 never goes below $`\eta L \sigma^2`$. Schedules that end
near zero (cosine, linear) trade early speed for a low final floor. Section 5 gives a second
way to remove the floor without lowering the step.

*Checked by* `test_2_1_schedules`.

---

## 3. Data order

*Code:* `trainlab/samplers.py`.

Throughout, $`g_i = \nabla f_i(\theta)`$, $`a_i = \lVert g_i \rVert`$ and
$`\bar g = \frac1n\sum_i g_i = \nabla f(\theta)`$.

### Proposition 3.1 (importance sampling is unbiased)

Let $`p`$ be a probability vector with $`p_i > 0`$ for all $`i`$, draw $`I \sim p`$ and set
$`\hat g = g_I / (n p_I)`$. Then $`\mathbb{E}\hat g = \bar g`$ and

```math
\mathbb{E}\lVert \hat g - \bar g \rVert^2 = \frac{1}{n^2}\sum_{i=1}^n \frac{a_i^2}{p_i} - \lVert \bar g \rVert^2 .
```

*Proof.* $`\mathbb{E}\hat g = \sum_i p_i\, g_i/(n p_i) = \bar g`$ and
$`\mathbb{E}\lVert\hat g\rVert^2 = \sum_i p_i\, a_i^2/(n p_i)^2 = \frac{1}{n^2}\sum_i a_i^2/p_i`$;
the variance is the second moment minus $`\lVert\bar g\rVert^2`$. $`\square`$

Unbiasedness holds for *any* fully supported $`p`$, including one built from stale or
approximate scores. Only the variance depends on how good $`p`$ is.

*Checked by* `test_3_1_importance_unbiased`.

### Theorem 3.2 (variance-optimal sampling distribution)

Assume $`\sum_i a_i > 0`$. Among all probability vectors the variance in 3.1 is minimised by

```math
p_i^\star = \frac{a_i}{\sum_j a_j}, \qquad\text{with}\qquad
\mathbb{E}\lVert \hat g - \bar g \rVert^2 = \Big(\frac1n \sum_i a_i\Big)^2 - \lVert \bar g \rVert^2 .
```

*Proof.* Only $`\sum_i a_i^2/p_i`$ depends on $`p`$. By Cauchy-Schwarz, for any probability vector
$`p`$ that is positive wherever $`a_i > 0`$,

```math
\Big(\sum_i a_i\Big)^2 = \Big(\sum_i \frac{a_i}{\sqrt{p_i}} \sqrt{p_i}\Big)^2
\le \Big(\sum_i \frac{a_i^2}{p_i}\Big)\Big(\sum_i p_i\Big) = \sum_i \frac{a_i^2}{p_i},
```

with equality if and only if $`a_i/\sqrt{p_i} \propto \sqrt{p_i}`$, that is $`p_i \propto a_i`$.
Substituting $`p^\star`$ gives $`\frac{1}{n^2}(\sum_i a_i)^2`$. (Examples with $`a_i = 0`$ contribute
nothing to $`\hat g`$, so $`p^\star_i = 0`$ there does not break unbiasedness.) $`\square`$

*Checked by* `test_3_2_optimal_importance_distribution`.

### Corollary 3.3 (what importance sampling can gain)

The variance under uniform sampling minus the variance under $`p^\star`$ equals the population
variance of the gradient norms:

```math
\Big(\frac1n\sum_i a_i^2 - \lVert\bar g\rVert^2\Big) - \Big(\big(\tfrac1n\textstyle\sum_i a_i\big)^2 - \lVert\bar g\rVert^2\Big)
= \frac1n \sum_i a_i^2 - \Big(\frac1n\sum_i a_i\Big)^2 \;\ge\; 0 .
```

*Proof.* Put $`p_i = 1/n`$ in 3.1 and subtract 3.2. The result is $`\operatorname{Var}_i(a_i) \ge 0`$. $`\square`$

Importance sampling helps exactly when gradient norms are unequal across examples, which is
the case late in training when most examples are fitted, and it cannot help when they are equal.

*Checked by* `test_3_3_variance_gain`.

### Proposition 3.4 (defensive mixture)

For any probability vector $`q`$ and $`\lambda \in (0,1]`$ let $`p = (1-\lambda) q + \lambda/n`$. Then
the weights satisfy $`w_i = 1/(n p_i) \le 1/\lambda`$, and

```math
\frac{1}{n^2}\sum_i \frac{a_i^2}{p_i} \;\le\; \min\Big\lbrace \frac{1}{1-\lambda}\cdot\frac{1}{n^2}\sum_i \frac{a_i^2}{q_i},\;\; \frac{1}{\lambda}\cdot\frac1n\sum_i a_i^2 \Big\rbrace .
```

*Proof.* $`p_i \ge \lambda/n`$ gives $`w_i \le 1/\lambda`$ and $`a_i^2/p_i \le n a_i^2/\lambda`$;
$`p_i \ge (1-\lambda) q_i`$ gives $`a_i^2/p_i \le a_i^2/((1-\lambda) q_i)`$. $`\square`$

So the second moment under the mixture is never worse than $`1/(1-\lambda)`$ times that of the
intended distribution $`q`$, nor worse than $`1/\lambda`$ times that of uniform sampling, however
bad the scores behind $`q`$ are.

*Implemented in* `samplers.ImportanceSampler.probabilities`. *Checked by* `test_3_4_defensive_mixture`.

### Proposition 3.5 (a score that costs nothing)

For softmax cross-entropy with logits $`z = z_\theta(x)`$, probabilities
$`p = \operatorname{softmax}(z)`$ and label $`y`$,

```math
\nabla_z\, \ell = p - e_y, \qquad\text{hence}\qquad
\lVert \nabla_\theta\, \ell \rVert \le \lVert J_\theta(x) \rVert_{\text{op}} \, \lVert p - e_y \rVert ,
```

where $`J_\theta(x) = \partial z / \partial\theta`$.

*Proof.* The first identity is Lemma 4.1 with $`q = e_y`$. By the chain rule
$`\nabla_\theta \ell = J_\theta(x)^\top (p - e_y)`$, and $`\lVert J^\top v\rVert \le \lVert J\rVert_{\text{op}}\lVert v\rVert`$. $`\square`$

$`s_i = \lVert p_i - e_{y_i}\rVert`$ is available from the forward pass the training step performs
anyway. The sampler uses it in place of $`a_i`$ (Katharopoulos and Fleuret, 2018). By 3.1 this
substitution cannot introduce bias; it only makes the variance larger than the optimum of 3.2.

*Implemented in* `objectives.last_layer_grad_norm`. *Checked by* `test_3_5_logit_gradient`.

### Proposition 3.6 (the bias of a curriculum)

Sample $`I \sim q`$ and use $`g_I`$ *without* re-weighting. The expected update direction is
$`\sum_i q_i g_i`$, the gradient of the re-weighted objective $`\sum_i q_i f_i`$, and

```math
\Big\lVert \sum_i q_i g_i - \bar g \Big\rVert \;\le\; 2\, G\; \mathrm{TV}(q, u), \qquad G = \max_i a_i ,
```

where $`u`$ is the uniform distribution and
$`\mathrm{TV}(q,u) = \frac12\sum_i |q_i - 1/n|`$. If $`q`$ is uniform on a subset of size $`m`$,
then $`\mathrm{TV}(q, u) = 1 - m/n`$.

*Proof.* $`\lVert\sum_i (q_i - \frac1n) g_i\rVert \le \sum_i |q_i - \frac1n|\, a_i \le G \sum_i |q_i - \frac1n|`$.
For the subset case, $`\frac12\big[ m(\frac1m - \frac1n) + (n-m)\frac1n \big] = 1 - \frac mn`$. $`\square`$

### Corollary 3.7 (a curriculum that ends converges)

Run SGD with a curriculum that samples uniformly from the easiest fraction $`c_t`$ of the data,
with per-example gradient norms bounded by $`G`$ along the trajectory. Under the assumptions of
Theorem 1.3 (with $`\sigma^2`$ bounding the sampling variance at every step),

```math
\frac1T \sum_{t<T} \mathbb{E}\lVert\nabla f(\theta_t)\rVert^2 \le \frac{2(f(\theta_0)-f^\star)}{\eta T} + \eta L\sigma^2 + \frac{4G^2}{T}\sum_{t<T} (1 - c_t)^2 .
```

If $`c_t = 1`$ for all $`t \ge T_0`$, the last term is at most $`4G^2 T_0/T`$.

*Proof.* Theorem 1.3 with $`b_t = \sum_i q_{t,i}\, g_i - \bar g`$ and $`\lVert b_t\rVert \le 2G(1-c_t)`$
from 3.6. $`\square`$

A curriculum is therefore safe as long as it finishes: the bias it pays is confined to the
pacing phase. Whether the early bias *helps* (for instance by keeping mislabelled examples,
which have high loss, out of the early phase) is an empirical question the benchmark answers.

*Implemented in* `samplers.CurriculumSampler`. *Checked by* `test_3_6_curriculum_bias`.

---

## 4. Objectives

*Code:* `trainlab/objectives.py`, and the SAM branch of `trainer.Trainer.step`.

### Lemma 4.1 (gradient of cross-entropy in the logits)

For a target distribution $`q`$ over $`K`$ classes, logits $`z`$ and $`p = \operatorname{softmax}(z)`$,
the loss $`\ell(z) = -\sum_k q_k \log p_k`$ has gradient $`\nabla_z \ell = p - q`$.

*Proof.* $`\log p_k = z_k - \log\sum_j e^{z_j}`$ and $`\sum_k q_k = 1`$, so
$`\ell(z) = -\sum_k q_k z_k + \log\sum_j e^{z_j}`$ and
$`\partial\ell/\partial z_k = -q_k + e^{z_k}/\sum_j e^{z_j}`$. $`\square`$

### Proposition 4.2 (label smoothing keeps the optimum finite)

Label smoothing uses the target $`q = (1-\varepsilon) e_y + \varepsilon/K`$. For
$`0 < \varepsilon < 1`$ the loss is minimised over logits exactly when $`p = q`$, that is when

```math
z_y - z_k = \log\Big( 1 + \frac{K(1-\varepsilon)}{\varepsilon} \Big) \quad\text{for every } k \ne y .
```

For $`\varepsilon = 0`$ the infimum is not attained: the loss decreases as $`z_y - z_k \to \infty`$.

*Proof.* $`\ell`$ is convex in $`z`$ (a linear term plus log-sum-exp) and by 4.1 its gradient
vanishes exactly when $`p = q`$. Then $`p_y/p_k = (1 - \varepsilon + \varepsilon/K)/(\varepsilon/K) = 1 + K(1-\varepsilon)/\varepsilon`$ and $`p_y/p_k = e^{z_y - z_k}`$.
For $`\varepsilon = 0`$, $`\ell = -\log p_y > 0`$ for every finite $`z`$ and tends to 0 as the gap grows. $`\square`$

Without smoothing, a network that fits its labels is still pushed to scale its logits without
limit, including on mislabelled examples. Smoothing caps the logit gap.

*Checked by* `test_4_2_label_smoothing_optimum`.

### Proposition 4.3 (distillation gradient and the temperature factor)

Let $`p^\tau = \operatorname{softmax}(z/\tau)`$ and define, for student logits $`z_S`$ and teacher
logits $`z_T`$, $`\ell_{\mathrm{KD}} = \tau^2\, \mathrm{KL}(p_T^\tau \,\Vert\, p_S^\tau)`$. Then

```math
\nabla_{z_S}\, \ell_{\mathrm{KD}} = \tau\,\big( p_S^\tau - p_T^\tau \big),
\qquad
\lim_{\tau\to\infty} \nabla_{z_S}\, \ell_{\mathrm{KD}} = \frac1K\Big( (z_S - \bar z_S) - (z_T - \bar z_T) \Big),
```

where $`\bar z`$ is the mean logit.

*Proof.* $`\mathrm{KL}(p_T^\tau\Vert p_S^\tau) = \sum_k p_{T,k}^\tau \log p_{T,k}^\tau - \sum_k p_{T,k}^\tau \log p_{S,k}^\tau`$.
The first sum does not depend on $`z_S`$. The second is a cross-entropy with target $`p_T^\tau`$
evaluated at logits $`z_S/\tau`$, whose gradient in $`z_S/\tau`$ is $`p_S^\tau - p_T^\tau`$ by 4.1;
the chain rule contributes $`1/\tau`$, and the prefactor $`\tau^2`$. For the limit, expand
$`e^{z_k/\tau} = 1 + z_k/\tau + O(\tau^{-2})`$:
$`p^\tau_k = \frac1K + \frac{z_k - \bar z}{K\tau} + O(\tau^{-2})`$, and multiply the difference by $`\tau`$. $`\square`$

Without the factor $`\tau^2`$ the gradient would vanish like $`1/\tau^2`$; with it, the
high-temperature limit is logit matching (Hinton et al., 2015).

*Implemented in* `objectives.per_example_kd`. *Checked by* `test_4_3_distillation_gradient`.

### Corollary 4.4 (label smoothing is distillation from a uniform teacher)

With $`\tau = 1`$ and a teacher that outputs the uniform distribution $`u`$, the mixed loss
$`(1-\alpha)\,\mathrm{CE}(e_y, p) + \alpha\,\mathrm{KL}(u \Vert p)`$ has the same gradient in the
logits as label smoothing with $`\varepsilon = \alpha`$.

*Proof.* By 4.1 and 4.3 the gradient is
$`(1-\alpha)(p - e_y) + \alpha(p - u) = p - \big((1-\alpha) e_y + \alpha u\big)`$. $`\square`$

This matters for self-distillation in `trainlab`: the teacher is an exponential moving average of
the student, which at initialisation outputs nearly uniform probabilities. Early self-distillation
therefore acts as label smoothing and becomes a sharper signal as the teacher improves.

*Checked by* `test_4_4_smoothing_is_uniform_teacher`.

### Proposition 4.5 (the inner step of sharpness-aware minimisation)

Sharpness-aware minimisation (SAM; Foret et al., 2021) minimises
$`f^{\mathrm{SAM}}_\rho(\theta) = \max_{\lVert\epsilon\rVert\le\rho} f(\theta + \epsilon)`$. For the
first-order model of $`f`$ around $`\theta`$, with $`g = \nabla f(\theta) \ne 0`$,

```math
\max_{\lVert\epsilon\rVert\le\rho} \big[ f(\theta) + \langle g, \epsilon\rangle \big] = f(\theta) + \rho\lVert g\rVert,
\qquad\text{attained only at}\qquad \hat\epsilon = \rho\, \frac{g}{\lVert g\rVert}.
```

*Proof.* By Cauchy-Schwarz $`\langle g,\epsilon\rangle \le \lVert g\rVert\lVert\epsilon\rVert \le \rho\lVert g\rVert`$,
with equality if and only if $`\epsilon`$ is a non-negative multiple of $`g`$ with norm $`\rho`$. $`\square`$

The SAM update uses the gradient at the perturbed point, $`\nabla f(\theta)\big|_{\theta + \hat\epsilon}`$,
and ignores the dependence of $`\hat\epsilon`$ on $`\theta`$. It costs two gradient evaluations, which
`trainlab` charges to the budget.

*Checked by* `test_4_5_sam_inner_max`.

### Proposition 4.6 (SAM is a gradient-norm penalty up to curvature)

If $`f`$ is $`L`$-smooth then for every $`\theta`$ and $`\rho \ge 0`$

```math
\Big| f^{\mathrm{SAM}}_\rho(\theta) - f(\theta) - \rho\lVert\nabla f(\theta)\rVert \Big| \le \frac{L\rho^2}{2}.
```

*Proof.* Let $`g = \nabla f(\theta)`$. Upper bound: for every $`\lVert\epsilon\rVert \le \rho`$, Lemma 1.1 and
4.5 give $`f(\theta+\epsilon) \le f(\theta) + \langle g,\epsilon\rangle + \frac L2\lVert\epsilon\rVert^2 \le f(\theta) + \rho\lVert g\rVert + \frac{L\rho^2}{2}`$.
Lower bound: $`f^{\mathrm{SAM}}_\rho(\theta) \ge f(\theta + \hat\epsilon) \ge f(\theta) + \langle g,\hat\epsilon\rangle - \frac{L\rho^2}{2} = f(\theta) + \rho\lVert g\rVert - \frac{L\rho^2}{2}`$
(if $`g = 0`$ take any $`\hat\epsilon`$ of norm $`\rho`$). $`\square`$

*Checked by* `test_4_6_sam_sandwich`.

### Proposition 4.7 (at a critical point SAM measures the top eigenvalue)

Let $`f`$ be twice differentiable with an $`M`$-Lipschitz Hessian, and let $`\theta`$ be a critical
point with Hessian $`H`$. Then

```math
\Big| f^{\mathrm{SAM}}_\rho(\theta) - f(\theta) - \frac{\rho^2}{2} \max\lbrace \lambda_{\max}(H), 0 \rbrace \Big| \le \frac{M\rho^3}{6}.
```

*Proof.* Taylor's theorem with a Lipschitz Hessian gives
$`| f(\theta + \epsilon) - f(\theta) - \frac12 \epsilon^\top H \epsilon | \le \frac M6 \lVert\epsilon\rVert^3`$
at a critical point. Taking the maximum over $`\lVert\epsilon\rVert\le\rho`$ changes each side by at most
$`M\rho^3/6`$, and $`\max_{\lVert\epsilon\rVert\le\rho} \frac12\epsilon^\top H\epsilon = \frac{\rho^2}{2}\max\lbrace\lambda_{\max}(H), 0\rbrace`$
(take $`\epsilon`$ along the top eigenvector if $`\lambda_{\max} > 0`$, else $`\epsilon = 0`$). $`\square`$

Together, 4.6 and 4.7 say what SAM selects for: small gradients away from minima, and among
minima those with small $`\lambda_{\max}`$. Section 7 connects flatness to generalisation.

*Checked by* `test_4_7_sam_at_critical_point`.

### Corollary 4.8 (SAM converges to a neighbourhood)

Suppose every mini-batch objective $`f_{\mathcal B}`$ is $`L`$-smooth and
$`\mathbb{E}\lVert\nabla f_{\mathcal B}(\theta) - \nabla f(\theta)\rVert^2 \le \sigma^2`$. SAM with step size
$`\eta \le 1/L`$ satisfies

```math
\frac1T\sum_{t<T}\mathbb{E}\lVert\nabla f(\theta_t)\rVert^2 \le \frac{2(f(\theta_0)-f^\star)}{\eta T} + 2\eta L\,(\sigma^2 + L^2\rho^2) + L^2\rho^2 .
```

*Proof.* The SAM direction is $`g_t = \nabla f_{\mathcal B}(\theta_t + \hat\epsilon_{\mathcal B})`$ with
$`\lVert\hat\epsilon_{\mathcal B}\rVert = \rho`$. Write $`g_t = \nabla f_{\mathcal B}(\theta_t) + \delta_t`$; smoothness gives
$`\lVert\delta_t\rVert \le L\rho`$. Put $`b_t = \mathbb{E}[\delta_t\mid\mathcal F_t]`$ and
$`\xi_t = (\nabla f_{\mathcal B}(\theta_t) - \nabla f(\theta_t)) + (\delta_t - b_t)`$. Then $`\lVert b_t\rVert\le L\rho`$,
$`\mathbb{E}[\xi_t\mid\mathcal F_t]=0`$, and by $`\lVert x+y\rVert^2\le 2\lVert x\rVert^2 + 2\lVert y\rVert^2`$ together with
$`\mathbb{E}\lVert\delta_t - b_t\rVert^2 \le \mathbb{E}\lVert\delta_t\rVert^2 \le L^2\rho^2`$ we get
$`\mathbb{E}[\lVert\xi_t\rVert^2\mid\mathcal F_t] \le 2\sigma^2 + 2L^2\rho^2`$. Apply Theorem 1.3. $`\square`$

---

## 5. Iterate averaging

*Code:* `trainlab/averaging.py`.

The model. Near a minimum, along one eigen-direction of the Hessian with curvature $`h > 0`$,
SGD with gradient noise $`\xi_t`$ (independent, mean zero, variance $`\sigma^2`$) is

```math
\theta_{t+1} = \theta_t - \eta\,(h\theta_t - \xi_t) = a\,\theta_t + \eta\,\xi_t, \qquad a = 1 - \eta h, \qquad 0 < \eta < 2/h .
```

### Proposition 5.1 (the noise floor of the last iterate)

The recursion has a unique stationary variance

```math
v = \frac{\eta\,\sigma^2}{h\,(2 - \eta h)}, \qquad\text{and}\qquad \mathbb{E} f(\theta_t) - f^\star = \frac h2 v = \frac{\eta\sigma^2}{2(2-\eta h)} .
```

*Proof.* $`\theta_t`$ and $`\xi_t`$ are independent, so stationarity requires $`v = a^2 v + \eta^2\sigma^2`$,
that is $`v = \eta^2\sigma^2/(1-a^2)`$, and $`1 - a^2 = \eta h(2 - \eta h)`$. Since $`|a|<1`$ the variance
converges to $`v`$ from any start. $`\square`$

The last iterate's excess loss is proportional to $`\eta`$ and does not shrink with more steps.

*Checked by* `test_5_1_stationary_variance`.

### Theorem 5.2 (tail averaging)

Let $`\bar\theta_k = \frac1k\sum_{t=s}^{s+k-1}\theta_t`$ be the average of $`k`$ consecutive stationary
iterates. Then

```math
\operatorname{Var}(\bar\theta_k) = \frac{\sigma^2}{h^2 k} \;-\; \frac{2 v\, a\,(1 - a^k)}{k^2 (1-a)^2} .
```

In particular $`\operatorname{Var}(\bar\theta_k) \le \sigma^2/(h^2 k)`$ whenever $`0 \le a < 1`$ (that is
$`\eta \le 1/h`$), and $`\operatorname{Var}(\bar\theta_k) = \frac{\sigma^2}{h^2 k}\,(1 + O(1/k))`$ for any stable $`\eta`$.

*Proof.* In stationarity $`\operatorname{Cov}(\theta_t, \theta_{t+m}) = v\,a^{|m|}`$, because
$`\theta_{t+m} = a^m\theta_t + (\text{noise independent of } \theta_t)`$. Therefore

```math
\operatorname{Var}\Big(\sum_{t=s}^{s+k-1}\theta_t\Big) = v\Big[ k + 2\sum_{m=1}^{k-1}(k-m)\,a^m \Big].
```

*Claim:* $`S_k := \sum_{m=1}^{k-1}(k-m)a^m = \dfrac{a\,\big(k(1-a) - (1-a^k)\big)}{(1-a)^2}`$.
By induction: $`S_1 = 0`$ matches, and
$`S_{k+1} - S_k = \sum_{m=1}^{k} a^m = a(1-a^k)/(1-a)`$, which equals the difference of the
right-hand sides, $`a\big((1-a) - a^k(1-a)\big)/(1-a)^2`$. Substituting,

```math
\operatorname{Var}\Big(\sum_t \theta_t\Big) = v\Big[ k\,\frac{1+a}{1-a} - \frac{2a(1-a^k)}{(1-a)^2} \Big].
```

Finally $`v\,\frac{1+a}{1-a} = \frac{\eta^2\sigma^2}{(1-a)(1+a)}\cdot\frac{1+a}{1-a} = \frac{\eta^2\sigma^2}{(1-a)^2} = \frac{\sigma^2}{h^2}`$.
Divide by $`k^2`$. The correction term is non-positive when $`a \ge 0`$ and is $`O(1/k^2)`$ always. $`\square`$

The leading term $`\sigma^2/(h^2 k)`$ **does not depend on the step size**. Averaging turns a
noise floor proportional to $`\eta`$ into an error that decays like $`1/k`$, at any stable
constant step (Polyak and Juditsky, 1992). This is the justification for `TailAverage`
(stochastic weight averaging, Izmailov et al., 2018).

*Checked by* `test_5_2_tail_average_variance`.

### Proposition 5.3 (exponential moving average)

Let $`\tilde\theta_t = \beta\,\tilde\theta_{t-1} + (1-\beta)\,\theta_t`$ with $`0 \le \beta < 1`$, in
stationarity. Then

```math
\operatorname{Var}(\tilde\theta) = v \cdot \frac{1-\beta}{1+\beta} \cdot \frac{1 + a\beta}{1 - a\beta}.
```

*Proof.* $`\tilde\theta_t = (1-\beta)\sum_{j\ge0}\beta^j\theta_{t-j}`$, so

```math
\operatorname{Var}(\tilde\theta) = (1-\beta)^2\, v \sum_{j,l\ge0}\beta^{j+l}a^{|j-l|}
= (1-\beta)^2\, v\Big[ \sum_{j\ge0}\beta^{2j} + 2\sum_{j\ge0}\beta^{2j}\sum_{m\ge1}(a\beta)^m \Big]
= \frac{(1-\beta)^2\, v}{1-\beta^2}\Big[ 1 + \frac{2a\beta}{1-a\beta} \Big],
```

where the off-diagonal terms were grouped by $`m = |j - l|`$. Simplify using
$`(1-\beta)^2/(1-\beta^2) = (1-\beta)/(1+\beta)`$ and $`1 + 2a\beta/(1-a\beta) = (1+a\beta)/(1-a\beta)`$. $`\square`$

For uncorrelated iterates ($`a = 0`$) the factor is $`(1-\beta)/(1+\beta)`$, the variance of an
average over $`N_{\text{eff}} = (1+\beta)/(1-\beta)`$ independent samples: decay $`0.999`$ averages over
about 2000 steps. Correlation ($`a > 0`$) reduces the benefit, as the second factor shows.

*Implemented in* `averaging.EMA`. *Checked by* `test_5_3_ema_variance`.

---

## 6. Learning the procedure

*Code:* `optim.HypergradientLR`, `trainlab/search.py`.

### Proposition 6.1 (the hypergradient of the step size)

Let $`\theta_t = \theta_{t-1} - \eta\, u_{t-1}`$, where the direction $`u_{t-1}`$ does not depend on
$`\eta`$. Then

```math
\frac{\partial f(\theta_t)}{\partial \eta} = -\,\langle \nabla f(\theta_t),\, u_{t-1} \rangle .
```

*Proof.* Chain rule with $`\partial\theta_t/\partial\eta = -u_{t-1}`$. $`\square`$

Gradient descent on $`\eta`$ itself is therefore
$`\eta \leftarrow \eta + \kappa\,\langle \nabla f(\theta_t), u_{t-1}\rangle`$ (Baydin et al., 2018): raise
the step size while consecutive directions agree, lower it when they oppose. It needs one
inner product and no extra gradient. `trainlab` also offers the scale-free form
$`\eta \leftarrow \eta\,\exp(\kappa \cos\angle(\nabla f(\theta_t), u_{t-1}))`$, which moves $`\eta`$ in the
same direction and so has the same fixed points.

*Checked by* `test_6_1_hypergradient_is_derivative`.

### Proposition 6.2 (on a quadratic the hypergradient finds the line-search step)

Let $`f(\theta) = \frac12\theta^\top H\theta`$ with $`H`$ positive definite, $`g = H\theta \ne 0`$, and
$`\phi(\eta) = f(\theta - \eta g)`$. Then $`\phi`$ is convex and

```math
\phi'(\eta) = -\lVert g\rVert^2 + \eta\, g^\top H g, \qquad
\phi'(\eta) = 0 \iff \eta = \eta_{\text{ls}} := \frac{\lVert g\rVert^2}{g^\top H g},
```

the exact line-search step. In one dimension ($`H = h`$), $`\eta_{\text{ls}} = 1/h`$ for every
$`\theta`$, and the additive rule obeys

```math
\eta_{\text{new}} - \frac1h = \Big(\eta - \frac1h\Big)\big(1 - \kappa h^3\theta_{t-1}^2\big),
```

so $`|\eta - 1/h|`$ never increases as long as $`\kappa h^3\theta_{t-1}^2 \le 2`$, and $`\eta`$ moves
monotonically towards $`1/h`$ when $`\kappa h^3\theta_{t-1}^2 \le 1`$.

*Proof.* $`\nabla f(\theta - \eta g) = g - \eta H g`$, so by 6.1 $`\phi'(\eta) = -\langle g - \eta Hg, g\rangle`$,
and $`\phi'' = g^\top Hg > 0`$. In one dimension $`\theta_t = \theta_{t-1}(1 - \eta h)`$, the hypergradient
step adds $`\kappa\, g_t g_{t-1} = \kappa h^2\theta_{t-1}^2 (1 - \eta h) = -\kappa h^3\theta_{t-1}^2(\eta - 1/h)`$
to $`\eta`$; subtract $`1/h`$ from both sides. $`\square`$

$`1/h`$ is the step that reaches the minimum of a one-dimensional quadratic in a single step. The
rule finds it without being told $`h`$.

*Checked by* `test_6_2_hypergradient_quadratic`.

### Proposition 6.3 (the cost of successive halving)

Successive halving with reduction factor $`r \ge 2`$ starts $`n`$ recipes; rung $`j = 0, \dots, J`$
(with $`J = \lceil \log_r n\rceil`$) trains the surviving $`n_j = \lceil n/r^j\rceil`$ recipes up to a
cumulative budget $`R_j = R\, r^{\,j-J}`$ each, resuming earlier runs. If $`n = r^J`$ the total
compute is

```math
\sum_{j=0}^{J} n_j\,(R_j - R_{j-1}) = R\,\Big(1 + J\,\big(1 - \tfrac1r\big)\Big), \qquad R_{-1} := 0,
```

compared with $`nR`$ for training every recipe in full.

*Proof.* $`n_j R_j = r^{J-j}\cdot R\,r^{j-J} = R`$ for every $`j`$. Rung 0 costs $`n_0R_0 = R`$, and each
later rung costs $`n_j(R_j - R_{j-1}) = n_jR_j(1 - 1/r) = R(1-1/r)`$. $`\square`$

For $`n = 16`$, $`r = 2`$ that is $`3R`$ instead of $`16R`$.

*Implemented in* `search.halving_budget`. *Checked by* `test_6_3_halving_budget`.

### Proposition 6.4 (when the best recipe survives)

Let recipe $`i`$ have a validation-loss curve $`\ell_i(b)`$ with limit $`\nu_i`$ and
$`|\ell_i(b) - \nu_i| \le \gamma(b)`$ for a common envelope $`\gamma`$. Let $`i^\star = \arg\min_i \nu_i`$.
Consider a rung with budget $`b`$ and surviving set $`S \ni i^\star`$ that keeps the
$`k = \lceil |S|/r\rceil`$ recipes with the smallest $`\ell_i(b)`$. If

```math
\#\big\lbrace i \in S\setminus\lbrace i^\star\rbrace : \nu_i - \nu_{i^\star} \le 2\gamma(b) \big\rbrace \;<\; k ,
```

then $`i^\star`$ survives the rung. If this holds at every rung, successive halving returns $`i^\star`$.

*Proof.* $`i^\star`$ is dropped only if at least $`k`$ other recipes in $`S`$ have
$`\ell_i(b) \le \ell_{i^\star}(b)`$. For such an $`i`$,
$`\nu_i - \gamma(b) \le \ell_i(b) \le \ell_{i^\star}(b) \le \nu_{i^\star} + \gamma(b)`$, so
$`\nu_i - \nu_{i^\star} \le 2\gamma(b)`$. Fewer than $`k`$ recipes satisfy that. $`\square`$

The condition fails exactly when many recipes are within $`2\gamma(b)`$ of the best at a small
budget: recipes whose advantage appears late (slow starters) are the ones early stopping can
lose. Jamieson and Talwalkar (2016) turn this into a budget requirement.

*Implemented in* `search.successive_halving`. *Checked by* `test_6_4_halving_survival`.

---

## 7. Generalisation

Why should the *choice among minima* made by a training procedure matter for test error? The
PAC-Bayes bound below gives a sufficient reason in terms of two quantities a procedure
controls: how flat the solution is, and how far it moved from initialisation.

### Lemma 7.1 (change of measure; Donsker and Varadhan)

Let $`P`$ and $`Q`$ be probability measures with $`Q`$ absolutely continuous with respect to $`P`$,
and let $`\phi`$ be measurable with $`\mathbb{E}_P e^{\phi} < \infty`$. Then

```math
\mathbb{E}_Q[\phi] \;\le\; \mathrm{KL}(Q\Vert P) + \log \mathbb{E}_P\big[e^{\phi}\big].
```

*Proof.* Let $`Z = \mathbb{E}_P e^\phi`$ and define the probability measure $`G`$ by
$`dG = e^{\phi}\,dP / Z`$. If $`\mathrm{KL}(Q\Vert P) = \infty`$ there is nothing to prove. Otherwise

```math
0 \le \mathrm{KL}(Q\Vert G) = \mathbb{E}_Q\Big[\log\frac{dQ}{dP} - \phi + \log Z\Big] = \mathrm{KL}(Q\Vert P) - \mathbb{E}_Q[\phi] + \log Z . \qquad\square
```

*Checked by* `test_7_1_donsker_varadhan`.

### Lemma 7.2 (Hoeffding's lemma)

If $`X \in [a, b]`$ almost surely, then for all real $`s`$,
$`\mathbb{E}\, e^{s(X - \mathbb{E}X)} \le \exp\big(s^2 (b-a)^2/8\big)`$.

*Proof.* Let $`Y = X - \mathbb{E}X`$ and $`\psi(s) = \log\mathbb{E}e^{sY}`$. Then $`\psi(0) = 0`$,
$`\psi'(s) = \mathbb{E}[Ye^{sY}]/\mathbb{E}[e^{sY}]`$ so $`\psi'(0) = 0`$, and

```math
\psi''(s) = \frac{\mathbb{E}[Y^2e^{sY}]}{\mathbb{E}[e^{sY}]} - \Big(\frac{\mathbb{E}[Ye^{sY}]}{\mathbb{E}[e^{sY}]}\Big)^2
```

is the variance of $`Y`$ under the tilted probability measure with density proportional to
$`e^{sY}`$. Under any measure $`Y`$ lies in an interval of length $`b - a`$ with midpoint $`c`$, so
its variance is at most $`\mathbb{E}(Y - c)^2 \le (b-a)^2/4`$. By Taylor's theorem
$`\psi(s) = \frac{s^2}{2}\psi''(\zeta) \le s^2(b-a)^2/8`$ for some $`\zeta`$ between 0 and $`s`$. $`\square`$

*Checked by* `test_7_2_hoeffding_lemma`.

### Theorem 7.3 (PAC-Bayes bound)

Let the loss take values in $`[0,1]`$, let $`S`$ be $`n`$ independent samples from $`\mathcal D`$, and
let the prior $`P`$ over parameters be chosen independently of $`S`$. Fix $`\lambda > 0`$ and
$`\delta\in(0,1)`$. With probability at least $`1-\delta`$ over $`S`$, simultaneously for every
distribution $`Q`$ over parameters,

```math
\mathbb{E}_{\theta\sim Q} R(\theta) \;\le\; \mathbb{E}_{\theta\sim Q}\, r(\theta) + \frac{\lambda}{8n} + \frac{\mathrm{KL}(Q\Vert P) + \log(1/\delta)}{\lambda}.
```

*Proof.* Fix $`\theta`$. $`R(\theta) - r(\theta) = \frac1n\sum_{i=1}^n (\mathbb{E}\ell_i - \ell_i)`$ is an average of
independent, centred terms, each confined to an interval of length 1. By independence and
Lemma 7.2 with $`s = \lambda/n`$,

```math
\mathbb{E}_S\, e^{\lambda(R(\theta) - r(\theta))} = \prod_{i=1}^n \mathbb{E}\, e^{\frac{\lambda}{n}(\mathbb{E}\ell_i - \ell_i)} \le \exp\Big(\frac{\lambda^2}{8n}\Big).
```

Integrate over $`\theta\sim P`$. Since $`P`$ does not depend on $`S`$, Fubini's theorem gives
$`\mathbb{E}_S\,\mathbb{E}_{P}\, e^{\lambda(R - r)} \le e^{\lambda^2/(8n)}`$, and Markov's inequality gives, with
probability at least $`1-\delta`$ over $`S`$,

```math
\mathbb{E}_{P}\, e^{\lambda(R - r)} \le \frac{1}{\delta}\exp\Big(\frac{\lambda^2}{8n}\Big).
```

On that event apply Lemma 7.1 with $`\phi = \lambda(R - r)`$, for any $`Q`$:
$`\lambda\,\mathbb{E}_Q[R - r] \le \mathrm{KL}(Q\Vert P) + \frac{\lambda^2}{8n} + \log\frac1\delta`$. Divide by $`\lambda`$. $`\square`$

$`\lambda`$ must be fixed before seeing the data. Choosing
$`\lambda = \sqrt{8n\,(\mathrm{KL} + \log(1/\delta))}`$ would give the familiar
$`\sqrt{(\mathrm{KL} + \log(1/\delta))/(2n)}`$; a union bound over a grid of $`\lambda`$ values recovers
that up to a logarithmic factor.

*Checked by* `test_7_3_pac_bayes_bound`.

### Corollary 7.4 (flatness and distance from initialisation)

Take $`P = \mathcal N(\theta_0, s^2 I)`$ centred at the initialisation and
$`Q = \mathcal N(\hat\theta, s^2 I)`$ centred at the trained solution. Then
$`\mathrm{KL}(Q\Vert P) = \lVert\hat\theta - \theta_0\rVert^2/(2s^2)`$. If moreover the empirical risk $`r`$ is
twice differentiable with an $`M`$-Lipschitz Hessian, then with probability at least $`1-\delta`$

```math
\mathbb{E}_{Q} R \;\le\; r(\hat\theta) + \underbrace{\frac{s^2}{2}\operatorname{tr}\nabla^2 r(\hat\theta)}_{\text{flatness}} + \underbrace{\frac{\lVert\hat\theta-\theta_0\rVert^2}{2\lambda s^2}}_{\text{distance travelled}} + \frac{\lambda}{8n} + \frac{\log(1/\delta)}{\lambda} + \frac{M s^3 (d+2)^{3/2}}{6}.
```

*Proof.* For the KL term, $`\log\frac{dQ}{dP}(x) = \frac{\lVert x-\theta_0\rVert^2 - \lVert x-\hat\theta\rVert^2}{2s^2}`$; under
$`x\sim Q`$, $`\mathbb{E}\lVert x - \hat\theta\rVert^2 = ds^2`$ and
$`\mathbb{E}\lVert x-\theta_0\rVert^2 = ds^2 + \lVert\hat\theta-\theta_0\rVert^2`$. For the empirical term write
$`x = \hat\theta + \epsilon`$, $`\epsilon\sim\mathcal N(0, s^2I)`$. Taylor's theorem gives
$`|r(\hat\theta+\epsilon) - r(\hat\theta) - \langle\nabla r,\epsilon\rangle - \frac12\epsilon^\top\nabla^2 r\,\epsilon| \le \frac M6\lVert\epsilon\rVert^3`$.
Taking expectations, $`\mathbb{E}\langle\nabla r,\epsilon\rangle = 0`$,
$`\mathbb{E}\,\epsilon^\top A\epsilon = s^2\operatorname{tr}A`$, and by Jensen
$`\mathbb{E}\lVert\epsilon\rVert^3 \le (\mathbb{E}\lVert\epsilon\rVert^4)^{3/4} = (s^4 d(d+2))^{3/4} \le s^3(d+2)^{3/2}`$.
Substitute both into Theorem 7.3. $`\square`$

Neither underbraced term is a property of the architecture alone: both depend on where the
training procedure ends up. Weight decay and early stopping shrink the distance term; SAM
(4.7) and averaging (section 5) target the flatness term. `Trainer.diagnose` reports
$`\operatorname{tr}\nabla^2 r`$, $`\lambda_{\max}`$ and $`\lVert\hat\theta-\theta_0\rVert`$ so the two can be compared across
recipes.

*Checked by* `test_7_4_gaussian_kl_and_smoothing`.

### Proposition 7.5 (Hutchinson's trace estimator)

If the random vector $`z`$ satisfies $`\mathbb{E}[zz^\top] = I`$ (for example independent $`\pm1`$ entries),
then $`\mathbb{E}[z^\top Hz] = \operatorname{tr}H`$ for every square matrix $`H`$.

*Proof.* $`\mathbb{E}[z^\top Hz] = \mathbb{E}\operatorname{tr}(Hzz^\top) = \operatorname{tr}(H\,\mathbb{E}[zz^\top]) = \operatorname{tr}H`$. $`\square`$

Each sample needs one Hessian-vector product, computed by differentiating
$`\langle\nabla f(\theta), z\rangle`$ once more. $`\lambda_{\max}`$ is obtained by power iteration on the same
products.

*Implemented in* `diagnostics.hutchinson_trace`, `diagnostics.top_hessian_eigenvalue`.
*Checked by* `test_7_5_hutchinson_and_power_iteration`.

---

## 8. A certificate: what the architecture can represent

*Code:* `trainlab/planted.py`, `scripts/run_certificate.py`.

Corollary 0.2 bounds the training gap from below by comparing two trained networks. A
*witness*, a set of weights written down by hand, removes the dependence on any training
run and turns the bound into an equality.

### Proposition 8.1 (witness bound)

For any parameter vector $`\theta^\circ`$, $`R_{\mathcal F} \le R(\theta^\circ)`$. Consequently the
approximation error is at most $`R(\theta^\circ) - R^\star`$, and every $`\hat\theta`$ has training
gap $`R(\hat\theta) - R_{\mathcal F} \ge R(\hat\theta) - R(\theta^\circ)`$. If $`R(\theta^\circ) = R^\star`$,
then the approximation error is zero and

```math
R(\hat\theta) - R_{\mathcal F} = R(\hat\theta) - R^\star \qquad\text{for every } \hat\theta .
```

*Proof.* $`R_{\mathcal F}`$ is an infimum over $`\theta`$, so $`R^\star \le R_{\mathcal F} \le R(\theta^\circ)`$;
with $`R(\theta^\circ) = R^\star`$ all three coincide. $`\square`$

When the input domain is finite, $`R(\theta^\circ)`$ can be computed by enumerating every input.
The statement is then exact, with no sampling error, and holds for every distribution on that
domain.

**Remark (trained witnesses).** Nothing in the proposition requires $`\theta^\circ`$ to be written
by hand. Any weights of the same architecture will do, in particular the result of a longer or
better run: if $`\theta_B`$ is trained with budget $`B`$ and $`\theta_{B'}`$ with $`B' > B`$, then the
training gap of the shorter run is at least $`R(\theta_B) - R(\theta_{B'})`$. The language-modelling
report uses the proposition this way ("What more compute buys" in
`scripts/gpu/make_lm_report.py`). Two things are lost compared with a constructed witness: the
risks are estimated on a held-out sample, so the bound carries sampling error, and a trained
witness never shows the approximation error to be zero, so the bound stays a lower bound.

### Proposition 8.2 (splitting the training gap)

Let $`\theta^\circ`$ be a witness and let $`\tilde\theta`$ be the output of some other procedure run on
the same sample with the same budget as $`\hat\theta`$. Then

```math
R(\hat\theta) - R(\theta^\circ)
= \underbrace{R(\hat\theta) - R(\tilde\theta)}_{\text{attributable to the procedure}}
+ \underbrace{R(\tilde\theta) - R(\theta^\circ)}_{\text{not yet attributed}} .
```

*Proof.* Telescoping. $`\square`$

The first term is certified to be the procedure's fault: another procedure did better with
the same data and compute. The second may be due to finite data, to the budget, or to
procedures nobody has tried; it shrinks whenever a better procedure is found.

### Lemma 8.3 (Fourier readout)

Let $`p`$ be an odd prime, $`K \subset \lbrace 1, \dots, (p-1)/2 \rbrace`$ non-empty, $`w_k = 2\pi k/p`$ and
$`s_K(\delta) = \sum_{k\in K}\cos(w_k\delta)`$. Then $`s_K(0) = |K|`$ and

```math
\mu_K := |K| - \max_{\delta \not\equiv 0 \ (\mathrm{mod}\ p)} s_K(\delta) \;>\; 0 .
```

Hence for integers $`a, b`$ the map $`c \mapsto s_K(a + b - c)`$ on $`\lbrace 0, \dots, p-1 \rbrace`$ has the
unique maximiser $`c = (a+b) \bmod p`$, and exceeds its value at every other $`c`$ by at least $`\mu_K`$.

*Proof.* $`\cos(w_k\delta) = 1`$ if and only if $`p`$ divides $`k\delta`$. Since $`p`$ is prime and
$`0 < k < p`$, that happens only when $`p`$ divides $`\delta`$. So for $`\delta \not\equiv 0`$ every term
is strictly below 1, and the maximum over the $`p - 1`$ non-zero residues is strictly below $`|K|`$. $`\square`$

*Implemented in* `planted.margin`. *Checked by* `test_8_3_fourier_readout`.

### Lemma 8.4 (multiplying with GELU)

Let $`\mathrm{GELU}(u) = u\,\Phi(u)`$ with $`\Phi`$ the standard normal distribution function, and
$`g(u) = \mathrm{GELU}(u) + \mathrm{GELU}(-u)`$. Then $`g(u) = u\,\operatorname{erf}(u/\sqrt2)`$ and, for $`|u| \le 1`$,

```math
\Big| \sqrt{\tfrac{\pi}{2}}\; g(u) - u^2 \Big| \le \frac{u^4}{6}.
```

Define $`\Pi_\varepsilon(X, Y) = \dfrac{g(\varepsilon(X+Y)) - g(\varepsilon(X-Y))}{4\sqrt{2/\pi}\;\varepsilon^2}`$.
For $`|X|, |Y| \le 1`$ and $`0 < \varepsilon \le 1/2`$,

```math
\big| \Pi_\varepsilon(X, Y) - XY \big| \le \frac{2\varepsilon^2}{3}.
```

*Proof.* $`g(u) = u(\Phi(u) - \Phi(-u)) = u\operatorname{erf}(u/\sqrt2)`$. From
$`\operatorname{erf}(z) = \frac{2}{\sqrt\pi}\sum_{n\ge0}\frac{(-1)^n z^{2n+1}}{n!\,(2n+1)}`$,

```math
\sqrt{\tfrac{\pi}{2}}\; g(u) = \sum_{n\ge0} \frac{(-1)^n\, u^{2n+2}}{2^n\, n!\,(2n+1)} = u^2 - \frac{u^4}{6} + \frac{u^6}{40} - \cdots
```

The ratio of consecutive terms is $`u^2(2n+1)/(2(n+1)(2n+3)) \le u^2/6`$ in absolute value, so for
$`|u| \le 1`$ the series alternates with decreasing terms and its error after the first term is at
most the second term, $`u^4/6`$. Now put $`u_\pm = \varepsilon(X \pm Y)`$, so $`|u_\pm| \le 2\varepsilon \le 1`$
and $`u_+^2 - u_-^2 = 4\varepsilon^2 XY`$. Then

```math
\big|\Pi_\varepsilon(X,Y) - XY\big| \le \frac{u_+^4 + u_-^4}{6\cdot 4\varepsilon^2}
= \frac{\varepsilon^2\,\big[(X+Y)^4 + (X-Y)^4\big]}{24}
= \frac{\varepsilon^2\,(X^4 + 6X^2Y^2 + Y^4)}{12} \le \frac{8\varepsilon^2}{12}. \qquad\square
```

A pair of hidden units with pre-activations $`\pm u`$ therefore computes a square, and four units
compute a product, to accuracy $`O(\varepsilon^2)`$.

*Implemented in* `planted.even_gelu_product`. *Checked by* `test_8_4_gelu_product`.

### The construction

Fix frequencies $`K = \lbrace k_1, \dots, k_m \rbrace`$ as in 8.3, $`w_i = 2\pi k_i/p`$, and
$`\varepsilon \in (0, 1/2]`$. Write

```math
\varphi(a) = \big(\cos w_1 a, \dots, \cos w_m a,\ \sin w_1 a, \dots, \sin w_m a\big) \in \mathbb{R}^{2m},
\qquad v^{\pm} = (v, -v) \in \mathbb{R}^{4m}.
```

The residual stream of width $`d \ge 12m + 8`$ is split into three blocks $`\mathsf T, \mathsf A, \mathsf C`$ of
$`4m`$ coordinates and four *marker* pairs of coordinates, one per position. The input is the
sequence $`(a, \text{op}, b, =)`$ and the output is read at the last position.

* **Embedding.** A number token $`a`$ is embedded as $`\varphi(a)^{\pm}`$ in $`\mathsf T`$; the tokens
  "op" and "=" as zero. Position $`j`$ adds $`(1, -1)`$ in marker pair $`j`$.
* **Attention, layer 1.** Head 1: the query reads marker 3 and the key reads marker 0, scaled so
  that the attention logit from the last position is $`\Lambda`$ at position 0 and $`0`$ elsewhere;
  the value reads $`\mathsf T`$ and the output is written, as a $`\pm`$ pair, into $`\mathsf A`$. Head 2 is
  the same with marker 2 as key and $`\mathsf T`$ as destination. All other heads output zero.
* **MLP, layer 1.** For each $`i`$ and each $`(X, Y) \in \lbrace \cos w_i a, \sin w_i a\rbrace \times \lbrace \cos w_i b, \sin w_i b \rbrace`$
  there are four hidden units with pre-activations $`\pm\varepsilon(X+Y)`$ and $`\pm\varepsilon(X-Y)`$.
  The output layer forms $`\Pi_\varepsilon(X,Y)`$ and writes $`(\hat c, \hat s)^{\pm}`$ into $`\mathsf C`$,
  with $`\hat c_i`$ and $`\hat s_i`$ as displayed below the list.
* **Later layers** have zero output weights and contribute nothing.
* **Unembedding.** The row of class $`c < p`$ is $`\lambda\,\varphi(c)^{\pm}`$ on $`\mathsf C`$ and zero
  elsewhere; the rows of the two non-number classes are zero.

```math
\hat c_i = \Pi_\varepsilon(\cos w_i a, \cos w_i b) - \Pi_\varepsilon(\sin w_i a, \sin w_i b), \qquad
\hat s_i = \Pi_\varepsilon(\sin w_i a, \cos w_i b) + \Pi_\varepsilon(\cos w_i a, \sin w_i b).
```

All biases are zero and all LayerNorm gains are one. This uses $`12m+8`$ of the $`d`$ residual
coordinates, $`2m`$ value coordinates per head and $`16m`$ hidden units.

### Theorem 8.5 (the frozen architecture represents modular addition)

In the construction above, suppose each of the two heads puts all of its attention weight on
its source position. Let $`E = \tfrac{4\sqrt2}{3}\, m\,\varepsilon^2`$ and assume $`2E < \mu_K`$. Then for every
input $`(a, b)`$ there is a scale $`S > 0`$ such that the logits $`z`$ satisfy

```math
\Big| \frac{z_c}{S} - s_K(a + b - c) \Big| \le E \quad (c < p), \qquad z_c = 0 \quad (c \ge p),
```

and the logit of $`c^\star = (a + b) \bmod p`$ exceeds every other logit by at least
$`S \cdot \min\lbrace \mu_K - 2E,\ m - E \rbrace > 0`$. In particular the network outputs $`(a+b) \bmod p`$ on
all $`p^2`$ inputs.

*Proof.*
*Step 1: every LayerNorm is a fixed rescaling.* A vector of the form $`v^{\pm}`$ has coordinate
mean zero, and every vector that reaches a LayerNorm at a position the circuit uses is a sum of
such vectors on disjoint coordinates. Centring therefore does nothing, and LayerNorm divides
by $`\sqrt{\lVert x\rVert^2/d + \epsilon_{\mathrm{LN}}}`$. Since $`\lVert\varphi(a)\rVert^2 = m`$ for every $`a`$, the squared
norms are $`2m + 2`$ at the two number positions, $`2`$ at the last position before attention and
$`4m + 2`$ after it: constants, independent of the input. They are absorbed into the weights.

*Step 2: attention moves the operands.* With all weight on the source position, head 1
delivers $`\varphi(a)^{\pm}`$ into $`\mathsf A`$ and head 2 delivers $`\varphi(b)^{\pm}`$ into $`\mathsf T`$ at the
last position, where $`\mathsf T`$ was zero because "=" embeds to zero.

*Step 3: the MLP multiplies.* By Lemma 8.4 each $`\Pi_\varepsilon`$ is within $`2\varepsilon^2/3`$ of the
product it stands for, and by the angle-addition formulas
$`\cos w_i(a+b) = \cos w_i a\cos w_i b - \sin w_i a\sin w_i b`$ and
$`\sin w_i(a+b) = \sin w_i a\cos w_i b + \cos w_i a\sin w_i b`$, so

```math
|\hat c_i - \cos w_i(a+b)| \le \tfrac{4}{3}\varepsilon^2, \qquad |\hat s_i - \sin w_i(a+b)| \le \tfrac43\varepsilon^2 .
```

*Step 4: the readout.* The input of the final LayerNorm is again a sum of paired vectors, so it
is divided by some $`\sigma_f > 0`$. With $`S = 2\lambda/\sigma_f`$,

```math
\frac{z_c}{S} = \sum_{i=1}^m \big( \hat c_i \cos w_i c + \hat s_i \sin w_i c \big), \qquad
\sum_{i=1}^m \big( \cos w_i(a+b) \cos w_i c + \sin w_i(a+b) \sin w_i c \big) = s_K(a+b-c).
```

The two differ by at most $`\sum_i \tfrac43\varepsilon^2\,(|\cos w_i c| + |\sin w_i c|) \le m \cdot \tfrac43\varepsilon^2\cdot\sqrt2 = E`$.
The rows of the non-number classes are zero, so their logits are zero.

*Step 5: the argmax.* By Lemma 8.3, $`z_{c^\star}/S \ge m - E`$ while $`z_c/S \le m - \mu_K + E`$ for
every other residue. The gap is at least $`\mu_K - 2E > 0`$ against residues and at least $`m - E`$
against the zero logits; $`m - E > 0`$ because $`E < \mu_K/2 \le m`$. $`\square`$

*Remark (soft attention).* A softmax puts weight $`1/(1 + 3e^{-\Lambda})`$ on the source position,
not 1. With $`\Lambda = 40`$ the leak is below $`2\cdot10^{-17}`$, far under single-precision rounding
of the order-one features. Instead of carrying it through the argument, the next result checks
the concrete network on every input.

*Checked by* `test_8_5_construction_error_bound`.

### Corollary 8.6 (certificate for the benchmark architecture)

Take the benchmark network (width 64, two layers, four heads) and $`p = 53`$, with
$`K = \lbrace 2, 12, 21, 26 \rbrace`$ ($`\mu_K \approx 2.383`$), $`\varepsilon = 0.1`$ ($`E \approx 0.075`$) and $`\Lambda = 40`$. The
single-precision network returned by `planted.fourier_solution` classifies all $`53^2 = 2809`$
inputs correctly, with a logit gap of at least 22. Therefore, for the 0-1 loss and every
distribution on the task's inputs, $`R_{\mathcal F} = R^\star = 0`$: the approximation error of the
frozen architecture on this task is exactly zero, and the training gap of any trained copy
equals its error rate.

*Proof.* The input domain is finite; `planted.exhaustive_check` evaluates the network on every
element of it and finds no error. Apply Proposition 8.1. $`\square`$

This is a computer-assisted proof: the theorem explains why the weights work, the enumeration
establishes that the concrete floating-point network does. The witness uses 2,316 non-zero
parameters out of 107,392.

*Implemented in* `scripts/run_certificate.py`. *Checked by* `test_8_6_certificate`.

---

## 9. Architecture against recipe

*Code:* `trainlab/architectures.py`, `trainlab/analysis.py`, `scripts/run_grid.py`; at scale
`trainlab/lm` and `scripts/gpu/make_lm_report.py`.

Sections 0 and 8 compare recipes on one network. To say that the recipe matters *more than*
the architecture, the architecture has to vary as well. Train every architecture
$`a = 1..A`$ with every recipe $`r = 1..R`$ on seeds $`s = 1..S`$ and record a score $`y_{ars}`$. Bars
denote averages over the missing indices: $`\bar y`$, $`\bar y_a`$, $`\bar y_r`$, $`\bar y_{ar}`$.

The score is any real number per run. It is test accuracy for the modular-addition grid and
test bits per byte for the language-modelling grids on enwik8; the results of this section are
identities in the scores and do not depend on which it is, or on whether higher is better.

### Proposition 9.1 (decomposition of a balanced grid)

```math
\underbrace{\sum_{a,r,s} (y_{ars} - \bar y)^2}_{SS_{\text{total}}}
= \underbrace{RS \sum_a (\bar y_a - \bar y)^2}_{SS_{\text{arch}}}
+ \underbrace{AS \sum_r (\bar y_r - \bar y)^2}_{SS_{\text{recipe}}}
+ \underbrace{S \sum_{a,r} (\bar y_{ar} - \bar y_a - \bar y_r + \bar y)^2}_{SS_{\text{inter}}}
+ \underbrace{\sum_{a,r,s} (y_{ars} - \bar y_{ar})^2}_{SS_{\text{seed}}} .
```

*Proof.* Write $`y_{ars} - \bar y = \alpha_a + \beta_r + \gamma_{ar} + e_{ars}`$ with
$`\alpha_a = \bar y_a - \bar y`$, $`\beta_r = \bar y_r - \bar y`$,
$`\gamma_{ar} = \bar y_{ar} - \bar y_a - \bar y_r + \bar y`$ and $`e_{ars} = y_{ars} - \bar y_{ar}`$.
Square and sum; the four squared terms give the four sums of squares, so it remains to show
that the cross terms vanish. $`\sum_s e_{ars} = 0`$ for every $`(a, r)`$, which kills every cross
term containing $`e`$, because the other factor does not depend on $`s`$. Next,
$`\sum_r \gamma_{ar} = R\bar y_a - R\bar y_a - R\bar y + R\bar y = 0`$ for every $`a`$ and likewise
$`\sum_a \gamma_{ar} = 0`$ for every $`r`$, which kills $`\sum \alpha_a\gamma_{ar}`$ and
$`\sum\beta_r\gamma_{ar}`$. Finally $`\sum_{a,r}\alpha_a\beta_r = (\sum_a\alpha_a)(\sum_r\beta_r) = 0`$. $`\square`$

The ratio $`SS_x / SS_{\text{total}}`$ is the share of the variation that source $`x`$ accounts for.

*Implemented in* `analysis.two_way_decomposition`. *Checked by* `test_9_1_grid_decomposition`.

### Proposition 9.2 (what noise alone contributes, and how to remove it)

Suppose $`y_{ars} = m_{ar} + \varepsilon_{ars}`$ with independent errors of mean zero and variance
$`\sigma^2_{ar}`$, and let $`\bar\sigma^2`$ be the average of the $`\sigma^2_{ar}`$ over cells. Decompose
the table of cell means $`m_{ar}`$ as in 9.1 into $`\alpha^m_a`$, $`\beta^m_r`$, $`\gamma^m_{ar}`$. Then

```math
\mathbb{E}\, SS_{\text{arch}} = RS\sum_a (\alpha^m_a)^2 + (A-1)\,\bar\sigma^2, \qquad
\mathbb{E}\, SS_{\text{recipe}} = AS\sum_r (\beta^m_r)^2 + (R-1)\,\bar\sigma^2,
```

```math
\mathbb{E}\, SS_{\text{inter}} = S\sum_{a,r} (\gamma^m_{ar})^2 + (A-1)(R-1)\,\bar\sigma^2, \qquad
\mathbb{E}\, SS_{\text{seed}} = AR(S-1)\,\bar\sigma^2 .
```

Consequently, with $`MS_{\text{seed}} = SS_{\text{seed}} / (AR(S-1))`$ and $`df_x`$ the multiplier of
$`\bar\sigma^2`$ in the line for source $`x`$, the quantity $`SS_x - df_x \cdot MS_{\text{seed}}`$ is an unbiased
estimate of the systematic part of $`SS_x`$.

*Proof.* $`\bar y_a - \bar y = \alpha^m_a + (\bar\varepsilon_a - \bar\varepsilon)`$, and the cross term has
mean zero, so $`\mathbb{E}\,SS_{\text{arch}} = RS\sum_a(\alpha^m_a)^2 + RS\,\mathbb{E}\sum_a(\bar\varepsilon_a - \bar\varepsilon)^2`$.
By the identity $`\sum_a (x_a - \bar x)^2 = \sum_a x_a^2 - A\bar x^2`$ and independence,

```math
\mathbb{E}\sum_a(\bar\varepsilon_a - \bar\varepsilon)^2 = \sum_a \operatorname{Var}(\bar\varepsilon_a) - A\operatorname{Var}(\bar\varepsilon)
= \frac{1}{R^2 S}\sum_{a,r}\sigma^2_{ar}\Big(1 - \frac1A\Big) = \frac{(A-1)\,\bar\sigma^2}{RS},
```

using $`\operatorname{Var}(\bar\varepsilon_a) = \frac{1}{R^2S}\sum_r\sigma^2_{ar}`$,
$`\operatorname{Var}(\bar\varepsilon) = \frac{1}{A^2R^2S}\sum_{a,r}\sigma^2_{ar}`$ and
$`\sum_{a,r}\sigma^2_{ar} = AR\,\bar\sigma^2`$. The recipe line is the same with the roles
exchanged. For the cells, the same identity gives
$`\mathbb{E}\, S\sum_{a,r}(\bar\varepsilon_{ar} - \bar\varepsilon)^2 = \sum_{a,r}\sigma^2_{ar} - \frac{1}{AR}\sum_{a,r}\sigma^2_{ar} = (AR-1)\bar\sigma^2`$;
by 9.1 applied to the noise this between-cell total is the sum of the three noise contributions,
so the interaction receives $`(AR - 1) - (A-1) - (R-1) = (A-1)(R-1)`$ times $`\bar\sigma^2`$. Finally each
cell's $`\sum_s (y_{ars} - \bar y_{ar})^2`$ has expectation $`(S-1)\sigma^2_{ar}`$. $`\square`$

Two consequences. First, a factor with more levels collects more noise: with no real effects at
all, source $`x`$ still receives the share $`df_x/(ARS - 1)`$. Second, the correction does not need
equal variances across cells, only a balanced design and independent runs.

*Implemented in* `analysis.two_way_decomposition` (field `corrected`).
*Checked by* `test_9_2_noise_correction`.

### Proposition 9.3 (what an architecture effect means)

For two architectures with function classes $`\mathcal F_a, \mathcal F_{a'}`$ and trained outputs
$`\hat\theta_a, \hat\theta_{a'}`$, write $`G_a = R(\hat\theta_a) - R_{\mathcal F_a}`$ for the training gap. Then

```math
R(\hat\theta_a) - R(\hat\theta_{a'}) = \big(R_{\mathcal F_a} - R_{\mathcal F_{a'}}\big) + \big(G_a - G_{a'}\big).
```

If both architectures have a witness of zero excess risk (Proposition 8.1), the first bracket is
zero and every difference between them, under any recipes, is a difference of training gaps.

*Proof.* Add and subtract $`R_{\mathcal F_a}`$ and $`R_{\mathcal F_{a'}}`$. With witnesses,
$`R_{\mathcal F_a} = R_{\mathcal F_{a'}} = R^\star`$. $`\square`$

This separates two claims that "architecture matters" can mean. The first bracket is
*representation*: what the architecture can express. The second is *trainability*: how the
architecture shapes what a given procedure finds. A trained network that makes no error on the
whole input domain is itself a witness, so the grid certifies the first bracket to be zero for
every architecture that reaches zero error in at least one run. Whatever architecture effect
then remains in 9.1 is trainability, which is a property of the pair (architecture, procedure)
and therefore still a statement about training.

*Checked by* `test_9_3_architecture_effect_identity`.

---

## 10. What the theory does not say

* **(H) is proved here for one task only.** Proposition 0.1 is an identity; it does not say
  which term is larger. Corollary 8.6 settles it for one architecture on modular addition, where
  the approximation term is exactly zero. That is a statement about a small, exactly
  representable task. For tasks without a known exact solution only the lower bounds of
  Corollary 0.2 and Proposition 8.1 are available, and (H) remains a hypothesis.
* **(H) does not say the architecture is irrelevant, and the experiments say it is not.** (H)
  is about the approximation term. An architecture also acts through the training gap, by
  shaping which solutions a procedure finds (Proposition 9.3). In the grid of section 9 all four
  architectures have zero approximation error, yet the architecture is the largest single source
  of variation in test accuracy, ahead of the recipe. "Training is the bottleneck" is supported
  in the sense that representation is not; "the recipe matters more than the architecture" is
  not supported there.
* **The shares of section 9 belong to a grid, not to "architecture" or "recipe".** Proposition
  9.1 decomposes the scores of one set of architectures, one set of recipes and one compute
  budget. Change any of the three and the shares change. In the language-modelling runs
  (`results_gpu/LM_RESULTS.md`), with the architectures and recipes held fixed at 1.7M
  parameters, the recipe's share falls from 72% to 23% and the architecture's rises from 13% to
  73% as the budget grows sixteen-fold. Neither number is a constant of nature, and a share is
  only as representative as the lists it was computed from.
* **At scale nothing is certified.** No exact solution for enwik8 can be written down, so
  Corollary 8.6 has no counterpart there. Trained witnesses (the remark after Proposition 8.1)
  give lower bounds on training gaps and nothing more. In Proposition 9.3 the first bracket is
  therefore unknown: the gap of about 0.25 bits per byte between architectures that persists in
  those runs may be representation, trainability or both, and the theory here cannot say which.
* **The training gap includes the data.** A zero approximation error makes all remaining error
  a training gap, but part of a training gap can be unavoidable for any procedure given a
  finite sample. Proposition 8.2 separates what is certified to be the procedure's fault from
  what is not yet attributed.
* **Smoothness is an assumption.** Sections 1 to 4 assume an $`L`$-smooth objective. Transformer
  losses are not globally smooth; the results describe behaviour in regions where a local
  constant applies, and $`\lambda_{\max}`$ from the diagnostics is the local stand-in for $`L`$.
* **Section 5 is a local model.** It is exact for a quadratic with additive noise and a
  description, not a theorem, for a network near a minimum.
* **PAC-Bayes bounds are usually loose.** Corollary 7.4 identifies which quantities matter and
  in which direction. Evaluated numerically on real networks it is often vacuous unless the
  posterior is optimised (Dziugaite and Roy, 2017). It also requires a bounded, smooth loss,
  not the 0-1 error itself.
* **Flatness is a sufficient condition, and it depends on scale.** Corollary 7.4 bounds the
  risk by flatness *plus* distance; it does not say sharp solutions generalise badly. The
  Hessian is not invariant to rescaling the weights (Dinh et al., 2017), and a network that
  drives its training loss to zero has vanishing curvature whether or not it generalises. In
  this repository's benchmark the solutions that generalise are the *sharper* ones by several
  orders of magnitude (see `results/RESULTS.md`), so raw $`\lambda_{\max}`$ or
  $`\operatorname{tr} H`$ must not be read as a generalisation score.
* **Convergence is to stationary points.** Theorem 1.3 bounds gradient norms. It does not
  distinguish minima that generalise from minima that memorise; that distinction is the
  subject of section 7 and of the experiments.
* **The grid's seeds are reused.** Proposition 9.2 assumes independent runs. In the grid the same
  seeds are used in every cell, so runs that share a seed share a data order and, within an
  architecture, an initialisation. The corrected shares are therefore approximate. Three or
  four architectures and fourteen recipes are also a small sample of either population.
* **The witness is not what training finds.** The constructed solution has a weight norm about
  nineteen times that of a random initialisation and is far from every trained solution. It
  proves existence; it says nothing about reachability, which is the open question.

---

## 11. References

* A. G. Baydin, R. Cornish, D. M. Rubio, M. Schmidt, F. Wood. *Online learning rate adaptation with hypergradient descent.* ICLR 2018.
* Y. Bengio, J. Louradour, R. Collobert, J. Weston. *Curriculum learning.* ICML 2009.
* L. Bottou, O. Bousquet. *The tradeoffs of large scale learning.* NeurIPS 2007.
* O. Catoni. *PAC-Bayesian supervised classification: the thermodynamics of statistical learning.* IMS Lecture Notes, 2007.
* J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, A. Talwalkar. *Gradient descent on neural networks typically occurs at the edge of stability.* ICLR 2021.
* L. Dinh, R. Pascanu, S. Bengio, Y. Bengio. *Sharp minima can generalize for deep nets.* ICML 2017.
* M. D. Donsker, S. R. S. Varadhan. *Asymptotic evaluation of certain Markov process expectations for large time.* Comm. Pure Appl. Math., 1975.
* G. K. Dziugaite, D. M. Roy. *Computing nonvacuous generalization bounds for deep (stochastic) neural networks with many more parameters than training data.* UAI 2017.
* P. Foret, A. Kleiner, H. Mobahi, B. Neyshabur. *Sharpness-aware minimization for efficiently improving generalization.* ICLR 2021.
* S. Ghadimi, G. Lan. *Stochastic first- and zeroth-order methods for nonconvex stochastic programming.* SIAM J. Optim., 2013.
* G. Hinton, O. Vinyals, J. Dean. *Distilling the knowledge in a neural network.* arXiv:1503.02531, 2015.
* W. Hoeffding. *Probability inequalities for sums of bounded random variables.* J. Amer. Statist. Assoc., 1963.
* M. F. Hutchinson. *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.* Comm. Statist. Simulation Comput., 1989.
* P. Izmailov, D. Podoprikhin, T. Garipov, D. Vetrov, A. G. Wilson. *Averaging weights leads to wider optima and better generalization.* UAI 2018.
* K. Jamieson, A. Talwalkar. *Non-stochastic best arm identification and hyperparameter optimization.* AISTATS 2016.
* A. Katharopoulos, F. Fleuret. *Not all samples are created equal: deep learning with importance sampling.* ICML 2018.
* D. P. Kingma, J. Ba. *Adam: a method for stochastic optimization.* ICLR 2015.
* I. Loshchilov, F. Hutter. *SGDR: stochastic gradient descent with warm restarts.* ICLR 2017.
* I. Loshchilov, F. Hutter. *Decoupled weight decay regularization.* ICLR 2019.
* D. A. McAllester. *PAC-Bayesian model averaging.* COLT 1999.
* S. McCandlish, J. Kaplan, D. Amodei. *An empirical model of large-batch training.* arXiv:1812.06162, 2018.
* B. T. Polyak, A. B. Juditsky. *Acceleration of stochastic approximation by averaging.* SIAM J. Control Optim., 1992.
* A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. *Grokking: generalization beyond overfitting on small algorithmic datasets.* arXiv:2201.02177, 2022.
* H. Robbins, S. Monro. *A stochastic approximation method.* Ann. Math. Statist., 1951.
* C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. *Rethinking the Inception architecture for computer vision.* CVPR 2016.
* A. Tarvainen, H. Valpola. *Mean teachers are better role models.* NeurIPS 2017.
