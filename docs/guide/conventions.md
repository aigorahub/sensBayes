# Modeling Conventions

This page documents the exact parameterization and argument conventions used throughout `sensBayes` in both Python and R so you can interpret results unambiguously and avoid subtle pitfalls.

## `A-not-A` Argument Semantics

Both Python `sensbayes.discrim_bayes(..., method="anota")` and R `sensBayes::discrim_bayes(..., method = "AnotA")` follow authoritative **`sensR::AnotA(x1, n1, x2, n2)`** semantics:

- `hits` (`x1`): number of `"A"` responses on **A-samples** out of `n_a` (`n1`) A-samples.
- `false_alarms` (`x2`): number of `"A"` responses on **Not-A samples** out of `n_not_a` (`n2`) Not-A samples.

Under this convention, the signal-detection likelihood is:

$$P(\text{"A"} \mid A) = \Phi(d' - \tau), \qquad P(\text{"A"} \mid \text{not-}A) = \Phi(-\tau)$$

!!! note "Why Python Requires Keyword-Only Arguments for `A-not-A`"
    Supply the four counts by keyword in Python. The count convention also matches sensPy 0.3.0.

    In R, `sensBayes::discrim_bayes(..., method = "AnotA")` accepts either `x1, n1, x2, n2` (matching `sensR::AnotA`) or the explicit aliases `hits, n_a, false_alarms, n_not_a`.

## `2-AC` Response Ordering and Signed $d'$

For the 2-AC protocol (`method="twoac"` / `"2-AC"` / `"twoAC"`), counts are passed in the same order as `sensR::twoAC`:

- `data = (n_a, n_no_pref, n_b)` in Python
- `data = c(n_a, n_no_pref, n_b)` in R

Positive $d' > 0$ means **B** is perceived as stronger/preferred over **A**:

$$P(\text{"A"}) = \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"no pref"}) = \Phi\!\left(\frac{\tau - d'}{\sqrt{2}}\right) - \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"B"}) = \Phi\!\left(\frac{d' - \tau}{\sqrt{2}}\right)$$

Default integration bounds on $d'$ adapt automatically to the sign of `dprime_prior`:

- If `dprime_prior` is non-negative (such as the default `HalfNormal(1.5)`), `dprime_bounds` defaults to `[0, 8]`.
- If `dprime_prior` is unconstrained (such as `Prior.normal(0.0, 1.5)` / `prior_normal(0, 1.5)`), `dprime_bounds` defaults to `[-8, 8]`, allowing signed bidirectional preference inference.

## Hierarchical Scale Semantics and `softplus` Floor

In Tier 2 `hierarchical_discrim()` (identical across PyMC, NumPyro, and Stan):

$$\eta_j = \mu_{d'} + \sigma_{d'} z_{\text{panelist}[j]} + \sum_g \sigma_g z_{g[j]}, \qquad d'_j = \text{softplus}(\eta_j) = \log(1 + e^{\eta_j})$$

Keep these three distinctions in mind when reading hierarchical summaries and ROPE probabilities:

1. **`mu_dprime` is on the latent pre-softplus scale**, not on the $d'$ scale.
2. **`dprime_pop = softplus(mu_dprime)` is the population-median sensitivity on the $d'$ scale** (because $\text{softplus}$ is strictly increasing, the median of $\text{softplus}(\eta)$ equals $\text{softplus}(\text{median}(\eta)) = \text{softplus}(\mu_{d'})$). By default, `hdi()`, `prob_similar()`, `prob_different()`, and `plot()` on a hierarchical fit operate on `param="dprime_pop"`.
3. **Prior support.** Tier 2 defaults to `Normal(0, 1.5)` on `mu_dprime`. With a nonnegative prior such as `HalfNormal(1.5)`, `dprime_pop` has a lower bound of $\log(2)$. Other positive parameters retain their own lower bound of zero.

`prob_similar(delta)` and `prob_different(delta)` warn when the threshold is at or below the target's lower bound. For `delta = 0` on `dprime_pop`, the difference probability is structurally 1, even under the default Normal prior.

## Summary of Default Priors and Bounds

| Model / Protocol | Parameter | Default Prior | Default Integration Bounds |
| --- | --- | --- | --- |
| Tier 1 — all 1D protocols | $d'$ | $\text{HalfNormal}(1.5)$ | $[0, 8]$ |
| Tier 1 — `A-not-A` | $d'$, $\tau$ | $d' \sim \text{HalfNormal}(1.5)$, $\tau \sim \text{Normal}(0, 2)$ | $d' \in [0, 8]$ (or $[-8, 8]$ with a signed prior), $\tau \in [-5, 5]$ |
| Tier 1 — `same-different` | $d'$, $\tau$ | $d' \sim \text{HalfNormal}(1.5)$, $\tau \sim \text{HalfNormal}(2)$ | $d' \in [0, 8]$, $\tau \in (10^{-6}, 5]$ |
| Tier 1 — `2-AC` | $d'$, $\tau$ | $d' \sim \text{HalfNormal}(1.5)$, $\tau \sim \text{HalfNormal}(2)$ | $d' \in [0, 8]$ (or $[-8, 8]$ if unconstrained), $\tau \in (10^{-6}, 5]$ |
| Tier 2 — `hierarchical_discrim` | $\mu_{d'}$, $\sigma_{d'}$, $\sigma_g$ | $\mu_{d'} \sim \text{Normal}(0, 1.5)$, $\sigma_{d'}, \sigma_g \sim \text{HalfNormal}(0.5)$ | MCMC (unbounded / positive) |
