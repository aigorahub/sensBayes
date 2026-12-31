# Tier 1: Exact deterministic inference and assurance

Python and R provide `discrim_bayes()` for unreplicated sensory tests and `assurance()` for planning. Both use deterministic quadrature and run without MCMC.

## How adaptive Gauss-Legendre quadrature works

Rather than using a fixed uniform grid (which loses precision at large sample sizes $n$ or along narrow 2D ridges), `discrim_bayes()` adapts the integration mesh directly to each posterior:

- **1D protocols (`2-AFC`, `3-AFC`, `duo-trio`, `triangle`, `tetrad`, `hexad`):**
    1. Locate the posterior mode on the intersected prior/domain bounds via coarse scan + golden-section / zoomed refinement.
    2. Measure asymmetric left and right log-posterior drop widths around the mode so both sharp large-$n$ peaks and boundary modes at $d' = 0$ are tightly resolved.
    3. Place composite Gauss-Legendre panels (32-point per panel in Python; 24-point per panel in R) around the mode and compute exact posterior moments plus a spectral CDF.
    4. Evaluate ROPE probabilities (`prob_similar`, `prob_different`), medians, and continuous equal-density Highest Density Intervals (`hdi`) via cubic Hermite CDF evaluation and safeguarded Newton inversion.

- **2D protocols at `dim = 1` (`A-not-A`, `same-different`, `2-AC`):**
    1. For each candidate $d'$, locate the conditional ridge mode $\hat{\tau}(d')$ via analytic warm-starts and safeguarded Newton + zoom refinement, then integrate out $\tau$ using ridge-centered composite Gauss-Legendre panels.
    2. Adapt the outer marginal $d'$ panels directly to $\log p(d' \mid y)$, inserting extra breakpoints whenever the conditional $\tau$-ridge hits a boundary cliff.
    3. Recover both the exact marginal posterior over $d'$ (grid, PDF, CDF, mean, median, SD, HDI, ROPE probabilities) and the exact marginal posterior mean and SD of $\tau$.

Accuracy is verified to $< 10^{-4}$ against high-precision reference posteriors across boundary cases (`0` correct, at-chance, all-correct), bounded priors, skewed 2D ridges, and extreme sample sizes up to $n = 10{,}000$.

For equal-covariance multidimensional sensitivity analysis (`dim = 2, 3`), `discrim_bayes()` uses shared degree-56 Chebyshev surrogates for `tetrad` (summed squared within-pair Mahalanobis distance rule), `triangle`, and `duotrio`, and dedicated exact central/noncentral $\chi^2_d$ conditional quadrature for `samediff`; Python `assurance()` also supports `dim = 1, 2, 3` for `tetrad`, `triangle`, and `duotrio`. See [Equal-covariance sensory dimensions](protocols.md#equal-covariance-sensory-dimensions).

## Working with priors and bounds

Both Python and R expose matching prior constructors:

| Prior Family | Python (`sensbayes`) | R (`sensBayes`) | Support |
| --- | --- | --- | --- |
| Half-Normal | `Prior.half_normal(scale=1.5)` / `HalfNormal(1.5)` | `prior_half_normal(scale = 1.5)` | $[0, \infty)$ |
| Normal | `Prior.normal(loc=0.0, scale=2.0)` / `Normal(0.0, 2.0)` | `prior_normal(loc = 0, scale = 2.0)` | $(-\infty, \infty)$ |
| Truncated Normal | `Prior.truncated_normal(loc=0.0, scale=1.5, lower=0.0, upper=math.inf)` | `prior_truncated_normal(loc = 0, scale = 1.5, lower = 0, upper = Inf)` | $[\text{lower}, \text{upper}]$ |
| Uniform | `Prior.uniform(lower=0.0, upper=8.0)` / `Uniform(0.0, 8.0)` | `prior_uniform(lower = 0, upper = 8)` | $[\text{lower}, \text{upper}]$ |

Integration domains (`dprime_bounds`, `tau_bounds`) are automatically intersected with the prior's support.

=== "Python"

    ```python
    from sensbayes import Prior, discrim_bayes

    fit = discrim_bayes(
        42,
        60,
        method="3-AFC",
        dprime_prior=Prior.truncated_normal(loc=1.0, scale=0.8, lower=0.0, upper=5.0),
        hdi_prob=0.90,
    )

    print(fit.summary())              # uses default hdi_prob=0.90
    print(fit.hdi(0.95))              # override credible mass on demand
    print(fit.prob_similar(0.75))     # P(d' < 0.75 | y)
    print(fit.prob_different(0.75))   # P(d' > 0.75 | y)
    ```

=== "R"

    ```r
    library(sensBayes)

    fit <- discrim_bayes(
      42,
      60,
      method = "3-AFC",
      dprime_prior = prior_truncated_normal(loc = 1.0, scale = 0.8, lower = 0, upper = 5),
      hdi_prob = 0.90
    )

    summary(fit)                      # uses default hdi_prob = 0.90
    hdi(fit, prob = 0.95)             # override credible mass on demand
    prob_similar(fit, delta = 0.75)   # P(d' < 0.75 | y)
    prob_different(fit, delta = 0.75) # P(d' > 0.75 | y)
    ```

The default prior on Tier 1 d-prime is `HalfNormal(1.5)`. A signed prior widens the default domain for A-not-A and 2-AC to `[-8, 8]`. Each result records `integration_bounds` after intersecting the domain with prior support. A custom prior or bounds choice warns if it excludes more than 0.1% of prior mass.

## Posterior plots and exporting results

=== "Python"

    ```python
    # Interactive Plotly density plot with shaded HDI and optional ROPE
    fig = fit.plot(rope=1.0, hdi_prob=0.95, title="3-AFC Posterior")
    fig.show()

    # Serialize summaries, priors, and metadata to dict or JSON
    payload = fit.to_dict()
    json_str = fit.to_json(indent=2)

    # Convert to ArviZ DataTree lazily (requires optional arviz)
    # idata = fit.to_arviz(n_draws=4000, random_seed=42)
    ```

=== "R"

    ```r
    # Returns a ggplot2 object when ggplot2 is installed, or draws with base R graphics
    plot(fit, rope = 1.0, hdi_prob = 0.95, title = "3-AFC Posterior")
    ```

## Bayesian assurance sample-size planning (Python)

Bayesian **assurance** is the unconditional predictive probability (averaged over a **design prior** on the true sensitivity $d'$) that a planned experiment of size $n$ will satisfy a specified Bayesian decision rule evaluated under an **analysis prior**.

Unlike frequentist power (which fixes $d'$ at a single point and ignores parameter uncertainty), `assurance()` integrates exactly over both a continuous `design_prior` (or a fixed scalar $d'$ point) and the exact discrete binomial outcome distribution $k \sim \text{Binomial}(n, \Psi(d'))$, with **zero MCMC** and **zero Monte Carlo noise**.

### Supported decision criteria

1. **`criterion="difference"`**: Success when $P(d' > \delta \mid k, n) \ge \text{prob\_threshold}$.
2. **`criterion="similarity"`**: Success when $P(d' < \delta \mid k, n) \ge \text{prob\_threshold}$.
3. **`criterion="hdi_width"`**: Success when $\text{width}\bigl(\text{HDI}_{\text{hdi\_prob}}(d' \mid k, n)\bigr) \le \text{max\_hdi\_width}$.

### Exact minimum sample size vs. fixed-$n$ evaluation

Pass **either** `sample_size` (to evaluate assurance at one $n$) **or** `target_assurance` (to find the exact smallest $n \in [n_{\min}, n_{\max}]$ achieving `target_assurance`). Because binomial critical regions exhibit discrete sawtooth non-monotonicity as $n$ increases, `assurance()` scans $[n_{\min}, n_{\max}]$ sequentially with warm-started critical counts. The default returns the first crossing. To require assurance to stay at or above the target at every size through `n_max`, set `require_stable=True` (R: `require_stable = TRUE`). Use the same settings with `sensBayes::assurance()` in R.

```python
from sensbayes import Prior, assurance

# 1. Evaluate assurance at a fixed sample size n = 60
eval_res = assurance(
    method="triangle",
    design_prior=Prior.truncated_normal(1.5, 0.4, 0.0, 8.0),
    analysis_prior=Prior.half_normal(1.5),
    sample_size=60,
    criterion="difference",
    delta=0.5,
    prob_threshold=0.95,
)
print(f"Assurance at n=60: {eval_res.assurance:.3f} (success for k in {eval_res.critical_k_range})")

# 2. Find minimum sample size for 80% assurance of similarity (d' < 1.0)
sim_plan = assurance(
    method="tetrad",
    design_prior=Prior.truncated_normal(0.2, 0.15, 0.0, 8.0),
    target_assurance=0.80,
    criterion="similarity",
    delta=1.0,
    prob_threshold=0.95,
    n_min=10,
    n_max=300,
)
print(f"Similarity plan: n = {sim_plan.sample_size}, assurance = {sim_plan.assurance:.3f}")

# 3. Precision planning: minimum sample size so 95% HDI width <= 0.8
prec_plan = assurance(
    method="2-AFC",
    design_prior=1.2,  # point design prior is also supported
    target_assurance=0.80,
    criterion="hdi_width",
    max_hdi_width=0.8,
    hdi_prob=0.95,
)
print(f"Precision plan: n = {prec_plan.sample_size}, assurance = {prec_plan.assurance:.3f}")
```
