# Quick start

This guide walks through the core `sensBayes` workflows in both **Python** and **R**.

## 1. Exact Bayesian inference for 1D protocols (Tier 1)

Suppose a triangle test yields `18` correct identifications out of `30` trials. `discrim_bayes()` computes the exact posterior over $d'$ via mode-centered adaptive Gauss-Legendre quadrature under the default sensory prior $d' \sim \text{HalfNormal}(1.5)$ on $[0, 8]$.

=== "Python"

    ```python
    from sensbayes import discrim_bayes

    fit = discrim_bayes(18, 30, method="triangle")

    print(fit.summary())
    print("95% HDI:", fit.hdi(0.95))
    print("P(d' < 1.0):", fit.prob_similar(1.0))
    print("P(d' > 0.5):", fit.prob_different(0.5))

    # Interactive Plotly posterior density + HDI + ROPE shading
    fig = fit.plot(rope=1.0)
    fig.show()
    ```

=== "R"

    ```r
    library(sensBayes)

    fit <- discrim_bayes(18, 30, method = "triangle")

    summary(fit)
    hdi(fit, prob = 0.95)
    prob_similar(fit, delta = 1.0)
    prob_different(fit, delta = 0.5)

    # Posterior density plot (ggplot2 if installed, base R otherwise)
    plot(fit, rope = 1.0)
    ```

## 2. Exact inference for 2D protocols (A-not-A, Same-Different, 2-AC)

For two-parameter protocols with sensitivity $d'$ and decision criterion $\tau$, `discrim_bayes()` integrates out $\tau$ conditionally along the posterior ridge $\hat{\tau}(d')$ at every quadrature node and returns the exact marginal posterior for $d'$ along with posterior moments for $\tau$.

=== "Python"

    ```python
    from sensbayes import Prior, discrim_bayes

    # A-not-A: keyword-only counts matching sensR::AnotA(x1, n1, x2, n2)
    anota_fit = discrim_bayes(
        method="A-not-A",
        hits=16,
        n_a=20,
        false_alarms=5,
        n_not_a=20,
    )
    print(anota_fit.summary())

    # Same-Different: data=(ss, ds, sd, dd) or explicit keyword counts
    sd_fit = discrim_bayes(method="samediff", data=(15, 5, 6, 14))
    print(sd_fit.summary())

    # 2-AC: data=(n_a, n_no_pref, n_b); allow signed d' with Normal prior
    twoac_fit = discrim_bayes(
        method="twoac",
        data=(12, 8, 25),
        dprime_prior=Prior.normal(0.0, 1.5),
    )
    print(twoac_fit.summary())
    ```

=== "R"

    ```r
    library(sensBayes)

    # A-not-A: accepts sensR::AnotA(x1, n1, x2, n2) or explicit aliases
    anota_fit <- discrim_bayes(
      method = "AnotA",
      x1 = 16, n1 = 20, x2 = 5, n2 = 20
    )
    summary(anota_fit)

    # Same-Different: data = c(ss, ds, sd, dd)
    sd_fit <- discrim_bayes(method = "samediff", data = c(15, 5, 6, 14))
    summary(sd_fit)

    # 2-AC: data = c(n_a, n_no_pref, n_b); allow signed d' with prior_normal()
    twoac_fit <- discrim_bayes(
      method = "twoAC",
      data = c(12, 8, 25),
      dprime_prior = prior_normal(0, 1.5)
    )
    summary(twoac_fit)
    ```

## 3. Custom priors

Both languages provide matching prior constructors (`HalfNormal`, `Normal`, `TruncatedNormal`, `Uniform`).

=== "Python"

    ```python
    from sensbayes import Prior, discrim_bayes

    fit = discrim_bayes(
        22,
        30,
        method="tetrad",
        dprime_prior=Prior.truncated_normal(loc=1.2, scale=0.6, lower=0.0, upper=6.0),
        hdi_prob=0.90,
    )
    print(fit.summary())
    ```

=== "R"

    ```r
    library(sensBayes)

    fit <- discrim_bayes(
      22,
      30,
      method = "tetrad",
      dprime_prior = prior_truncated_normal(loc = 1.2, scale = 0.6, lower = 0, upper = 6),
      hdi_prob = 0.90
    )
    summary(fit)
    ```

## 4. Bayesian assurance sample-size planning

`assurance()` computes exact discrete Bayesian assurance (the predictive probability of meeting a posterior decision criterion) or finds the smallest sample size $n$ achieving `target_assurance`, without running MCMC:

```python
from sensbayes import Prior, assurance

# Minimum sample size so P(d' > 0.5 | y) >= 0.95 happens with >= 80% assurance
plan = assurance(
    method="tetrad",
    design_prior=Prior.truncated_normal(1.5, 0.4, 0.0, 8.0),
    analysis_prior=Prior.half_normal(1.5),
    target_assurance=0.80,
    criterion="difference",
    delta=0.5,
    prob_threshold=0.95,
)
print(f"n = {plan.sample_size}, assurance = {plan.assurance:.3f}, k range = {plan.critical_k_range}")
```

In R, call `sensBayes::assurance()` with the same settings and use
`sensBayes::prior_truncated_normal()` and `sensBayes::prior_half_normal()`
for the priors.

## 5. Hierarchical panelist models (Tier 2)

When panelists complete replicated trials, `hierarchical_discrim()` fits the non-centered hierarchical Thurstonian model across **PyMC 6** (`nutpie` or `numpyro`), **native NumPyro** (JAX `float64`), or **Stan** (`cmdstanr`).

=== "Python"

    ```python
    from sensbayes import Prior, hierarchical_discrim

    hfit = hierarchical_discrim(
        correct=[4, 3, 5, 2, 4, 6],
        total=[6, 6, 6, 6, 6, 6],
        method="triangle",
        panelist_id=["P1", "P2", "P3", "P4", "P5", "P6"],
        backend="pymc",     # or "numpyro"
        sampler="nutpie",   # or "numpyro" (under PyMC)
        random_seed=42,
    )

    print(hfit.summary())
    print("95% HDI (dprime_pop):", hfit.hdi(0.95))
    print("P(dprime_pop > 1.0):", hfit.prob_different(1.0))

    # The default Normal prior allows near-null similarity tests.
    hfit_chance = hierarchical_discrim(
        correct=[2, 2, 1, 3, 2, 2],
        total=[6, 6, 6, 6, 6, 6],
        method="triangle",
        panelist_id=["P1", "P2", "P3", "P4", "P5", "P6"],
        random_seed=42,
    )
    print("P(dprime_pop < 0.5):", hfit_chance.prob_similar(0.5))
    ```

=== "R"

    ```r
    library(sensBayes)

    hfit <- hierarchical_discrim(
      correct = c(4, 3, 5, 2, 4, 6),
      total = rep(6, 6),
      method = "triangle",
      panelist_id = paste0("P", 1:6),
      seed = 42L
    )

    summary(hfit)
    hdi(hfit, prob = 0.95)
    prob_different(hfit, delta = 1.0)

    # The default Normal prior allows near-null similarity tests.
    hfit_chance <- hierarchical_discrim(
      correct = c(2, 2, 1, 3, 2, 2),
      total = rep(6, 6),
      method = "triangle",
      panelist_id = paste0("P", 1:6),
      seed = 42L
    )
    prob_similar(hfit_chance, delta = 0.5)
    ```

## Next steps

- [Protocols and surrogates](../guide/protocols.md): mathematical details of all 9 protocols and Chebyshev surrogates
- [Tier 1 exact inference and assurance](../guide/tier1.md): quadrature accuracy, priors, ROPE decisions, and assurance planning
- [Tier 2 hierarchical models](../guide/hierarchical.md): multi-level panelist, session, batch, and product-pair modeling and diagnostics
- [Modeling conventions](../guide/conventions.md): semantic rules for `A-not-A`, `2-AC`, and `dprime_pop`
