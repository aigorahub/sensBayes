# Tier 2: Hierarchical panelist models

When panelists complete replicated trials (or when studies span multiple sessions, product batches, or product pairs), assuming a single shared $d'$ across all observations ignores between-panelist heterogeneity and understates uncertainty. `hierarchical_discrim()` fits a non-centered hierarchical Thurstonian model across all six 1D protocols (`2-AFC`, `3-AFC`, `duo-trio`, `triangle`, `tetrad`, `hexad`), and supports equal-covariance multidimensional sensitivity (`dim = 1, 2, 3`) for `tetrad`, `triangle`, and `duotrio` across all four Tier 2 backends ([Equal-covariance sensory dimensions](protocols.md#equal-covariance-sensory-dimensions)).

## Identical mathematical specification across engines

Every Tier 2 backend (**PyMC 6** with `nutpie` and `numpyro` samplers, **native NumPyro** with JAX `float64`, and **Stan** via `cmdstanr`) implements the exact same statistical model and uses the same shared Chebyshev surrogates (`shared/chebyshev_coeffs.json`):

$$\begin{aligned}
\mu_{d'} &\sim \text{Normal}(0, 1.5) \quad \text{(default)} \\
\sigma_{d'} &\sim \text{HalfNormal}(0.5) \\
z_{\text{panelist}, p} &\sim \text{Normal}(0, 1) \qquad (p = 1, \dots, P) \\
\sigma_g &\sim \text{HalfNormal}(0.5), \quad z_{g, \ell} \sim \text{Normal}(0, 1) \quad \text{(for each optional random effect } g\text{)} \\
\eta_j &= \mu_{d'} + \sigma_{d'} z_{\text{panelist}[j]} + \sum_g \sigma_g z_{g[j]} \\
d'_j &= \text{softplus}(\eta_j) = \log\bigl(1 + e^{\eta_j}\bigr) \\
k_j &\sim \text{Binomial}\bigl(n_j,\, \Psi(d'_j)\bigr)
\end{aligned}$$

Two derived quantities on the $d'$ scale are recorded at every MCMC draw:

- **`dprime_pop`** $= \text{softplus}(\mu_{d'})$: population-median sensitivity on the $d'$ scale (default target of `hdi()`, `prob_similar()`, `prob_different()`, and `plot()`).
- **`dprime_panelist[p]`** $= \text{softplus}(\mu_{d'} + \sigma_{d'} z_{\text{panelist}, p})$: individual panelist sensitivity on the $d'$ scale.

!!! warning "Note on the default `mu_prior` and the `softplus` floor"
    Set `mu_prior=Prior.half_normal(1.5)` in Python or `mu_prior = prior_half_normal(1.5)` in R to impose a nonnegative latent mean. This bounds `dprime_pop` below by $\log(2)$. Both probability methods warn at or below the selected parameter's lower bound. [Modeling conventions](conventions.md#hierarchical-scale-semantics-and-softplus-floor)

## Basic panelist model

=== "Python"

    ```python
    from sensbayes import Prior, hierarchical_discrim

    hfit = hierarchical_discrim(
        correct=[4, 3, 5, 2, 4, 6, 5, 3],
        total=[6, 6, 6, 6, 6, 6, 6, 6],
        method="triangle",
        panelist_id=["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"],
        backend="pymc",     # "pymc" (default) or "numpyro"
        sampler="nutpie",   # under PyMC: "nutpie" (default) or "numpyro"
        chains=4,
        tune=1000,
        draws=2000,
        target_accept=0.95,
        random_seed=42,
    )

    print(hfit.summary())
    print(hfit.summary(include_panelists=True))
    ```

=== "R"

    ```r
    library(sensBayes)

    hfit <- hierarchical_discrim(
      correct = c(4, 3, 5, 2, 4, 6, 5, 3),
      total = rep(6, 8),
      method = "triangle",
      panelist_id = paste0("P", 1:8),
      chains = 4L,
      iter_warmup = 1000L,
      iter_sampling = 2000L,
      adapt_delta = 0.95,
      seed = 42L
    )

    summary(hfit)
    summary(hfit, include_panelists = TRUE)
    ```

## Crossed and additional random effects

You can include any combination of `session_id`, `batch_id`, and `product_pair` (each requiring at least 2 distinct levels). Their variance scales share `re_prior` (default `HalfNormal(0.5)`).

=== "Python"

    ```python
    hfit = hierarchical_discrim(
        correct=[4, 5, 3, 4, 6, 5, 2, 3, 4, 5, 3, 4],
        total=[6] * 12,
        method="tetrad",
        panelist_id=["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5", "P5", "P6", "P6"],
        session_id=["S1", "S2"] * 6,
        batch_id=["B1", "B1", "B2", "B2"] * 3,
        mu_prior=Prior.normal(0.0, 1.5),
        sigma_prior=Prior.half_normal(0.5),
        re_prior=Prior.half_normal(0.5),
        backend="numpyro",
        random_seed=42,
    )
    print(hfit.summary())
    ```

=== "R"

    ```r
    hfit <- hierarchical_discrim(
      correct = c(4, 5, 3, 4, 6, 5, 2, 3, 4, 5, 3, 4),
      total = rep(6, 12),
      method = "tetrad",
      panelist_id = rep(paste0("P", 1:6), each = 2),
      session_id = rep(c("S1", "S2"), times = 6),
      batch_id = rep(c("B1", "B1", "B2", "B2"), times = 3),
      mu_prior = prior_normal(0, 1.5),
      sigma_prior = prior_half_normal(0.5),
      re_prior = prior_half_normal(0.5),
      seed = 42L
    )
    summary(hfit)
    ```

## Choosing a backend and sampler

| Language | Backend / Sampler | Install Requirement | Strengths |
| --- | --- | --- | --- |
| Python | `backend="pymc", sampler="nutpie"` (default) | `pip install "./python[bayes-pymc]"` | Rust NUTS sampler; fast compilation and zero JAX dependency |
| Python | `backend="pymc", sampler="numpyro"` | `pip install "./python[bayes]"` | PyMC model graph lowered to JAX XLA with parallel `pmap` chains |
| Python | `backend="numpyro", sampler="nuts"` | `pip install "./python[bayes-numpyro]"` | Direct JAX `float64` model; lowest total runtime in the benchmarks, with ESS/s varying by parameter and dataset |
| R | Stan via `cmdstanr` | `cmdstanr` + `install_cmdstan()` | Native R/Stan workflow; C++ executable is compiled once and cached across calls |

All four engines produce statistically indistinguishable posteriors on identical datasets (see [Benchmarks](benchmarks.md)).

## Diagnostics, posterior queries, and downstream tools

Use `summary(include_panelists=True)` in Python or `summary(fit, include_panelists = TRUE)` in R to see the original panelist labels and Monte Carlo standard errors. A fit warns when it reports divergences, maximum R-hat above 1.01, or minimum bulk or tail ESS below 100 per chain.

JAX samplers enable float64 during sampling. Set `cores=1` in Python to run JAX chains sequentially. JAX fixes the number of host devices on first use, so start a fresh process to change the CPU device count.

Both Python and R automatically compute full-model convergence diagnostics across all scalar and panelist parameters:

- `divergences` in Python and R (`num_divergent` is kept as an R compatibility alias) for divergent NUTS transitions
- `rhat` (rank-normalized $\hat{R}$) and `max_rhat`
- `ess_bulk`, `ess_tail`, `mcse_mean`, and `mcse_sd`
- Separate `compile_sec` and `sample_sec` timings

=== "Python"

    ```python
    print(hfit.diagnostics["divergences"], hfit.diagnostics["max_rhat"])

    # Query dprime_pop (default) or any scalar parameter such as mu_dprime / sigma_dprime
    print("dprime_pop 95% HDI:", hfit.hdi(0.95))
    print("sigma_dprime 95% HDI:", hfit.hdi(0.95, param="sigma_dprime"))
    print("P(dprime_pop > 1.0):", hfit.prob_different(1.0))

    # Plot posterior density for dprime_pop or sigma_dprime
    fig = hfit.plot(param="dprime_pop", rope=1.0)
    fig.show()

    # Access ArviZ DataTree directly
    idata = hfit.to_arviz()
    ```

=== "R"

    ```r
    hfit$diagnostics$divergences
    hfit$diagnostics$max_rhat

    # Query dprime_pop (default) or any scalar parameter such as mu_dprime / sigma_dprime
    hdi(hfit, prob = 0.95)
    hdi(hfit, prob = 0.95, param = "sigma_dprime")
    prob_different(hfit, delta = 1.0)

    # Plot posterior density
    plot(hfit, param = "dprime_pop", rope = 1.0)

    # Access underlying posterior::draws_df or CmdStanMCMC object directly
    head(hfit$draws)
    hfit$cmdstan_fit$cmdstan_summary()
    ```
