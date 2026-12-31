# sensBayes

**Bayesian Thurstonian models for sensory discrimination, ordered-category ratings, and ranking in Python and R.**

## Start with your study

### Try it in your browser

Open the public web calculator at [sensbayes.aigora.ai](https://sensbayes.aigora.ai) to try all seven workflows with built-in presets or non-confidential study uploads, with no local installation required. For confidential studies, run the local Python or R dashboard on your own machine.

### Open the local dashboard

After [installation](getting-started/installation.md), run
`sensbayes-dashboard` from a Python terminal or `sensBayes::run_app()` from R.
Enter your counts in the browser. [Dashboard guide](guide/dashboards.md)

### Use an AI assistant

Share [llms.txt](llms.txt), the [full reference](llms-full.txt), or the
[bundled skill](https://raw.githubusercontent.com/aigorahub/sensBayes/main/skills/sensbayes/SKILL.md).
The [AI assistant guide](guide/ai-assistants.md) shows what to tell the assistant
and how to check the result.

### Run a short script

Replace the example counts and set `delta` to the smallest sensory difference
that would matter to your decision.

=== "Python"

    ```python
    from sensbayes import discrim_bayes, interpret

    fit = discrim_bayes(18, 30, method="triangle")
    print(interpret(fit, delta=1.0))
    ```

=== "R"

    ```r
    library(sensBayes)

    fit <- discrim_bayes(18, 30, method = "triangle")
    cat(interpret(fit, delta = 1), "\n")
    ```

## About the package

`sensBayes` provides fast, exact, and cross-language Bayesian inference for Thurstonian sensory discrimination, conflict-aware historical borrowing, and ranking studies in both **Python** (`sensbayes`) and **R** (`sensBayes`), backed by a single shared mathematical source of truth (`shared/chebyshev_coeffs.json`, degree-32 Chebyshev surrogates for 1D protocols and degree-56 log-failure surrogates for equal-covariance multidimensional `dim = 2, 3` Tetrad, Triangle, and Duo-Trio, each with maximum error $< 10^{-12}$ on $d' \in [0, 8]$ and $C^1$-smooth exponential tails for $d' > 8$, plus exact central/noncentral $\chi^2_d$ Same-Different).

## Ordered-category ratings

Place products rated on standard ordered scales or Just-About-Right (JAR) / Relative-to-Reference scales onto the Thurstonian $d'$ scale with exact analytical MLE (`ratings_mle()`), aggregate Bayesian inference (`ratings_bayes()`), and hierarchical subject scale-usage modeling (`hierarchical_ratings_bayes()`), with full `soft_pmfs` support. [Ordered-category ratings guide](guide/ratings.md)

## Bayesian ranking

Fit complete rankings and incomplete-block designs, combine hard observations with weighted ranking PMFs, and estimate subject-level variation. Python and R share an exact log-space normalizer and offer deterministic fits for two or three products under equal dependency. [Bayesian ranking guide](guide/ranking.md)

## Two-tier architecture

- **Tier 1: Exact deterministic quadrature (`discrim_bayes`, `assurance`)**
    - Mode-centered adaptive composite Gauss-Legendre quadrature across all **9 protocols** (six 1D forced-choice + three 2D signal-detection protocols at `dim = 1`) with **zero MCMC dependencies**, plus equal-covariance multidimensional sensitivity (`dim = 2, 3`) for Tetrad, Triangle, and Duo-Trio via shared Chebyshev surrogates and for Same-Different via dedicated central/noncentral $\chi^2_d$ conditional quadrature ([Equal-covariance sensory dimensions](guide/protocols.md#equal-covariance-sensory-dimensions)).
    - **Python (`sensbayes`)**: Numba-accelerated (`< 1 ms` warmed at `dim = 1`), exact continuous HDI and ROPE similarity/difference probabilities, interactive Plotly posterior plots, plus exact discrete Bayesian `assurance()` sample-size planning.
    - **R (`sensBayes`)**: Vectorized pure R (importing only CRAN `jsonlite` and `posterior`, with **no C++ toolchain required**; `1.7-4.1 ms` warmed on typical unreplicated `dim = 1` designs), exact discrete `assurance()` planning, plus S3 methods (`summary`, `print`, `hdi`, `prob_similar`, `prob_different`, `plot`).
    - Verified to $< 10^{-4}$ posterior accuracy up to $n = 10{,}000$, including skewed 2D ridges and bounded priors.

- **Tier 2: Hierarchical panelist modeling (`hierarchical_discrim`)**
    - Identical non-centered softplus hierarchical model with panelist random effects and optional `session_id`, `batch_id`, and `product_pair` random effects across all six 1D protocols (plus `dim = 1, 2, 3` equal-covariance sensitivity for Tetrad, Triangle, and Duo-Trio).
    - **Python (`sensbayes`)**: Lazily imported optional backends: **PyMC 6** (`nutpie` Rust NUTS or `numpyro` JAX samplers) and **native NumPyro** (JAX `float64`). Top-level `import sensbayes` never imports MCMC libraries.
    - **R (`sensBayes`)**: Identical **Stan** model via `cmdstanr` (strictly in `Suggests`, loaded lazily).
    - **4-way cross-language parity**: All 24 runs had zero divergences and maximum $\hat{R} < 1.01$. All 5,496 MCSE checks and 5,496 HDI checks passed. See [Benchmarks](guide/benchmarks.md).

## Quick example

=== "Python"

    ```python
    from sensbayes import Prior, assurance, discrim_bayes, hierarchical_discrim

    # Tier 1: Exact Bayesian inference (< 1 ms warmed, zero MCMC deps)
    fit = discrim_bayes(18, 30, method="triangle")
    print(fit.summary())
    print("95% HDI:", fit.hdi(0.95))
    print("P(d' < 1.0):", fit.prob_similar(1.0))
    print("P(d' > 0.5):", fit.prob_different(0.5))

    # Tier 1 2D: A-not-A (keyword-only counts matching sensR::AnotA)
    anota_fit = discrim_bayes(
        method="A-not-A", hits=16, n_a=20, false_alarms=5, n_not_a=20
    )

    # Bayesian assurance sample-size planning (zero MCMC deps)
    plan = assurance(
        method="tetrad",
        design_prior=Prior.truncated_normal(1.5, 0.4, 0.0, 8.0),
        target_assurance=0.80,
        criterion="difference",
        delta=0.5,
    )
    print(f"Required n = {plan.sample_size} (assurance = {plan.assurance:.3f})")

    # Tier 2: Hierarchical panelist model (PyMC nutpie/numpyro or native NumPyro)
    hfit = hierarchical_discrim(
        correct=[4, 3, 5, 2, 4, 6],
        total=[6, 6, 6, 6, 6, 6],
        method="triangle",
        panelist_id=["P1", "P2", "P3", "P4", "P5", "P6"],
        backend="pymc",     # or "numpyro"
        sampler="nutpie",   # or "numpyro" (under PyMC)
    )
    print(hfit.summary())
    ```

=== "R"

    ```r
    library(sensBayes)

    # Tier 1: Exact Bayesian inference in pure R (no C++ toolchain needed)
    fit <- discrim_bayes(18, 30, method = "triangle")
    summary(fit)
    hdi(fit, prob = 0.95)
    prob_similar(fit, delta = 1.0)
    prob_different(fit, delta = 0.5)

    # Exact discrete Bayesian assurance planning
    plan <- assurance(
      method = "tetrad",
      design_prior = prior_truncated_normal(1.5, 0.4, 0.0, 8.0),
      target_assurance = 0.80,
      criterion = "difference",
      delta = 0.5,
      require_stable = TRUE
    )
    print(plan)

    # Tier 1 2D: A-not-A matching sensR::AnotA(x1, n1, x2, n2)
    anota_fit <- discrim_bayes(
      method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20
    )
    summary(anota_fit)

    # Tier 2: Identical hierarchical model in Stan (requires optional cmdstanr)
    hfit <- hierarchical_discrim(
      correct = c(4, 3, 5, 2, 4, 6),
      total = rep(6, 6),
      method = "triangle",
      panelist_id = paste0("P", 1:6)
    )
    summary(hfit)
    ```

## Supported protocols

| Protocol | Accepted Names | Dimension | Tier 1 (Exact Quadrature) | Tier 2 (Hierarchical MCMC) |
| --- | --- | --- | :---: | :---: |
| 2-AFC | `"2-AFC"`, `"twoafc"`, `"twoAFC"` | 1D closed-form ($p_g = 1/2$) | Python + R | PyMC + NumPyro + Stan |
| 3-AFC | `"3-AFC"`, `"threeafc"`, `"threeAFC"` | 1D Chebyshev-32 ($p_g = 1/3$) | Python + R | PyMC + NumPyro + Stan |
| Duo-Trio | `"duo-trio"`, `"duotrio"`, `"duo"` | 1D closed-form ($p_g = 1/2$) | Python + R | PyMC + NumPyro + Stan |
| Triangle | `"triangle"`, `"tri"` | 1D Chebyshev-32 ($p_g = 1/3$) | Python + R | PyMC + NumPyro + Stan |
| Tetrad | `"tetrad"` | 1D Chebyshev-32 ($p_g = 1/3$) | Python + R | PyMC + NumPyro + Stan |
| Hexad | `"hexad"` | 1D Chebyshev-32 ($p_g = 1/10$) | Python + R | PyMC + NumPyro + Stan |
| A-not-A | `"A-not-A"`, `"anota"`, `"AnotA"` | 2D $(d', \tau \in \mathbb{R})$ | Python + R | Not supported |
| Same-Different | `"same-different"`, `"samediff"` | 2D $(d' \ge 0, \tau > 0)$ | Python + R | Not supported |
| 2-AC | `"2-AC"`, `"twoac"`, `"twoAC"` | 2D $(d', \tau > 0)$ | Python + R | Not supported |

## Documentation map

- [Installation](getting-started/installation.md): Python and R setup and optional Tier 2 MCMC backends
- [Quick start](getting-started/quickstart.md): side-by-side Python and R walkthrough
- [Protocols and surrogates](guide/protocols.md): all nine protocols, psychometric functions, and Chebyshev surrogates
- [Tier 1 exact inference and assurance](guide/tier1.md): adaptive quadrature, priors, ROPE decisions, plotting, and assurance planning
- [Tier 2 hierarchical models](guide/hierarchical.md): non-centered panelist and crossed random-effects modeling in PyMC, NumPyro, and Stan
- [Historical priors](guide/historical-priors.md): conflict-aware robust MAP priors, protocol noise calibration (`compare_protocols()`), sensory ESS, and mixture priors
- [Ordered-category ratings](guide/ratings.md): standard and JAR/Relative Thurstonian ratings (MLE, Bayesian, hierarchical subject intercepts, and soft PMFs)
- [Bayesian ranking](guide/ranking.md): Thurstonian ranking with rank-induced dependencies, incomplete blocks, soft PMFs, and frequentist MLE comparison
- [Interactive dashboards](guide/dashboards.md): local Streamlit and R Shiny side-by-side Bayesian and frequentist workflows
- [Modeling conventions](guide/conventions.md): `A-not-A` semantics, `2-AC` ordering, and hierarchical `softplus` scale notes
- [Benchmarks](guide/benchmarks.md): verified 4-way cross-language MCMC timing and parity benchmarks
- [API reference](api/index.md): Python (`sensbayes`) and R (`sensBayes`) function reference

## Sibling frequentist packages

For frequentist maximum-likelihood estimation, profile-likelihood confidence intervals, power analysis, or Degree-of-Difference (DOD) models:

- **[sensR](https://cran.r-project.org/package=sensR)**: the original R package for frequentist Thurstonian sensory discrimination by Per Bruun Brockhoff and Rune Haubo Bojesen Christensen.
- **[sensPy](https://github.com/aigorahub/sensPy)**: the companion Python package for frequentist Thurstonian sensory discrimination.

## Disclaimer

!!! note "Beta release"
    `sensBayes` is provided "as is", without warranty of any kind. Users are responsible for independently verifying results before relying on them in production, regulatory, or research contexts.

## Authors and citation

`sensBayes` is authored by John M. Ennis (`john.m.ennis@aigora.com`) and Daniel M. Ennis.

If you use `sensBayes` in research or reporting, cite it as:

> Ennis, J. M., & Ennis, D. M. (2026). sensBayes: Bayesian Thurstonian Models for Sensory Discrimination, Ratings, and Ranking in Python and R. https://github.com/aigorahub/sensBayes

Machine-readable citation metadata is available in [CITATION.cff](https://github.com/aigorahub/sensBayes/blob/main/CITATION.cff).

## License and acknowledgments

Licensed under the **GNU General Public License version 2.0 or later** (`GPL-2.0-or-later`).

Built upon the foundational Thurstonian sensory discrimination framework of [sensR](https://cran.r-project.org/package=sensR) by Per Bruun Brockhoff and Rune Haubo Bojesen Christensen, and Ennis & Jesionka (2011).
