# Changelog

All notable changes to `sensBayes` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Python and R accept `dim=2` or `dim=3` for equal-covariance Tetrad, Triangle, Duo-Trio, and Same-Different. The forced-choice links share log-failure Chebyshev coefficients, and Same-Different uses chi-square probabilities. Inspired by Greengard et al. (2026), building on Ennis and Mullen (1985, 1986), Kapenga et al. (1987), Ennis and Johnson (1994), and Ennis et al. (1998). [Protocol rules and sources](guide/protocols.md#equal-covariance-sensory-dimensions)

## [0.2.0] - 2026-12-26

### Added

- Bayesian Thurstonian ranking in Python and R, with incomplete blocks, weighted soft PMFs, hierarchical subject effects, exact log normalization, and the published Ennis and Ennis and McKeon fixtures. [Bayesian ranking guide](guide/ranking.md)

- **Ranking** in Streamlit and Shiny. Five presets and the bounded `ranking,count[,weight,subject_id]` CSV editor feed automatic Tier 1 quadrature or an explicit Tier 2 sampling run. Product intervals, a rank-probability heatmap, two CSV exports, and reproducible code are available after fitting. [Dashboard guide](guide/dashboards.md#analyze-a-ranking-study)
- `ranking_mle()` in Python and R, with observed-information confidence intervals and fit diagnostics. **Ranking** compares aggregate MLE and Bayesian fits in both dashboards and can show a Tier 2 MLE before sampling. [Ranking guide](guide/ranking.md#frequentist-ranking-fit)
- Mixture priors for Tier 1 inference and assurance, full-count log marginal likelihoods, and component weights for one- and two-dimensional fits.
- Historical category priors, a safeguard for prior–data conflict, and trial-equivalent prior size in Python and R. [Historical prior guide](guide/historical-priors.md)
- **Use past tests** in both dashboards, with synthetic examples and a mixed-protocol CSV library.
- Exact Frequentist power alongside Bayesian assurance in **Sample size**, with sample sizes stable through the scan and the probability of a wrong call at the d′ limit. [Dashboard guide](guide/dashboards.md)

### Fixed

- Tier 1 ranking quadrature improves one-sided contrast intervals in wide-prior benchmarks and retains precision in fixtures with extreme counts. Three-product convergence uses posterior SD to scale moment changes. Ordinary default-prior fits avoid unnecessary refinement.

## [0.1.0] - 2026-12-24

### Added

- Optional local Streamlit and Shiny dashboards. **Compare** shows exact frequentist tests and a confidence interval alongside Bayesian estimates, with five presets and code that reproduces both columns. **A-not-A and similar**, **Priors and protocols**, **Sample size**, and **Panel** cover the other study and planning workflows. [Dashboard guide](guide/dashboards.md)
- Standalone Python and R packages in the `sensBayes` repository (`shared/`, `python/`, `r/`, `benchmarks/`)
- Shared degree-32 Chebyshev psychometric surrogates (`shared/chebyshev_coeffs.json`, max absolute error `< 3e-13` on $d' \in [0, 8]$ with $C^1$-smooth exponential tails above $d' = 8$) and cross-language validation fixtures (`shared/test_cases.json`)
- Python **`sensbayes`** package:
    - Tier 1 exact mode-centered adaptive Gauss-Legendre quadrature (`discrim_bayes`) across all 6 1D and 3 2D protocols (`< 1 ms` warmed, zero MCMC dependencies)
    - Exact discrete Bayesian assurance and HDI-width sample-size planning (`assurance`)
    - Interactive Plotly posterior visualizations (`plot_posterior` / `BayesDiscrimResult.plot()`) and lazy ArviZ export (`to_arviz()`)
    - Lazily imported Tier 2 hierarchical panelist modeling (`hierarchical_discrim`) with PyMC 6 (`nutpie` Rust NUTS and `numpyro` JAX samplers) and native NumPyro (JAX `float64`) backends
- Standalone R **`sensBayes`** package (`r/`):
    - Vectorized pure base-R Tier 1 adaptive quadrature (`discrim_bayes`) with no C++ compiler required
    - S3 methods (`summary`, `print`, `hdi`, `prob_similar`, `prob_different`, `plot` with `ggplot2` or base-R fallback)
    - Lazily loaded Tier 2 Stan hierarchical modeling (`hierarchical_discrim`) via `cmdstanr`
- Reproducible 4-way cross-language hierarchical MCMC benchmarks (`benchmarks/`) verifying convergence, 3-SD ground-truth recovery, and pairwise combined-MCSE parity across PyMC (`nutpie`), PyMC (`numpyro`), native NumPyro, and Stan (`cmdstanr`)

### Model defaults and bounds

- Tier 2 uses `Normal(0, 1.5)` for the latent population mean. `HalfNormal(1.5)` remains available and is still the default for Tier 1 d-prime.
- Signed priors expand the default A-not-A and 2-AC integration domain to `[-8, 8]`. Fits record effective bounds and warn when a custom prior or bounds excludes more than 0.1% of prior mass.
- Tier 2 summaries include panelist labels and Monte Carlo standard errors. Probability methods warn at or below the target parameter's lower support bound.
- The prior constructors are HalfNormal, Normal, TruncatedNormal, and Uniform. The provisional Python beta prior constructor was removed.

## Related packages

Frequentist sensory discrimination models are available in [sensPy](https://github.com/aigorahub/sensPy) (0.3.0 on GitHub) and [sensR](https://cran.r-project.org/package=sensR) (1.5-5 on [GitHub](https://github.com/aigorahub/sensR)). The A-not-A false-alarm convention is consistent across the packages.
