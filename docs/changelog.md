# Changelog

All notable changes to `sensBayes` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.1] - 2026-12-30

- Protocol comparisons and historical fits warn when they mix unspecified and specified-direction tests. Historical fits report calibration uncertainty only when it was propagated.
- Historical diagnostics recalibrate conflict thresholds (`BF >= 3` or `p < 0.05` for mild, `BF >= 10` or `p < 0.01` for strong) and flag rises in reference variance during the prior effective-size scan.
- Python and R can choose an assurance target that holds through the end of the search (`require_stable`), resolve narrow mixture design priors cleanly (rejecting unresolved atoms), and warn on disconnected HDI-width regions only for the selected sample size. R now exposes `assurance()` for scripted use.
- Two-dimensional count validation agrees across languages. Weighted ratings fits warn how weights affect credible intervals, and native NumPyro ranking reports sampling time.

## [0.4.0] - 2026-12-30

- Historical priors record their source and target protocols. Changing protocols without a calibration emits an equal-noise warning.
- Python and R support paired perceptual noise estimates with `compare_protocols()`, fixed or uncertain historical transfer, and finite and local isopower thresholds.
- The Streamlit and Shiny dashboards offer relative noise controls in **Details** for cross-protocol archives. [Historical prior guide](guide/historical-priors.md)

## [0.3.3] - 2026-12-29

### Changed

- Dashboards (Streamlit, Shiny, and the hosted web app) name the standard ratings scale **Hedonic or intensity**, label the standard-scale `prob_best` column **Chance highest**, and add two presets: **9-point sweetness intensity (3 products)** and **5-point relative saltiness (3 products)**. The five earlier presets are unchanged.
- The local dashboards share the hosted app's palette and layout: a warm off-white page, dark green-gray ink, a terracotta accent in place of teal, an italic serif wordmark, tabular numbers, press states on buttons, and visible focus rings.
- `interpret()` for standard and relative Bayesian ratings now says a product "has the largest chance of rating highest" instead of "the highest chance of being highest" (Python and R), and frequentist ranking/ratings omnibus p-values below 0.001 display as `< 0.001`.
- The ratings guide gains a [Choose a scale type](guide/ratings.md#choose-a-scale-type) section that maps hedonic, intensity, JAR, and relative studies to `scale_type`.
- Updated `r/NEWS.md` so `0.3.3` is the initial CRAN submission release, superseding `0.3.2` before CRAN reopened.

## [0.3.2] - 2026-12-29

### Changed

- Credited John M. Ennis and Daniel M. Ennis consistently across Python/PyPI package metadata (`python/pyproject.toml`), `CITATION.cff`, `r/DESCRIPTION`, `README.md`, `python/README.md`, and `docs/index.md`.
- Added an **Authors and citation** section with the standard software citation and link to `CITATION.cff` in `README.md`, `python/README.md`, and `docs/index.md`.
- Shipped as a pre-CRAN GitHub and PyPI release (later superseded by `0.3.3` as the initial CRAN submission release before CRAN reopened).

## [0.3.1] - 2026-12-28

### Added

- **Ratings** tab in both local Streamlit and Shiny dashboards with five presets (hedonic, JAR single-product and multi-formulation, and hierarchical panelist scale usage), wide and long CSV editing/upload, automatic aggregate MLE preview without MCMC dependencies, on-demand Bayesian and hierarchical sampling, cut-point aligned category boundaries, JAR/relative ideal profiles, pairwise superiority heatmaps, CSV exports, and runnable Python or R code. [Dashboard guide](guide/dashboards.md#analyze-a-ratings-study)

### Fixed

- Hierarchical ratings `predicted_probs` and `ideal_proportions` in Python and R now compute population-marginal probabilities using `sqrt(sigma^2 + tau_subject^2)` per draw, labeled explicitly in the dashboards.
- `ratings_mle()` and `ratings_bayes()` now allocate guaranteed-unique baseline labels when product names collide with `"Ideal"` / `"Ideal (0)"` or `"Reference"` / `"Reference (0)"`, reject unordered `set`/`frozenset` soft PMFs and simultaneous `count`/`counts` or `weight`/`weights` long columns, and compute `lrt_stat` via centered cell deviances to avoid catastrophic cancellation at extreme counts.
- Updated `README.md`, `python/README.md`, `llms-full.txt`, `skills/sensbayes/SKILL.md`, `docs/guide/ratings.md`, and `r/NEWS.md` for full seven-workflow ratings documentation and plain-language consistency.

## [0.3.0] - 2026-12-28

### Added

- Thurstonian ordered-category ratings in Python and R (`ratings_mle()`, `ratings_bayes()`, and `hierarchical_ratings_bayes()`), covering standard ordered scales, Just-About-Right / relative scales (`scale_type="jar"` / `"relative"`), weighted probabilistic `soft_pmfs`, exact analytical gradients and observed Fisher information, separation/boundary diagnostics, and non-centered hierarchical subject scale-usage intercepts across PyMC (`nutpie`), native NumPyro, and CmdStan. [Ordered-category ratings guide](guide/ratings.md)
- Equal-covariance multidimensional discrimination (`dim=2` or `dim=3`) in Python and R for Tetrad, Triangle, Duo-Trio, and Same-Different. Forced-choice links share degree-56 log-failure Chebyshev coefficients, and Same-Different uses chi-square probabilities. Inspired by Greengard et al. (2026), building on Ennis and Mullen (1985, 1986), Kapenga et al. (1987), Ennis and Johnson (1994), and Ennis et al. (1998). [Protocol rules and sources](guide/protocols.md#equal-covariance-sensory-dimensions)
- CRAN and PyPI release packaging: PEP 561 `py.typed`, PyPI metadata/classifiers and built-wheel smoke checks in `publish.yml`, CRAN-compliant `r/DESCRIPTION`, `r/NEWS.md`, `r/cran-comments.md`, runnable `< 5 s` Rd examples, and dedicated `r-cran-check` CI verification (`R CMD check --as-cran` with `_R_CHECK_DEPENDS_ONLY_=true`).

### Fixed

- Multi-start optimization for `ranking_mle()` in Python and R to avoid local optima on sparse or skewed ranking datasets.
- Same-Different `dim=2, 3` quadrature with mixture priors, ridge resolution, centered conditional variance, and extreme tail stability.
- A-not-A signed mixture priors and custom `tau` priors, bimodal truncated normal mixture means, and `Prior("half_normal", loc=...)` validation.
- Dashboard fixes for Streamlit historical prior persistence and Shiny CSV bare quotes, integer formatting, and R 4.1–4.3 `%||%` compatibility.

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
    - Vectorized pure-R Tier 1 adaptive quadrature (`discrim_bayes`) with no C++ compiler required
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
