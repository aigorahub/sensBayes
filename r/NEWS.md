# sensBayes 0.4.1

- Warn when protocol calibration or historical pooling crosses decision-rule families.
- Report uncertainty only when the historical fit propagates a noise calibration.
- Recalibrate conflict thresholds (`BF >= 3` or `p < 0.05` for mild, `BF >= 10` or `p < 0.01` for strong) and flag increases in reference posterior variance during prior effective-size searches.
- Add scripted `assurance()` with first-crossing and `require_stable` searches, per-atom quadrature checks for narrow mixture design priors, and selected-row disconnected HDI-width warnings.
- Align two-dimensional count validation with Python and warn when weights temper the ratings posterior.

# sensBayes 0.4.0

- Track source and target protocols on historical priors and warn once per call for uncalibrated transfer.
- Calibrate perceptual noise from paired trials with `compare_protocols()`. Pass fixed ratios or a calibration result to `prior_from_history()`.
- Report finite and local isopower thresholds and adjust cross-protocol archives in Shiny.

# sensBayes 0.3.3

* Initial CRAN release.
* The 'Shiny' dashboard names the standard ratings scale "Hedonic or intensity",
  labels standard-scale `prob_best` as "Chance highest", and adds sweetness
  intensity and saltiness relative-to-reference presets. It also adopts a warm
  off-white palette with a terracotta accent, an italic serif wordmark, and
  tabular numbers.
* `interpret()` for standard and relative Bayesian ratings now says a product
  "has the largest chance of rating highest", and frequentist omnibus p-values
  below 0.001 display as `< 0.001`.

# sensBayes 0.3.2

* Pre-CRAN GitHub and PyPI release.
* Aligned author attribution (John M. Ennis and Daniel M. Ennis) and software
  citation guidance across the R package, Python/PyPI metadata, GitHub README,
  and documentation site.

# sensBayes 0.3.1

* Pre-CRAN GitHub and PyPI release.
* Added the **Ratings** tab to the local 'Shiny' dashboard (`run_app()`),
  bringing full seven-workflow parity (hedonic and JAR/relative presets, wide
  and long CSV upload, automatic aggregate MLE preview, on-demand Bayesian and
  hierarchical subject-effect 'Stan' fits, plots, CSV exports, and runnable R
  code).
* Hierarchical ratings `predicted_probs` and `ideal_proportions` now use
  population-marginal scale `sqrt(sigma^2 + tau_subject^2)` per draw, and
  JAR/relative baseline labels guarantee uniqueness when product names collide
  with `"Ideal"` or `"Ideal (0)"` (or `"Reference"` / `"Reference (0)"`).
* Improved `ratings_mle()` likelihood-ratio stability via centered cell
  deviances for extreme counts and rejected simultaneous `count`/`counts` or
  `weight`/`weights` columns in long data.

# sensBayes 0.3.0

* Pre-CRAN GitHub release.
* Exact mode-centered adaptive Gauss-Legendre quadrature (`discrim_bayes()`)
  in pure R for six one-dimensional forced-choice protocols (`twoAFC`,
  `threeAFC`, `duotrio`, `triangle`, `tetrad`, `hexad`) and three
  two-dimensional criterion protocols (`AnotA`, `samediff`, `twoAC`),
  including equal-covariance multidimensional discrimination (`dim = 2, 3`)
  for `tetrad`, `triangle`, `duotrio`, and `samediff`.
* Shared degree-32 Chebyshev psychometric surrogates for `dim = 1` and
  degree-56 log-failure surrogates for `dim = 2, 3` (`psi()`, `log1m_psi()`,
  `get_surrogate_spec()`, `p_guess()`, `normalize_protocol()`) with
  C1-smooth exponential tails.
* Prior constructors (`prior_half_normal()`, `prior_normal()`,
  `prior_truncated_normal()`, `prior_uniform()`, `prior_mixture()`),
  conflict-aware robust meta-analytic-predictive (MAP) historical borrowing
  (`prior_from_history()`, `prior_conflict()`, `prior_ess()`), and plain-English
  posterior interpretation (`interpret()`).
* Thurstonian ordered-category ratings analysis (`ratings_mle()`,
  `ratings_bayes()`, `hierarchical_ratings_bayes()`) for standard ordered scales
  and Just-About-Right / Relative scales, with exact analytical gradients and
  observed Fisher information, separation/boundary diagnostics, weighted
  `soft_pmfs`, and non-centered subject scale-usage intercepts in 'Stan'.
* Exact dynamic-programming Thurstonian ranking with rank-induced
  dependencies (`ranking_log_z()`, `ranking_probs()`, `ranking_bayes()`,
  `hierarchical_ranking_bayes()`, `ranking_mle()`) plus published benchmark
  datasets (`ennis2013_table3()`, `mckeon_gifts()`).
* S3 posterior methods (`summary()`, `print()`, `plot()`, `hdi()`,
  `prob_different()`, `prob_similar()`), optional Tier 2 hierarchical 'Stan'
  modeling (`hierarchical_discrim()`, `hierarchical_ranking_bayes()`,
  `hierarchical_ratings_bayes()`) via 'cmdstanr', and an optional local 'Shiny'
  dashboard (`run_app()`).
