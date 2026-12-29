# sensBayes 0.3.0

* Initial CRAN release.
* Exact mode-centered adaptive Gauss-Legendre quadrature (`discrim_bayes()`)
  in pure base R for six one-dimensional forced-choice protocols (`twoAFC`,
  `threeAFC`, `duotrio`, `triangle`, `tetrad`, `hexad`) and three
  two-dimensional criterion protocols (`AnotA`, `samediff`, `twoAC`),
  including equal-covariance multidimensional discrimination (`dim = 2, 3`)
  for `tetrad`, `triangle`, `duotrio`, and `samediff`.
* Shared degree-32 Chebyshev psychometric surrogates (`psi()`, `log1m_psi()`,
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
  dashboard (`run_app()`) with seven workflows including ordered-category and
  JAR/relative **Ratings**.
