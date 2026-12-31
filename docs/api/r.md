# R API Reference (`sensBayes`)

Complete reference for every exported function and `sensbayes_fit` S3 method in the standalone R package `sensBayes` (`r/`).

## Plain-English summaries

`interpret(x, ...)` returns a character string for a discrimination fit,
historical prior, prior conflict check, Bayesian ranking fit, or maximum
likelihood ranking. For discrimination, use `interpret(fit, delta=NULL, prob=NULL)`.
Omitting `delta` uses 1 d-prime. Set it to your action standard. Supply `prob` to override the fitted credible
interval mass. With a signed discrimination prior, the summary compares
the magnitude of d-prime with the action standard. Ranking uses the interval
reported by the fit.

```r
fit <- sensBayes::discrim_bayes(18, 30, method = "triangle")
cat(sensBayes::interpret(fit, delta = 1), "\n")
```

## Local dashboard

### `run_app()`

Launch the [local Shiny dashboard](../guide/dashboards.md#launch-in-r). Install
`shiny` and `bslib` before calling this function.

```r
run_app(port = getOption("shiny.port"), host = "127.0.0.1",
        launch.browser = interactive(), ...)
```

Supply `port` to use a specific port, or leave it `NULL` to let Shiny choose.
The launcher uses the loopback host by default. Set `launch.browser = FALSE`
to open the URL yourself. Extra arguments pass to `shiny::runApp()`.

## Inference

### `discrim_bayes()`

Exact deterministic Bayesian inference (Tier 1) via vectorized pure-R mode-centered adaptive composite Gauss-Legendre quadrature (imports `jsonlite` and `posterior`; no MCMC or C++ toolchain required).

```r
discrim_bayes(
  correct = NULL,
  total = NULL,
  method = "triangle",
  x1 = NULL,
  n1 = NULL,
  x2 = NULL,
  n2 = NULL,
  hits = NULL,
  n_a = NULL,
  false_alarms = NULL,
  n_not_a = NULL,
  data = NULL,
  dprime_prior = NULL,
  tau_prior = NULL,
  dprime_bounds = NULL,
  tau_bounds = NULL,
  hdi_prob = 0.95,
  dim = 1L,
  nsamesame = NULL,
  ndiffsame = NULL,
  nsamediff = NULL,
  ndiffdiff = NULL
)
```

| Argument | Description |
| --- | --- |
| `correct`, `total` | Non-negative integer counts for 1D protocols (`0 <= correct <= total`, `total > 0`). |
| `method` | Protocol name or alias (default `"triangle"`). Supports `"twoAFC"`, `"threeAFC"`, `"duotrio"`, `"triangle"`, `"tetrad"`, `"hexad"`, `"AnotA"`, `"samediff"`, and `"twoAC"` (plus aliases). |
| `x1`, `n1`, `x2`, `n2` | Counts for `method = "AnotA"` following `sensR::AnotA`: `x1` = `"A"` responses on A-samples out of `n1`, `x2` = `"A"` responses on Not-A samples out of `n2`. |
| `hits`, `n_a`, `false_alarms`, `n_not_a` | Explicit aliases for `x1`, `n1`, `x2`, `n2` in `A-not-A`. |
| `data` | Integer count vector for `samediff` (`c(ss, ds, sd, dd)`) or `twoAC` (`c(n_a, n_no_pref, n_b)`). |
| `nsamesame`, `ndiffsame`, `nsamediff`, `ndiffdiff` | Named same-different counts in the same order as the count vector. Supply either these four names or `data`. |
| `dprime_prior` | `sensbayes_prior` for $d'$ (default `prior_half_normal(1.5)`). |
| `tau_prior` | `sensbayes_prior` for $\tau$ in 2D protocols (default `prior_normal(0, 2)` for `A-not-A`; `prior_half_normal(2)` for `samediff` and `twoAC`). |
| `dprime_bounds`, `tau_bounds` | Optional length-2 numeric integration bounds intersected with prior support. |
| `hdi_prob` | Default credible mass in `(0, 1)` used by `summary()`, `hdi()`, and `plot()` (default `0.95`). `fit$hdi_95` always stores the 95% HDI. |
| `dim` | Whole numeric scalar sensory dimension in `{1, 2, 3}` (default `1L`). Values `2` and `3` are supported for equal-covariance `tetrad` (summed squared within-pair Mahalanobis distance rule), `triangle`, `duotrio`, and `samediff`; directional protocols and `hexad` require `dim = 1L`. See [Equal-covariance sensory dimensions](../guide/protocols.md#equal-covariance-sensory-dimensions). |

**Returns:** An S3 object of class `"sensbayes_fit"` containing `protocol`, `engine = "grid"`, `is_hierarchical = FALSE`, `mean`, `median`, `sd`, `hdi_95`, `d_grid`, `d_weights`, `d_pdf`, `d_cdf`, `tau_summary` (for 2D fits), `data`, and `priors`.

---

### `hierarchical_discrim()`

Fits the non-centered softplus hierarchical Thurstonian discrimination model in **Stan** via lazily loaded `cmdstanr` (Tier 2). Supports all six 1D protocols.

```r
hierarchical_discrim(
  correct,
  total,
  method = "triangle",
  panelist_id = NULL,
  session_id = NULL,
  batch_id = NULL,
  product_pair = NULL,
  mu_prior = NULL,
  sigma_prior = NULL,
  re_prior = NULL,
  chains = 4L,
  iter_warmup = 1000L,
  iter_sampling = 2000L,
  parallel_chains = chains,
  adapt_delta = 0.95,
  seed = NULL,
  refresh = 0L,
  dim = 1L
)
```

| Argument | Description |
| --- | --- |
| `correct`, `total` | Equal-length integer vectors of correct and trial counts (`0 <= correct <= total`, `total > 0`). |
| `method` | 1D discrimination protocol (default `"triangle"`). |
| `panelist_id` | Optional panelist identifier vector (defaults to `seq_along(correct) - 1L`). Must have at least 2 distinct levels when supplied. |
| `session_id`, `batch_id`, `product_pair` | Optional vectors for additional crossed/nested random effects (each requires $\ge 2$ distinct levels). |
| `mu_prior` | Prior for latent `mu_dprime`. The default is `prior_normal(0, 1.5)`. Use `prior_half_normal(1.5)` to require a nonnegative latent mean. |
| `sigma_prior` | `prior_half_normal()` prior for panelist SD `sigma_dprime` (default `prior_half_normal(0.5)`). |
| `re_prior` | `prior_half_normal()` prior for optional random-effect SDs (default `prior_half_normal(0.5)`). |
| `chains`, `iter_warmup`, `iter_sampling`, `parallel_chains`, `adapt_delta`, `seed`, `refresh` | NUTS sampling controls forwarded to `cmdstanr`. |
| `dim` | Whole numeric scalar sensory dimension in `{1, 2, 3}` (default `1L`). Values `2` and `3` are supported for `tetrad` (summed squared-distance rule), `triangle`, and `duotrio`. |

**Returns:** An S3 object of class `"sensbayes_fit"` with `engine = "stan"`, `is_hierarchical = TRUE`, `draws` (`posterior::draws_df`), `cmdstan_fit`, and `diagnostics` (`summary_table`, `divergences`, `num_divergent`, `max_rhat`, `max_rhat_all`, `min_ess_bulk`, `min_ess_tail`, `compile_sec`, `sample_sec`).

---

## Prior Constructors

All constructors return an object of class `"sensbayes_prior"`.

```r
prior_half_normal(scale = 1.5)
prior_normal(loc = 0, scale = 2.0)
prior_truncated_normal(loc = 0, scale = 1.5, lower = 0, upper = Inf)
prior_uniform(lower = 0, upper = 8)
prior_mixture(components, weights)
```

---

Mixtures normalize positive weights and flatten nested components. They can
be supplied for d′ or τ in Tier 1. Tier 1 fits report `log_marginal_likelihood`,
including count coefficients. For a mixture d′ prior, the weights before
and after updating are `prior_component_weights` and
`posterior_component_weights`. For a τ mixture the fields use the `tau_`
prefix. When both axes mix, the `joint_` weights are matrices with d′ rows
and τ columns.

## Bayesian assurance

```r
assurance(method = "triangle", design_prior = 1.5, analysis_prior = NULL,
          sample_size = NULL, target_assurance = NULL,
          criterion = "difference", delta = 0.5, prob_threshold = 0.95,
          max_hdi_width = 0.5, hdi_prob = 0.95,
          n_min = 10L, n_max = 500L, dim = 1L, require_stable = FALSE)
```

Use `sample_size` for a fixed trial count or `target_assurance` to search.
Set `require_stable = TRUE` to choose the first count from which the target
holds through `n_max`. If no count qualifies, the result returns the best
count seen with `reached_target = FALSE`. The result includes the probability
and the critical count range when that range is contiguous.

## Historical priors

```r
prior_from_history(studies, method = NULL, mu_prior = NULL,
                   sigma_prior = NULL, robust_weight = 0.2,
                   robust_prior = NULL, max_components = 3L, l1_tol = 0.01,
                   dim = 1L, target_method = NULL, protocol_noise = NULL)
prior_ess(prior, method = "tetrad", reference_prior = NULL, n_max = 500L,
          dim = 1L)
prior_conflict(history, correct, total, method = NULL, dim = NULL)
```

`prior_from_history()` accepts a data frame with `correct`, `total`, and
an optional `protocol` column. Its `sensbayes_historical_prior` result
includes the analysis `prior`, `map_prior` before the safeguard, `robust_component`,
`l1_error`, and predictive and hyperparameter summaries. Use `print()`
or `summary()` to inspect it.

`prior_ess()` returns the trial-equivalent size on [0, 8] with zero when the prior variance is at least
the reference variance. The logical `"capped"` attribute is true only when
no crossing occurs through `n_max`. The logical `non_monotone` attribute records a rise in expected reference posterior variance during the scan, which also triggers a warning. `prior_conflict()`
returns the conditional Bayes factor and predictive tail, the raw-evidence
update to the safeguard weight, and the conflict level. Set `method`
explicitly for a mixed-protocol history without a target. The conflict cutoffs are a predictive tail below 0.01 or a Bayes factor of at least 10 for strong conflict, and below 0.05 or at least 3 for mild conflict. See the [historical prior
guide](../guide/historical-priors.md) for examples and interpretation.

## Paired protocol calibration

```r
compare_protocols(studies, reference = "triangle", target = "tetrad",
                  dprime_prior = NULL, log_ratio_prior = NULL,
                  ratio_bounds = c(0.25, 4.0), dim = 1L, hdi_prob = 0.95)
isopower_threshold(reference, target, dprime = 1.0, dim = 1L)
asymptotic_isopower_limit(reference, target, dim = 1L)
prob_noise_below(x, threshold)
prob_noise_above(x, threshold)
prob_target_more_powerful(x, dprime = 1.0)
effect_ratio_hdi(x, prob = NULL)
```

Each paired row has `ref_correct`, `ref_total`, `target_correct`, and
`target_total`. The result supports `print()`, `summary()`, `interpret()`,
and `hdi()`. Use it as `protocol_noise` in `prior_from_history()`
to propagate uncertainty in the ratio.

## S3 Methods for `sensbayes_fit`

### `summary(object, prob = NULL, include_panelists = FALSE, ...)`

Returns a `data.frame` summarizing posterior `mean`, `sd`, `median`, `hdi_low`, and `hdi_high` (plus `rhat`, `ess_bulk`, `ess_tail`, `mcse_mean`, and `mcse_sd` for Tier 2 hierarchical fits). Set `include_panelists = TRUE` on a Tier 2 fit to include individual `dprime_panelist[label]` rows with panelist identifiers.

### `print(x, ...)`

Prints a compact header (including `divergences` and `max_rhat` for Tier 2 fits) followed by the rounded `summary()` table, and invisibly returns `x`.

### `hdi(object, prob = NULL, param = NULL, ...)`

Returns a named length-2 numeric vector `c(lower = ..., upper = ...)` giving the shortest `prob` Highest Density Interval. Defaults to `param = "d_prime"` for Tier 1 and `param = "dprime_pop"` for Tier 2 (selectable via `param = "mu_dprime"`, `"sigma_dprime"`, etc.).

### `prob_similar(object, delta, param = NULL, ...)`

Computes the posterior similarity probability $P(\text{param} < \delta \mid y)$. Uses cubic Hermite CDF evaluation on Tier 1 fits and empirical draw proportions on Tier 2 fits. It warns when the threshold is at or below the selected parameter's lower support bound. With a signed prior, the one-sided probability includes all negative values below the threshold.

### `prob_different(object, delta = 0, param = NULL, ...)`

Computes the posterior difference probability $P(\text{param} > \delta \mid y)$. Both probability methods warn at or below the target's lower support bound. For `dprime_pop` under a nonnegative `mu_prior`, the bound is $\log(2)$.

### `plot(x, rope = NULL, hdi_prob = NULL, param = NULL, title = NULL, ...)`

Plots the posterior density with shaded HDI interval, dashed mean line, and optional dotted ROPE threshold line. Returns a `ggplot` object when `ggplot2` is installed, or draws via base R graphics and invisibly returns `x` otherwise.

---

## Psychometric surrogates & utilities

```r
normalize_protocol(protocol)
p_guess(protocol)
get_surrogate_spec(protocol, dim = 1L)
psi(d_prime, protocol, dim = 1L)
log1m_psi(d_prime, protocol, dim = 1L)
```

- **`normalize_protocol(protocol)`**: Maps any supported 1D or 2D protocol name or alias to its canonical lowercase key (`"twoafc"`, `"threeafc"`, `"duotrio"`, `"triangle"`, `"tetrad"`, `"hexad"`, `"anota"`, `"samediff"`, `"twoac"`).
- **`p_guess(protocol)`**: Returns the chance guessing probability for a 1D protocol ($1/2$, $1/3$, or $1/10$).
- **`get_surrogate_spec(protocol, dim = 1L)`**: Returns the packaged Chebyshev coefficient specification, domain, chance probability, and tail parameters for `protocol` and `dim` (`dim = 1` degree 32 for `triangle`, `threeafc`, `tetrad`, and `hexad`; `dim = 2, 3` degree 56 log-failure surrogates for `tetrad`, `triangle`, and `duotrio`).
- **`psi(d_prime, protocol, dim = 1L)`**: Evaluates $\Psi(d')$ via closed forms (`twoafc`, 1D `duotrio`) or shared Chebyshev surrogates with $C^1$ tail extrapolation above $d' = 8$ (`triangle`, `threeafc`, `tetrad`, `hexad`, and `dim = 2, 3` `tetrad`/`triangle`/`duotrio`). For `tetrad` with `dim >= 2`, uses the summed squared within-pair Mahalanobis distance rule.
- **`log1m_psi(d_prime, protocol, dim = 1L)`**: Evaluates $\log(1 - \Psi(d'))$ stably in log-space without underflowing to `-Inf` at large $d'$.


## Ordered-category ratings

| Function | Return value |
| --- | --- |
| `ratings_mle()` | Aggregate `sensbayes_ratings_mle` with product $d'$ estimates, category boundaries, pairwise contrasts, omnibus LRT/Wald tests, ideal proportions (for JAR/relative), and explicit convergence status |
| `ratings_bayes()` | Aggregate `sensbayes_ratings_fit` via Stan (`cmdstanr`) with posterior product locations, boundaries, pairwise probabilities, ideal proportions, and MCMC diagnostics |
| `hierarchical_ratings_bayes()` | Hierarchical `sensbayes_ratings_fit` adding non-centered subject scale-usage intercepts (`tau_subject_summary`, `subject_summary`) |

`summary()`, `print()`, `plot()`, and `interpret()` dispatch on both `sensbayes_ratings_mle` and `sensbayes_ratings_fit`. Use `?ratings_mle` and `?ratings_bayes` for input formats, `scale_type` (`"standard"`, `"jar"`, `"relative"`), `soft_pmfs`, and sampler controls. See the [ordered-category ratings guide](../guide/ratings.md).

## Bayesian ranking

| Function | Return value |
| --- | --- |
| `ranking_bayes()` | Aggregate `sensbayes_ranking_fit` with product locations, pairwise contrasts, rank probabilities and block predictions |
| `ranking_mle()` | Aggregate `sensbayes_ranking_mle` with product and contrast estimates, Wald intervals, and fit status |
| `hierarchical_ranking_bayes()` | Fit with population and subject summaries, contrast SD `tau_mu`, and convergence diagnostics |
| `ranking_log_z(mu, delta)` | Exact log normalizer for a block of 2–12 products |
| `ranking_probs(mu, r, products, order, permutation)` | Permutations, probabilities, log probabilities, and the normalizer |
| `ennis2013_table3()`, `mckeon_gifts()` | Published permutation matrices, counts, labels, orientation, and source |

`summary()`, `print()`, and `plot()` dispatch on `sensbayes_ranking_fit`. `summary()` and `print()` also dispatch on `sensbayes_ranking_mle`. Use `?ranking_mle` for maximum likelihood options and `?ranking_bayes` for prior and sampler arguments. The [Bayesian ranking guide](../guide/ranking.md) gives the hard and soft input schemas.
