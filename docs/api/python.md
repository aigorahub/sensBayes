# Python API Reference (`sensbayes`)

All top-level symbols are importable directly from `sensbayes` without importing any MCMC libraries (`pymc`, `pytensor`, `nutpie`, `numpyro`, `jax`, or `arviz`).

## Inference & study design

### `discrim_bayes`

::: sensbayes.discrim_bayes

### `hierarchical_discrim`

::: sensbayes.hierarchical_discrim

### `assurance`

Set `require_stable=True` to find the first size from which assurance
stays at or above target through `n_max`. The default returns the first crossing.

::: sensbayes.assurance

### `prior_from_history`

::: sensbayes.prior_from_history

### `prior_ess`

::: sensbayes.prior_ess

### `evaluate_conflict`

::: sensbayes.evaluate_conflict

See the [historical prior guide](../guide/historical-priors.md) for the
bounded model, the analysis mixture, and the conflict and prior-size estimands.

## Paired protocol calibration

### `compare_protocols`

::: sensbayes.compare_protocols

### `ProtocolNoiseResult`

::: sensbayes.ProtocolNoiseResult

### `isopower_threshold`

::: sensbayes.isopower_threshold

### `asymptotic_isopower_limit`

::: sensbayes.asymptotic_isopower_limit

## Ordered-Category Ratings

### `ratings_mle`

::: sensbayes.ratings_mle

### `FrequentistRatingsResult`

::: sensbayes.FrequentistRatingsResult

### `ratings_bayes`

::: sensbayes.ratings_bayes

### `hierarchical_ratings_bayes`

::: sensbayes.hierarchical_ratings_bayes

### `BayesRatingsResult`

::: sensbayes.BayesRatingsResult

See the [ordered-category ratings guide](../guide/ratings.md) for standard vs. Just-About-Right / Relative scale parameterizations, soft PMFs, and hierarchical subject scale-usage modeling.

## Ranking

### `ranking_bayes`

::: sensbayes.ranking_bayes

### `ranking_mle`

::: sensbayes.ranking_mle

### `FrequentistRankingResult`

::: sensbayes.FrequentistRankingResult

### `hierarchical_ranking_bayes`

::: sensbayes.hierarchical_ranking_bayes

### `ranking_log_z`

::: sensbayes.ranking_log_z

### `ranking_probs`

::: sensbayes.ranking_probs

### `BayesRankingResult`

::: sensbayes.BayesRankingResult

`ennis2013_table3()` and `mckeon_gifts()` return rankings, counts, product labels, display order, and source metadata. See the [Bayesian ranking guide](../guide/ranking.md) for incomplete blocks, the soft PMF schema, and posterior summaries.

## Priors

### `Prior`

::: sensbayes.Prior

### Mixtures

Use `Prior.mixture(components, weights)` for Tier 1 fits and assurance.
Nested mixtures are flattened and positive weights are normalized.
Tier 1 fits expose `log_marginal_likelihood` and, for mixture axes,
`prior_component_weights` and `posterior_component_weights`.
In 2D, the τ and joint fields use the `tau_` and `joint_` prefixes.

### Convenience prior factories

::: sensbayes.HalfNormal

::: sensbayes.Normal

::: sensbayes.TruncatedNormal

::: sensbayes.Uniform

## Result Containers

### `interpret`

::: sensbayes.interpret

Call `interpret(fit, delta=1.0)` or `fit.interpret(delta=1.0)` for a
plain-English summary. It supports discrimination, historical priors,
prior conflict, Bayesian ranking, maximum likelihood ranking, and assurance.
For discrimination, set the action standard and optionally change the
credible interval mass with `prob`. Omitting `delta` uses 1 d-prime.
With a signed discrimination prior, the summary compares the magnitude of
d-prime with the action standard. Ranking and assurance use the original
fit settings. Read the narrative alongside the detailed result.

### `BayesDiscrimResult`

::: sensbayes.BayesDiscrimResult

### `AssuranceResult`

::: sensbayes.AssuranceResult

### Historical results

::: sensbayes.HistoricalPriorResult

::: sensbayes.PriorConflictResult

::: sensbayes.PriorESSResult

## Psychometric surrogates & utilities

### `psi`

::: sensbayes.surrogates.psi

### `log1m_psi`

::: sensbayes.surrogates.log1m_psi

### `get_surrogate_spec`

::: sensbayes.surrogates.get_surrogate_spec

### `p_guess`

::: sensbayes.surrogates.p_guess

### `normalize_protocol`

::: sensbayes.surrogates.normalize_protocol

## Visualization

### `plot_posterior`

::: sensbayes.plots.plot_posterior
