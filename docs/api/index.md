# API reference

`sensBayes` exposes parallel APIs in **Python** (`sensbayes`) and **R** (`sensBayes`) backed by the same shared Chebyshev surrogates (`shared/chebyshev_coeffs.json`) and identical statistical models.

## Cross-language API map

| Capability | Python (`sensbayes`) | R (`sensBayes`) |
| --- | --- | --- |
| Tier 1 exact Bayesian inference (6 1D + 3 2D protocols) | `discrim_bayes(...)` | `discrim_bayes(...)` |
| Tier 2 hierarchical panelist MCMC (6 1D protocols) | `hierarchical_discrim(...)` | `hierarchical_discrim(...)` |
| Ordered-category ratings (standard and JAR/relative scales) | `ratings_mle(...)`, `ratings_bayes(...)`, `hierarchical_ratings_bayes(...)` | `ratings_mle(...)`, `ratings_bayes(...)`, `hierarchical_ratings_bayes(...)` |
| Thurstonian ranking (aggregate and hierarchical) | `ranking_mle(...)`, `ranking_bayes(...)`, `hierarchical_ranking_bayes(...)` | `ranking_mle(...)`, `ranking_bayes(...)`, `hierarchical_ranking_bayes(...)` |
| Bayesian assurance and HDI-width sample size planning | `assurance(...)` | Sample size tab of `run_app()` |
| Prior constructors | `Prior.half_normal()`, `Prior.normal()`, `Prior.truncated_normal()`, `Prior.uniform()`, `Prior.mixture()` | `prior_half_normal()`, `prior_normal()`, `prior_truncated_normal()`, `prior_uniform()`, `prior_mixture()` |
| Posterior summary table | `fit.summary(prob=..., include_panelists=...)` | `summary(fit, prob = ..., include_panelists = ...)` |
| Highest Density Interval (HDI) | `fit.hdi(prob=..., param=...)` | `hdi(fit, prob = ..., param = ...)` |
| Similarity ROPE $P(\theta < \delta \mid y)$ | `fit.prob_similar(delta, param=...)` | `prob_similar(fit, delta, param = ...)` |
| Difference ROPE $P(\theta > \delta \mid y)$ | `fit.prob_different(delta=0.0, param=...)` | `prob_different(fit, delta = 0, param = ...)` |
| Posterior visualization | `fit.plot(rope=..., hdi_prob=..., param=...)` (Plotly) | `plot(fit, rope = ..., hdi_prob = ..., param = ...)` (`ggplot2` or base R) |
| Interoperability and serialization | `fit.to_dict()`, `fit.to_json()`, `fit.to_arviz()` | `fit$draws` (`posterior::draws_df`), `fit$cmdstan_fit` |
| Psychometric surrogates and utilities | `sensbayes.surrogates.psi`, `log1m_psi`, `p_guess`, `normalize_protocol` | `psi()`, `log1m_psi()`, `p_guess()`, `normalize_protocol()` |

## Language references

- **[Python API reference (`sensbayes`)](python.md)**: auto-generated signatures, parameter annotations, and docstrings from `python/src/sensbayes/`.
- **[R API reference (`sensBayes`)](r.md)**: reference for every exported function and S3 method in `r/NAMESPACE`.
