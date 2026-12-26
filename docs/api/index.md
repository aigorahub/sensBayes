# API Reference

`sensBayes` exposes parallel APIs in **Python** (`sensbayes`) and **R** (`sensBayes`) backed by the same shared Chebyshev surrogates (`shared/chebyshev_coeffs.json`) and identical statistical models.

## Cross-Language API Map

| Capability | Python (`sensbayes`) | R (`sensBayes`) |
| --- | --- | --- |
| Tier 1 exact Bayesian inference (6 1D + 3 2D protocols) | `discrim_bayes(...)` | `discrim_bayes(...)` |
| Tier 2 hierarchical panelist MCMC (6 1D protocols) | `hierarchical_discrim(...)` | `hierarchical_discrim(...)` |
| Bayesian assurance & HDI-width sample size planning | `assurance(...)` | — |
| Prior constructors | `Prior.half_normal()`, `Prior.normal()`, `Prior.truncated_normal()`, `Prior.uniform()` (and aliases `HalfNormal`, `Normal`, `TruncatedNormal`, `Uniform`) | `prior_half_normal()`, `prior_normal()`, `prior_truncated_normal()`, `prior_uniform()` |
| Posterior summary table | `fit.summary(prob=..., include_panelists=...)` | `summary(fit, prob = ..., include_panelists = ...)` |
| Highest Density Interval (HDI) | `fit.hdi(prob=..., param=...)` | `hdi(fit, prob = ..., param = ...)` |
| Similarity ROPE $P(\theta < \delta \mid y)$ | `fit.prob_similar(delta, param=...)` | `prob_similar(fit, delta, param = ...)` |
| Difference ROPE $P(\theta > \delta \mid y)$ | `fit.prob_different(delta=0.0, param=...)` | `prob_different(fit, delta = 0, param = ...)` |
| Posterior visualization | `fit.plot(rope=..., hdi_prob=..., param=...)` (Plotly) | `plot(fit, rope = ..., hdi_prob = ..., param = ...)` (`ggplot2` or base R) |
| Interoperability / serialization | `fit.to_dict()`, `fit.to_json()`, `fit.to_arviz()` | `fit$draws` (`posterior::draws_df`), `fit$cmdstan_fit` |
| Psychometric surrogates & utilities | `sensbayes.surrogates.psi`, `log1m_psi`, `p_guess`, `normalize_protocol` | `psi()`, `log1m_psi()`, `p_guess()`, `normalize_protocol()` |

## Language References

- **[Python API Reference (`sensbayes`)](python.md)** — Auto-generated signatures, parameter annotations, and docstrings from `python/src/sensbayes/`.
- **[R API Reference (`sensBayes`)](r.md)** — Complete reference for every exported function and `sensbayes_fit` S3 method in `r/NAMESPACE`.
