# sensBayes

**Bayesian Thurstonian models for sensory discrimination, ordered-category ratings, and ranking in Python and R.**

[![Python CI](https://github.com/aigorahub/sensBayes/actions/workflows/pytest.yml/badge.svg)](https://github.com/aigorahub/sensBayes/actions/workflows/pytest.yml)
[![R CMD check](https://github.com/aigorahub/sensBayes/actions/workflows/r-check.yml/badge.svg)](https://github.com/aigorahub/sensBayes/actions/workflows/r-check.yml)
[![Documentation](https://img.shields.io/badge/docs-aigorahub.github.io%2FsensBayes-indigo.svg)](https://aigorahub.github.io/sensBayes/)
[![Web Calculator](https://img.shields.io/badge/web%20app-sensbayes.aigora.ai-9b3d2c.svg)](https://sensbayes.aigora.ai)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v2+](https://img.shields.io/badge/License-GPL%20v2+-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)

---

## Start with your study

### Try it in your browser

Open the public web calculator at [sensbayes.aigora.ai](https://sensbayes.aigora.ai) to try all seven workflows with built-in presets or non-confidential study uploads, with no installation required. For confidential studies, run one of the local dashboards on your own computer.

### Open the local dashboard

After [installation](#installation), run one command and enter your counts in the browser:

- Python: `sensbayes-dashboard`
- R: `sensBayes::run_app()`

Both dashboards run locally on loopback and pair classical tests with Bayesian summaries. [Dashboard guide](https://aigorahub.github.io/sensBayes/guide/dashboards/)

### Use an AI assistant

Share [llms.txt](llms.txt) or point your coding assistant at the [bundled skill](skills/sensbayes/SKILL.md). Use the [full reference](llms-full.txt) for exact argument names and example scripts.

### Run a short script

The example below evaluates a triangle test with 18 correct answers out of 30. Replace the counts and set `delta` to the smallest d-prime that matters to your decision.

```python
from sensbayes import discrim_bayes, interpret

fit = discrim_bayes(18, 30, method="triangle")
print(interpret(fit, delta=1.0))
```

```r
library(sensBayes)

fit <- discrim_bayes(18, 30, method = "triangle")
cat(interpret(fit, delta = 1), "\n")
```

---

## What sensBayes covers

`sensBayes` brings sensory difference tests, historical borrowing, ordered-category ratings, and rankings onto a single Thurstonian d-prime scale in both Python (`sensbayes`) and R (`sensBayes`). Both packages share the same psychometric tables and exact ranking normalizer, with cross-language numerical parity checks.

- **Unreplicated discrimination and sample-size planning (`discrim_bayes`, `assurance`):** Deterministic adaptive quadrature across all nine forced-choice and criterion protocols, plus equal-covariance multidimensional models (`dim = 1, 2, 3`) for Tetrad, Triangle, Duo-Trio, and Same-Different. Typical warmed `dim = 1` `discrim_bayes()` fits run in under 1 ms in Python and 1 to 4 ms in pure R with no MCMC or C++ compiler required. For the six one-dimensional forced-choice protocols (and `dim = 2, 3` where multidimensional links exist), `assurance()` plans exact discrete sample sizes in both Python and R, with first-crossing and stable-horizon (`require_stable`) search.
- **Historical borrowing and protocol calibration (`prior_from_history`, `compare_protocols`):** Builds conflict-aware robust meta-analytic-predictive (MAP) priors from past studies, tracks source and target protocols, checks prior-data conflict (`evaluate_conflict()` / `prior_conflict()`), estimates trial-equivalent prior size (`prior_ess()`), calibrates perceptual noise ratios across paired same-family studies, and computes finite and local isopower thresholds (`isopower_threshold()`, `asymptotic_isopower_limit()`). [Historical prior guide](https://aigorahub.github.io/sensBayes/guide/historical-priors/)
- **Replicated panels (`hierarchical_discrim`):** Fits an identical non-centered hierarchical panelist model (with optional session, batch, and product-pair effects) using optional, lazily imported MCMC backends: PyMC 6 (`nutpie` or `numpyro`) and native NumPyro in Python, or Stan (`cmdstanr`) in R.
- **Ordered-category ratings (`ratings_mle`, `ratings_bayes`, `hierarchical_ratings_bayes`):** Analyzes standard hedonic or intensity scales and Just-About-Right (JAR) or Relative-to-Reference scales with analytical gradients, observed Fisher information, separation diagnostics, weighted `soft_pmfs`, and hierarchical subject scale-usage intercepts. [Ordered-category ratings guide](https://aigorahub.github.io/sensBayes/guide/ratings/)
- **Thurstonian ranking (`ranking_mle`, `ranking_bayes`, `hierarchical_ranking_bayes`):** Estimates product locations, pairwise differences, and rank probabilities from complete or incomplete-block rankings with rank-induced dependencies and optional weighted ranking PMFs. Two- and three-product equal-dependency aggregate fits run deterministically without MCMC. [Ranking guide](https://aigorahub.github.io/sensBayes/guide/ranking/)

---

## Installation

### Python (`sensbayes`)

Install from PyPI (Python `>=3.12,<3.15`):

```bash
# Core package: exact quadrature, historical borrowing, assurance, ratings MLE, ranking (no MCMC deps)
pip install sensbayes

# Local Streamlit dashboard
pip install "sensbayes[dashboard]"

# Optional Tier 2 MCMC backends (PyMC + nutpie and/or native NumPyro)
pip install "sensbayes[bayes]"
# Or pick one backend: "sensbayes[bayes-pymc]" or "sensbayes[bayes-numpyro]"
```

You can also install directly from GitHub or a local checkout:

```bash
pip install "git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
pip install "./python[bayes]"
```

Importing `sensbayes` loads only the core package. Optional MCMC libraries are imported only when you call a sampling function.

### R (`sensBayes`)

All Tier 1 discrimination, historical borrowing, protocol calibration, discrete `assurance()`, and classical ratings/ranking workflows install and run in pure R (importing only CRAN `jsonlite` and `posterior`, with no C++ compiler required):

```r
# Install directly from GitHub (pure R, no C++ compiler needed)
install.packages("remotes")
remotes::install_github("aigorahub/sensBayes", subdir = "r")

# Or from a local checkout
install.packages("r", repos = NULL, type = "source")

# Optional: enable Tier 2 hierarchical Stan models via cmdstanr
install.packages(
  "cmdstanr",
  repos = c("https://stan-dev.r-universe.dev", getOption("repos"))
)
cmdstanr::install_cmdstan(cores = 2)
```

### Local dashboards

Both local dashboards expose seven matched tabs: **Compare**, **A-not-A and similar**, **Priors and protocols**, **Sample size**, **Panel**, **Ratings**, and **Ranking**. Each tab provides CSV export and reproducible Python or R code under **Details**, and **Priors and protocols** (past tests), **Panel**, **Ratings**, and **Ranking** also accept CSV uploads.

```bash
pip install "sensbayes[dashboard]"
sensbayes-dashboard
```

```r
install.packages(c("shiny", "bslib"))
sensBayes::run_app()
```

See the [dashboard guide](https://aigorahub.github.io/sensBayes/guide/dashboards/) for CSV formats, limits, and optional sampler dependencies.

---

## Supported protocols

| Protocol | Type | Tier 1 (Exact quadrature) | Tier 2 (Hierarchical MCMC) |
| --- | --- | :---: | :---: |
| `2-AFC` (`twoafc` / `twoAFC`) | 1D closed-form | Python + R | PyMC + NumPyro + Stan |
| `3-AFC` (`threeafc` / `threeAFC`) | 1D Chebyshev-32 | Python + R | PyMC + NumPyro + Stan |
| `duo-trio` (`duotrio`) | 1D closed-form | Python + R | PyMC + NumPyro + Stan |
| `triangle` | 1D Chebyshev-32 | Python + R | PyMC + NumPyro + Stan |
| `tetrad` | 1D Chebyshev-32 | Python + R | PyMC + NumPyro + Stan |
| `hexad` | 1D Chebyshev-32 | Python + R | PyMC + NumPyro + Stan |
| `A-not-A` (`anota` / `AnotA`) | 2D $(d', \tau)$ | Python + R | Not supported |
| `same-different` (`samediff`) | 2D $(d', \tau > 0)$ | Python + R | Not supported |
| `2-AC` (`twoac` / `twoAC`) | 2D $(d', \tau > 0)$ | Python + R | Not supported |

---

## Quick start

### Python (`sensbayes`)

```python
from sensbayes import Prior, assurance, discrim_bayes, hierarchical_discrim

# Tier 1: exact Bayesian inference (< 1 ms warmed, no MCMC deps)
fit = discrim_bayes(18, 30, method="triangle")
print(fit.summary())
print("95% HDI:", fit.hdi(0.95))
print("P(d' < 1.0):", fit.prob_similar(1.0))
print("P(d' > 0.5):", fit.prob_different(0.5))

# Tier 1 2D: A-not-A (keyword-only counts following sensR::AnotA semantics)
anota_fit = discrim_bayes(
    method="A-not-A", hits=16, n_a=20, false_alarms=5, n_not_a=20
)

# Exact discrete Bayesian assurance planning
plan = assurance(
    method="tetrad",
    design_prior=Prior.truncated_normal(1.5, 0.4, 0.0, 8.0),
    target_assurance=0.80,
    criterion="difference",
    delta=0.5,
    require_stable=True,
)
print(f"Required sample size: n = {plan.sample_size} (assurance = {plan.assurance:.3f})")

# Tier 2: non-centered hierarchical panelist model (PyMC nutpie, PyMC numpyro, or native NumPyro)
hfit = hierarchical_discrim(
    correct=[4, 3, 5, 2, 4, 6],
    total=[6, 6, 6, 6, 6, 6],
    method="triangle",
    panelist_id=["P1", "P2", "P3", "P4", "P5", "P6"],
    backend="pymc",      # or "numpyro"
    sampler="nutpie",    # or "numpyro" (under PyMC)
)
print(hfit.summary())
```

### R (`sensBayes`)

```r
library(sensBayes)

# Tier 1: exact Bayesian inference in pure R (no C++ toolchain needed)
fit <- discrim_bayes(18, 30, method = "triangle")
summary(fit)
hdi(fit, prob = 0.95)
prob_similar(fit, delta = 1.0)

# Tier 1 2D: A-not-A matching sensR::AnotA(x1, n1, x2, n2)
anota_fit <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20)
summary(anota_fit)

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

# Tier 2: identical hierarchical model in Stan (requires optional cmdstanr)
hfit <- hierarchical_discrim(
  correct = c(4, 3, 5, 2, 4, 6),
  total = rep(6, 6),
  method = "triangle",
  panelist_id = paste0("P", 1:6)
)
summary(hfit)
```

---

## Important modeling conventions

### A-not-A counts

Both Python `sensbayes.discrim_bayes(..., method="anota")` and R `sensBayes::discrim_bayes(..., method = "AnotA")` follow **`sensR::AnotA(x1, n1, x2, n2)`** semantics:

- `hits` (`x1`): `"A"` responses on A-samples out of `n_a` (`n1`) A-samples.
- `false_alarms` (`x2`): `"A"` responses on Not-A samples out of `n_not_a` (`n2`) Not-A samples.

Supply all four counts by keyword.

### Hierarchical scale semantics and `softplus` floor

In the Tier 2 non-centered hierarchical model (identical across PyMC, NumPyro, and Stan):

$$\eta_j = \mu_{d'} + \sigma_{d'} z_{\text{panelist}[j]} + \sum_g \sigma_g z_{g[j]}, \qquad d'_j = \text{softplus}(\eta_j) = \log(1 + e^{\eta_j})$$

- `mu_dprime` is the latent pre-softplus location parameter, not a value on the $d'$ scale.
- `dprime_pop = softplus(mu_dprime)` is the population-median sensitivity on the $d'$ scale and is the default target of `hdi()`, `prob_similar()`, and `prob_different()` on hierarchical fits.
- Tier 2 uses `mu_prior = Normal(0, 1.5)` by default so `dprime_pop` can approach zero. With an explicit nonnegative `mu_prior` such as `HalfNormal(1.5)`, `dprime_pop` has lower bound `log(2)`.
- `prob_similar()` and `prob_different()` warn at or below the parameter's lower support bound.
- Tier 1 uses `HalfNormal(1.5)` for $d'$. For A-not-A and 2-AC with a signed prior, the default domain expands to `[-8, 8]`, and `prob_similar(delta)` evaluates the one-sided probability `P(d' < delta)`. Fits record effective bounds and warn when a custom prior or bound excludes more than 0.1% of prior mass.
- `assurance()` conditions its design prior on `[0, 8]` and normalizes the retained probability mass.

---

## 4-way cross-language benchmark results

Each fit uses the same seeded dataset and `Normal(0, 1.5)` on `mu_dprime` with four parallel chains, 1,000 warmup iterations, and 2,000 draws per chain. Compilation and sampling are timed separately. [Full benchmark report](benchmarks/results.md)

### Protocol: `triangle`

| Dataset | Engine | Compile (s) | Sample (s) | Total (s) | ESS/s (`mu`) | ESS/s (`sigma`) | `mu_dprime` mean ± sd [95% HDI] (true) | `sigma_dprime` mean ± sd [95% HDI] (true) | `dprime_pop` mean ± sd [95% HDI] | Div | Max R-hat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| `small` (20x4) | PyMC 6 (`nutpie`) | 8.05 | 0.72 | 8.77 | 16010 | 5894 | 1.913 ± 0.355 [1.226, 2.609] (1.80) | 0.392 ± 0.285 [0.000, 0.925] (0.60) | 2.058 ± 0.306 [1.478, 2.675] | 0 | 1.0023 |
| `small` (20x4) | PyMC 6 (`numpyro`) | 2.17 | 0.31 | 2.48 | 30291 | 13507 | 1.918 ± 0.349 [1.228, 2.589] (1.80) | 0.391 ± 0.285 [0.000, 0.931] (0.60) | 2.062 ± 0.301 [1.480, 2.656] | 0 | 1.0015 |
| `small` (20x4) | Native NumPyro (JAX) | 1.29 | 0.13 | 1.42 | 113471 | 35746 | 1.914 ± 0.352 [1.245, 2.619] (1.80) | 0.399 ± 0.296 [0.000, 0.969] (0.60) | 2.059 ± 0.303 [1.494, 2.686] | 0 | 1.0014 |
| `small` (20x4) | Stan (`cmdstanr`) | 10.58 | 3.39 | 13.97 | 2710 | 1210 | 1.923 ± 0.346 [1.239, 2.612] (1.80) | 0.386 ± 0.287 [0.000, 0.936] (0.60) | 2.066 ± 0.299 [1.488, 2.677] | 0 | 1.0021 |
| `medium` (50x6) | PyMC 6 (`nutpie`) | 1.96 | 0.68 | 2.63 | 25768 | 6067 | 2.086 ± 0.167 [1.750, 2.406] (1.80) | 0.226 ± 0.173 [0.000, 0.551] (0.60) | 2.204 ± 0.148 [1.910, 2.493] | 0 | 1.0026 |
| `medium` (50x6) | PyMC 6 (`numpyro`) | 1.64 | 0.33 | 1.97 | 34486 | 12882 | 2.087 ± 0.170 [1.762, 2.423] (1.80) | 0.230 ± 0.174 [0.000, 0.560] (0.60) | 2.205 ± 0.151 [1.920, 2.508] | 0 | 1.0022 |
| `medium` (50x6) | Native NumPyro (JAX) | 0.96 | 0.29 | 1.24 | 37819 | 14002 | 2.088 ± 0.169 [1.761, 2.413] (1.80) | 0.226 ± 0.172 [0.000, 0.552] (0.60) | 2.206 ± 0.150 [1.920, 2.499] | 0 | 1.0013 |
| `medium` (50x6) | Stan (`cmdstanr`) | 0.00 | 8.94 | 8.94 | 1486 | 452 | 2.084 ± 0.172 [1.740, 2.412] (1.80) | 0.228 ± 0.172 [0.000, 0.559] (0.60) | 2.203 ± 0.152 [1.901, 2.498] | 0 | 1.0022 |
| `large` (150x10) | PyMC 6 (`nutpie`) | 1.58 | 1.82 | 3.39 | 3672 | 655 | 1.894 ± 0.089 [1.716, 2.063] (1.80) | 0.504 ± 0.159 [0.171, 0.815] (0.60) | 2.035 ± 0.077 [1.881, 2.183] | 0 | 1.0025 |
| `large` (150x10) | PyMC 6 (`numpyro`) | 1.50 | 0.91 | 2.41 | 12084 | 2259 | 1.894 ± 0.089 [1.725, 2.073] (1.80) | 0.502 ± 0.161 [0.155, 0.805] (0.60) | 2.035 ± 0.077 [1.889, 2.192] | 0 | 1.0033 |
| `large` (150x10) | Native NumPyro (JAX) | 0.89 | 0.84 | 1.73 | 10785 | 1512 | 1.894 ± 0.087 [1.718, 2.058] (1.80) | 0.492 ± 0.170 [0.116, 0.810] (0.60) | 2.034 ± 0.076 [1.883, 2.179] | 0 | 1.0062 |
| `large` (150x10) | Stan (`cmdstanr`) | 0.00 | 25.16 | 25.16 | 344 | 83 | 1.893 ± 0.089 [1.724, 2.075] (1.80) | 0.506 ± 0.161 [0.157, 0.803] (0.60) | 2.033 ± 0.078 [1.888, 2.193] | 0 | 1.0025 |

### Protocol: `tetrad`

| Dataset | Engine | Compile (s) | Sample (s) | Total (s) | ESS/s (`mu`) | ESS/s (`sigma`) | `mu_dprime` mean ± sd [95% HDI] (true) | `sigma_dprime` mean ± sd [95% HDI] (true) | `dprime_pop` mean ± sd [95% HDI] | Div | Max R-hat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| `small` (20x4) | PyMC 6 (`nutpie`) | 1.85 | 0.48 | 2.33 | 27476 | 6621 | 1.153 ± 0.283 [0.597, 1.701] (1.50) | 0.421 ± 0.288 [0.000, 0.963] (0.50) | 1.435 ± 0.212 [1.030, 1.863] | 0 | 1.0021 |
| `small` (20x4) | PyMC 6 (`numpyro`) | 1.21 | 0.28 | 1.49 | 32606 | 11296 | 1.150 ± 0.282 [0.573, 1.684] (1.50) | 0.424 ± 0.290 [0.000, 0.959] (0.50) | 1.433 ± 0.211 [1.018, 1.851] | 0 | 1.0013 |
| `small` (20x4) | Native NumPyro (JAX) | 1.17 | 0.17 | 1.34 | 43628 | 22155 | 1.150 ± 0.285 [0.571, 1.682] (1.50) | 0.433 ± 0.292 [0.001, 0.974] (0.50) | 1.433 ± 0.213 [1.019, 1.853] | 0 | 1.0012 |
| `small` (20x4) | Stan (`cmdstanr`) | 0.00 | 2.97 | 2.97 | 2744 | 1242 | 1.148 ± 0.288 [0.581, 1.701] (1.50) | 0.429 ± 0.292 [0.000, 0.967] (0.50) | 1.431 ± 0.215 [1.025, 1.869] | 0 | 1.0017 |
| `medium` (50x6) | PyMC 6 (`nutpie`) | 1.92 | 0.67 | 2.59 | 14870 | 1980 | 1.449 ± 0.142 [1.159, 1.721] (1.50) | 0.457 ± 0.238 [0.000, 0.861] (0.50) | 1.662 ± 0.115 [1.432, 1.885] | 0 | 1.0026 |
| `medium` (50x6) | PyMC 6 (`numpyro`) | 1.24 | 0.35 | 1.59 | 29320 | 6460 | 1.448 ± 0.147 [1.160, 1.734] (1.50) | 0.465 ± 0.234 [0.010, 0.863] (0.50) | 1.661 ± 0.119 [1.427, 1.891] | 0 | 1.0021 |
| `medium` (50x6) | Native NumPyro (JAX) | 0.87 | 0.33 | 1.20 | 18268 | 6272 | 1.449 ± 0.143 [1.171, 1.734] (1.50) | 0.466 ± 0.231 [0.000, 0.848] (0.50) | 1.662 ± 0.115 [1.432, 1.888] | 0 | 1.0025 |
| `medium` (50x6) | Stan (`cmdstanr`) | 0.00 | 7.98 | 7.98 | 1165 | 255 | 1.447 ± 0.143 [1.174, 1.743] (1.50) | 0.466 ± 0.234 [0.001, 0.853] (0.50) | 1.660 ± 0.116 [1.434, 1.894] | 0 | 1.0024 |
| `large` (150x10) | PyMC 6 (`nutpie`) | 1.62 | 1.69 | 3.31 | 3169 | 1088 | 1.449 ± 0.070 [1.315, 1.589] (1.50) | 0.498 ± 0.100 [0.303, 0.691] (0.50) | 1.660 ± 0.057 [1.553, 1.775] | 0 | 1.0024 |
| `large` (150x10) | PyMC 6 (`numpyro`) | 1.04 | 0.54 | 1.58 | 10298 | 4562 | 1.447 ± 0.071 [1.306, 1.583] (1.50) | 0.497 ± 0.098 [0.303, 0.687] (0.50) | 1.659 ± 0.057 [1.546, 1.769] | 0 | 1.0042 |
| `large` (150x10) | Native NumPyro (JAX) | 0.88 | 0.61 | 1.49 | 9369 | 4416 | 1.448 ± 0.069 [1.313, 1.584] (1.50) | 0.494 ± 0.098 [0.307, 0.691] (0.50) | 1.660 ± 0.056 [1.551, 1.771] | 0 | 1.0026 |
| `large` (150x10) | Stan (`cmdstanr`) | 0.00 | 21.31 | 21.31 | 332 | 135 | 1.447 ± 0.068 [1.311, 1.580] (1.50) | 0.498 ± 0.097 [0.312, 0.694] (0.50) | 1.659 ± 0.055 [1.547, 1.764] | 0 | 1.0017 |

### Statistical parity and convergence summary

- Convergence (`divergences == 0`, `max_rhat < 1.01`): 24/24 engine-dataset runs passed.
- Pairwise mean and SD parity: 5,496/5,496 checks passed (tolerance `max(0.005, m * combined MCSE)` with `m = 4` for scalars and `m = 5` for panelist comparisons).
- Pairwise HDI endpoints: 5,496/5,496 checks passed.
- Calibrated 3-SD ground-truth recovery (`|mean - truth| < 3 * posterior_sd`): 40/40 checks passed.

---

## Repository layout

```text
sensBayes/
├── shared/
│   ├── generate_surrogates.py   # Computes Chebyshev coeffs and exact reference posteriors
│   ├── chebyshev_coeffs.json    # Shared degree-32 (dim 1), degree-56 (dim 2/3), and C1 tails
│   └── test_cases.json          # Shared 1D/2D and hierarchical cross-language fixtures
├── python/
│   ├── pyproject.toml           # sensbayes 0.4.1 (Python >=3.12,<3.15)
│   ├── src/sensbayes/           # Tier 1 quadrature, assurance, historical, ratings, ranking, dashboard
│   └── tests/                   # Core, dashboard, and MCMC tests
├── r/
│   ├── DESCRIPTION              # Standalone R package (cmdstanr in Suggests)
│   ├── R/                       # Pure-R surrogates, priors, quadrature, assurance, historical, ratings, ranking
│   ├── inst/extdata/            # Byte-identical chebyshev_coeffs.json
│   ├── inst/stan/               # Stan models for Tier 2 hierarchical fits
│   └── tests/testthat/          # testthat suite (Stan oracle, hierarchical fits, Shiny dashboard)
└── benchmarks/
    ├── run_python.py            # Isolated subprocess runner (PyMC nutpie/numpyro + NumPyro)
    ├── run_r.R                  # Stan (cmdstanr) runner
    ├── compare_all.py           # Convergence, 3-SD recovery, and combined-MCSE parity checks
    └── results.md               # Verified 4-way benchmark table
```

---

## Related frequentist packages

For frequentist maximum-likelihood estimation, profile-likelihood confidence intervals, classical power analysis, or Degree-of-Difference (DOD) models, see [sensR](https://cran.r-project.org/package=sensR) in R and [sensPy](https://github.com/aigorahub/sensPy) in Python.

## Disclaimer

> **Beta release:** `sensBayes` is provided "as is", without warranty of any kind. Users are responsible for independently verifying results before relying on them in production, regulatory, or research contexts.

## Authors and citation

`sensBayes` is authored by John M. Ennis (`john.m.ennis@aigora.com`) and Daniel M. Ennis.

If you use `sensBayes` in research or reporting, cite it as:

> Ennis, J. M., & Ennis, D. M. (2026). sensBayes: Bayesian Thurstonian Models for Sensory Discrimination, Ratings, and Ranking in Python and R. https://github.com/aigorahub/sensBayes

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## License

Licensed under the GNU General Public License version 2.0 or later. See [LICENSE](LICENSE) for details.

## Acknowledgments

Built on the Thurstonian sensory framework of [sensR](https://cran.r-project.org/package=sensR) by Per Bruun Brockhoff and Rune Haubo Bojesen Christensen, Ennis & Jesionka (2011), Ennis & Ennis (2013), and Ennis, Rousseau & Ennis (2014).
