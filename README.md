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

Open the public web calculator at [sensbayes.aigora.ai](https://sensbayes.aigora.ai) to explore all seven workflows with built-in presets or non-confidential study uploads, with no installation required. For confidential studies, run one of the local dashboards below.

### Open the local dashboard

After [installation](#installation), run one command and enter your counts in the browser.

- Run `sensbayes-dashboard` in a Python terminal.
- Run `sensBayes::run_app()` in the R console.

The dashboard runs on your computer. [Dashboard guide](docs/guide/dashboards.md)

### Use an AI assistant

Share [llms.txt](llms.txt) or ask your coding assistant to read the
[bundled skill](skills/sensbayes/SKILL.md). Use the [full reference](llms-full.txt)
for exact argument names and example scripts.

### Run a short script

The example uses a triangle test with 18 correct answers out of 30. Replace
the counts and set `delta` to the smallest d-prime that matters to your decision.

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

## Overview

`sensBayes` provides Bayesian sensory discrimination, conflict-aware historical borrowing, ordered-category ratings, and Thurstonian ranking analysis in Python and R, with side-by-side Bayesian and frequentist interactive dashboards. Both packages share the same psychometric functions and exact ranking normalizer.

- **`shared/`**: Generator (`generate_surrogates.py`) producing degree-32 Chebyshev surrogates for one sensory dimension and degree-56 surrogates for dimensions 2 and 3 (`chebyshev_coeffs.json`, max error `< 3e-13` on $d' \in [0, 8]$ with $C^1$-smooth exponential tails above $d' = 8$) and cross-language validation fixtures (`test_cases.json`).
- **`python/`**: Ships **`sensbayes`**:
  - **Tier 1 (`discrim_bayes`, `assurance`):** Numba-accelerated mode-centered adaptive composite Gauss-Legendre quadrature with **zero MCMC dependencies**, `< 1e-4` accuracy (verified up to $n = 10{,}000$, including skewed 2D ridges and bounded priors), and **`< 1 ms` warmed `discrim_bayes()` runtime** across all 9 protocols (six 1D + three 2D), plus exact discrete Bayesian `assurance()`.
  - **Tier 2 (`hierarchical_discrim`):** Non-centered hierarchical panelist modeling on two optional, lazily imported backends: **PyMC 6** (`nutpie` Rust NUTS and `numpyro` JAX samplers) and **native NumPyro** (JAX `float64`).
- **`r/`**: Standalone R package **`sensBayes`**:
  - **Tier 1 (`discrim_bayes`):** Vectorized pure base-R mode-centered adaptive quadrature with **no C++ toolchain required** (`1.7-4.1 ms` warmed on typical unreplicated designs across all 9 protocols).
  - **Tier 2 (`hierarchical_discrim`):** Identical non-centered hierarchical model in **Stan** via `cmdstanr` (strictly in `Suggests`, loaded lazily).
- **`benchmarks/`**: Reproducible 4-way cross-language hierarchical MCMC benchmarks comparing PyMC 6 (`nutpie`), PyMC 6 (`numpyro`), native NumPyro (JAX), and Stan (`cmdstanr`).

---

## Ordered-category ratings

`ratings_mle()`, `ratings_bayes()`, and `hierarchical_ratings_bayes()` analyze products evaluated on standard ordered rating scales (such as 5- or 9-point hedonic or intensity scales) and Just-About-Right (JAR) or Relative-to-Reference scales on the common Thurstonian $d'$ scale. Both Python and R support exact analytical gradients and observed Fisher information, separation diagnostics, weighted `soft_pmfs`, and non-centered hierarchical subject scale-usage intercepts. [Ordered-category ratings guide](docs/guide/ratings.md)

## Bayesian ranking

`ranking_bayes()` estimates product locations, pairwise differences, and rank probabilities from complete rankings of each presented block. It accepts weighted ranking PMFs alongside hard observations. Use `hierarchical_ranking_bayes()` to estimate between-subject variation. For aggregate maximum likelihood estimates and confidence intervals, use `ranking_mle()` in Python or R. [Ranking guide](docs/guide/ranking.md)

## Monorepo structure

```text
sensBayes/
├── shared/
│   ├── generate_surrogates.py   # Computes Chebyshev coeffs + exact reference posteriors
│   ├── chebyshev_coeffs.json    # Shared degree-32 (dim 1), degree-56 (dim 2/3) and C1 tails
│   └── test_cases.json          # Shared 1D/2D & hierarchical cross-language fixtures
├── python/
│   ├── pyproject.toml           # sensbayes 0.4.0 (Python >=3.12,<3.15)
│   ├── src/sensbayes/           # Tier 1 quadrature, assurance, plots, lazy Tier 2 backends
│   └── tests/                   # Quadrature, model, and backend tests
├── r/
│   ├── DESCRIPTION              # Standalone R package (cmdstanr in Suggests)
│   ├── R/                       # Pure-R surrogates, priors, Tier 1 quadrature, S3, Tier 2 Stan
│   ├── inst/extdata/            # Byte-identical chebyshev_coeffs.json
│   ├── inst/stan/               # hierarchical_discrim.stan
│   └── tests/testthat/          # testthat suite (Stan oracle, hierarchical fits, Shiny dashboard)
└── benchmarks/
    ├── run_python.py            # Isolated subprocess runner (PyMC nutpie/numpyro + NumPyro)
    ├── run_r.R                  # Stan (cmdstanr) runner
    ├── compare_all.py           # Enforces convergence, 3-SD recovery & combined-MCSE parity
    └── results.md               # Verified 4-way benchmark table
```

---

## Installation

### Python (`sensbayes`)

Install directly from GitHub (or from a local checkout):

```bash
# Direct install from GitHub
pip install "git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
pip install "sensbayes[dashboard] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
pip install "sensbayes[bayes] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

# Or from a local checkout
pip install ./python
pip install "./python[bayes]"  # Both Tier 2 backends
```

Once published on PyPI, you can also install with `pip install sensbayes`, `pip install "sensbayes[dashboard]"`, or `pip install "sensbayes[bayes]"` (`bayes-pymc`, `bayes-numpyro`, `static-plots`).

Importing `sensbayes` loads the core package. Hierarchical backends load when requested.

### R (`sensBayes`)

Tier 1 (`discrim_bayes`, `psi`, `log1m_psi`, `hdi`, `prob_similar`, `prob_different`, `plot`) installs and runs in pure R with no C++ compiler:

```r
# Install directly from GitHub (pure R, no C++ compiler needed)
install.packages("remotes")
remotes::install_github("aigorahub/sensBayes", subdir = "r")

# Or from a local checkout (after installing CRAN Imports: jsonlite, posterior)
install.packages("r", repos = NULL, type = "source")

# Optional: enable Tier 2 hierarchical Stan models via cmdstanr
install.packages(
  "cmdstanr",
  repos = c("https://stan-dev.r-universe.dev", getOption("repos"))
)
cmdstanr::install_cmdstan(cores = 2)
```

### Local dashboards

Use **Compare** to see frequentist tests and a confidence interval alongside the Bayesian posterior and the chance that d′ exceeds your threshold. Try one of five presets or enter your own counts. The other tabs cover **A-not-A and similar**, **Priors and protocols**, **Sample size**, **Panel**, **Ratings**, and **Ranking**.

Run either dashboard from a checkout.

```bash
pip install "./python[dashboard]"
sensbayes-dashboard
```

```r
install.packages(c("shiny", "bslib"))
sensBayes::run_app()
```

In **Priors and protocols**, open **Use past tests** to compare a new test with a historical library. In **Sample size**, compare exact Frequentist power and Bayesian assurance through a chosen maximum trial count.

Use `Prior.mixture()` in Python or `prior_mixture()` in R to specify a mixture for Tier 1. In either language, `prior_from_history()` fits a bounded sensory prior and `prior_ess()` estimates its trial-equivalent size. Evaluate agreement with `history.evaluate_conflict()` in Python or `prior_conflict()` in R. [Historical prior guide](https://aigorahub.github.io/sensBayes/guide/historical-priors/)

Use `compare_protocols()` on paired studies to estimate the relative
perceptual noise of two protocols. Historical priors can use that estimate
when the new study changes protocols. [Protocol transfer guide](https://aigorahub.github.io/sensBayes/guide/historical-priors/#transfer-across-protocols)


In **Ratings**, choose one of seven presets or paste or upload a wide (`product,<cat1>,...`) or long (`product,rating[,count,weight,subject_id]`) CSV on hedonic or intensity, JAR, or relative-to-reference scales. Aggregate studies preview the frequentist MLE without a sampler; install an optional sampler and choose **Run ratings model** for Bayesian or hierarchical subject scale-usage fits.

In **Ranking**, choose one of five presets or paste or upload a
`ranking,count[,weight,subject_id]` CSV. Equal-dependency aggregate fits
with two or three products use automatic quadrature. Larger studies,
free dependency, and subject effects use optional samplers after you
select **Run ranking model**. Aggregate comparisons can show the MLE before any sampling. The ranking guide explains the
[quadrature updates for wide priors and large counts](https://aigorahub.github.io/sensBayes/guide/ranking/#tier-1-quadrature-with-wide-priors-and-large-counts).

Both launchers default to loopback. The **Details** section provides CSV exports and reproducible code. See the [dashboard guide](https://aigorahub.github.io/sensBayes/guide/dashboards/) for the seven workflows, CSV formats and limits, and optional sampling dependencies.

---

## Supported protocols

| Protocol | Type | Tier 1 (Exact Quadrature) | Tier 2 (Hierarchical MCMC) |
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

# Tier 1: Exact Bayesian inference (< 1 ms, zero MCMC deps)
fit = discrim_bayes(18, 30, method="triangle")
print(fit.summary())
print("95% HDI:", fit.hdi(0.95))
print("P(d' < 1.0):", fit.prob_similar(1.0))
print("P(d' > 0.5):", fit.prob_different(0.5))

# Tier 1 2D: A-not-A (keyword-only counts following sensR::AnotA semantics)
anota_fit = discrim_bayes(
    method="A-not-A", hits=16, n_a=20, false_alarms=5, n_not_a=20
)

# Bayesian assurance sample-size planning (pure NumPy/Numba, zero MCMC deps)
plan = assurance(
    method="tetrad",
    design_prior=Prior.truncated_normal(1.5, 0.4, 0.0, 8.0),
    target_assurance=0.80,
    criterion="difference",
    delta=0.5,
)
print(f"Required sample size: n = {plan.sample_size} (assurance = {plan.assurance:.3f})")

# Tier 2: Non-centered hierarchical panelist model (PyMC nutpie, PyMC numpyro, or native NumPyro)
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

# Tier 1: Exact Bayesian inference in pure R (no C++ toolchain needed)
fit <- discrim_bayes(18, 30, method = "triangle")
summary(fit)
hdi(fit, prob = 0.95)
prob_similar(fit, delta = 1.0)

# Tier 1 2D: A-not-A matching sensR::AnotA(x1, n1, x2, n2)
anota_fit <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20)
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

---

## Important modeling conventions

### A-not-A counts

Both Python `sensbayes.discrim_bayes(..., method="anota")` and R `sensBayes::discrim_bayes(..., method = "AnotA")` follow authoritative **`sensR::AnotA(x1, n1, x2, n2)`** semantics:

- `hits` (`x1`): `"A"` responses on A-samples out of `n_a` (`n1`) A-samples.
- `false_alarms` (`x2`): `"A"` responses on Not-A samples out of `n_not_a` (`n2`) Not-A samples.

Supply all four counts by keyword.

### Hierarchical scale semantics and `softplus` floor

In the Tier 2 non-centered hierarchical model (identical across PyMC, NumPyro, and Stan):

$$\eta_j = \mu_{d'} + \sigma_{d'} z_{\text{panelist}[j]} + \sum_g \sigma_g z_{g[j]}, \qquad d'_j = \text{softplus}(\eta_j) = \log(1 + e^{\eta_j})$$

- `mu_dprime` is the **latent pre-softplus location parameter** (not on the $d'$ scale).
- `dprime_pop = softplus(mu_dprime)` is the **population-median sensitivity on the $d'$ scale**, and is the default target of `hdi()`, `prob_similar()`, and `prob_different()` on hierarchical fits.
- Tier 2 uses `mu_prior = Normal(0, 1.5)` by default. The population median can fall below `log(2)` and approach zero. With an explicit nonnegative `mu_prior` such as `HalfNormal(1.5)`, `dprime_pop` has lower bound `log(2)`.
- `prob_similar()` and `prob_different()` warn at or below the parameter's lower support bound. For `dprime_pop` under a nonnegative prior, that bound is `log(2)`. With the default Tier 2 prior, use a positive difference threshold.
- Tier 1 uses `HalfNormal(1.5)` for d-prime. For A-not-A and 2-AC with a signed prior, the default domain expands to `[-8, 8]`. Fits report effective bounds and warn when a custom prior or bound excludes more than 0.1% of its mass.

- With a signed Tier 1 prior, `prob_similar(delta)` is the one-sided probability
  `P(d' < delta)`, including negative values of d-prime.
- `assurance()` conditions its design prior on the part of its support within
  `[0, 8]` and normalizes the retained probability mass.

---

## 4-way cross-language benchmark results

Each fit uses the same seeded dataset and an explicit `Normal(0, 1.5)` prior on `mu_dprime`. Sampling uses four parallel chains, 1,000 warmup iterations, and 2,000 draws per chain. Compilation and sampling are timed separately. [Full benchmark report](benchmarks/results.md)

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

### Statistical parity & convergence verification

- **Convergence (`divergences == 0`, `max_rhat < 1.01`):** 24/24 engine-dataset runs passed
- **Pairwise mean and SD parity:** 5496/5496 checks passed. The tolerance is `max(0.005, m × combined MCSE)`, with `m = 4` for scalars and `m = 5` for the larger set of panelist comparisons.
- **Pairwise HDI endpoints:** 5496/5496 checks passed. The tolerance is the largest of 0.005, `m` times the combined mean and SD MCSE, and 15% of the wider interval.
- **Calibrated 3-SD ground-truth recovery (`|mean - truth| < 3 * posterior_sd`):** 40/40 checks passed
- **Overall status:** PASS (0 failures)

---

The separate frequentist package is sensPy 0.3.0. [sensPy](https://github.com/aigorahub/sensPy)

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

Built upon the foundational Thurstonian sensory framework of [sensR](https://cran.r-project.org/package=sensR) by Per Bruun Brockhoff and Rune Haubo Bojesen Christensen, Ennis & Jesionka (2011), Ennis & Ennis (2013), and Ennis, Rousseau & Ennis (2014).
