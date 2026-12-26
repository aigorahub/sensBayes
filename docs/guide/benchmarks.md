# 4-Way Cross-Language Hierarchical Benchmarks

`sensBayes` includes a reproducible 4-way benchmark suite (`benchmarks/`) verifying both **sampling performance** and **exact statistical parity** across all four Tier 2 MCMC engines on identical fixed-seed datasets from `shared/test_cases.json`.

## Benchmark Design & Timing Hygiene

Every fit explicitly uses `mu_prior = Normal(0, 1.5)`. The CSVs include the population median and labeled panelist estimates, HDIs, and Monte Carlo standard errors.

- **Engines compared:** PyMC 6 (`nutpie`), PyMC 6 (`numpyro`), Native NumPyro (JAX `float64`), and Stan (`cmdstanr` 1.0.0 / CmdStan 2.40.0).
- **Matched sampling budget:** `chains = 4`, `parallel_chains = 4`, `warmup = 1,000`, `draws = 2,000` (8,000 post-warmup draws per engine), `target_accept / adapt_delta = 0.95`.
- **Datasets:** Shared fixed-seed datasets for both `triangle` and `tetrad` at three scales:
    - `small`: 20 panelists $\times$ 4 trials (80 total trials)
    - `medium`: 50 panelists $\times$ 6 trials (300 total trials)
    - `large`: 150 panelists $\times$ 10 trials (1,500 total trials)
- **Comparable compile vs. sample timing:** Each Python engine ran in an isolated subprocess (`jax.local_device_count() == 4`), followed sequentially by R/Stan (`MAKEFLAGS=-j2` for C++ compile). All four engines explicitly separate compilation (`nutpie.compile_pymc_model`, PyTensor $\to$ JAX lowering + XLA AOT compile, XLA AOT compile, `cmdstan_model()`) from synchronized post-compile sampling time (`Sample (s)` = 1,000 warmup + 2,000 draws across 4 parallel chains, excluding ArviZ / `posterior` postprocessing). `ESS/s` is `ess_bulk / Sample (s)`, and `Total (s) = Compile (s) + Sample (s)`. Stan compiles its C++ executable once on `triangle/small` and reuses it on the remaining 5 datasets (`Compile = 0.00`), whereas Python/JAX engines compile per model shape.

## Protocol: `triangle`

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

## Protocol: `tetrad`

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

## Statistical Parity & Convergence Verification

- **Convergence (`divergences == 0`, `max_rhat < 1.01`):** 24/24 engine-dataset runs passed
- **Pairwise mean and SD parity:** 5496/5496 checks passed. The tolerance is `max(0.005, m × combined MCSE)`, with `m = 4` for scalars and `m = 5` for the larger set of panelist comparisons.
- **Pairwise HDI endpoints:** 5496/5496 checks passed. The tolerance is the largest of 0.005, `m` times the combined mean and SD MCSE, and 15% of the wider interval.
- **Calibrated 3-SD ground-truth recovery (`|mean - truth| < 3 * posterior_sd`):** 40/40 checks passed
- **Overall status:** PASS (0 failures)

## Reproducing the Benchmarks

```bash
# Run Python backends in isolated subprocesses
python benchmarks/run_python.py

# Run R / Stan (cmdstanr) backend sequentially
Rscript benchmarks/run_r.R

# Verify convergence, parity, and regenerate benchmarks/results.md
python benchmarks/compare_all.py
```

## Ranking benchmarks

Seven fixtures ran through PyMC with nutpie, native NumPyro, and CmdStan 2.40.0 using four chains per fit. All 21 fits had zero divergences and the largest R-hat in the recorded run was 1.005350. All 123 estimated-mean comparisons and 15 fixed reference-zero checks (138 total) passed the combined-MCSE tolerance $4\sqrt{\mathrm{SE}_1^2+\mathrm{SE}_2^2}+0.01$. The minimum bulk ESS across the published-data fits was 2,190.6.

| Fixture | What was checked |
| --- | --- |
| Ennis and Ennis Table 3 | Recovery of the generating product locations and rank thresholds from 1,000 outcomes |
| Fig. 2 outcome thinning | Same 512 kept outcomes in all engines, with predictions compared to the full 1,000-count table |
| McKeon single gifts | Classical MLE agrees with Table 4a. Bayesian means agree with an independent posterior reference. |
| Complete separation | Finite posterior estimates and intervals when one order accounts for every trial |
| Balanced incomplete blocks | Eight products, 70 tetrads, four observations per block |
| Hierarchical subject recovery | Twenty subjects with prespecified between-subject contrast SD |
| Eight-product complete blocks | Stable sampling with the dynamic program inside the likelihood |

For the 178 McKeon observations, the fitted thresholds from the numerical MLE are approximately $(0,0.160,0.339,1)$. The posterior mean thresholds under the default Dirichlet(2,2,2) prior are approximately $(0,0.264,0.514,1)$, closer to equal spacing. The posterior probability that the correlation between the two lowest ranks ($V_{12}$) exceeds that between the two highest ranks ($V_{34}$) is approximately 0.87. [Ranking model and fixtures](ranking.md)

The following measurements are elapsed milliseconds per warmed normalizer call on one Apple Silicon Mac. Each call includes building the log-edge probabilities for one block. They were collected over 40 repeated calls in Python and 80 in R. Individual runtimes vary with hardware and load.

| Items in block | Python (ms) | R (ms) |
| --- | ---: | ---: |
| 2 | 0.008 | 0.037 |
| 4 | 0.007 | 0.037 |
| 6 | 0.010 | 0.087 |
| 8 | 0.028 | 0.200 |
| 10 | 0.126 | 0.550 |
| 12 | 0.682 | 2.225 |

The dynamic program retains exponential time complexity, $O(t^2 2^t)$, while evaluating the exact normalizer. Full permutation enumeration takes $O(t!\,t)$. The timings for ten and twelve items are normalization runs. Full HMC fits were tested through eight items.

### Ranking MLE checks

The Python and R implementations recover the exact signed 2-AFC estimate
and observed-information standard error. Both agree on the Equal and
Free fits for the published Table 3 and McKeon data. With Free dependency,
`ranking_mle()` estimates rank thresholds of approximately
$(0, 0.399, 0.700, 1)$ on Table 3 and $(0, 0.160, 0.339, 1)$ on McKeon.

The following are rounded full fit times on one Apple Silicon Mac for a
12-product block. The dataset contains 12 cyclic rotations of
`ABCDEFGHIJKL` with counts
`[98, 12, 21, 13, 8, 12, 31, 10, 9, 14, 23, 11]`. Python timings use a warm
process. R uses base `nlminb` with the analytic gradient. Free dependency
runs multiple starts and probes for boundary solutions. Runtime depends on the
number and size of the blocks and on the convergence of each fit.

| Dependency | Python (s) | R (s) |
| --- | ---: | ---: |
| Equal | 0.2 | 0.6 |
| Free | 18 | 33 |

### Reproduce Bayesian engine parity

Run CmdStan first from the repository root with CmdStan 2.40.0 available. The R suite writes its posterior means and Monte Carlo standard errors to a fresh exchange file. macOS uses a temporary directory because BSD `mktemp` requires the template to end in `X` characters.

```bash
if [ "$(uname -s)" = Darwin ]; then
  PARITY=$(mktemp -d /tmp/sb-ranking-parity.XXXXXX)/parity.json
else
  PARITY=$(mktemp /tmp/sb-ranking-parity.XXXXXX.json)
fi &&
  SENSBAYES_RANKING_PARITY="$PARITY" \
  Rscript -e 'testthat::test_local("r", filter = "^stan-ranking$", reporter = "summary")'
```

With the Python Bayesian extras installed, continue in the same shell. The three-engine parity check runs only when CmdStan has written the exchange file. The last command records Python's warmed normalization times.

```bash
cd python
test -s "$PARITY" &&
  SENSBAYES_RANKING_PARITY="$PARITY" \
  python -m pytest tests/test_ranking.py -m slow -s -W error
python -m pytest tests/test_ranking.py -k test_dp_scaling -s -W error
```
