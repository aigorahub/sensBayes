# 4-Way Cross-Language Hierarchical MCMC Benchmarks

Matched 4-engine comparison of the identical non-centered softplus
hierarchical Thurstonian discrimination model across Python and R.
Every fit explicitly used `mu_prior = Normal(0, 1.5)`.

- **Engines:** PyMC 6 (`nutpie`), PyMC 6 (`numpyro`), Native NumPyro (JAX `float64`), Stan (`cmdstanr`)
- **Sampling budget (identical on all 4 engines):** `chains = 4`, `parallel_chains = 4`, `warmup = 1,000`, `draws = 2,000` (8,000 post-warmup draws), `target_accept / adapt_delta = 0.95`
- **Datasets:** Shared fixed-seed datasets from `shared/test_cases.json`: `small` (20 panelists x 4 trials), `medium` (50 x 6), `large` (150 x 10) for both `triangle` and `tetrad`
- **Comparable timing & execution hygiene:** Each Python engine ran in its own isolated subprocess (`jax.local_device_count() == 4`); R/Stan ran sequentially afterwards (`MAKEFLAGS=-j2` for C++ compile). All four engines explicitly separate compilation (`nutpie.compile_pymc_model`, PyTensor->JAX lowering + XLA AOT `jax.pmap(...).lower(...).compile()`, XLA AOT `lower().compile()`, and `cmdstan_model()`) from synchronized post-compile sampling time (`sample_sec` = 1,000 warmup + 2,000 draws across 4 parallel chains, `jax.block_until_ready()`, excluding ArviZ/posterior postprocessing). `ESS/s` is computed as `ess_bulk / sample_sec`; `total_sec = compile_sec + sample_sec`. Note that `stan_cmdstanr` compiles its C++ binary once on `triangle/small` and reuses it across the remaining 5 datasets (`compile_sec = 0.00`), whereas Python/JAX backends compile per model shape.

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
