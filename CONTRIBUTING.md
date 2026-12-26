# Contributing to sensBayes

The Python package `sensbayes` and the R package `sensBayes` use common
psychometric surrogates and reference data in `shared/`.

## Repository layout

```text
sensBayes/
├── shared/       # Chebyshev surrogate generator, coefficients, shared test fixtures
├── python/       # Python package sensbayes
├── r/            # Standalone R package: sensBayes (Tier 1 pure R + Tier 2 Stan)
└── benchmarks/   # 4-way cross-language hierarchical MCMC benchmarks
```

## Getting Started

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/aigorahub/sensBayes.git
   cd sensBayes
   ```
2. **Python setup (`python/`):**
   ```bash
   cd python
   uv venv .venv --python 3.12
   # Core package for Tier 1 quadrature
   uv pip install --python .venv/bin/python -e . pytest hypothesis ruff mypy
   # Or with both Tier 2 hierarchical MCMC backends (PyMC 6 + NumPyro/JAX)
   uv pip install --python .venv/bin/python -e ".[bayes]" pytest hypothesis ruff mypy
   ```
3. **R setup (`r/`):**
   ```r
   install.packages(c("jsonlite", "posterior", "sensR", "ggplot2", "roxygen2", "testthat"))
   # Optional Tier 2 Stan backend:
   install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
   cmdstanr::install_cmdstan(cores = 2)
   ```

## Development Guidelines

### Code Style
- **Python (`python/src/`):** Follow PEP 8 (`ruff check`, `ruff format`), strict type hints (`mypy src/sensbayes`), and NumPy-style docstrings. Load MCMC dependencies only when requested.
- **R (`r/`):** Document exported functions with `roxygen2` (`roxygen2::roxygenise("r")`), keep `cmdstanr` strictly in `Suggests`, and never leave compiled Stan executables inside `r/inst/stan/`.
- **Shared surrogates (`shared/`):** Regenerate `chebyshev_coeffs.json` and `test_cases.json` via `python shared/generate_surrogates.py` so the copies in `shared/`, `python/src/sensbayes/data/`, `r/inst/extdata/`, and `r/tests/testthat/fixtures/` stay byte-identical.

### Testing
- **Python core (zero MCMC deps):**
  ```bash
  cd python
  .venv/bin/pytest tests/ -m "not bayes_pymc and not bayes_numpyro"
  .venv/bin/ruff check src/sensbayes tests/test_sensbayes_core.py tests/test_sensbayes_backends.py tests/test_dashboard.py tests/test_ranking.py tests/test_historical.py
  .venv/bin/mypy src/sensbayes
  ```
- **Python Tier 2 backends (sequential):**
  ```bash
  cd python
  # Fast smoke suite
  .venv/bin/pytest tests/test_sensbayes_backends.py -m "(bayes_pymc or bayes_numpyro) and not slow"
  # Full convergence + 3-engine parity suite
  .venv/bin/pytest tests/test_sensbayes_backends.py
  ```
- **R package:**
  ```bash
  Rscript -e 'testthat::test_local("r")'
  R CMD build r && R CMD check --no-manual sensBayes_0.2.0.tar.gz
  ```

## Submitting Changes

1. Create a feature branch: `git checkout -b feat/your-feature`
2. Ensure all Python and R checks pass cleanly.
3. Update documentation as needed and open a pull request against `main`.
