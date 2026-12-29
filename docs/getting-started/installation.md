# Installation

`sensBayes` provides standalone Python (`sensbayes` 0.3.2) and R (`sensBayes` 0.3.2) packages from the same repository (`aigorahub/sensBayes`).

## Requirements

- **Python (`sensbayes`):** Python `>=3.12,<3.15` with `numpy`, `scipy`, `pandas`, `numba`, and `plotly`.
  Optional Tier 2 MCMC backends: `pymc`, `nutpie`, `numpyro`, `jax`, and `arviz`.
- **R (`sensBayes`):** R `>=4.1.0` with CRAN packages `jsonlite` and `posterior`.
  Optional Tier 2 Stan backend: `cmdstanr` + CmdStan. Optional plotting backend: `ggplot2`.

!!! tip "Zero-MCMC Tier 1 and lazy backend imports"
    - In Python, `import sensbayes` **never** imports `pymc`, `pytensor`, `nutpie`, `numpyro`, `jax`, or `arviz`, even when Tier 2 extras are installed. Tier 1 (`discrim_bayes`, `assurance`, `psi`, `log1m_psi`) works immediately with zero MCMC dependencies.
    - In R, Tier 1 (`discrim_bayes`, `psi`, `log1m_psi`, `hdi`, `prob_similar`, `prob_different`, `plot`) installs and runs in pure base R with **no C++ compiler required**. `cmdstanr` is in `Suggests`. The package checks for it when running hierarchical discrimination, Bayesian ratings, or Tier 2 ranking. In Shiny, those checks happen on the **Panel**, **Ratings**, and **Ranking** tabs when a sampler is needed.

## Clone the repository

```bash
git clone https://github.com/aigorahub/sensBayes.git
cd sensBayes
```

## Install in Python

Install directly from GitHub or from a local checkout (version 0.3.2):

=== "GitHub (pip)"

    ```bash
    # Core install: Tier 1 exact quadrature, historical borrowing, ranking, assurance (zero MCMC deps)
    pip install "git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

    # With local Streamlit comparison dashboard
    pip install "sensbayes[dashboard] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

    # With PyMC 6 + nutpie (Rust NUTS) backend for Tier 2 hierarchical models
    pip install "sensbayes[bayes-pymc] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

    # With native NumPyro + JAX (float64) backend for Tier 2 hierarchical models
    pip install "sensbayes[bayes-numpyro] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

    # With BOTH PyMC 6 and NumPyro backends
    pip install "sensbayes[bayes] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

    # Optional static matplotlib plotting extra
    pip install "sensbayes[static-plots] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
    ```

=== "Local checkout (uv)"

    ```bash
    # Core editable install
    uv pip install -e ./python

    # With both Tier 2 hierarchical MCMC backends
    uv pip install -e "./python[bayes]"
    ```

Once published on PyPI, replace the GitHub URL with `sensbayes` (e.g., `pip install sensbayes`, `pip install "sensbayes[dashboard]"`, `pip install "sensbayes[bayes]"`).

### Verify Python installation

```python
import sensbayes

print(sensbayes.__version__)
fit = sensbayes.discrim_bayes(18, 30, method="triangle")
print(fit)
```

## Install in R

```r
# 1. Install directly from GitHub (pure R, no C++ compiler needed)
install.packages("remotes")
remotes::install_github("aigorahub/sensBayes", subdir = "r")

# Or from a local checkout after installing CRAN Imports:
# install.packages(c("jsonlite", "posterior"))
# install.packages("r", repos = NULL, type = "source")

# 2. Optional: enable ggplot2 output from plot(fit)
install.packages("ggplot2")

# 3. Optional: enable Tier 2 Stan hierarchical models via cmdstanr
install.packages(
  "cmdstanr",
  repos = c("https://stan-dev.r-universe.dev", getOption("repos"))
)
cmdstanr::install_cmdstan(cores = 2)
```

### Verify R installation

```r
library(sensBayes)

packageVersion("sensBayes")
fit <- discrim_bayes(18, 30, method = "triangle")
print(fit)
```

## Optional dashboards

To launch the Python dashboard:

```bash
pip install "sensbayes[dashboard] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
sensbayes-dashboard
```

From a local checkout, use `pip install "./python[dashboard]"`. Add a [sampling backend](#install-in-python) for Tier 2 fits.

To launch the R dashboard after installing sensBayes:

```r
install.packages(c("shiny", "bslib"))
sensBayes::run_app()
```

See [Interactive dashboards](../guide/dashboards.md) for the optional sampling
dependencies and launch arguments.

## Next steps

Continue to the [Quick Start](quickstart.md) guide for side-by-side Python and R examples covering 1D/2D protocols, custom priors, Bayesian assurance, and hierarchical panelist models.
