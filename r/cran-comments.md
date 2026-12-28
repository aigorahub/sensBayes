## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.

## Notes on dependencies and examples

* `cmdstanr` is listed in `Suggests` and is available via
  `Additional_repositories: https://stan-dev.r-universe.dev`. All Tier 1
  functionality, runnable examples, and CRAN tests run in pure R without
  `cmdstanr` or a C++ toolchain; all uses of `cmdstanr`, `shiny`, `bslib`,
  `ggplot2`, and `sensR` are conditionally guarded with
  `requireNamespace(..., quietly = TRUE)`.
* `\dontrun{}` is used exclusively for `hierarchical_discrim()` and
  `hierarchical_ranking_bayes()`, and `\donttest{}` guarded by
  `if (interactive() && requireNamespace("cmdstanr", quietly = TRUE))` is used
  for `ratings_bayes()` / `hierarchical_ratings_bayes()`, all of which require
  an external `cmdstanr`/CmdStan C++ installation (and `cmdstanr` spawns a
  persistent `processx` supervisor connection during compilation). `run_app()`
  is guarded with `if (interactive())`. All other exported functions (including
  `ratings_mle()`) have runnable examples that complete in < 5 seconds total.

## Test environments

* Local macOS (arm64), R 4.6.2 (`R CMD check --as-cran`, including
  `_R_CHECK_DEPENDS_ONLY_=true`)
* GitHub Actions (ubuntu-latest), R release (`R CMD check --as-cran` with
  `_R_CHECK_DEPENDS_ONLY_=true` and full test suite including optional
  `cmdstanr`, `shiny`, `bslib`, `ggplot2`, and `sensR` jobs)
