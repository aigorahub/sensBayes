# Package internal environment holding cached Chebyshev specs, Gauss-Legendre
# rules, and compiled Stan model cache directory (always outside package tree).
.sensbayes_env <- new.env(parent = emptyenv())

#' Compute n-point Gauss-Legendre nodes, weights, and spectral CDF matrix
#'
#' Uses the Golub-Welsch symmetric tridiagonal eigendecomposition on `[-1, 1]`
#' so pure base R needs zero external quadrature packages.
#'
#' @noRd
.make_gl_rule <- function(n) {
  i <- seq_len(n - 1L)
  b <- i / sqrt(4 * i * i - 1)
  jacobi <- matrix(0, nrow = n, ncol = n)
  idx_upper <- cbind(i, i + 1L)
  idx_lower <- cbind(i + 1L, i)
  jacobi[idx_upper] <- b
  jacobi[idx_lower] <- b
  eig <- eigen(jacobi, symmetric = TRUE)
  ord <- order(eig$values)
  x <- eig$values[ord]
  vecs <- eig$vectors[, ord, drop = FALSE]
  w <- 2 * (vecs[1L, ]^2)

  # Evaluate Legendre polynomials P_0 .. P_n at nodes x.
  P <- matrix(0, nrow = n + 1L, ncol = n)
  P[1L, ] <- 1
  if (n >= 1L) {
    P[2L, ] <- x
  }
  if (n >= 2L) {
    for (r in seq_len(n - 1L)) {
      P[r + 2L, ] <- ((2 * r + 1) * x * P[r + 1L, ] - r * P[r, ]) / (r + 1)
    }
  }
  # Q[i, j] = (w_j / 2) * [(x_i + 1) + sum_{r=1}^{n-1} P_r(x_j)*(P_{r+1}(x_i)-P_{r-1}(x_i))]
  diff_P <- P[3L:(n + 1L), , drop = FALSE] - P[1L:(n - 1L), , drop = FALSE]
  inner <- crossprod(diff_P, P[2L:n, , drop = FALSE])
  Q <- outer(x + 1, w, FUN = function(a, b_w) 0.5 * b_w * a) +
    sweep(inner, 2L, 0.5 * w, FUN = "*")
  list(x = x, w = w, q = Q)
}

#' Return a writable Stan binary cache directory outside the package tree
#' @noRd
.stan_cache_dir <- function() {
  cache_dir <- getOption("sensBayes.stan_cache_dir")
  if (is.null(cache_dir)) cache_dir <- file.path(tempdir(), "sensBayes_stan_cache")
  if (!is.character(cache_dir) || length(cache_dir) != 1L ||
      is.na(cache_dir) || !nzchar(cache_dir)) {
    stop("`sensBayes.stan_cache_dir` must be a non-empty directory path.", call. = FALSE)
  }
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(cache_dir) || file.access(cache_dir, 2L) != 0L) {
    stop("Stan cache directory is not writable: ", cache_dir, call. = FALSE)
  }
  normalizePath(cache_dir, mustWork = TRUE)
}

.onLoad <- function(libname, pkgname) {
  .sensbayes_env$gl24 <- .make_gl_rule(24L)
  .sensbayes_env$gl14 <- .make_gl_rule(14L)
  .sensbayes_env$gl10 <- .make_gl_rule(10L)
  .sensbayes_env$gl6 <- .make_gl_rule(6L)
  .sensbayes_env$chebyshev <- NULL
  .sensbayes_env$stan_models <- new.env(parent = emptyenv())
}
