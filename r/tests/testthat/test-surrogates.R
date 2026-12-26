# R Chebyshev Psi(d') accuracy vs sensR::psyfun and high-precision R integrate(),
# C1 tail smoothness above d'=8, finite log1m_psi, and packaged JSON integrity.

exact_threeafc_r <- function(d) {
  if (d <= 0) return(1 / 3)
  stats::integrate(
    function(u) stats::dnorm(u) * stats::pnorm(u + d)^2,
    lower = -Inf, upper = Inf, rel.tol = 1e-12, abs.tol = 1e-13
  )$value
}

exact_tetrad_r <- function(d) {
  if (d <= 0) return(1 / 3)
  val <- stats::integrate(
    function(z) {
      pz <- stats::pnorm(z)
      pzd <- stats::pnorm(z - d)
      stats::dnorm(z) * (2 * pz * pzd - pzd^2)
    },
    lower = -Inf, upper = Inf, rel.tol = 1e-12, abs.tol = 1e-13
  )$value
  1 - 2 * val
}

exact_hexad_r <- function(d) {
  if (d <= 0) return(0.1)
  p1 <- stats::integrate(
    function(u) 3 * stats::dnorm(u) * stats::pnorm(-u)^2 * stats::pnorm(u + d)^3,
    lower = -Inf, upper = Inf, rel.tol = 1e-12, abs.tol = 1e-13
  )$value
  p2 <- stats::integrate(
    function(x) 3 * stats::dnorm(x) * stats::pnorm(-x)^2 * stats::pnorm(x - d)^3,
    lower = -Inf, upper = Inf, rel.tol = 1e-12, abs.tol = 1e-13
  )$value
  p1 + p2
}

test_that("packaged chebyshev_coeffs.json exists and matches shared copy if present", {
  pkg_path <- system.file("extdata", "chebyshev_coeffs.json", package = "sensBayes")
  expect_true(nzchar(pkg_path) && file.exists(pkg_path))
  # When running from repo checkout, verify byte-for-byte parity with shared/.
  shared_cand <- normalizePath(
    file.path(test_path("..", "..", ".."), "shared", "chebyshev_coeffs.json"),
    mustWork = FALSE
  )
  if (file.exists(shared_cand)) {
    b_pkg <- readBin(pkg_path, what = "raw", n = file.info(pkg_path)$size)
    b_shr <- readBin(shared_cand, what = "raw", n = file.info(shared_cand)$size)
    expect_identical(b_pkg, b_shr)
  }
})

test_that("twoAFC, duotrio, and triangle match sensR::psyfun to < 1e-8 on [0, 8]", {
  skip_if_not_installed("sensR")
  d_grid <- seq(0, 8, by = 0.1)
  for (proto in c("twoAFC", "duotrio", "triangle")) {
    approx_vals <- psi(d_grid, proto)
    ref_vals <- sensR::psyfun(d_grid, method = proto)
    max_err <- max(abs(approx_vals - ref_vals))
    expect_lt(max_err, 1e-8)
  }
})

test_that("threeAFC, tetrad, and hexad match high-precision R integrate() to < 1e-12 on [0, 8]", {
  d_grid <- seq(0, 8, length.out = 41L)

  err_3afc <- max(abs(psi(d_grid, "threeAFC") - vapply(d_grid, exact_threeafc_r, numeric(1L))))
  expect_lt(err_3afc, 1e-12)

  err_tet <- max(abs(psi(d_grid, "tetrad") - vapply(d_grid, exact_tetrad_r, numeric(1L))))
  expect_lt(err_tet, 1e-12)

  err_hex <- max(abs(psi(d_grid, "hexad") - vapply(d_grid, exact_hexad_r, numeric(1L))))
  expect_lt(err_hex, 1e-12)

  # Also confirm agreement with sensR::psyfun within sensR's known tolerances.
  if (requireNamespace("sensR", quietly = TRUE)) {
    expect_lt(max(abs(psi(d_grid, "threeAFC") - sensR::psyfun(d_grid, method = "threeAFC"))), 2e-4)
    expect_lt(max(abs(psi(d_grid, "tetrad") - sensR::psyfun(d_grid, method = "tetrad"))), 5e-4)
    d_hex <- seq(0, 5.3, length.out = 25L)
    expect_lt(max(abs(psi(d_hex, "hexad") - sensR::psyfun(d_hex, method = "hexad"))), 1.5e-3)
  }
})

test_that("C1 smooth tail above d'=8 is continuous, monotonic, and log1m_psi stays finite", {
  h <- 1e-4
  for (proto in c("triangle", "threeAFC", "tetrad", "hexad")) {
    p_m2 <- psi(8 - 2 * h, proto)
    p_m1 <- psi(8 - h, proto)
    p_0 <- psi(8, proto)
    p_p1 <- psi(8 + h, proto)
    p_p2 <- psi(8 + 2 * h, proto)
    d_left <- (3 * p_0 - 4 * p_m1 + p_m2) / (2 * h)
    d_right <- (-3 * p_0 + 4 * p_p1 - p_p2) / (2 * h)
    expect_lt(abs(d_right - d_left), max(1e-7 * abs(d_left), 1e-10))

    d_tail <- c(8, 8.5, 9, 10, 15, 40)
    vals <- psi(d_tail, proto)
    expect_true(all(is.finite(vals)))
    expect_true(all(diff(vals) >= -1e-15))
    expect_lt(abs(vals[length(vals)] - 1), 1e-12)
  }

  for (proto in c("twoAFC", "threeAFC", "duotrio", "triangle", "tetrad", "hexad")) {
    l1m <- log1m_psi(c(0, 4, 8, 12, 25, 40), proto)
    expect_true(all(is.finite(l1m)))
    expect_true(all(l1m < 0))
    expect_true(all(diff(l1m) <= 1e-12))
  }
})

test_that("protocol aliases normalize identically across sensR and lowercase spellings", {
  expect_identical(normalize_protocol("twoAFC"), "twoafc")
  expect_identical(normalize_protocol("2-AFC"), "twoafc")
  expect_identical(normalize_protocol("threeAFC"), "threeafc")
  expect_identical(normalize_protocol("3-AFC"), "threeafc")
  expect_identical(normalize_protocol("duo-trio"), "duotrio")
  expect_identical(normalize_protocol("AnotA"), "anota")
  expect_identical(normalize_protocol("A-not-A"), "anota")
  expect_identical(normalize_protocol("same-different"), "samediff")
  expect_identical(normalize_protocol("twoAC"), "twoac")
  expect_identical(normalize_protocol("2-AC"), "twoac")
  expect_equal(p_guess("hexad"), 0.1)
})


test_that("infinite duo-trio log survival and NA protocol are handled", {
  expect_equal(log1m_psi(Inf, "duotrio"), -Inf)
  expect_equal(log1m_psi(-Inf, "duotrio"), log(0.5))
  expect_error(normalize_protocol(NA_character_), "non-empty character")
})
