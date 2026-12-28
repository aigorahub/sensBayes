# Exact response probabilities for the squared-distance criterion. R's noncentral
# pchisq may switch to subtraction in the upper tail at ncp >= 80. Sum the
# nonnegative Poisson mixture in that regime and recover unresolved log tails.
.samediff_log_tail <- function(x, df, ncp, upper) {
  x <- rep_len(x, max(length(x), length(ncp)))
  ncp <- rep_len(ncp, length(x))
  output <- numeric(length(x))
  central <- ncp == 0
  output[central] <- stats::pchisq(x[central], df, lower.tail = !upper, log.p = TRUE)
  direct <- !central & (ncp < 80 | !is.finite(x) | !is.finite(ncp) | x <= 0)
  output[direct] <- stats::pchisq(x[direct], df, ncp = ncp[direct],
                                 lower.tail = !upper, log.p = TRUE)
  # R truncates the Poisson sum at small absolute error. The relative error
  # can still be large for tiny upper tails, so use the positive terms there.
  fallback <- which(!central & (!direct | !is.finite(output) | (upper & output < -20)) &
                      x > 0 & is.finite(x) & is.finite(ncp))
  if (length(fallback)) {
    rate <- ncp[fallback] / 2
    z <- x[fallback] / 2
    limits <- ceiling(pmax(rate, sqrt(rate * z)) + 16 * sqrt(rate + z + 1) + 80)
    if (max(limits) > 200000) {
      stop("Same-different tail exceeds numerical integration range.", call. = FALSE)
    }
    for (block in .history_blocks(length(fallback), max(limits) + 1)) {
      i <- fallback[block]
      last <- max(limits[block])
      j <- rep.int(seq.int(0, last), length(i))
      terms <- stats::dpois(j, rep(rate[block], each = last + 1), log = TRUE) +
        stats::pchisq(rep(x[i], each = last + 1), df + 2 * j, lower.tail = !upper, log.p = TRUE)
      output[i] <- .history_row_lse(matrix(terms, nrow = length(i), byrow = TRUE))
    }
  }
  output
}

.samediff_response_logs <- function(d, tau, dim) {
  x <- tau^2 / 2
  ncp <- d^2 / 2
  list(stats::pchisq(x, dim, log.p = TRUE),
       stats::pchisq(x, dim, lower.tail = FALSE, log.p = TRUE),
       .samediff_log_tail(x, dim, ncp, FALSE),
       .samediff_log_tail(x, dim, ncp, TRUE))
}

.samediff_edges <- function(counts, dim, dp, tp, db, tb) {
  rates <- function(yes, no) {
    n <- yes + no + 1
    p <- (yes + 0.5) / n
    sd <- sqrt(p * (1 - p) / n)
    pmax(0.5 / n, pmin(1 - 0.5 / n, p + sd * c(-9, -3, 0, 3, 9)))
  }
  counts <- as.double(counts)
  ns <- sum(counts[1:2])
  nd <- sum(counts[3:4])
  rates_tau <- if (ns > 0) rates(counts[1L], counts[2L]) else rates(counts[3L], counts[4L])
  extra_t <- sqrt(2 * stats::qchisq(rates_tau, dim))
  extra_d <- numeric(0)
  if (ns + nd > 1000 && (sum(counts[c(1L, 3L)]) == 0 || sum(counts[c(2L, 4L)]) == 0)) {
    # Resolve one-sided boundary layers for unanimous response rows.
    lower <- sum(counts[c(1L, 3L)]) == 0
    edge <- if (lower) tb[1L] else tb[2L]
    step <- if (lower) diff(tb) else -diff(tb)
    extra_t <- c(extra_t, edge + step * 10^seq(-8, -1))
  }
  if (ns > 0 && nd > 0 && counts[1L] * nd < counts[3L] * ns) {
    # Reversed response rates put the mode near d'=0 and the pooled rate.
    yes <- counts[1L] + counts[3L]
    p <- (yes + 0.5) / (ns + nd + 1)
    pooled <- stats::qchisq(p, dim)
    extra_t <- c(extra_t, sqrt(2 * stats::qchisq(rates(yes, ns + nd - yes), dim)))
    curvature <- (counts[3L] - nd * p) / (2 * p * (1 - p)) *
      (p - stats::pchisq(pooled, dim + 2))
    if (curvature > 0) {
      extra_d <- pmax(db[1L], pmin(db[2L], c(1, 3, 9) / sqrt(curvature)))
    }
  }
  extra_t <- pmax(tb[1L], pmin(tb[2L], extra_t))
  if (ns > 0 && nd > 0) {
    for (t in extra_t) {
      for (p in rates(counts[3L], counts[4L])) {
        residual <- function(d) exp(.samediff_log_tail(t^2 / 2, dim, d^2 / 2, FALSE)) - p
        if (residual(db[1L]) > 0 && residual(db[2L]) < 0) {
          extra_d <- c(extra_d, stats::uniroot(residual, db, tol = 1e-13)$root)
        }
      }
    }
  }
  list(d = .prior_merge_edges(c(seq(db[1L], db[2L], length.out = 17L),
                               .prior_support_edges(dp, db), extra_d)),
       tau = .prior_merge_edges(c(seq(tb[1L], tb[2L], length.out = 17L),
                                 .prior_support_edges(tp, tb), extra_t)))
}

.solve_samediff_multidimensional <- function(counts, dim, dp, tp, db, tb) {
  edges <- .samediff_edges(counts, dim, dp, tp, db, tb)
  rule <- .historical_gl(32L)
  d <- .expand_gl_panels(edges$d, rule)
  tau <- .expand_gl_panels(edges$tau, rule)
  grid <- c(db[1L], d$x, db[2L])
  log_posterior <- outer(.log_prior_vec(grid, .quadrature_prior(dp, db)),
                         .log_prior_vec(tau$x, .quadrature_prior(tp, tb)), "+")
  response <- .samediff_response_logs(rep(grid, length(tau$x)),
                                     rep(tau$x, each = length(grid)), dim)
  for (i in which(counts > 0)) log_posterior <- log_posterior + counts[i] * response[[i]]
  peak <- max(log_posterior)
  if (!is.finite(peak)) stop("Posterior normalization failed (zero probability mass).", call. = FALSE)
  joint <- sweep(exp(log_posterior - peak), 2L, tau$w, "*")
  density <- rowSums(joint)
  interior <- seq_along(d$x) + 1L
  norm <- sum(density[interior] * d$w)
  if (norm <= 0) stop("Posterior normalization failed (zero probability mass).", call. = FALSE)
  pdf <- density / norm
  d_mass <- pdf[interior] * d$w
  t_mass <- as.vector(crossprod(d$w, joint[interior, , drop = FALSE])) / norm
  dm <- sum(d_mass * d$x)
  tm <- sum(t_mass * tau$x)
  list(grid = grid, weights = c(0, d_mass, 0), pdf = pdf,
       cdf = .spectral_cdf_from_panels(pdf[interior], edges$d, rule),
       mean = dm, sd = sqrt(sum(d_mass * (d$x - dm)^2)),
       tau_summary = list(mean = tm, sd = sqrt(sum(t_mass * (tau$x - tm)^2))),
       log_kernel = peak + log(norm))
}
