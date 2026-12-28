# Exact response probabilities for the squared-distance criterion. R's noncentral
# pchisq may switch to subtraction in the upper tail at ncp >= 80. Sum the
# nonnegative Poisson mixture in that regime and recover unresolved log tails.
# Evaluate on centered radii if a Poisson series would be impractical.
.samediff_radial_log_tail <- function(radius, center, dim, upper) {
  dim <- .validate_dim(dim, "samediff")
  if (radius == 0) return(if (upper) 0 else -Inf)
  offset <- radius - center
  if ((offset < 0) == upper) {
    return(log1p(-exp(.samediff_radial_log_tail(radius, center, dim, !upper))))
  }
  if (abs(offset) / sqrt(2) > sqrt(.Machine$double.xmax)) return(-Inf)
  scale <- 1 / max(abs(offset), 1)
  direction <- if (upper) 1 else -1
  endpoint <- if (upper) 40 else min(40, radius / scale)
  rule <- .historical_gl(64L)
  steps <- (rule$x + 1) * (endpoint / 2)
  shift <- steps * scale
  radial <- radius + direction * shift
  density <- -abs(offset) * shift - .5 * shift^2
  if (center == 0) {
    density <- density + (dim - 1) * log(radial) -
      ((dim / 2 - 1) * log(2) + lgamma(dim / 2))
  } else {
    log_product <- log(radial) + log(center)
    if (dim == 2L) {
      moderate <- log_product < log(1e6)
      adjustment <- numeric(length(radial))
      adjustment[moderate] <- log(besselI(exp(log_product[moderate]), 0, expon.scaled = TRUE))
      inverse <- exp(-log_product[!moderate])
      adjustment[!moderate] <- -.5 * (log(2 * pi) + log_product[!moderate]) +
        log1p(inverse * (1 / 8 + inverse * 9 / 128))
      density <- density + log(radial) + adjustment
    } else {
      cross <- exp(pmin(log_product, log(400)))
      density <- density - .5 * log(2 * pi)
      if (dim == 1L) density <- density + log1p(exp(-2 * cross)) else {
        density <- density + log(radial) - log(center) + log(-expm1(-2 * cross))
      }
    }
  }
  -.5 * offset * offset + log(scale) + log(endpoint / 2) +
    .prior_logsumexp(density + log(rule$w))
}

.samediff_log_tail <- function(x, df, ncp, upper) {
  df <- .validate_dim(df, "samediff")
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
  fallback <- which(!central & (!direct | !is.finite(output) | output < -650 | (upper & output < -20)) &
                      x > 0 & is.finite(x) & is.finite(ncp))
  if (length(fallback)) {
    rate <- ncp[fallback] / 2
    z <- x[fallback] / 2
    limits <- ceiling(pmax(rate, sqrt(rate) * sqrt(z)) + 16 * sqrt(rate + z + 1) + 80)
    large <- !is.finite(limits) | limits > 200000
    output[fallback[large]] <- vapply(fallback[large], function(i) {
      .samediff_radial_log_tail(sqrt(x[i]), sqrt(ncp[i]), df, upper)
    }, numeric(1L))
    fallback <- fallback[!large]
    rate <- rate[!large]
    limits <- limits[!large]
    blocks <- if (length(fallback)) .history_blocks(length(fallback), max(limits) + 1) else list()
    for (block in blocks) {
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
  dim <- .validate_dim(dim, "samediff")
  size <- max(length(d), length(tau))
  radius <- rep_len(abs(tau) / sqrt(2), size)
  center <- rep_len(abs(d) / sqrt(2), size)
  limit <- sqrt(.Machine$double.xmax)
  x <- rep(Inf, size)
  ncp <- rep(Inf, size)
  x[radius < limit] <- radius[radius < limit]^2
  ncp[center < limit] <- center[center < limit]^2
  central <- center == 0
  central_overflow <- !is.finite(x)
  extreme <- ncp >= 100000 | x > 1e7
  tails <- function(upper) {
    same <- stats::pchisq(x, dim, lower.tail = !upper, log.p = TRUE)
    same[central_overflow] <- vapply(which(central_overflow), function(i) {
      .samediff_radial_log_tail(radius[i], 0, dim, upper)
    }, numeric(1L))
    result <- same
    native <- !extreme & !central
    result[native] <- .samediff_log_tail(x[native], dim, ncp[native], upper)
    far <- extreme & !central
    result[far] <- vapply(which(far), function(i) {
      .samediff_radial_log_tail(radius[i], center[i], dim, upper)
    }, numeric(1L))
    list(same = same, diff = result)
  }
  lower <- tails(FALSE)
  upper <- tails(TRUE)
  list(lower$same, upper$same, lower$diff, upper$diff)
}

.samediff_rate_breaks <- function(yes, no) {
  n <- yes + no + 1
  p <- (yes + 0.5) / n
  sd <- sqrt(p * (1 - p) / n)
  pmax(0.5 / n, pmin(1 - 0.5 / n, p + sd * c(-9, -3, 0, 3, 9)))
}

.samediff_edges <- function(counts, dim, dp, tp, db, tb) {
  dim <- .validate_dim(dim, "samediff")
  counts <- as.double(counts)
  ns <- sum(counts[1:2])
  nd <- sum(counts[3:4])
  rates_tau <- if (ns > 0) .samediff_rate_breaks(counts[1L], counts[2L]) else .samediff_rate_breaks(counts[3L], counts[4L])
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
    extra_t <- c(extra_t, sqrt(2 * stats::qchisq(.samediff_rate_breaks(yes, ns + nd - yes), dim)))
    curvature <- (counts[3L] - nd * p) / (2 * p * (1 - p)) *
      (p - stats::pchisq(pooled, dim + 2))
    if (curvature > 0) {
      extra_d <- pmax(db[1L], pmin(db[2L], c(1, 3, 9) / sqrt(curvature)))
    }
  }
  extra_t <- pmax(tb[1L], pmin(tb[2L], extra_t))
  if (nd >= 1000 || (ns > 0 && nd > 0)) {
    for (t in unique(c(extra_t, tb))) {
      for (p in .samediff_rate_breaks(counts[3L], counts[4L])) {
        residual <- function(d) {
          log_cdf <- if (d >= sqrt(200000) || t > sqrt(2e7)) {
            .samediff_radial_log_tail(t / sqrt(2), d / sqrt(2), dim, FALSE)
          } else .samediff_log_tail(t^2 / 2, dim, d^2 / 2, FALSE)
          exp(log_cdf) - p
        }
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

.samediff_boundary_knots <- function(d, counts, dim, bounds) {
  span <- diff(bounds)
  out <- lapply(1:2, function(i) {
    edge <- bounds[i]
    direction <- if (i == 1L) 1 else -1
    step <- min(span / 4, max(8 * .Machine$double.eps * abs(edge),
                              min(span * 1e-6, abs(edge) * 1e-4)))
    inward <- edge + direction * step
    response <- .samediff_response_logs(rep(d, 2L), rep(c(edge, inward), each = length(d)), dim)
    drop <- numeric(length(d))
    for (j in which(counts > 0)) {
      pair <- matrix(response[[j]], ncol = 2L)
      finite <- is.finite(pair[, 1L]) & is.finite(pair[, 2L])
      drop[finite] <- drop[finite] + counts[j] * (pair[finite, 1L] - pair[finite, 2L])
    }
    scale <- numeric(length(d))
    scale[drop > 0] <- abs(inward - edge) / pmax(drop[drop > 0], 1e-8)
    offsets <- outer(scale, c(.25, 1, 4, 16, 48))
    offsets[] <- pmin(offsets, span)
    knots <- edge + direction * offsets
    knots[] <- pmax(bounds[1L], pmin(bounds[2L], knots))
    knots
  })
  do.call(cbind, out)
}

.samediff_joint_tau_knots <- function(d, counts, dim, prior, bounds) {
  # The conditional mode can lie between the two row-specific modes.
  active <- which(counts > 0)
  log_density <- function(tau) {
    response <- unlist(.samediff_response_logs(d, tau, dim), use.names = FALSE)
    .log_prior_vec(tau, prior) + sum(counts[active] * response[active])
  }
  span <- diff(bounds)
  mode <- stats::optimize(log_density, bounds, maximum = TRUE, tol = span * 1e-11)$maximum
  step <- span * 1e-5
  lo <- mode - step
  hi <- mode + step
  if (lo <= bounds[1L] || hi >= bounds[2L]) return(rep(bounds[1L], 7L))
  peak <- log_density(mode)
  drop <- (peak - log_density(lo)) + (peak - log_density(hi))
  scale <- if (is.finite(drop) && drop > 0) step / sqrt(drop) else step
  pmax(bounds[1L], pmin(bounds[2L], mode + scale * c(-9, -3, -1, 0, 1, 3, 9)))
}

.samediff_conditional <- function(d, common, counts, dim, prior, bounds, rule, sharp) {
  dim <- .validate_dim(dim, "samediff")
  size <- length(d)
  diff_total <- sum(as.double(counts[3:4]))
  if (diff_total == 0) d <- 0
  log_density <- mean <- variance <- numeric(length(d))
  for (start in seq.int(1L, length(d), by = 64L)) {
    indices <- start:min(start + 63L, length(d))
    values <- d[indices]
    edges <- list(common)
    if (sharp) {
      boundary <- .samediff_boundary_knots(values, counts, dim, bounds)
      if (diff_total > 0) {
        p <- .samediff_rate_breaks(counts[3L], counts[4L])
        native <- values < sqrt(200000)
        ridge <- outer(values, sqrt(2) * stats::qnorm(p), "+")
        if (any(native)) {
          selected <- values[native]
          q <- stats::qchisq(rep(p, each = length(selected)), dim,
                            ncp = rep(selected^2 / 2, length(p)))
          ridge[native, ] <- sqrt(2 * q)
        }
        ridge[] <- pmax(bounds[1L], pmin(bounds[2L], ridge))
        boundary <- cbind(boundary, ridge)
      }
      edges <- lapply(seq_along(values), function(i) sort(c(common, boundary[i, ])))
    }

    keep <- Reduce("|", lapply(edges, function(x) c(TRUE, diff(x) > 0)))
    edges <- lapply(edges, function(x) x[keep])

    integrate <- function(panels, gl = rule) {
      grids <- lapply(panels, .expand_gl_panels, gl_rule = gl)
      if (length(panels) == 1L) {
        tau <- matrix(rep(grids[[1L]]$x, each = length(values)), nrow = length(values))
        weights <- matrix(rep(grids[[1L]]$w, each = length(values)), nrow = length(values))
      } else {
        tau <- do.call(rbind, lapply(grids, "[[", "x"))
        weights <- do.call(rbind, lapply(grids, "[[", "w"))
      }
      lp <- matrix(.log_prior_vec(as.vector(tau), prior), nrow = length(values))
      response <- .samediff_response_logs(rep(values, ncol(tau)), as.vector(tau), dim)
      for (j in which(counts > 0)) lp <- lp + counts[j] * response[[j]]
      lp[weights == 0] <- -Inf
      peak <- apply(lp, 1L, max)
      mass <- exp(lp - ifelse(is.finite(peak), peak, 0)) * weights
      total <- rowSums(mass)
      norm <- ifelse(total > 0, total, 1)
      offset <- tau - bounds[1L]
      center <- rowSums(mass * offset) / norm
      list(log_density = peak + log(total), mean = center,
           variance = rowSums(mass * (offset - center)^2) / norm)
    }

    agrees <- function(first, second) {
      live <- is.finite(second$log_density)
      match <- live == is.finite(first$log_density)
      comparable <- live & match
      tolerance <- pmax(1e-7, 8 * .Machine$double.eps * abs(second$log_density[comparable]))
      match[comparable] <-
        abs(second$log_density[comparable] - first$log_density[comparable]) <= tolerance &
        abs(second$mean[comparable] - first$mean[comparable]) <= 1e-7 &
        abs(sqrt(second$variance[comparable]) - sqrt(first$variance[comparable])) <= 1e-7
      match
    }
    result <- integrate(edges)
    if (sharp) {
      match <- agrees(integrate(edges, .historical_gl(16L)), result)
      if (!all(match)) {
        if (diff_total > 0 && any(counts[1:2] > 0)) {
          cuts <- matrix(bounds[1L], nrow = length(values), ncol = 7L)
          for (i in which(!match)) {
            cuts[i, ] <- .samediff_joint_tau_knots(values[i], counts, dim, prior, bounds)
          }
          edges <- lapply(seq_along(values), function(i) sort(c(edges[[i]], cuts[i, ])))
          result <- integrate(edges)
        }
        for (step in seq_len(3L)) {
          edges <- lapply(edges, function(x) sort(c(x, x[-length(x)] + diff(x) / 2)))
          refined <- integrate(edges)
          match <- agrees(result, refined)
          result <- refined
          if (all(match)) break
        }
        if (!all(match)) stop("Same-different inner tau quadrature did not converge.", call. = FALSE)
      }
    }
    log_density[indices] <- result$log_density
    mean[indices] <- result$mean
    variance[indices] <- result$variance
  }
  list(log_density = rep_len(log_density, size), mean = rep_len(mean, size),
       variance = rep_len(variance, size))
}

.solve_samediff_multidimensional <- function(counts, dim, dp, tp, db, tb) {
  dim <- .validate_dim(dim, "samediff")
  edges <- .samediff_edges(counts, dim, dp, tp, db, tb)
  rule <- .historical_gl(32L)
  sharp <- max(sum(as.double(counts[1:2])), sum(as.double(counts[3:4]))) >= 1000
  d_prior <- .quadrature_prior(dp, db)
  t_prior <- .quadrature_prior(tp, tb)

  integrate <- function(d_edges) {
    d <- .expand_gl_panels(d_edges, rule)
    grid <- c(db[1L], d$x, db[2L])
    marginal <- .samediff_conditional(grid, edges$tau, counts, dim, t_prior, tb, rule, sharp)
    log_density <- marginal$log_density + .log_prior_vec(grid, d_prior)
    peak <- max(log_density)
    if (!is.finite(peak)) stop("Posterior normalization failed (zero probability mass).", call. = FALSE)
    density <- exp(log_density - peak)
    interior <- seq_along(d$x) + 1L
    norm <- sum(density[interior] * d$w)
    if (norm <= 0) stop("Posterior normalization failed (zero probability mass).", call. = FALSE)
    pdf <- density / norm
    mass <- pdf[interior] * d$w
    dm <- sum(mass * d$x)
    tm <- sum(mass * marginal$mean[interior])
    list(grid = grid, weights = c(0, mass, 0), pdf = pdf,
         cdf = .spectral_cdf_from_panels(pdf[interior], d_edges, rule),
         mean = dm, sd = sqrt(sum(mass * (d$x - dm)^2)),
         tau_summary = list(
           mean = tb[1L] + tm,
           sd = sqrt(sum(mass * (marginal$variance[interior] + (marginal$mean[interior] - tm)^2)))
         ),
         log_kernel = peak + log(norm))
  }
  fit <- integrate(edges$d)
  if (!sharp) return(fit)
  diagnostics <- function(x) c(x$mean, x$sd, unlist(x$tau_summary), x$log_kernel)
  for (step in seq_len(3L)) {
    edges$d <- sort(c(edges$d, (utils::head(edges$d, -1L) + utils::tail(edges$d, -1L)) / 2))
    refined <- integrate(edges$d)
    changes <- abs(diagnostics(refined) - diagnostics(fit))
    tolerance <- max(1e-7, 8 * .Machine$double.eps * abs(refined$log_kernel))
    if (max(changes[1:4]) < 1e-7 && changes[5L] < tolerance) return(refined)
    fit <- refined
  }
  stop("Same-different quadrature did not converge.", call. = FALSE)
}
