# List fields survive JSON serialization. Accept attributes on older priors.
.history_prior_dim <- function(prior) {
  if (!is.list(prior)) return(NULL)
  dim <- prior$history_dim
  if (is.null(dim)) dim <- attr(prior, "history_dim")
  if (!is.null(dim)) return(.validate_dim(dim))
  if (isTRUE(prior$from_history) || isTRUE(attr(prior, "from_history"))) 1L else NULL
}

.mark_history_prior <- function(prior, dim) {
  attr(prior, "from_history") <- TRUE
  prior$from_history <- TRUE
  attr(prior, "history_dim") <- dim
  prior$history_dim <- dim
  if (identical(prior$family, "mixture")) {
    prior$components <- lapply(prior$components, .mark_history_prior, dim = dim)
  }
  prior
}

.check_prior_role <- function(prior, role) {
  if (!is.null(.history_prior_dim(prior))) {
    stop(sprintf("A historical d-prime prior cannot be used as %s.", role), call. = FALSE)
  }
}

.check_history_dim <- function(prior, dim) {
  history_dim <- .history_prior_dim(prior)
  if (!is.null(history_dim) && dim != history_dim) {
    stop(sprintf("dim=%d does not match the historical prior's dim=%d.", dim, history_dim),
         call. = FALSE)
  }
}

# Deterministic quadrature and constrained mixture fitting on the sensory scale.
.history_d_edges <- c(0, 0.0005, 0.002, 0.01, 0.05, 0.15, 0.35, seq(0.5, 8, length.out = 19L))
.history_mu_edges <- c(-4, -1, 1, 3, 5.5, 8)
.history_sigma_edges <- c(0.02, 0.08, 0.25, 0.75, 1.8, 4)
.historical_cache <- new.env(parent = emptyenv())

.historical_gl <- function(order) {
  key <- paste0("gl", order)
  if (is.null(.historical_cache[[key]])) .historical_cache[[key]] <- .make_gl_rule(order)
  .historical_cache[[key]]
}

.history_nodes <- function(edges, order) {
  gl <- .historical_gl(order)
  m <- length(edges) - 1L
  half <- diff(edges) / 2
  list(x = as.vector(sweep(outer(gl$x, half), 2L, edges[seq_len(m)] + half, "+")),
       w = as.vector(outer(gl$w, half)))
}

.history_protocol <- function(method) {
  kind <- normalize_protocol(method)
  if (!kind %in% .PROTOCOLS_1D) stop("Choose a one-dimensional protocol for historical inference.", call. = FALSE)
  kind
}

.history_counts <- function(k, n) {
  if (!is.numeric(k) || !is.numeric(n) || length(k) != 1L ||
      length(n) != 1L || !all(is.finite(c(k, n))) ||
      k != floor(k) || n != floor(n) || k < 0 || k > n || n < 1 || n > 2147483647) {
    stop("Use integer counts with 0 <= correct <= total <= 2147483647.", call. = FALSE)
  }
  c(as.numeric(k), as.numeric(n))
}

.history_studies <- function(studies, method) {
  if (!is.data.frame(studies) || !all(c("correct", "total") %in% names(studies)) ||
      !nrow(studies)) stop("Provide a data frame with at least one study and correct and total columns.", call. = FALSE)
  kind <- if (!is.null(method)) .history_protocol(method)
  if (!"protocol" %in% names(studies)) {
    if (is.null(kind)) stop("Supply a protocol for each study or set method.", call. = FALSE)
    studies$protocol <- kind
  }
  protocol <- vapply(as.character(studies[["protocol"]]), .history_protocol, character(1L), USE.NAMES = FALSE)
  if (!is.null(kind) && any(kind != protocol)) {
    stop("The scalar method must agree with every study protocol.", call. = FALSE)
  }
  counts <- vapply(seq_len(nrow(studies)), function(i) {
    .history_counts(studies$correct[i], studies$total[i])
  }, numeric(2L))
  data.frame(correct = counts[1L, ], total = counts[2L, ], protocol = protocol)
}

.history_tn_log <- function(d, mu, sigma, upper = 8) {
  low_z <- -mu / sigma
  if (is.infinite(upper)) {
    log_mass <- stats::pnorm(-low_z, log.p = TRUE)
  } else {
    high_z <- (upper - mu) / sigma
    left <- stats::pnorm(ifelse(low_z >= 0, -low_z, high_z), log.p = TRUE)
    right <- stats::pnorm(ifelse(low_z >= 0, -high_z, low_z), log.p = TRUE)
    log_mass <- left + log(-expm1(right - left))
  }
  mode <- pmin(pmax(mu, 0), upper)
  shift <- outer(-mode, d, "+") / sigma
  residual <- (mu - mode) / sigma
  shift * (residual - 0.5 * shift) - (0.5 * residual^2 + log(sigma) + 0.5 * log(2 * pi) + log_mass)
}

.history_row_lse <- function(x) {
  largest <- apply(x, 1L, max)
  finite <- is.finite(largest)
  largest[finite] <- largest[finite] + log(rowSums(exp(x[finite, , drop = FALSE] - largest[finite])))
  largest
}

.history_log_kernel <- function(d, k, n, method, dim = 1L) {
  k * log(psi(d, method, dim)) + (n - k) * log1m_psi(d, method, dim)
}

.history_study_edges <- function(studies, dim = 1L) {
  edges <- .history_d_edges
  modes <- numeric()
  studies <- unique(studies)
  stencils <- list()
  for (i in seq_len(nrow(studies))) {
    k <- studies$correct[i]
    n <- studies$total[i]
    method <- studies$protocol[i]
    p <- psi(c(0, 8), method, dim)
    rate <- k / n
    mode <- if (rate <= p[1L]) 0 else if (rate >= p[2L]) 8 else {
      stats::uniroot(function(d) psi(d, method, dim) - rate, c(0, 8), tol = 1e-13)$root
    }
    modes <- c(modes, mode)
    change <- diff(psi(c(max(0, mode - 1e-4), min(8, mode + 1e-4)), method, dim))
    se <- sqrt(rate * (1 - rate) / n) * 2e-4 / max(change, 1e-20)
    if (mode > 0 && mode < 8 && se >= 0.08) next
    center <- .history_log_kernel(mode, k, n, method, dim)
    local <- mode
    for (endpoint in setdiff(c(0, 8), mode)) {
      for (drop in c(1, 4, 12, 36)) {
        objective <- function(d) .history_log_kernel(d, k, n, method, dim) - center + drop
        if (objective(endpoint) < 0) {
          local <- c(local, stats::uniroot(objective, sort(c(mode, endpoint)), tol = 1e-15)$root)
        }
      }
    }
    if (nrow(studies) <= 32L || length(local) == 1L) {
      edges <- c(edges, local)
    } else {
      width <- min(diff(sort(unique(local))))
      stencils[[length(stencils) + 1L]] <- cbind(point = local, width = width)
    }
  }
  if (length(stencils)) {
    nearby <- do.call(rbind, stencils)
    last <- -Inf
    last_width <- 0
    for (i in order(nearby[, 1L], nearby[, 2L])) {
      point <- nearby[i, 1L]
      width <- nearby[i, 2L]
      if (point - last > 0.5 * min(width, last_width)) {
        edges <- c(edges, point)
        last <- point
        last_width <- width
      }
    }
  }
  list(edges = .prior_merge_edges(edges), modes = modes)
}

.history_hyper_axis <- function(prior, base, extra, order, default) {
  bounds <- if (inherits(prior, "sensbayes_prior")) .prior_clip(prior, range(base)) else c(Inf, -Inf)
  if (bounds[1L] >= bounds[2L] || prior$family == "mixture") {
    stop("Hyperpriors must be atomic with positive mass on the model support.", call. = FALSE)
  }
  edges <- c(base, extra)
  edges <- c(bounds, edges[edges > bounds[1L] & edges < bounds[2L]])
  if (!identical(prior, default)) edges <- c(edges, .prior_support_edges(prior, bounds))
  edges <- .prior_merge_edges(edges)
  grid <- .history_nodes(edges, order)
  log_w <- log(grid$w) + .prior_density_parts(grid$x, prior, bounds)$log_density
  list(x = grid$x, w = grid$w, log_w = log_w - .prior_logsumexp(log_w),
       order = order, edges = edges)
}

.history_pooled_edges <- function(studies, counts, dim = 1L) {
  number <- sum(counts)
  k <- rowsum(studies$correct * counts, studies$protocol)
  n <- rowsum(studies$total * counts, studies$protocol)
  methods <- rownames(k)
  pooled <- function(d) sum(vapply(seq_along(methods), function(i) {
    .history_log_kernel(d, k[i, 1L], n[i, 1L], methods[i], dim)
  }, numeric(1L)))
  center <- stats::optimize(pooled, c(0, 8), maximum = TRUE, tol = 1e-12)$maximum
  candidates <- c(0, center, 8)
  center <- candidates[which.max(vapply(candidates, pooled, numeric(1L)))]
  peak <- pooled(center)
  drop <- function(d) pooled(d) - peak + 2
  wings <- numeric()
  for (end in setdiff(c(0, 8), center)) {
    if (drop(end) < 0) {
      root <- stats::uniroot(drop, sort(c(center, end)), tol = 1e-14)$root
      wings <- c(wings, abs(center - root) / 2)
    }
  }
  width <- max(0.02 / sqrt(number), if (length(wings)) min(wings) else 1)
  if (width >= 0.28) return(list(mu = numeric(), sigma = numeric()))
  sigma <- c(0.035, 0.055, 0.13, 0.38)
  if (number >= 50L) sigma <- c(sigma, 0.02 * (1 + c(4, 18, 80) / number))
  list(mu = center + c(-8, -3, -1, 1, 3, 8) * width,
       sigma = sigma)
}

.history_blocks <- function(n, width) {
  size <- min(512L, max(1L, floor(1000000 / width)))
  lapply(seq.int(1L, n, by = size), function(i) i:min(n, i + size - 1L))
}

.history_predictive_density <- function(x, mu, sigma, posterior, correction) {
  live <- posterior >= 1e-15
  mu <- mu[live]
  sigma <- sigma[live]
  posterior <- posterior[live] / sum(posterior[live])
  correction <- correction[live]
  density <- numeric(length(x))
  for (block in .history_blocks(length(mu), length(x))) {
    for (nodes in .history_blocks(length(x), length(block))) {
      log_pdf <- .history_tn_log(x[nodes], mu[block], sigma[block])
      density[nodes] <- density[nodes] + as.vector(crossprod(posterior[block],
        exp(log_pdf - correction[block])))
    }
  }
  density
}

.history_hyperposterior <- function(studies, mu_prior, sigma_prior, order = 10L, d_order = 32L, dim = 1L) {
  ids <- match(paste(studies$correct, studies$total, studies$protocol),
               unique(paste(studies$correct, studies$total, studies$protocol)))
  distinct <- unique(studies)
  counts <- tabulate(ids, nrow(distinct))
  panels <- .history_study_edges(distinct, dim)
  extra <- .history_pooled_edges(distinct, counts, dim)
  base_mu <- prior_truncated_normal(0, 2, -4, 8)
  base_sigma <- prior_truncated_normal(0, 1, 0.02, 4)
  mu <- .history_hyper_axis(mu_prior, .history_mu_edges, extra$mu, order, base_mu)
  sigma <- .history_hyper_axis(sigma_prior, .history_sigma_edges, extra$sigma, order, base_sigma)
  joint_mu <- rep(mu$x, each = length(sigma$x))
  joint_sigma <- rep(sigma$x, times = length(mu$x))
  grid <- .history_nodes(panels$edges, d_order)
  log_dw <- log(grid$w)
  protocols <- unique(distinct$protocol)
  basis <- stats::setNames(lapply(protocols, function(m) {
    list(yes = log(psi(grid$x, m, dim)), no = log1m_psi(grid$x, m, dim))
  }), protocols)
  likelihood <- function(block) {
    ll <- vapply(block, function(i) {
      rule <- basis[[distinct$protocol[i]]]
      distinct$correct[i] * rule$yes + (distinct$total[i] - distinct$correct[i]) * rule$no
    }, numeric(length(grid$x)))
    ll <- sweep(ll, 2L, apply(ll, 2L, max), "-")
    envelope <- if (ncol(ll) == 1L) ll[, 1L] else ll[cbind(seq_len(nrow(ll)),
      max.col(ll, ties.method = "first"))]
    centered <- ll - envelope
    list(envelope = envelope, centered = centered, scaled = exp(centered))
  }

  # The study likelihood and Cartesian hyperparameter matrices are streamed
  # when a library cannot fit into one bounded allocation.
  studies_blocks <- .history_blocks(nrow(distinct), length(grid$x))
  small <- nrow(distinct) * length(grid$x) <= 1000000
  cached <- if (small) lapply(studies_blocks, likelihood)
  posterior <- rep(mu$log_w, each = length(sigma$x)) +
    rep(sigma$log_w, times = length(mu$x))
  mass <- numeric(length(joint_mu))
  for (block in .history_blocks(length(joint_mu), length(grid$x))) {
    kernel <- .history_tn_log(grid$x, joint_mu[block], joint_sigma[block])
    pw <- sweep(kernel, 2L, log_dw, "+")
    mass[block] <- .history_row_lse(pw)
    pw <- pw - mass[block]
    for (i in seq_along(studies_blocks)) {
      study_block <- studies_blocks[[i]]
      ll <- if (small) cached[[i]] else likelihood(study_block)
      # Center the joint weights on each study block's likelihood envelope.
      joint <- sweep(pw, 2L, ll$envelope, "+")
      peak <- joint[cbind(seq_len(nrow(joint)), max.col(joint, ties.method = "first"))]
      marg <- exp(joint - peak) %*% ll$scaled
      logs <- log(pmax(marg, 1e-300)) + peak
      for (j in which(colSums(marg <= 1e-300) > 0L)) {
        bad <- marg[, j] <= 1e-300
        logs[bad, j] <- .history_row_lse(sweep(
          joint[bad, , drop = FALSE], 2L, ll$centered[, j], "+"
        ))
      }
      posterior[block] <- posterior[block] + as.vector(logs %*% counts[study_block])
    }
  }
  posterior <- exp(posterior - .prior_logsumexp(posterior))
  density <- .history_predictive_density(grid$x, joint_mu, joint_sigma, posterior, mass)
  list(x = grid$x, w = grid$w, edges = panels$edges, density = density, d_order = d_order,
       mu = joint_mu, sigma = joint_sigma, posterior = posterior, error = max(abs(expm1(mass))),
       mu_axis = mu, sigma_axis = sigma)
}

.history_tail_moments <- function(alpha) {
  if (alpha > 16) {
    increment <- term <- -1 / alpha^2
    for (i in 2:13) {
      term <- term * (-(2 * i - 1) / alpha^2)
      increment <- increment + term
    }
    mean <- -alpha * increment / (1 + increment)
    mills <- alpha / (1 + increment)
  } else {
    mills <- exp(stats::dnorm(alpha, log = TRUE) - stats::pnorm(-alpha, log.p = TRUE))
    mean <- mills - alpha
  }
  c(mean, max(0, 1 - mills * mean))
}

.history_em_component <- function(mean, second) {
  sigma_min <- 0.02
  alpha_max <- 20
  v <- max(0, second - mean^2)
  cv <- sqrt(v) / mean
  tail <- .history_tail_moments(alpha_max)
  candidates <- matrix(c(-alpha_max, sigma_min), ncol = 2L)
  if (cv > 0 && cv < sqrt(tail[2L]) / tail[1L]) {
    error <- function(alpha) {
      moments <- .history_tail_moments(alpha)
      sqrt(moments[2L]) / moments[1L] - cv
    }
    alpha <- stats::uniroot(error, c(min(-40, -2 / max(cv, 1e-10)), alpha_max), tol = 1e-11)$root
    sigma <- mean / .history_tail_moments(alpha)[1L]
    if (sigma >= sigma_min) candidates <- rbind(candidates, c(-alpha, sigma))
  }
  if (sigma_min * tail[1L] < mean) {
    error <- function(alpha) sigma_min * .history_tail_moments(alpha)[1L] - mean
    alpha <- stats::uniroot(error, c(min(-40, -2 * mean / sigma_min), alpha_max), tol = 1e-11)$root
    candidates <- rbind(candidates, c(-alpha, sigma_min))
  }
  tmp <- alpha_max * mean
  sig_alpha <- max(sigma_min, (tmp + sqrt(tmp^2 + 4 * second)) / 2)
  candidates <- rbind(candidates, c(-alpha_max, sig_alpha))
  a <- candidates[, 1L]
  sigma <- candidates[, 2L]
  score <- -0.5 * (v + (mean - a * sigma)^2) / sigma^2 - log(sigma) - stats::pnorm(a, log.p = TRUE)
  best <- which.max(score)
  c(a[best] * sigma[best], sigma[best])
}

.history_em_fit <- function(x, mass, loc, scale) {
  scale <- pmax(scale, 0.02)
  loc <- pmax(loc, -20 * scale)
  weights <- rep(1 / length(loc), length(loc))
  progress <- numeric(251L)
  for (i in seq_along(progress)) {
    log_joint <- .history_tn_log(x, loc, scale, Inf) + log(weights)
    norm <- .history_row_lse(t(log_joint))
    progress[i] <- sum(mass * norm)
    if (i > 1L && progress[i] < progress[i - 1L] - 1e-13) {
      stop("Constrained mixture update decreased weighted likelihood.", call. = FALSE)
    }
    if (i == length(progress)) break
    responsibility <- sweep(exp(sweep(log_joint, 2L, norm, "-")), 2L, mass, "*")
    new_weights <- rowSums(responsibility)
    new_loc <- loc
    new_scale <- scale
    for (j in which(new_weights >= 1e-12)) {
      w <- responsibility[j, ] / new_weights[j]
      component <- .history_em_component(sum(w * x), sum(w * x^2))
      new_loc[j] <- component[1L]
      new_scale[j] <- component[2L]
    }
    new_weights <- pmax(new_weights, .Machine$double.xmin)
    new_weights <- new_weights / sum(new_weights)
    if (max(abs(new_loc - loc), abs(new_scale - scale), abs(new_weights - weights)) < 1e-9) break
    loc <- new_loc
    scale <- new_scale
    weights <- new_weights
  }
  atoms <- Map(prior_truncated_normal, loc, scale)
  prior <- if (length(atoms) == 1L) atoms[[1L]] else prior_mixture(atoms, weights)
  list(prior = prior, progress = progress[seq_len(i)])
}

.history_predictive_mixture <- function(fit, max_components, tol) {
  d <- fit$x
  dm <- fit$w * fit$density
  mean <- sum(dm * d)
  sd <- sqrt(sum(dm * (d - mean)^2))
  factors <- list(1, c(0.5, 1.8), c(0.35, 1, 2.5), c(0.3, 0.75, 1.5, 2.8))
  best <- list(error = Inf)
  base <- c(.history_d_edges, utils::head(.history_d_edges, -1L) + diff(.history_d_edges) / 2)
  for (n in seq_len(max_components)) {
    starts <- list(list(loc = rep(mean, n), scale = sd * factors[[n]]))
    if (n > 1L) {
      quantiles <- stats::approx(cumsum(dm), d, (seq_len(n) - 0.5) / n, rule = 2L, ties = "ordered")$y
      starts[[2L]] <- list(loc = quantiles, scale = rep(sd / sqrt(n), n))
    }
    for (start in starts) {
      prior <- .history_em_fit(d, dm, start$loc, start$scale)$prior
      edges <- .prior_merge_edges(c(base, .prior_support_edges(prior, c(0, 8))))
      grid <- .history_nodes(edges, 32L)
      density <- .history_predictive_density(grid$x, fit$mu, fit$sigma, fit$posterior,
                                               numeric(length(fit$posterior)))
      parts <- .prior_density_parts(grid$x, prior, c(0, 8))
      approximation <- exp(parts$log_density + .prior_quadratic_difference(parts$z, 0))
      error <- sum(grid$w * abs(density - approximation)) +
        .prior_mass_outside(c(0, 8), prior)
      if (error < best$error - 1e-12) best <- list(prior = prior, error = error)
    }
    if (best$error <= tol) break
  }
  best
}

.history_map_summary <- function(fit) {
  mass <- fit$w * fit$density
  mean <- sum(mass * fit$x)
  x <- c(0, fit$x, 8)
  pdf <- c(fit$density[1L], fit$density, utils::tail(fit$density, 1L))
  cdf <- .spectral_cdf_from_panels(fit$density, fit$edges, .historical_gl(fit$d_order))
  list(mean = mean, sd = sqrt(sum(mass * (fit$x - mean)^2)),
       median = .inverse_cdf_vec(0.5, x, pdf, cdf, FALSE)$x,
       hdi_95 = .hdi_from_grid(x, pdf, cdf, 0.95))
}

.history_hyper_summary <- function(axis, mass) {
  mean <- sum(mass * axis$x)
  pdf <- mass / axis$w
  cdf <- .spectral_cdf_from_panels(pdf, axis$edges, .historical_gl(axis$order))
  x <- c(axis$edges[1L], axis$x, utils::tail(axis$edges, 1L))
  p <- c(pdf[1L], pdf, utils::tail(pdf, 1L))
  list(mean = mean, sd = sqrt(sum(mass * (axis$x - mean)^2)),
       ci_95 = .inverse_cdf_vec(c(0.025, 0.975), x, p, cdf, FALSE)$x)
}

#' Fit a historical sensory prior
#'
#' A bounded hierarchical truncated-normal model pools binomial sensory tests
#' on the d-prime scale. A deterministic mixture approximates its predictive
#' density and can include a vague safeguard for new data.
#'
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid.
#' @param studies Data frame with integer-valued `correct` and `total` columns
#'   and an optional `protocol` column with one-dimensional protocol names.
#' @param method Optional common protocol, which must agree with supplied rows.
#' @param mu_prior,sigma_prior Atomic hyperpriors. Defaults are truncated
#'   normals with locations 0, scales 2 and 1, and bounds `[-4, 8]` and `[0.02, 4]`.
#' @param robust_weight Prior weight on the safeguard, in [0, 1).
#' @param robust_prior Nonnegative atomic safeguard, default half-normal(1.5).
#' @param max_components Maximum number of fitted components, from 1 to 4.
#' @param l1_tol Positive total-line L1 approximation tolerance.
#' @return A `sensbayes_historical_prior` list with `prior` ready for analysis,
#'   `map_prior` without the safeguard, `robust_component`, `robust_weight`,
#'   `l1_error`, `hyper_summary`, `map_summary`, `d_grid`, `map_pdf_exact`,
#'   `studies`, `d_weights`, and `max_mass_error`.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' past <- data.frame(correct = c(17L, 19L, 18L), total = c(30L, 30L, 30L))
#' hist_prior <- prior_from_history(
#'   past, method = "tetrad", max_components = 1L, l1_tol = 0.5
#' )
#' hist_prior
#' @export
prior_from_history <- function(studies, method = NULL, mu_prior = NULL,
                               sigma_prior = NULL, robust_weight = 0.2,
                               robust_prior = NULL, max_components = 3L, l1_tol = 0.01, dim = 1L) {
  rows <- .history_studies(studies, method)
  dim <- .validate_dim(dim)
  for (kind in unique(rows$protocol)) .validate_dim(dim, kind)
  .check_prior_role(mu_prior, "mu_prior")
  .check_prior_role(sigma_prior, "sigma_prior")
  if (!is.numeric(robust_weight) || length(robust_weight) != 1L ||
      !is.finite(robust_weight) || robust_weight < 0 || robust_weight >= 1) {
    stop("robust_weight must be at least zero and less than one.", call. = FALSE)
  }
  if (!is.numeric(max_components) || length(max_components) != 1L || !is.finite(max_components) ||
      max_components != floor(max_components) || max_components < 1 || max_components > 4) {
    stop("max_components must be an integer between 1 and 4.", call. = FALSE)
  }
  if (!is.numeric(l1_tol) || length(l1_tol) != 1L || !is.finite(l1_tol) || l1_tol <= 0) {
    stop("l1_tol must be positive and finite.", call. = FALSE)
  }
  if (is.null(robust_prior)) robust_prior <- prior_half_normal()
  .check_history_dim(robust_prior, dim)
  if (!inherits(robust_prior, "sensbayes_prior") || robust_prior$family == "mixture" ||
      robust_prior$lower < 0 || !is.finite(.prior_log_mass_inside(robust_prior, 0, 8))) {
    stop("robust_prior must be atomic and nonnegative with mass in [0, 8].", call. = FALSE)
  }
  if (nrow(rows) < 3L) warning("With fewer than three past tests, heterogeneity depends mostly on the hyperprior.", call. = FALSE)
  if (is.null(mu_prior)) mu_prior <- prior_truncated_normal(0, 2, -4, 8)
  if (is.null(sigma_prior)) sigma_prior <- prior_truncated_normal(0, 1, 0.02, 4)
  fit <- .history_hyperposterior(rows, mu_prior, sigma_prior, dim = dim)
  mixture <- .history_predictive_mixture(fit, max_components, l1_tol)
  joint_mass <- matrix(fit$posterior, nrow = length(fit$sigma_axis$x))
  if (mixture$error > l1_tol) {
    warning(sprintf("Historical mixture l1_error %.6g exceeds l1_tol %g.", mixture$error, l1_tol), call. = FALSE)
  }
  map_prior <- .mark_history_prior(mixture$prior, dim)
  prior <- if (robust_weight > 0) {
    prior_mixture(list(map_prior, robust_prior), c(1 - robust_weight, robust_weight))
  } else map_prior
  structure(list(prior = prior, map_prior = map_prior,
                 robust_component = robust_prior, robust_weight = robust_weight,
                 l1_error = mixture$error, hyper_summary = list(
                   mu = .history_hyper_summary(fit$mu_axis, colSums(joint_mass)),
                   sigma = .history_hyper_summary(fit$sigma_axis, rowSums(joint_mass))
                 ), map_summary = .history_map_summary(fit), d_grid = fit$x,
                 map_pdf_exact = fit$density, studies = rows, d_weights = fit$w,
                 max_mass_error = fit$error, dim = dim),
            class = "sensbayes_historical_prior")
}

#' @export
print.sensbayes_historical_prior <- function(x, ...) {
  cat(sprintf("Historical sensory prior from %d past tests\n", nrow(x$studies)))
  cat(sprintf("Predictive mean d-prime: %.3f; safeguard weight: %.1f%%\n",
              x$map_summary$mean, 100 * x$robust_weight))
  if (isTRUE(x$dim > 1L)) cat(trimws(.dimension_note(x$dim, x$studies$protocol)), "\n", sep = "")
  invisible(x)
}

#' @export
summary.sensbayes_historical_prior <- function(object, ...) {
  c(object[c("map_summary", "hyper_summary", "robust_weight", "l1_error", "max_mass_error")],
    .dimension_metadata(object$dim, object$studies$protocol))
}

.history_window_grid <- function(...) {
  priors <- list(...)
  edges <- c(.history_d_edges, unlist(lapply(priors, .prior_support_edges, bounds = c(0, 8))))
  grid <- .history_nodes(.prior_merge_edges(edges), 32L)
  log_mass <- lapply(priors, function(prior) {
    log_w <- .prior_density_parts(grid$x, prior, c(0, 8))$log_density + log(grid$w)
    norm <- .prior_logsumexp(log_w)
    if (!is.finite(norm)) stop("Both priors must have positive mass on [0, 8].", call. = FALSE)
    log_w - norm
  })
  list(x = grid$x, log_mass = log_mass)
}

#' Estimate a sensory prior's trial-equivalent size
#'
#' Compare prior variance on `[0, 8]` to the predictive expected posterior
#' variance under a reference prior. The first integer crossing is located
#' by sequential search and interpolated between adjacent trial counts.
#'
#' @param prior Analysis prior.
#' @param method One-dimensional sensory protocol.
#' @param reference_prior Reference prior, default half-normal(1.5).
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid.
#' @param n_max Search limit, an integer from 1 through 2000.
#' @return Trial-equivalent size, with logical attribute `capped`.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' prior_ess(prior_truncated_normal(1.2, 0.5, lower = 0), method = "tetrad",
#'           n_max = 50L)
#' @export
prior_ess <- function(prior, method = "tetrad", reference_prior = NULL, n_max = 500L, dim = 1L) {
  kind <- .history_protocol(method)
  dim <- .validate_dim(dim, kind)
  .check_history_dim(prior, dim)
  if (!is.numeric(n_max) || length(n_max) != 1L || !is.finite(n_max) ||
      n_max != floor(n_max) || n_max < 1 || n_max > 2000) {
    stop("n_max must be an integer between 1 and 2000.", call. = FALSE)
  }
  if (is.null(reference_prior)) reference_prior <- prior_half_normal()
  .check_history_dim(reference_prior, dim)
  grid <- .history_window_grid(prior, reference_prior)
  x <- grid$x
  lp <- grid$log_mass[[1L]]
  lr <- grid$log_mass[[2L]]
  p <- exp(lp)
  r <- exp(lr)
  centered <- x - sum(r * x)
  center2 <- centered^2
  target <- sum(p * (x - sum(p * x))^2)
  previous <- sum(r * center2)
  if (target >= previous) return(structure(0, capped = FALSE))
  yes <- log(psi(x, kind, dim))
  no <- log1m_psi(x, kind, dim)
  for (n in seq_len(n_max)) {
    k <- seq.int(0, n)
    ll <- outer(k, yes) + outer(n - k, no)
    ref_log <- sweep(ll, 2L, lr, "+")
    q <- exp(ref_log - .history_row_lse(ref_log))
    v <- pmax(0, as.vector(q %*% center2) - as.vector(q %*% centered)^2)
    predictive <- .history_row_lse(sweep(ll, 2L, lp, "+")) + lchoose(n, k)
    average <- sum(exp(predictive - .prior_logsumexp(predictive)) * v)
    if (average <= target) {
      return(structure(n - 1 + (previous - target) / (previous - average), capped = FALSE))
    }
    previous <- average
  }
  structure(as.numeric(n_max), capped = TRUE)
}

.history_conflict_quadrature <- function(fit, prior, k, n, method, dim = 1L) {
  study <- data.frame(correct = k, total = n, protocol = method)
  edges <- .prior_merge_edges(c(.history_study_edges(study, dim)$edges,
                                .prior_support_edges(prior, c(0, 8)), fit$d_grid))
  grid <- .history_nodes(edges, 32L)
  density <- .prior_density_parts(grid$x, prior, c(0, 8))
  mass <- .prior_interval_mass_parts(prior, 0, 8)
  list(d = grid$x, log_w = density$log_density + log(grid$w) +
         .prior_quadratic_difference(density$z, mass[1L]) - mass[2L])
}

.history_conditional_evidence <- function(fit, prior, k, n, method, dim = 1L) {
  grid <- .history_conflict_quadrature(fit, prior, k, n, method, dim)
  d <- grid$d
  q <- grid$log_w
  log_z <- .prior_logsumexp(q + .history_log_kernel(d, k, n, method, dim)) + lchoose(n, k)
  probability <- psi(d, method, dim)
  mass <- exp(q)
  tail <- min(sum(mass * stats::pbinom(k, n, probability)),
              sum(mass * stats::pbinom(k - 1, n, probability, lower.tail = FALSE)))
  list(log_z = log_z, p = min(1, 2 * tail))
}

#' Assess conflict between past tests and new sensory counts
#'
#' The Bayes factor and the inclusive predictive tails condition both priors
#' on `[0, 8]`. The posterior safeguard uses the corresponding raw bounded
#' marginal likelihoods, consistent with the analysis mixture.
#'
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid.
#'   A NULL value uses the historical fit's dimension (1 for older fits).
#' @param history Result of `prior_from_history()`.
#' @param correct,total Correct responses and total trials in the new test.
#' @param method New test protocol. Required when past protocols differ.
#' @return A `sensbayes_prior_conflict` list with Bayes factors, predictive
#'   tail probability, safeguard weights and shift, and conflict level.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' past <- data.frame(correct = c(17L, 19L, 18L), total = c(30L, 30L, 30L))
#' hist_prior <- prior_from_history(
#'   past, method = "tetrad", max_components = 1L, l1_tol = 0.5
#' )
#' prior_conflict(hist_prior, correct = 20L, total = 30L)
#' @export
prior_conflict <- function(history, correct, total, method = NULL, dim = NULL) {
  counts <- .history_counts(correct, total)
  k <- counts[1L]
  n <- counts[2L]
  if (is.null(method)) {
    method <- unique(history$studies$protocol)
    if (length(method) != 1L) stop("Set method explicitly for a mixed-protocol history.", call. = FALSE)
  }
  kind <- .history_protocol(method)
  history_dim <- if (is.null(history$dim)) 1L else history$dim
  if (is.null(dim)) dim <- history_dim
  dim <- .validate_dim(dim, kind)
  if (dim != history_dim) stop("dim does not match the historical fit.", call. = FALSE)
  for (prior in list(history$prior, history$map_prior, history$robust_component)) {
    .check_history_dim(prior, dim)
  }
  fit <- function(prior) withCallingHandlers(
    discrim_bayes(k, n, method = kind, dprime_prior = prior, dim = dim),
    warning = function(w) {
      if (grepl("prior has .* mass outside integration bounds", conditionMessage(w))) invokeRestart("muffleWarning")
    }
  )
  historical <- fit(history$map_prior)
  vague <- fit(history$robust_component)
  hm <- .history_conditional_evidence(historical, history$map_prior, k, n, kind, dim)
  vm <- .history_conditional_evidence(vague, history$robust_component, k, n, kind, dim)
  log_bf <- vm$log_z - hm$log_z
  bf <- exp(log_bf)
  w <- history$robust_weight
  a <- vague$.evidence_parts
  b <- historical$.evidence_parts
  ratio <- .prior_quadratic_difference(a[1L], b[1L]) + a[3L] - b[3L]
  posterior <- if (w > 0) stats::plogis(log(w) - log1p(-w) + ratio) else 0
  level <- if (hm$p < 0.05 || bf >= 3) "strong" else if (hm$p < 0.15 || bf >= 1.5) "mild" else "none"
  structure(list(bf_conflict = bf, log_bf_conflict = log_bf, p_predictive = hm$p,
                 prior_robust_weight = w, posterior_robust_weight = posterior,
                 weight_shift = posterior - w, level = level, method = kind, dim = dim),
            class = "sensbayes_prior_conflict")
}

#' @export
print.sensbayes_prior_conflict <- function(x, ...) {
  cat(sprintf("Prior-data conflict: %s; conditional Bayes factor: %.3g\n", x$level, x$bf_conflict))
  cat(sprintf("Safeguard weight: %.1f%% prior, %.1f%% posterior\n",
              100 * x$prior_robust_weight, 100 * x$posterior_robust_weight))
  if (isTRUE(x$dim > 1L)) {
    cat(sprintf("New test protocol: %s.\n", x$method))
    cat(trimws(.dimension_note(x$dim, x$method)), "\n", sep = "")
  }
  invisible(x)
}


#' @export
summary.sensbayes_prior_conflict <- function(object, ...) {
  result <- unclass(object)
  result$dim <- NULL
  c(result, .dimension_metadata(object$dim, object$method))
}
