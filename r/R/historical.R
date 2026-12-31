# List fields survive JSON serialization. Accept attributes on older priors.
.history_prior_dim <- function(prior) {
  if (!is.list(prior)) return(NULL)
  dim <- prior$history_dim
  if (is.null(dim)) dim <- attr(prior, "history_dim")
  if (!is.null(dim)) return(.validate_dim(dim))
  if (isTRUE(prior$from_history) || isTRUE(attr(prior, "from_history"))) 1L else NULL
}

.history_field <- function(prior, name) {
  value <- prior[[name]]
  if (is.null(value)) attr(prior, name, exact = TRUE) else value
}

.mark_history_prior <- function(prior, dim, protocols = character(),
                                target_method = NULL, noise_calibrated = FALSE) {
  values <- list(from_history = TRUE, history_dim = dim, history_protocols = protocols,
                 history_target_method = target_method, history_noise_calibrated = noise_calibrated)
  for (name in names(values)) {
    prior[name] <- values[name]
    attr(prior, name) <- values[[name]]
  }
  if (identical(prior$family, "mixture")) {
    prior$components <- lapply(prior$components, .mark_history_prior,
                               dim, protocols, target_method, noise_calibrated)
  }
  prior
}

.check_history_protocol <- function(method, ...) {
  sources <- character()
  for (prior in list(...)) {
    target <- .history_field(prior, "history_target_method")
    if (!is.null(target) && target != method) {
      stop(sprintf("method='%s' does not match historical target_method='%s'.",
                   method, target), call. = FALSE)
    }
    protocols <- .history_field(prior, "history_protocols")
    if (length(protocols) && !setequal(protocols, method) &&
        !isTRUE(.history_field(prior, "history_noise_calibrated"))) {
      sources <- union(sources, protocols)
    }
  }
  if (!length(sources)) return(invisible(NULL))
  guidance <- if (method %in% .PROTOCOLS_1D) {
    'Supply target_method and protocol_noise, or protocol_noise="equal".'
  } else 'Supply protocol_noise="equal" to confirm the assumption.'
  warning(sprintf(
    "Historical protocols %s transferred to %s assume equal perceptual noise (Ennis, 2012). %s",
    paste(sort(sources), collapse = ", "), method, guidance
  ), call. = FALSE)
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

.history_cross_family_message <- paste(
  "This comparison mixes unspecified and specified-direction protocols.",
  "Their decision rules and low-d-prime sensitivity differ."
)

.history_mixes_protocol_families <- function(methods) {
  specified <- methods %in% c("twoafc", "threeafc")
  any(specified) && any(!specified)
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
  .history_count_kernel(k, n, log(psi(d, method, dim)), log1m_psi(d, method, dim))
}

.history_count_kernel <- function(k, n, yes, no) {
  if (k == n) return(k * yes)
  if (k == 0) return(n * no)
  k * yes + (n - k) * no
}

.history_study_edges <- function(studies, dim = 1L, scales = NULL) {
  edges <- .history_d_edges
  modes <- numeric()
  studies <- unique(studies)
  stencils <- list()
  for (i in seq_len(nrow(studies))) {
    k <- studies$correct[i]
    n <- studies$total[i]
    method <- studies$protocol[i]
    scale <- if (is.null(scales)) 1 else scales[[method]]
    p <- psi(c(0, 8 * scale), method, dim)
    rate <- k / n
    mode <- if (rate <= p[1L]) 0 else if (rate >= p[2L]) 8 else {
      stats::uniroot(function(d) psi(scale * d, method, dim) - rate, c(0, 8), tol = 1e-13)$root
    }
    modes <- c(modes, mode)
    change <- diff(psi(scale * c(max(0, mode - 1e-4), min(8, mode + 1e-4)), method, dim))
    se <- sqrt(rate * (1 - rate) / n) * 2e-4 / max(change, 1e-20)
    if (mode > 0 && mode < 8 && se >= 0.08) next
    center <- .history_log_kernel(scale * mode, k, n, method, dim)
    local <- mode
    for (endpoint in setdiff(c(0, 8), mode)) {
      for (drop in c(1, 4, 12, 36)) {
        objective <- function(d) {
          val <- .history_log_kernel(scale * d, k, n, method, dim) - center + drop
          if (is.finite(val)) val else -1e300
        }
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

.history_pooled_edges <- function(studies, counts, dim = 1L, scales = NULL) {
  number <- sum(counts)
  k <- rowsum(studies$correct * counts, studies$protocol)
  n <- rowsum(studies$total * counts, studies$protocol)
  methods <- rownames(k)
  pooled <- function(d) sum(vapply(seq_along(methods), function(i) {
    x <- if (is.null(scales)) d else d * scales[[methods[i]]]
    .history_log_kernel(x, k[i, 1L], n[i, 1L], methods[i], dim)
  }, numeric(1L)))
  safe_pooled <- function(d) {
    val <- pooled(d)
    if (is.finite(val)) val else -1e300
  }
  center <- stats::optimize(safe_pooled, c(0, 8), maximum = TRUE, tol = 1e-12)$maximum
  candidates <- c(0, center, 8)
  center <- candidates[which.max(vapply(candidates, safe_pooled, numeric(1L)))]
  peak <- pooled(center)
  if (!is.finite(peak)) {
    stop("protocol_noise produces an unresolved likelihood on [0, 8].", call. = FALSE)
  }
  drop <- function(d) {
    val <- pooled(d)
    if (is.finite(val)) val - peak + 2 else -1e300
  }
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

.history_hyperposterior <- function(studies, mu_prior, sigma_prior, order = 10L,
                                    d_order = 32L, dim = 1L, scales = NULL) {
  ids <- match(paste(studies$correct, studies$total, studies$protocol),
               unique(paste(studies$correct, studies$total, studies$protocol)))
  distinct <- unique(studies)
  counts <- tabulate(ids, nrow(distinct))
  panels <- .history_study_edges(distinct, dim, scales)
  peaks <- vapply(seq_len(nrow(distinct)), function(i) {
    m <- distinct$protocol[i]
    scale <- if (is.null(scales)) 1 else scales[[m]]
    .history_log_kernel(panels$modes[i] * scale, distinct$correct[i], distinct$total[i], m, dim)
  }, numeric(1L))
  extra <- .history_pooled_edges(distinct, counts, dim, scales)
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
    x <- if (is.null(scales)) grid$x else grid$x * scales[[m]]
    list(yes = log(psi(x, m, dim)), no = log1m_psi(x, m, dim))
  }), protocols)
  likelihood <- function(block) {
    ll <- vapply(block, function(i) {
      rule <- basis[[distinct$protocol[i]]]
      .history_count_kernel(distinct$correct[i], distinct$total[i], rule$yes, rule$no)
    }, numeric(length(grid$x)))
    col_max <- apply(ll, 2L, max)
    if (any(!is.finite(col_max)) || any(peaks[block] - col_max > 700)) {
      stop("protocol_noise produces an unresolved likelihood on [0, 8].", call. = FALSE)
    }
    ll <- sweep(ll, 2L, col_max, "-")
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
       mu_axis = mu, sigma_axis = sigma, correction = mass)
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

.history_predictive_mixture <- function(fit, max_components, tol, density_at = NULL) {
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
      density <- if (is.null(density_at)) {
        .history_predictive_density(grid$x, fit$mu, fit$sigma, fit$posterior,
                                    numeric(length(fit$posterior)))
      } else density_at(grid$x)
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
#' density and can include a vague safeguard for new data. Pooling or
#' transferring between unspecified and specified-direction protocols warns.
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
#' past <- data.frame(correct = c(7L, 8L, 7L), total = c(10L, 10L, 10L))
#' hist_prior <- prior_from_history(
#'   past, method = "twoafc", max_components = 1L, l1_tol = 0.5
#' )
#' hist_prior
#' @param target_method Optional forced-choice protocol for the new study.
#' @param protocol_noise Relative perceptual standard deviations by protocol,
#'   the string `"equal"` to acknowledge equal noise, or a calibration from
#'   [compare_protocols()]. Omit to retain the equal-noise assumption and warn
#'   when the resulting prior is used across protocols.
#' @export
prior_from_history <- function(studies, method = NULL, mu_prior = NULL,
                               sigma_prior = NULL, robust_weight = 0.2,
                               robust_prior = NULL, max_components = 3L, l1_tol = 0.01, dim = 1L,
                               target_method = NULL, protocol_noise = NULL) {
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
  sources <- table(rows$protocol)
  source_protocols <- stats::setNames(as.integer(sources), names(sources))
  settings <- .history_noise_settings(names(sources), target_method, protocol_noise, dim)
  target <- settings$target
  if (.history_mixes_protocol_families(c(names(sources), target))) {
    warning(.history_cross_family_message, call. = FALSE)
  }
  if (!is.null(target)) {
    .check_history_protocol(target, robust_prior)
  } else {
    if (!is.null(.history_field(robust_prior, "history_target_method"))) {
      stop("Set target_method explicitly when robust_prior targets a protocol.", call. = FALSE)
    }
    if (length(sources) == 1L) .check_history_protocol(names(sources)[[1L]], robust_prior)
  }
  uncertain <- inherits(protocol_noise, "sensbayes_protocol_noise") &&
    !identical(names(sources), target)
  if (uncertain) {
    transfer <- .history_uncertain_transfer(rows, mu_prior, sigma_prior, dim, protocol_noise,
                                           target, max_components, l1_tol)
    fit <- transfer$fit
    mixture <- transfer$mixture
    hyper_summary <- transfer$hyper_summary
  } else {
    fit <- .history_hyperposterior(rows, mu_prior, sigma_prior, dim = dim,
                                  scales = settings$scales)
    mixture <- .history_predictive_mixture(fit, max_components, l1_tol)
    joint_mass <- matrix(fit$posterior, nrow = length(fit$sigma_axis$x))
    hyper_summary <- list(
      mu = .history_hyper_summary(fit$mu_axis, colSums(joint_mass)),
      sigma = .history_hyper_summary(fit$sigma_axis, rowSums(joint_mass))
    )
  }
  if (mixture$error > l1_tol) {
    warning(sprintf("Historical mixture l1_error %.6g exceeds l1_tol %g.", mixture$error, l1_tol), call. = FALSE)
  }
  map_prior <- .mark_history_prior(mixture$prior, dim, names(sources), target,
                                   !is.null(protocol_noise))
  prior <- if (robust_weight > 0) {
    prior_mixture(list(map_prior, robust_prior), c(1 - robust_weight, robust_weight))
  } else map_prior
  structure(list(prior = prior, map_prior = map_prior,
                 robust_component = robust_prior, robust_weight = robust_weight,
                 l1_error = mixture$error, hyper_summary = hyper_summary,
                 map_summary = .history_map_summary(fit), d_grid = fit$x,
                 map_pdf_exact = fit$density, studies = rows, d_weights = fit$w,
                 max_mass_error = fit$error, dim = dim, target_method = target,
                 source_protocols = source_protocols, protocol_noise = settings$relative,
                 noise_calibrated = !is.null(protocol_noise), noise_uncertainty = uncertain),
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
  c(object[c("map_summary", "hyper_summary", "robust_weight", "l1_error", "max_mass_error",
             "target_method", "source_protocols", "protocol_noise", "noise_calibrated",
             "noise_uncertainty")],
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
#' @return Trial-equivalent size with logical attributes `capped` and
#'   `non_monotone`. The latter is true, and a warning is issued, if the
#'   expected reference posterior variance rises during the scan.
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
  if (is.null(reference_prior)) reference_prior <- prior_half_normal()
  .check_history_protocol(kind, prior, reference_prior)
  .prior_ess(prior, kind, reference_prior, n_max, dim)
}

.prior_ess <- function(prior, kind, reference_prior, n_max, dim) {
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
  non_monotone <- FALSE
  if (target >= previous) return(structure(0, capped = FALSE, non_monotone = FALSE))
  value <- as.numeric(n_max)
  capped <- TRUE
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
    non_monotone <- non_monotone || average > previous + 1e-12
    if (average <= target) {
      fraction <- if (previous > average) (previous - target) / (previous - average) else 1
      value <- n - 1 + min(1, max(0, fraction))
      capped <- FALSE
      break
    }
    previous <- average
  }
  if (non_monotone) {
    warning(paste(
      "Expected reference posterior variance rose during the prior ESS scan.",
      "The estimate uses the first crossing when one is found."
    ), call. = FALSE)
  }
  structure(value, capped = capped, non_monotone = non_monotone)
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
#' marginal likelihoods, consistent with the analysis mixture. Conflict is
#' strong for a predictive p-value below 0.01 or a Bayes factor of at least
#' 10 in favor of the safeguard. Otherwise it is mild below 0.05 or at a
#' Bayes factor of at least 3.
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
#' past <- data.frame(correct = c(7L, 8L, 7L), total = c(10L, 10L, 10L))
#' hist_prior <- prior_from_history(
#'   past, method = "twoafc", max_components = 1L, l1_tol = 0.5
#' )
#' prior_conflict(hist_prior, correct = 8L, total = 10L)
#' @export
prior_conflict <- function(history, correct, total, method = NULL, dim = NULL) {
  counts <- .history_counts(correct, total)
  k <- counts[1L]
  n <- counts[2L]
  if (is.null(method)) method <- history$target_method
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
  .check_history_protocol(kind, history$prior, history$map_prior, history$robust_component)
  fit <- function(prior) withCallingHandlers(
    .discrim_bayes(k, n, method = kind, dprime_prior = prior, dim = dim),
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
  level <- if (hm$p < 0.01 || bf >= 10) "strong" else if (hm$p < 0.05 || bf >= 3) "mild" else "none"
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

.history_efficacy <- function(method, dim) {
  pg <- p_guess(method)
  order <- 2
  if (method %in% c("twoafc", "threeafc")) {
    order <- 1
    lead <- 1 / (2 * sqrt(pi))
  } else if (method == "hexad") {
    lead <- 0.173490540775154
  } else {
    lead <- c(1 / (2 * pi * sqrt(3)), 1 / (8 * sqrt(3)),
              1 / (3 * pi * sqrt(3)))[dim]
    if (method == "tetrad") lead <- c(2 * lead, 5 / 36, 17 * lead / 9)[dim]
  }
  c(order, lead / sqrt(pg * (1 - pg)))
}

.history_small_gain_coeffs <- function(method, dim) {
  pg <- p_guess(method)
  eff <- .history_efficacy(method, dim)
  lead <- eff[2L] * sqrt(pg * (1 - pg))
  if (method == "threeafc") {
    return(c(1, lead, 1 / (4 * pi * sqrt(3)), -lead / 12))
  }
  if (method == "twoafc") {
    return(c(1, lead, -lead / 12, lead / 160))
  }
  c4 <- if (method == "triangle") {
    c(-lead / 12, -(1 - 1 / pi) / (96 * sqrt(3)), -1 / (72 * pi * sqrt(3)))[dim]
  } else if (method == "tetrad") {
    c(-(5 / 36) * lead, -11 / 864, -67 / (1620 * pi * sqrt(3)))[dim]
  } else if (method == "duotrio") {
    c(-lead / 9, -1 / (96 * sqrt(3)), -1 / (45 * pi * sqrt(3)))[dim]
  } else 0
  c(2, lead, c4, 0)
}

.history_small_gain <- function(dprime, method, dim) {
  c <- .history_small_gain_coeffs(method, dim)
  if (method == "threeafc") return(dprime * (c[2L] + dprime * (c[3L] + dprime * c[4L])))
  if (method == "twoafc") {
    d2 <- dprime * dprime
    return(dprime * (c[2L] + d2 * (c[3L] + d2 * c[4L])))
  }
  d2 <- dprime * dprime
  d2 * (c[2L] + d2 * c[3L])
}

.history_chance_gain <- function(dprime, method, dim) {
  if (dprime <= 2e-3) return(.history_small_gain(dprime, method, dim))
  sur <- psi(dprime, method, dim) - p_guess(method)
  if (dprime >= 5e-3) return(sur)
  t <- (dprime - 2e-3) / 3e-3
  s <- t * t * (3 - 2 * t)
  (1 - s) * .history_small_gain(dprime, method, dim) + s * sur
}

.history_invert_small_gain <- function(goal, method, dim) {
  c <- .history_small_gain_coeffs(method, dim)
  if (method == "threeafc") {
    d <- 2 * goal / (c[2L] + sqrt(c[2L]^2 + 4 * c[3L] * goal))
    for (i in 1:4) {
      f <- d * (c[2L] + d * (c[3L] + d * c[4L])) - goal
      df <- c[2L] + d * (2 * c[3L] + 3 * d * c[4L])
      d <- d - f / df
    }
    return(d)
  }
  if (method == "twoafc") {
    d <- goal / c[2L]
    for (i in 1:4) {
      d2 <- d * d
      f <- d * (c[2L] + d2 * (c[3L] + d2 * c[4L])) - goal
      df <- c[2L] + d2 * (3 * c[3L] + 5 * d2 * c[4L])
      d <- d - f / df
    }
    return(d)
  }
  d <- sqrt(goal / c[2L])
  for (i in 1:4) {
    d2 <- d * d
    f <- d2 * (c[2L] + d2 * c[3L]) - goal
    df <- d * (2 * c[2L] + 4 * d2 * c[3L])
    d <- d - f / df
  }
  d
}

#' Compare protocol power at a fixed sensitivity or near chance
#'
#' The finite-sensitivity threshold assumes equal trial counts and significance
#' levels with a nonempty one-sided rejection region. The local limit compares
#' Pitman efficacies as sensitivity approaches zero. Finite-sensitivity
#' comparisons across protocol families warn. At a shared guessing rate the
#' equal-power ratio tends to zero or diverges near zero d-prime, depending
#' on which protocol is the reference.
#'
#' @param reference,target Forced-choice protocol names.
#' @param dprime Reference d-prime in (0, 8].
#' @param dim Number of sensory dimensions, as a whole numeric scalar.
#' @return Target-to-reference noise ratio at equal power, or NULL when the
#'   guessing rates (finite sensitivity) or leading orders (local limit) differ.
#' @examples
#' isopower_threshold("triangle", "tetrad", 1)
#' asymptotic_isopower_limit("triangle", "hexad")
#' @export
isopower_threshold <- function(reference, target, dprime = 1.0, dim = 1L) {
  .isopower_threshold(reference, target, dprime, dim, warn_cross_family = TRUE)
}

.isopower_threshold <- function(reference, target, dprime, dim, warn_cross_family = FALSE) {
  ref <- .history_protocol(reference)
  tgt <- .history_protocol(target)
  dim <- .validate_dim(dim, ref)
  .validate_dim(dim, tgt)
  if (!is.numeric(dprime) || length(dprime) != 1L ||
      !is.finite(dprime) || dprime <= 0 || dprime > 8) {
    stop("dprime must be finite and in (0, 8].", call. = FALSE)
  }
  if (warn_cross_family && .history_mixes_protocol_families(c(ref, tgt))) {
    warning(paste(.history_cross_family_message,
      "At the same guessing rate, the equal-power noise ratio diverges",
      "as d-prime approaches zero for an unspecified reference and tends",
      "to zero in the reverse comparison."), call. = FALSE)
  }
  pg <- p_guess(ref)
  if (pg != p_guess(tgt)) return(NULL)
  if (ref == tgt) return(1)
  if (dprime <= 1e-10) {
    a <- .history_efficacy(ref, dim)
    b <- .history_efficacy(tgt, dim)
    if (a[1L] == b[1L]) return((b[2L] / a[2L])^(1 / b[1L]))
    if (a[1L] == 2 && b[1L] == 1) return((b[2L] / a[2L]) / dprime)
    return(sqrt(b[2L] / a[2L]) * sqrt(dprime))
  }
  gain_ref <- .history_chance_gain(dprime, ref, dim)
  if (gain_ref <= 0.5 * (1 - pg)) {
    small_cap <- .history_chance_gain(2e-3, tgt, dim)
    if (gain_ref <= small_cap) return(dprime / .history_invert_small_gain(gain_ref, tgt, dim))
    if (.history_chance_gain(8, tgt, dim) < gain_ref) {
      stop("Matched target d-prime exceeds the calibrated [0, 8] domain.", call. = FALSE)
    }
    log_d <- stats::uniroot(
      function(u) .history_chance_gain(exp(u), tgt, dim) - gain_ref,
      c(log(2e-3), log(8)), tol = 1e-14
    )$root
    return(dprime / exp(log_d))
  }
  goal <- log1m_psi(dprime, ref, dim)
  objective <- function(d) log1m_psi(d, tgt, dim) - goal
  if (objective(8) > 0) {
    stop("Matched target d-prime exceeds the calibrated [0, 8] domain.", call. = FALSE)
  }
  dprime / stats::uniroot(objective, c(0, 8), tol = 1e-14)$root
}

#' @rdname isopower_threshold
#' @export
asymptotic_isopower_limit <- function(reference, target, dim = 1L) {
  ref <- .history_protocol(reference)
  tgt <- .history_protocol(target)
  dim <- .validate_dim(dim, ref)
  .validate_dim(dim, tgt)
  a <- .history_efficacy(ref, dim)
  b <- .history_efficacy(tgt, dim)
  if (a[1L] != b[1L]) return(NULL)
  (b[2L] / a[2L])^(1 / a[1L])
}

.validate_resolved_atoms <- function(prior, bounds, label, base_edges = numeric()) {
  gl <- .historical_gl(32L)$x
  merged <- .prior_merge_edges(c(bounds, base_edges, .prior_support_edges(prior, bounds)))
  if (length(merged) < 2L || any(diff(merged) <= 0)) {
    stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
  }
  grid <- .history_nodes(merged, 32L)
  log_w <- log(grid$w)
  for (atom in .prior_atoms(prior)$components) {
    clipped <- .prior_clip(atom, bounds)
    if (clipped[2L] <= clipped[1L]) next
    a <- clipped[1L]
    b <- clipped[2L]
    if (b - a <= 16 * .Machine$double.eps * max(1, abs(a), abs(b))) {
      stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
    }
    nodes <- 0.5 * (a + b) + 0.5 * (b - a) * gl
    if (!(a < nodes[1L] && nodes[length(nodes)] < b && all(diff(nodes) > 0))) {
      stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
    }
    if (atom$family != "uniform") {
      loc <- .prior_location(atom)
      center <- min(max(loc, a), b)
      dist <- abs(loc - center)
      eff_scale <- if (!is.finite(dist)) {
        0
      } else if (dist <= atom$scale) {
        atom$scale
      } else {
        atom$scale * (atom$scale / dist)
      }
      if (!is.finite(eff_scale) || eff_scale <= 16 * .Machine$double.eps * max(1, abs(center))) {
        stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
      }
    }
    mass_parts <- .prior_interval_mass_parts(atom, a, b)
    log_pdf <- .prior_cond_logpdf(grid$x, atom, c(a, b), mass_parts)
    active <- is.finite(log_pdf)
    if (!any(active)) {
      stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
    }
    mass <- exp(.prior_logsumexp(log_w[active] + log_pdf[active]))
    if (!is.finite(mass) || abs(mass - 1) > 1e-4) {
      stop(sprintf("%s contains an unresolved component at float64 resolution.", label), call. = FALSE)
    }
  }
}

.prior_support_segments <- function(prior, bounds) {
  atoms <- .prior_atoms(prior)$components
  clipped <- Filter(function(b) b[2L] > b[1L], lapply(atoms, .prior_clip, bounds = bounds))
  if (!length(clipped)) return(list())
  pts <- sort(unique(unlist(clipped)))
  segments <- list()
  for (i in seq_len(length(pts) - 1L)) {
    left <- pts[i]
    right <- pts[i + 1L]
    if (right - left <= 16 * .Machine$double.eps * max(1, abs(left), abs(right))) next
    mid <- 0.5 * (left + right)
    if (any(vapply(clipped, function(b) b[1L] <= mid && mid <= b[2L], logical(1L)))) {
      segments[[length(segments) + 1L]] <- c(left, right)
    }
  }
  segments
}

.prior_cond_logpdf <- function(x, prior, bounds, mass_parts) {
  parts <- .prior_density_parts(x, prior, bounds)
  parts$log_density + .prior_quadratic_difference(parts$z, mass_parts[1L]) - mass_parts[2L]
}

.calibration_peak <- function(kernel, lo, hi, seeds) {
  clip <- function(x) {
    val <- kernel(x)
    if (is.finite(val)) val else -1e300
  }
  candidates <- sort(unique(c(lo, hi, 0.5 * (lo + hi), seeds[seeds > lo & seeds < hi])))
  raw_vals <- vapply(candidates, kernel, numeric(1L))
  finite_idx <- which(is.finite(raw_vals))
  if (!length(finite_idx)) return(list(mode = 0.5 * (lo + hi), cuts = c(lo, hi)))
  j <- finite_idx[which.max(raw_vals[finite_idx])]
  in_range <- candidates[c(max(1L, j - 1L), min(j + 1L, length(candidates)))]
  mode <- candidates[j]
  value <- raw_vals[j]
  if (diff(in_range) > 16 * .Machine$double.eps * max(1, abs(in_range))) {
    opt <- stats::optimize(clip, in_range, maximum = TRUE, tol = 1e-13)$maximum
    opt_val <- kernel(opt)
    if (is.finite(opt_val) && opt_val > value) {
      mode <- opt
      value <- opt_val
    }
  }
  cuts <- mode
  for (end in setdiff(c(lo, hi), mode)) {
    for (drop in c(1, 4, 12, 36)) {
      objective <- function(x) {
        val <- kernel(x)
        if (is.finite(val)) val - value + drop else -1e300
      }
      if (objective(end) < 0) {
        cuts <- c(cuts, stats::uniroot(
          objective, sort(c(mode, end)), tol = 1e-15
        )$root)
      }
    }
  }
  list(mode = mode, cuts = cuts)
}

.calibration_cdf <- function(edges, nodes, pdf) {
  gl <- .historical_gl(32L)
  m <- length(edges) - 1L
  a <- edges[seq_len(m)]
  b <- edges[seq_len(m) + 1L]
  values <- matrix(pdf, nrow = 32L)
  mass <- c(0, cumsum(colSums(matrix(nodes$w * pdf, nrow = 32L))))
  inside <- sweep(sweep(gl$q %*% values, 2L, (b - a) / 2, "*"), 2L, mass[seq_len(m)], "+")
  degree <- 0:31
  vander <- .ranking_legendre(gl$x, 31L)
  rule <- (gl$w * vander) %*% ((degree + 0.5) * cbind((-1)^degree, 1))
  sides <- pmax(crossprod(rule, values), 0)
  cdf <- cummax(pmin(1, pmax(0, as.vector(rbind(mass[seq_len(m)], inside, mass[-1L])))))
  cdf[length(cdf)] <- 1
  list(grid = as.vector(rbind(a, matrix(nodes$x, nrow = 32L), b)),
       pdf = as.vector(rbind(sides[1L, ], values, sides[2L, ])), cdf = cdf)
}

.calibration_link <- function(method, dim) {
  pg <- p_guess(method)
  if (dim == 1L && method %in% c("twoafc", "duotrio")) {
    return(function(d) c(psi(d, method, dim), log1m_psi(d, method, dim)))
  }
  spec <- get_surrogate_spec(method, dim)
  function(d) {
    if (d <= 0) return(c(pg, log(1 - pg)))
    if (d <= spec$domain_high) {
      x <- .clenshaw_vec(d, spec$coeffs, spec$domain_low, spec$domain_high)
      if (dim > 1L) {
        logq <- min(log1p(-pg), x)
        return(c(-expm1(logq), logq))
      }
      p <- max(pg, min(1, x))
      return(c(p, log(max(1 - p, 1e-300))))
    }
    boundary <- if (dim > 1L) spec$log_q_max else log(1 - spec$p_max)
    logq <- boundary - spec$tail_rate * (d - spec$domain_high)
    c(-expm1(logq), logq)
  }
}

.calibration_posterior <- function(rows, ref, tgt, dim, dp, lp, bounds) {
  links <- list(.calibration_link(ref, dim), .calibration_link(tgt, dim))
  dp_edges <- .prior_support_edges(dp, c(0, 8))
  inner <- .prior_merge_edges(c(.history_d_edges, dp_edges))
  dp_segments <- .prior_support_segments(dp, c(0, 8))
  dp_mass_parts <- .prior_interval_mass_parts(dp, 0, 8)
  lp_mass_parts <- .prior_interval_mass_parts(lp, bounds[1L], bounds[2L])
  estimate <- function(k, n, link) {
    if (k / n <= link(0)[1L]) return(0)
    if (k / n >= link(8)[1L]) return(8)
    goal <- log1p(-k / n)
    stats::uniroot(function(d) link(d)[2L] - goal, c(0, 8), tol = 1e-14)$root
  }
  distinct <- unique(rows)
  indices <- match(do.call(paste, rows), do.call(paste, distinct))
  counts <- tabulate(indices, nrow(distinct))
  modes <- t(vapply(seq_len(nrow(distinct)), function(i) {
    r <- unlist(distinct[i, ], use.names = FALSE)
    c(estimate(r[1L], r[2L], links[[1L]]), estimate(r[3L], r[4L], links[[2L]]))
  }, numeric(2L)))
  positive <- modes[, 1L] > 0 & modes[, 2L] > 0
  seeds <- log(modes[positive, 1L] / modes[positive, 2L])
  cache <- new.env(parent = emptyenv())

  log_post <- function(u) {
    key <- sprintf("%.17g", u)
    previous <- cache[[key]]
    if (!is.null(previous)) return(previous)
    log_prior <- .prior_cond_logpdf(u, lp, bounds, lp_mass_parts)
    if (!is.finite(log_prior)) return(log_prior)
    sr <- exp(u / 2)
    st <- exp(-u / 2)
    values <- vapply(seq_len(nrow(distinct)), function(i) {
      r <- unlist(distinct[i, ], use.names = FALSE)
      integrand <- function(g) {
        dp_val <- .prior_cond_logpdf(g, dp, c(0, 8), dp_mass_parts)
        if (!is.finite(dp_val)) return(dp_val)
        a <- links[[1L]](g * sr)
        b <- links[[2L]](g * st)
        dp_val + sum(c(.history_count_kernel(r[1L], r[2L], log(a[1L]), a[2L]),
                       .history_count_kernel(r[3L], r[4L], log(b[1L]), b[2L])))
      }
      all_cuts <- numeric()
      for (seg in dp_segments) {
        seg_seeds <- c(modes[i, ] / c(sr, st), dp_edges)
        seg_seeds <- seg_seeds[seg_seeds > seg[1L] & seg_seeds < seg[2L]]
        local <- .calibration_peak(integrand, seg[1L], seg[2L], seg_seeds)
        all_cuts <- c(all_cuts, local$cuts)
      }
      nodes <- .history_nodes(.prior_merge_edges(c(inner, all_cuts)), 32L)
      log_density <- .prior_cond_logpdf(nodes$x, dp, c(0, 8), dp_mass_parts)
      kernel <- .history_log_kernel(nodes$x * sr, r[1L], r[2L], ref, dim) +
        .history_log_kernel(nodes$x * st, r[3L], r[4L], tgt, dim)
      counts[i] * .prior_logsumexp(kernel + log_density + log(nodes$w))
    }, numeric(1L))
    value <- log_prior + sum(values)
    cache[[key]] <- value
    value
  }
  list(log_post = log_post, seeds = seeds)
}

#' Estimate a perceptual noise ratio from paired protocol tests
#'
#' Each pair uses the same physical product difference. Counts are independent
#' conditional on the geometric mean of the pair's two sensitivities and the
#' shared target-to-reference noise ratio. Analyze separate groups if the noise
#' ratio is expected to vary by product. Mixing unspecified and
#' specified-direction protocols emits a warning.
#'
#' @param studies Data frame with ref_correct, ref_total, target_correct and
#'   target_total columns. Each row is a paired test.
#' @param reference,target Distinct forced-choice protocol names.
#' @param dprime_prior Nonnegative prior on geometric-mean d-prime, conditioned
#'   on `[0, 8]`. The default is HalfNormal with scale 1.5.
#' @param log_ratio_prior Prior on log noise ratio. Defaults to Normal(0, 0.5).
#' @param ratio_bounds Finite positive increasing bounds for the noise ratio.
#' @param dim Number of sensory dimensions, as a whole numeric scalar.
#' @param hdi_prob Default credible interval mass strictly between zero and one.
#' @return A sensbayes_protocol_noise fit with summaries of both ratio scales.
#' @examplesIf interactive()
#' fit <- compare_protocols(data.frame(
#'   ref_correct = 79, ref_total = 132, target_correct = 92, target_total = 132
#' ))
#' prob_target_more_powerful(fit)
#' archive <- data.frame(correct = c(17, 19, 18), total = 30)
#' prior_from_history(archive, "triangle", protocol_noise = fit, l1_tol = 0.1)
#' @export
compare_protocols <- function(studies, reference = "triangle", target = "tetrad",
                              dprime_prior = NULL, log_ratio_prior = NULL,
                              ratio_bounds = c(0.25, 4.0), dim = 1L, hdi_prob = 0.95) {
  ref <- .history_protocol(reference)
  tgt <- .history_protocol(target)
  dim <- .validate_dim(dim, ref)
  .validate_dim(dim, tgt)
  if (ref == tgt) stop("reference and target must be distinct protocols.", call. = FALSE)
  names <- c("ref_correct", "ref_total", "target_correct", "target_total")
  if (!is.data.frame(studies) || !nrow(studies) || !all(names %in% colnames(studies))) {
    stop("Provide a data frame with at least one pair and all four count columns.", call. = FALSE)
  }
  rows <- studies[names]
  if (.history_mixes_protocol_families(c(ref, tgt))) {
    warning(.history_cross_family_message, call. = FALSE)
  }
  for (i in seq_len(nrow(rows))) {
    .history_counts(rows$ref_correct[i], rows$ref_total[i])
    .history_counts(rows$target_correct[i], rows$target_total[i])
  }
  if (!is.numeric(hdi_prob) || length(hdi_prob) != 1L ||
      !is.finite(hdi_prob) || hdi_prob <= 0 || hdi_prob >= 1) {
    stop("hdi_prob must lie strictly between zero and one.", call. = FALSE)
  }
  if (!is.numeric(ratio_bounds) || length(ratio_bounds) != 2L ||
      any(!is.finite(ratio_bounds) | ratio_bounds <= 0)) {
    stop("ratio_bounds must contain two positive finite ratios.", call. = FALSE)
  }
  bounds <- log(ratio_bounds)
  if (diff(bounds) <= 0 || any(!is.finite(8 * c(ratio_bounds, 1 / ratio_bounds)))) {
    stop("ratio_bounds must be ordered with representable transfer scales.", call. = FALSE)
  }
  dp <- if (is.null(dprime_prior)) prior_half_normal() else dprime_prior
  lp <- if (is.null(log_ratio_prior)) prior_normal(0, 0.5) else log_ratio_prior
  .check_prior_role(dp, "dprime_prior")
  .check_prior_role(lp, "log_ratio_prior")
  if (!inherits(dp, "sensbayes_prior") || !isTRUE(dp$is_nonnegative) ||
      !is.finite(.prior_log_mass_inside(dp, 0, 8))) {
    stop("dprime_prior must be nonnegative with positive mass on [0, 8].", call. = FALSE)
  }
  if (!inherits(lp, "sensbayes_prior") || !is.finite(.prior_log_mass_inside(lp, bounds[1L], bounds[2L]))) {
    stop("log_ratio_prior must have positive mass within ratio_bounds.", call. = FALSE)
  }
  .validate_resolved_atoms(dp, c(0, 8), "dprime_prior", .history_d_edges)
  .validate_resolved_atoms(lp, bounds, "log_ratio_prior", seq(bounds[1L], bounds[2L], length.out = 17L))
  if (!length(.prior_support_segments(dp, c(0, 8)))) {
    stop("dprime_prior support on [0, 8] is unresolved at float64 resolution.", call. = FALSE)
  }
  lp_segments <- .prior_support_segments(lp, bounds)
  if (!length(lp_segments)) {
    stop("ratio_bounds are unresolved at float64 resolution.", call. = FALSE)
  }
  posterior <- .calibration_posterior(rows, ref, tgt, dim, dp, lp, bounds)
  lp_edges <- .prior_support_edges(lp, bounds)
  base <- c(seq(bounds[1L], bounds[2L], length.out = 17L), lp_edges)
  seeds <- posterior$seeds[posterior$seeds > bounds[1L] & posterior$seeds < bounds[2L]]
  all_cuts <- numeric()
  best_mode <- lp_segments[[1L]][1L]
  best_peak <- -Inf
  for (seg in lp_segments) {
    seg_seeds <- c(seq(seg[1L], seg[2L], length.out = 9L), lp_edges, seeds)
    seg_grid <- .prior_merge_edges(c(seg, seg_seeds[seg_seeds > seg[1L] & seg_seeds < seg[2L]]))
    seg_centers <- utils::head(seg_grid, -1L) + diff(seg_grid) / 2
    local <- .calibration_peak(posterior$log_post, seg[1L], seg[2L], c(seg_grid, seg_centers))
    all_cuts <- c(all_cuts, local$cuts)
    val <- posterior$log_post(local$mode)
    if (is.finite(val) && val > best_peak) {
      best_mode <- local$mode
      best_peak <- val
    }
  }
  edges <- .prior_merge_edges(c(base, all_cuts))
  if (length(edges) < 2L || any(diff(edges) <= 0)) {
    stop("ratio_bounds are unresolved at float64 resolution.", call. = FALSE)
  }
  nodes <- .history_nodes(edges, 32L)
  at_mode <- posterior$log_post(best_mode)
  peak <- list(mode = best_mode)
  centered <- vapply(nodes$x, posterior$log_post, numeric(1L)) - at_mode
  log_z <- .prior_logsumexp(centered + log(nodes$w))
  log_pdf <- centered - log_z
  pdf <- exp(log_pdf)
  mass <- nodes$w * pdf
  mass <- mass / sum(mass)
  cdf <- .calibration_cdf(edges, nodes, pdf)
  median_u <- .inverse_cdf_vec(.5, cdf$grid, cdf$pdf, cdf$cdf, TRUE)$x
  r <- exp(nodes$x)
  effect <- exp(-nodes$x)
  r_mean <- sum(mass * r)
  effect_mean <- sum(mass * effect)
  structure(list(
    reference = ref, target = tgt, dim = dim, studies = rows, ratio_bounds = ratio_bounds,
    hdi_prob = hdi_prob, mean = r_mean, sd = sqrt(sum((sqrt(mass) * (r - r_mean))^2)),
    median = exp(median_u), effect_ratio_mean = effect_mean,
    effect_ratio_sd = sqrt(sum((sqrt(mass) * (effect - effect_mean))^2)),
    effect_ratio_median = exp(-median_u),
    log_marginal_likelihood = sum(c(at_mode, log_z, lchoose(rows$ref_total, rows$ref_correct),
                                     lchoose(rows$target_total, rows$target_correct))),
    u_grid = nodes$x, u_weights = nodes$w, u_log_pdf = log_pdf, r_grid = r, r_pdf = pdf / r,
    dprime_prior = dp, log_ratio_prior = lp, .cdf = cdf, .mode = peak$mode,
    .log_posterior = posterior$log_post
  ), class = "sensbayes_protocol_noise")
}

#' @rdname hdi
#' @export
hdi.sensbayes_protocol_noise <- function(object, prob = NULL, ...) {
  z <- object$.cdf
  r <- exp(z$grid)
  if (is.null(prob)) prob <- object$hdi_prob
  .hdi_from_grid(r, z$pdf / r, z$cdf, prob)
}

#' Summarize probabilities and the reciprocal interval for a noise-ratio fit
#'
#' @param x A fit from [compare_protocols()].
#' @param threshold A positive finite noise ratio.
#' @param dprime Reference d-prime in (0, 8].
#' @param prob Interval mass, or NULL to use the fit's default.
#' @return A posterior probability, NULL for an unavailable isopower threshold,
#'   or the endpoints of a credible interval on the reciprocal ratio scale.
#' @export
prob_noise_below <- function(x, threshold) {
  if (!is.numeric(threshold) || length(threshold) != 1L ||
      !is.finite(threshold) || threshold <= 0) {
    stop("threshold must be positive and finite.", call. = FALSE)
  }
  z <- x$.cdf
  .interp_cdf_hermite(log(threshold), z$grid, z$pdf, z$cdf)
}

#' @rdname prob_noise_below
#' @export
prob_noise_above <- function(x, threshold) {
  prob_noise_below(x, threshold)
  z <- x$.cdf
  .interp_cdf_hermite(-log(threshold), -rev(z$grid), rev(z$pdf), 1 - rev(z$cdf))
}

#' @rdname prob_noise_below
#' @export
prob_target_more_powerful <- function(x, dprime = 1.0) {
  threshold <- .isopower_threshold(x$reference, x$target, dprime, x$dim)
  if (!is.null(threshold)) prob_noise_below(x, threshold)
}

#' @rdname prob_noise_below
#' @export
effect_ratio_hdi <- function(x, prob = NULL) {
  z <- x$.cdf
  effect <- exp(-rev(z$grid))
  if (is.null(prob)) prob <- x$hdi_prob
  .hdi_from_grid(effect, rev(z$pdf) / effect, 1 - rev(z$cdf), prob)
}

#' @export
print.sensbayes_protocol_noise <- function(x, ...) {
  cat(interpret(x), "\n", sep = "")
  invisible(x)
}

#' @export
summary.sensbayes_protocol_noise <- function(object, ...) {
  c(object[c("reference", "target", "dim", "mean", "sd", "median",
             "effect_ratio_mean", "effect_ratio_sd", "effect_ratio_median",
             "log_marginal_likelihood")],
    list(hdi = hdi(object), effect_ratio_hdi = effect_ratio_hdi(object)))
}


.history_noise_settings <- function(methods, target, noise, dim) {
  if (!is.null(target)) {
    target <- .history_protocol(target)
    .validate_dim(dim, target)
  }
  if (is.null(noise) || identical(noise, "equal")) {
    keys <- sort(unique(c(methods, target)))
    equal <- stats::setNames(rep(1, length(keys)), keys)
    return(list(target = target, relative = equal, scales = equal))
  }
  if (inherits(noise, "sensbayes_protocol_noise")) {
    if (noise$dim != dim) stop("protocol_noise dim must match the historical dim.", call. = FALSE)
    if (is.null(target)) target <- noise$target
    weights <- stats::setNames(c(1, noise$median), c(noise$reference, noise$target))
  } else {
    keys <- names(noise)
    if (!length(keys) || any(!nzchar(keys)) || (!is.numeric(noise) && !is.list(noise))) {
      stop('protocol_noise must be "equal", named weights or a compare_protocols() fit.', call. = FALSE)
    }
    keys <- vapply(keys, .history_protocol, character(1L), USE.NAMES = FALSE)
    for (key in keys) .validate_dim(dim, key)
    if (anyDuplicated(keys)) stop("Duplicate normalized protocol_noise keys.", call. = FALSE)
    weights <- stats::setNames(vapply(noise, function(value) {
      if (!is.numeric(value) || length(value) != 1L || !is.finite(value) || value <= 0) {
        stop("protocol_noise values must be positive finite numbers.", call. = FALSE)
      }
      as.numeric(value)
    }, numeric(1L)), keys)
    if (is.null(target)) {
      if (length(methods) != 1L || !setequal(methods, names(weights))) {
        stop("Specify target_method for named protocol_noise weights.", call. = FALSE)
      }
      target <- methods[[1L]]
    }
  }
  keys <- sort(unique(c(methods, target)))
  if (!all(keys %in% names(weights))) {
    stop("protocol_noise must cover every source and target protocol.", call. = FALSE)
  }
  scale <- weights[[target]] / weights
  relative <- weights / weights[[target]]
  if (any(!is.finite(c(8 * scale, relative)) | c(8 * scale, relative) <= 0)) {
    stop("protocol_noise implies unrepresentable transfer scales.", call. = FALSE)
  }
  if (any(!vapply(keys, function(k) is.finite(log1m_psi(8 * scale[[k]], k, dim)), logical(1L)))) {
    stop("protocol_noise produces an unresolved likelihood on [0, 8].", call. = FALSE)
  }
  list(target = target, relative = relative[keys], scales = scale)
}

.calibration_rule <- function(fit, order = 15L, tail_order = 8L) {
  bounds <- log(fit$ratio_bounds)
  z <- fit$.cdf
  bracket <- .inverse_cdf_vec(c(.0001, .9999), z$grid, z$pdf, z$cdf, TRUE)$x
  if (diff(bracket) < 1e-9) return(list(x = fit$.mode, w = 1))
  edges <- .prior_merge_edges(c(bounds, bracket, .prior_support_edges(fit$log_ratio_prior, bounds)))
  l <- utils::head(edges, -1L)
  r <- edges[-1L]
  panels <- lapply(which(r > l), function(i) {
    n <- if (l[i] >= bracket[1L] && r[i] <= bracket[2L]) order else tail_order
    .history_nodes(c(l[i], r[i]), n)
  })
  x <- unlist(lapply(panels, "[[", "x"))
  w <- unlist(lapply(panels, "[[", "w"))
  log_density <- vapply(x, fit$.log_posterior, numeric(1L))
  weight <- log_density - max(log_density) + log(w)
  weight <- exp(weight - .prior_logsumexp(weight))
  live <- weight >= 1e-10
  list(x = x[live], w = weight[live] / sum(weight[live]))
}

.history_merge_hyper_summary <- function(fits, weight, name) {
  axes <- lapply(fits, "[[", paste0(name, "_axis"))
  masses <- lapply(fits, function(fit) {
    mass <- matrix(fit$posterior, nrow = length(fit$sigma_axis$x))
    if (name == "mu") colSums(mass) else rowSums(mass)
  })
  mean <- sum(weight * unlist(Map(function(a, m) sum(a$x * m), axes, masses)))
  variance <- sum(weight * unlist(Map(function(a, m) sum((a$x - mean)^2 * m), axes, masses)))
  panels <- Map(function(a, m) {
    pdf <- m / a$w
    list(x = c(a$edges[1L], a$x, utils::tail(a$edges, 1L)),
         pdf = c(pdf[1L], pdf, utils::tail(pdf, 1L)),
         cdf = .spectral_cdf_from_panels(pdf, a$edges, .historical_gl(a$order)))
  }, axes, masses)
  edges <- .prior_merge_edges(unlist(lapply(axes, "[[", "edges")))
  probability <- function(x) {
    sum(weight * vapply(panels, function(panel) {
      .interp_cdf_hermite(x, panel$x, panel$pdf, panel$cdf)
    }, numeric(1L)))
  }
  cumulative <- vapply(edges, probability, numeric(1L))
  quantile <- function(prob) {
    i <- which(cumulative >= prob)[1L]
    stats::uniroot(function(x) probability(x) - prob, edges[c(i - 1L, i)], tol = 1e-13)$root
  }
  list(mean = mean, sd = sqrt(variance), ci_95 = c(quantile(.025), quantile(.975)))
}

.history_uncertain_transfer <- function(rows, mu, sigma, dim, calibration, target,
                                        max_components, tol) {
  rule <- .calibration_rule(calibration)
  keys <- c(calibration$reference, calibration$target)
  fits <- lapply(rule$x, function(u) {
    values <- if (target == calibration$target) c(exp(u), 1) else c(1, exp(-u))
    .history_hyperposterior(rows, mu, sigma, dim = dim, scales = stats::setNames(values, keys))
  })
  all_edges <- .prior_merge_edges(unlist(lapply(fits, "[[", "edges")))
  thinned <- all_edges[1L]
  if (length(all_edges) > 2L) {
    for (edge in all_edges[2L:(length(all_edges) - 1L)]) {
      if (edge - thinned[length(thinned)] >= 0.02) thinned <- c(thinned, edge)
    }
  }
  thinned <- c(thinned, all_edges[length(all_edges)])
  edges <- .prior_merge_edges(c(.history_d_edges, thinned))
  d <- .history_nodes(edges, 32L)
  pdf_on <- function(x, fit) {
    .history_predictive_density(x, fit$mu, fit$sigma, fit$posterior, fit$correction)
  }
  pdfs <- vapply(fits, function(fit) pdf_on(d$x, fit), numeric(length(d$x)))
  correction <- rule$w / as.vector(crossprod(d$w, pdfs))
  d$density <- as.vector(pdfs %*% correction)
  density_at <- function(x) {
    components <- vapply(fits, function(fit) pdf_on(x, fit), numeric(length(x)))
    as.vector(components %*% correction)
  }
  d$edges <- edges
  d$d_order <- 32L
  d$error <- max(vapply(fits, "[[", numeric(1L), "error"))
  list(fit = d, mixture = .history_predictive_mixture(d, max_components, tol, density_at),
       hyper_summary = list(mu = .history_merge_hyper_summary(fits, rule$w, "mu"),
                            sigma = .history_merge_hyper_summary(fits, rule$w, "sigma")))
}
