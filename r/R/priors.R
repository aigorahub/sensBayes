#' Prior Distribution Constructors for sensBayes
#'
#' Construct prior specifications shared across Tier 1 exact quadrature and
#' Tier 2 hierarchical Stan models.
#'
#' @param scale Positive scale parameter (`sigma > 0`).
#' @param loc Location parameter (`mu`).
#' @param lower Lower support bound.
#' @param upper Upper support bound.
#' @return An object of class `"sensbayes_prior"`.
#' @examples
#' prior_half_normal(1.5)
#' prior_normal(0, 2.0)
#' prior_truncated_normal(1.0, 0.5, lower = 0, upper = 8)
#' prior_uniform(0, 8)
#' @name priors
NULL

#' @rdname priors
#' @export
prior_half_normal <- function(scale = 1.5) {
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be a positive finite number.", call. = FALSE)
  }
  structure(
    list(
      family = "half_normal",
      loc = 0,
      scale = as.numeric(scale),
      lower = 0,
      upper = Inf,
      is_nonnegative = TRUE
    ),
    class = "sensbayes_prior"
  )
}

#' @rdname priors
#' @export
prior_normal <- function(loc = 0, scale = 2.0) {
  if (!is.numeric(loc) || length(loc) != 1L || !is.finite(loc)) {
    stop("`loc` must be a finite number.", call. = FALSE)
  }
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be a positive finite number.", call. = FALSE)
  }
  structure(
    list(
      family = "normal",
      loc = as.numeric(loc),
      scale = as.numeric(scale),
      lower = -Inf,
      upper = Inf,
      is_nonnegative = FALSE
    ),
    class = "sensbayes_prior"
  )
}

#' @rdname priors
#' @export
prior_truncated_normal <- function(loc = 0, scale = 1.5, lower = 0, upper = Inf) {
  if (!is.numeric(loc) || length(loc) != 1L || !is.finite(loc)) {
    stop("`loc` must be a finite number.", call. = FALSE)
  }
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be a positive finite number.", call. = FALSE)
  }
  if (!is.numeric(lower) || !is.numeric(upper) ||
      length(lower) != 1L || length(upper) != 1L ||
      is.na(lower) || is.na(upper) || lower >= upper) {
    stop("Require scalar bounds with `lower < upper`.", call. = FALSE)
  }
  structure(
    list(
      family = "truncated_normal",
      loc = as.numeric(loc),
      scale = as.numeric(scale),
      lower = as.numeric(lower),
      upper = as.numeric(upper),
      is_nonnegative = isTRUE(lower >= 0)
    ),
    class = "sensbayes_prior"
  )
}

#' @rdname priors
#' @export
prior_uniform <- function(lower = 0, upper = 8) {
  if (!is.numeric(lower) || !is.numeric(upper) ||
      length(lower) != 1L || length(upper) != 1L ||
      !is.finite(lower) || !is.finite(upper) || lower >= upper) {
    stop("`prior_uniform()` requires finite `lower < upper`.", call. = FALSE)
  }
  structure(
    list(
      family = "uniform",
      loc = 0.5 * (as.numeric(lower) + as.numeric(upper)),
      scale = as.numeric(upper) - as.numeric(lower),
      lower = as.numeric(lower),
      upper = as.numeric(upper),
      is_nonnegative = isTRUE(lower >= 0)
    ),
    class = "sensbayes_prior"
  )
}

#' @noRd
.default_dprime_prior <- function() {
  prior_half_normal(1.5)
}

#' @noRd
.default_mu_prior <- function() {
  prior_normal(0, 1.5)
}

#' @noRd
.default_sigma_prior <- function() {
  prior_half_normal(0.5)
}

#' @noRd
.default_tau_prior <- function(protocol) {
  if (identical(protocol, "anota")) {
    return(prior_normal(0, 2.0))
  }
  prior_half_normal(2.0)
}

#' @noRd
.log_prior_vec <- function(x, prior) {
  if (!inherits(prior, "sensbayes_prior")) {
    stop("Prior must be a `sensbayes_prior` created with prior_*().", call. = FALSE)
  }
  fam <- prior$family
  if (fam == "half_normal") {
    out <- -0.5 * (x / prior$scale)^2
    out[x < 0] <- -Inf
    return(out)
  }
  if (fam == "normal") {
    return(-0.5 * ((x - prior$loc) / prior$scale)^2)
  }
  if (fam == "truncated_normal") {
    reference <- min(max(prior$loc, prior$lower), prior$upper)
    shift <- (x - reference) / prior$scale
    out <- shift * ((prior$loc - reference) / prior$scale - 0.5 * shift)
    out[x < prior$lower | x > prior$upper] <- -Inf
    return(out)
  }
  if (fam == "uniform") {
    out <- rep(0, length(x))
    out[x < prior$lower | x > prior$upper] <- -Inf
    return(out)
  }
  if (fam == "mixture") {
    # Public density evaluation includes both closed component endpoints.
    parts <- .prior_density_parts(x, prior, c(-Inf, Inf))
    return(parts$log_density + .prior_quadratic_difference(parts$z, 0))
  }
  stop(sprintf("Unsupported prior family: %s", fam), call. = FALSE)
}

# Log Mills ratio. The asymptotic expansion avoids subtracting terms of
# order z^2 when evaluating tails far outside the normal location.
.log_mills <- function(z) {
  if (z < 16) {
    return(stats::pnorm(z, lower.tail = FALSE, log.p = TRUE) -
             stats::dnorm(z, log = TRUE))
  }
  u <- (1 / z)^2
  -log(z) + log1p(u * (-1 + u * (3 + u * (-15 + u * (105 - 945 * u)))))
}

.log_normal_tail_integral <- function(z, width, scale) {
  if (width == 0) return(-Inf)
  if (!is.finite(z)) stop("Normal prior interval cannot be resolved.", call. = FALSE)
  span <- width / scale
  loss <- span * (z + 0.5 * span)
  if (loss < 1e-6) {
    # Integrate the expansion of exp(-z*t - t^2/2) over the original width.
    linear <- z * span
    quadratic <- 0.5 * span^2
    mean <- linear / 2 + quadratic / 3
    mean_squared <- linear^2 / 3 + linear * quadratic / 2 + quadratic^2 / 5
    return(log(width) + log1p(0.5 * mean_squared - mean))
  }
  log_mills <- .log_mills(z)
  log_total <- log(scale) + log_mills
  if (loss > 40) return(log_total)
  log_total + log(-expm1(.log_mills(z + span) - log_mills - loss))
}

.normal_interval_log_kernel <- function(lo, hi, loc, scale) {
  if (loc <= lo) return(.log_normal_tail_integral((lo - loc) / scale, hi - lo, scale))
  if (loc >= hi) return(.log_normal_tail_integral((loc - hi) / scale, hi - lo, scale))
  left <- .log_normal_tail_integral(0, loc - lo, scale)
  right <- .log_normal_tail_integral(0, hi - loc, scale)
  max(left, right) + log1p(exp(-abs(left - right)))
}

.prior_mass_outside <- function(bounds, prior) {
  lo <- bounds[1L]
  hi <- bounds[2L]
  lower <- prior$lower
  upper <- prior$upper
  if (lo == lower && hi == upper) return(0)
  if (prior$family == "mixture") {
    outside <- vapply(prior$components, function(component) {
      clipped <- .prior_clip(component, bounds)
      if (clipped[1L] >= clipped[2L]) 1 else .prior_mass_outside(clipped, component)
    }, numeric(1))
    return(sum(prior$weights * outside))
  }
  if (prior$family == "uniform") {
    return(((lo - lower) + (upper - hi)) / (upper - lower))
  }
  loc <- .prior_location(prior)
  scale <- prior$scale
  reference <- min(max(loc, lower), upper)
  total <- .normal_interval_log_kernel(lower, upper, loc, scale)
  inside <- .normal_interval_log_kernel(lo, hi, loc, scale)
  shift <- (min(max(loc, lo), hi) - reference) / scale
  inside <- inside + shift * ((loc - reference) / scale - 0.5 * shift)
  -expm1(min(0, inside - total))
}

#' Finite mixture of sensory priors
#'
#' @param components List of `sensbayes_prior` objects.
#' @param weights Positive finite weights, normalized internally.
#' @return A `sensbayes_prior` containing at most 16 flattened atomic components.
#' @examples
#' mix <- prior_mixture(
#'   list(prior_truncated_normal(1.0, 0.4, lower = 0), prior_half_normal(1.5)),
#'   weights = c(0.8, 0.2)
#' )
#' discrim_bayes(18, 30, method = "triangle", dprime_prior = mix)
#' @export
prior_mixture <- function(components, weights) {
  if (!is.list(components) || !length(components) ||
      !all(vapply(components, inherits, logical(1), "sensbayes_prior"))) {
    stop("Provide a nonempty list of sensbayes_prior components.", call. = FALSE)
  }
  if (!is.numeric(weights) || length(weights) != length(components) ||
      any(!is.finite(weights) | weights <= 0)) {
    stop("Provide a positive finite weight for each component.", call. = FALSE)
  }
  parts <- lapply(components, .prior_atoms)
  atoms <- do.call(c, lapply(parts, "[[", "components"))
  history_dims <- unique(Filter(Negate(is.null), lapply(c(components, atoms), .history_prior_dim)))
  if (length(history_dims) > 1L) {
    stop("Cannot mix historical priors with conflicting history_dim values.", call. = FALSE)
  }
  if (length(atoms) > 16L) stop("A mixture can have at most 16 atomic components.", call. = FALSE)
  log_weights <- unlist(Map(function(part, w) part$log_weights + log(w), parts, weights))
  log_weights <- log_weights - .prior_logsumexp(log_weights)
  mixture <- structure(list(family = "mixture", components = atoms, weights = exp(log_weights),
                 log_weights = log_weights,
                 lower = min(vapply(atoms, "[[", numeric(1), "lower")),
                 upper = max(vapply(atoms, "[[", numeric(1), "upper")),
                 is_nonnegative = all(vapply(atoms, "[[", logical(1), "is_nonnegative"))),
            class = "sensbayes_prior")
  if (!length(history_dims)) return(mixture)
  historical <- Filter(function(prior) !is.null(.history_prior_dim(prior)), components)
  fields <- function(name) lapply(historical, .history_field, name = name)
  targets <- unique(unlist(fields("history_target_method")))
  if (length(targets) > 1L) {
    stop("Cannot mix historical priors with conflicting target_method values.", call. = FALSE)
  }
  target <- if (length(targets)) targets[[1L]]
  protocols <- sort(unique(as.character(unlist(fields("history_protocols")))))
  calibrated <- all(vapply(historical, function(prior) {
    isTRUE(.history_field(prior, "history_noise_calibrated")) ||
      (!is.null(target) && setequal(.history_field(prior, "history_protocols"), target))
  }, logical(1L)))
  .mark_history_prior(mixture, history_dims[[1L]], protocols, target, calibrated)
}

.prior_atoms <- function(prior) {
  if (!is.null(prior) && prior$family == "mixture") {
    list(components = prior$components, log_weights = prior$log_weights)
  } else list(components = list(prior), log_weights = 0)
}

.prior_logsumexp <- function(x) {
  peak <- max(x)
  if (is.finite(peak)) peak + log(sum(exp(x - peak))) else peak
}

.prior_quadratic_difference <- function(z, reference) {
  if (z == reference) 0 else -0.5 * (z - reference) * (z + reference)
}

.prior_location <- function(prior) {
  if (prior$family == "half_normal") 0 else prior$loc
}

.prior_clip <- function(prior, bounds) {
  c(max(bounds[1L], prior$lower), min(bounds[2L], prior$upper))
}

.prior_density_anchor <- function(prior, bounds) {
  if (prior$family == "uniform") return(c(0, -log(prior$upper - prior$lower)))
  loc <- .prior_location(prior)
  scale <- prior$scale
  full <- min(max(loc, prior$lower), prior$upper)
  reference <- min(max(loc, bounds[1L]), bounds[2L])
  norm <- .normal_interval_log_kernel(prior$lower, prior$upper, loc, scale)
  if (full == loc && abs(loc) > 1e4 * max(1, abs(bounds))) {
    z <- loc / scale
    x <- reference / scale
    return(c(abs(z), (z - 0.5 * x) * x - norm))
  }
  if (reference == full) return(c(0, -norm))
  if (bounds[1L] > 1e4 * max(1, diff(bounds))) {
    z <- abs(reference - loc) / scale
    return(c(z, 0.5 * ((full - loc) / scale)^2 - norm))
  }
  shift <- (reference - full) / scale
  c(0, shift * ((loc - full) / scale - 0.5 * shift) - norm)
}

.prior_density_parts <- function(x, prior, bounds) {
  atoms <- .prior_atoms(prior)
  values <- list()
  offsets <- numeric()
  for (i in seq_along(atoms$components)) {
    component <- atoms$components[[i]]
    clipped <- .prior_clip(component, bounds)
    if (clipped[1L] >= clipped[2L]) next
    anchor <- .prior_density_anchor(component, clipped)
    mask <- is.finite(x) & x >= clipped[1L] & x <= clipped[2L]
    log_density <- rep(-Inf, length(x))
    kernel <- if (component$family == "uniform") rep(0, sum(mask)) else {
      loc <- .prior_location(component)
      center <- min(max(loc, clipped[1L]), clipped[2L])
      shift <- (x[mask] - center) / component$scale
      shift * ((loc - center) / component$scale - 0.5 * shift)
    }
    log_density[mask] <- atoms$log_weights[i] + anchor[2L] + kernel
    offsets <- c(offsets, anchor[1L])
    values[[length(values) + 1L]] <- log_density
  }
  if (!length(values)) return(list(z = 0, log_density = rep(-Inf, length(x))))
  reference <- min(offsets)
  if (length(values) == 1L) return(list(z = reference, log_density = values[[1L]]))
  shifted <- Map(function(value, z) value + .prior_quadratic_difference(z, reference),
                 values, offsets)
  peak <- Reduce(pmax, shifted)
  log_density <- peak
  active <- is.finite(peak)
  log_density[active] <- peak[active] + log(Reduce(
    "+", lapply(shifted, function(value) exp(value[active] - peak[active]))
  ))
  list(z = reference, log_density = log_density)
}

.prior_interval_mass_parts <- function(prior, lo, hi) {
  atoms <- .prior_atoms(prior)
  offsets <- values <- numeric()
  for (i in seq_along(atoms$components)) {
    component <- atoms$components[[i]]
    bounds <- .prior_clip(component, c(lo, hi))
    if (bounds[1L] >= bounds[2L]) next
    anchor <- .prior_density_anchor(component, bounds)
    mass <- if (component$family == "uniform") log(diff(bounds)) else {
      .normal_interval_log_kernel(bounds[1L], bounds[2L], .prior_location(component), component$scale)
    }
    offsets <- c(offsets, anchor[1L])
    values <- c(values, atoms$log_weights[i] + anchor[2L] + mass)
  }
  if (!length(values)) return(c(0, -Inf))
  reference <- min(offsets)
  relative <- values + vapply(offsets, .prior_quadratic_difference, numeric(1), reference)
  c(reference, .prior_logsumexp(relative))
}

.prior_log_mass_inside <- function(prior, lo, hi) {
  parts <- .prior_interval_mass_parts(prior, lo, hi)
  min(0, parts[2L] + .prior_quadratic_difference(parts[1L], 0))
}

.prior_support_edges <- function(prior, bounds) {
  edges <- bounds
  for (atom in .prior_atoms(prior)$components) {
    clipped <- .prior_clip(atom, bounds)
    if (clipped[1L] >= clipped[2L]) next
    edges <- c(edges, clipped)
    if (atom$family != "uniform") {
      loc <- .prior_location(atom)
      center <- min(max(loc, clipped[1L]), clipped[2L])
      dist <- abs(loc - center)
      scale <- if (dist <= atom$scale) atom$scale else atom$scale * (atom$scale / dist)
      edges <- c(edges, pmin(clipped[2L], pmax(clipped[1L],
        center + c(-40, -9, -2.5, 0, 2.5, 9, 40) * scale)))
    }
  }
  edges
}

.prior_merge_edges <- function(edges) {
  edges <- sort(edges)
  keep <- logical(length(edges))
  keep[1L] <- TRUE
  last <- edges[1L]
  for (i in seq_along(edges)[-1L]) {
    if (edges[i] - last > 16 * .Machine$double.eps * max(1, abs(edges[i]))) {
      keep[i] <- TRUE
      last <- edges[i]
    }
  }
  result <- edges[keep]
  result[length(result)] <- edges[length(edges)]
  result
}
