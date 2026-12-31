.assurance_transition_edges <- function(k, n, method, bounds, dim) {
  lo <- bounds[1]
  hi <- bounds[2]
  psi_lo <- psi(lo, method, dim)
  psi_hi <- psi(hi, method, dim)
  unlist(lapply(k, function(kc) {
    pt <- min(max((kc - 0.5) / n, 1e-6), 1 - 1e-6)
    if (pt <= psi_lo) {
      dt <- lo
    } else if (pt >= psi_hi) {
      dt <- hi
    } else {
      a <- lo
      b <- hi
      for (i in seq_len(36L)) {
        mid <- (a + b) / 2
        if (psi(mid, method, dim) < pt) a <- mid else b <- mid
      }
      dt <- (a + b) / 2
    }
    h <- min(1e-3, (hi - lo) / 4)
    dl <- max(lo, dt - h)
    dr <- min(hi, dt + h)
    slope <- diff(psi(c(dl, dr), method, dim)) / max(dr - dl, 1e-9)
    sd <- max(sqrt(pt * (1 - pt) / n) / max(slope, 1e-3), 1e-4 * (hi - lo))
    edges <- dt + c(-8, -2.5, 0, 2.5, 8) * sd
    edges[edges > lo & edges < hi]
  }), use.names = FALSE)
}

.assurance_design_bounds <- function(design_prior) {
  if (is.numeric(design_prior)) {
    if (length(design_prior) != 1L || !is.finite(design_prior) || design_prior < 0) {
      stop("Point design d\u2032 must be nonnegative and finite.")
    }
    return(NULL)
  }
  if (!inherits(design_prior, "sensbayes_prior")) {
    stop("Design prior must be a prior or a finite nonnegative d\u2032.")
  }
  bounds <- c(max(0, design_prior$lower), min(8, design_prior$upper))
  if (bounds[1] >= bounds[2]) stop("Design prior has empty support on [0, 8].")
  for (atom in .prior_atoms(design_prior)$components) {
    clipped <- .prior_clip(atom, bounds)
    if (clipped[1L] < clipped[2L]) {
      .validate_resolved_atoms(atom, clipped, "Design prior")
    }
  }
  bounds
}

.assurance_weighted_design <- function(design_prior, bounds, extra_edges = numeric()) {
  atoms <- .prior_atoms(design_prior)
  grids <- lapply(seq_along(atoms$components), function(i) {
    atom <- atoms$components[[i]]
    clipped <- .prior_clip(atom, bounds)
    if (clipped[1L] >= clipped[2L]) return(NULL)
    edges <- c(.prior_support_edges(atom, clipped),
               extra_edges[extra_edges > clipped[1L] & extra_edges < clipped[2L]])
    gl <- .history_nodes(.prior_merge_edges(edges), 32L)
    log_p <- .prior_density_parts(gl$x, atom, clipped)$log_density
    if (!length(log_p) || !is.finite(max(log_p))) {
      stop("Design prior quadrature has no finite mass.", call. = FALSE)
    }
    weight <- gl$w * exp(log_p - max(log_p))
    total <- sum(weight)
    if (!is.finite(total) || total <= 0) {
      stop("Design prior quadrature has no finite mass.", call. = FALSE)
    }
    result <- list(x = gl$x, w = weight / total)
    if (design_prior$family == "mixture") {
      parts <- .prior_interval_mass_parts(atom, clipped[1L], clipped[2L])
      result$offset <- parts[1L]
      result$log_mass <- atoms$log_weights[i] + parts[2L]
    }
    result
  })
  grids <- Filter(Negate(is.null), grids)
  if (!length(grids)) stop("Design prior quadrature has no finite mass.", call. = FALSE)
  if (length(grids) == 1L) return(grids[[1L]][c("x", "w")])

  offsets <- vapply(grids, "[[", numeric(1L), "offset")
  relative <- vapply(grids, "[[", numeric(1L), "log_mass") +
    vapply(offsets, .prior_quadratic_difference, numeric(1L), min(offsets))
  norm <- .prior_logsumexp(relative)
  if (!is.finite(norm)) stop("Design prior quadrature has no finite mass.", call. = FALSE)
  weights <- Map(function(grid, weight) grid$w * weight, grids, exp(relative - norm))
  list(x = unlist(lapply(grids, "[[", "x"), use.names = FALSE),
       w = unlist(weights, use.names = FALSE))
}

.assurance_design_nodes <- function(design_prior, method, n, transitions, bounds, dim) {
  probability <- if (dim == 1L) {
    function(x) psi(x, method)
  } else {
    # Work in failure counts when the success probability rounds to one.
    function(x) exp(log1m_psi(x, method, dim))
  }
  if (is.null(bounds)) return(list(p = probability(design_prior), w = 1))
  transitions <- .assurance_transition_edges(transitions, n, method, bounds, dim)
  nodes <- .assurance_weighted_design(design_prior, bounds, transitions)
  list(p = probability(nodes$x), w = nodes$w)
}

.assurance_cutoff <- function(n, qualifies, increasing, hint = NULL) {
  # Search for the first true count, reversing the index for similarity.
  predicate <- if (increasing) qualifies else function(k) qualifies(n - k)
  transform <- if (increasing) identity else function(k) n - k
  if (!is.null(hint)) {
    probe <- max(0L, min(n, transform(hint)))
    if (predicate(probe)) {
      if (probe == 0L || !predicate(probe - 1L)) return(transform(probe))
    } else if (probe < n && predicate(probe + 1L)) {
      return(transform(probe + 1L))
    }
  }
  lo <- 0L
  hi <- n + 1
  while (lo < hi) {
    mid <- as.integer(lo + floor((hi - lo) / 2))
    if (predicate(mid)) hi <- mid else lo <- mid + 1
  }
  if (lo <= n) transform(lo) else NULL
}

.assurance_at_n <- function(n, method, criterion, design_prior, analysis_prior,
                            delta, prob_threshold, max_hdi_width, hdi_prob,
                            bounds, hint = NULL, dim = 1L) {
  fit <- function(k) .discrim_bayes(
    k, n, method = method, dprime_prior = analysis_prior, hdi_prob = hdi_prob, dim = dim)
  empty <- list(assurance = 0, critical_k_range = NULL, disconnected = FALSE, hint = NULL)
  disconnected <- FALSE
  cutoff <- NULL
  if (criterion == "hdi_width") {
    mask <- vapply(0:n, function(k) {
      diff(hdi(fit(k), prob = hdi_prob)) <= max_hdi_width
    }, logical(1))
    accepted <- which(mask) - 1L
    if (!length(accepted)) return(empty)
    disconnected <- any(diff(accepted) > 1L)
    critical <- if (!disconnected) range(accepted)
    transitions <- which(diff(as.integer(mask)) != 0L)
    outcomes <- if (dim == 1L) accepted else n - accepted
    condition <- function(p) vapply(p, function(q) {
      sum(stats::dbinom(outcomes, size = n, prob = q))
    }, numeric(1))
  } else {
    increasing <- criterion == "difference"
    probability <- function(k) {
      if (analysis_prior$family == "mixture") {
        below <- .grid_probability_below(fit(k), delta)
      } else {
        limits <- .intersect_bounds(c(0, 8), analysis_prior, "analysis_prior", min_lower = 0)
        if (delta <= limits[1L]) return(as.numeric(increasing))
        if (delta >= limits[2L]) return(as.numeric(!increasing))
        grid <- .solve_1d_grid(k, n, method, analysis_prior, limits[1L], limits[2L], dim)
        below <- .interp_cdf_hermite(delta, grid$grid, grid$pdf, grid$cdf)
      }
      if (increasing) 1 - below else below
    }
    cutoff <- .assurance_cutoff(n, function(k) probability(k) >= prob_threshold, increasing, hint)
    if (is.null(cutoff)) return(empty)
    if (increasing) {
      critical <- c(cutoff, n)
      transitions <- if (cutoff > 0) cutoff else integer()
      condition <- if (dim == 1L) {
        function(p) stats::pbinom(cutoff - 1L, n, p, lower.tail = FALSE)
      } else {
        function(p) stats::pbinom(n - cutoff, n, p)
      }
    } else {
      critical <- c(0L, cutoff)
      transitions <- if (cutoff < n) cutoff + 1L else integer()
      condition <- if (dim == 1L) {
        function(p) stats::pbinom(cutoff, n, p)
      } else {
        function(p) stats::pbinom(n - cutoff - 1L, n, p, lower.tail = FALSE)
      }
    }
  }
  nodes <- .assurance_design_nodes(design_prior, method, n, transitions, bounds, dim)
  list(assurance = min(1, max(0, sum(nodes$w * condition(nodes$p)))),
       critical_k_range = critical, disconnected = disconnected, hint = cutoff)
}

#' Plan sensory trial counts with Bayesian assurance
#'
#' Evaluate the chance that a future forced-choice test will meet a posterior
#' decision rule, or search a range of trial counts for a target chance.
#'
#' @param method Forced-choice protocol name.
#' @param design_prior A nonnegative point d-prime or a prior on d-prime,
#'   conditioned on `[0, 8]`.
#' @param analysis_prior Prior for the future test. Defaults to half-normal(1.5).
#' @param sample_size,target_assurance Supply exactly one of a positive trial
#'   count or a target probability strictly between zero and one.
#' @param criterion One of `"difference"`, `"similarity"`, or `"hdi_width"`.
#' @param delta Positive d-prime threshold for difference and similarity.
#' @param prob_threshold Required posterior probability for difference or similarity.
#' @param max_hdi_width Maximum credible interval width for `"hdi_width"`.
#' @param hdi_prob Credible interval mass strictly between zero and one.
#' @param n_min,n_max Inclusive positive integer search bounds.
#' @param dim Number of sensory dimensions, as a whole numeric scalar. For
#'   multidimensional Tetrad the model minimizes summed within-pair squared
#'   distances. Summed unsquared distances and closest-pair-first can select
#'   other pairings.
#' @param require_stable Logical. If true, choose the first trial count that
#'   meets the target at every subsequent count through `n_max`. Set `n_max`
#'   comfortably above the expected sample size to check for dips after the first
#'   crossing. By default the search stops when the target is first met.
#' @return A list with the chosen `sample_size`, its `assurance`, the
#'   `critical_k_range`, and the design settings. For a search with no qualifying
#'   size, `reached_target` is false and the best tried size is returned. For a
#'   fixed size, `reached_target` is NULL. If the selected size has disconnected
#'   HDI-width acceptance counts, it triggers a warning and leaves
#'   `critical_k_range` NULL.
#' @examples
#' assurance(method = "tetrad", sample_size = 30)
#' @export
assurance <- function(method = "triangle", design_prior = 1.5, analysis_prior = NULL,
                      sample_size = NULL, target_assurance = NULL,
                      criterion = "difference", delta = 0.5, prob_threshold = 0.95,
                      max_hdi_width = 0.5, hdi_prob = 0.95,
                      n_min = 10L, n_max = 500L, dim = 1L, require_stable = FALSE) {
  method <- normalize_protocol(method)
  if (!method %in% .PROTOCOLS_1D) {
    stop("assurance() requires a one-dimensional forced-choice protocol.", call. = FALSE)
  }
  dim <- .validate_dim(dim, method)
  if (is.null(sample_size) == is.null(target_assurance)) {
    stop("Provide exactly one of sample_size or target_assurance.", call. = FALSE)
  }
  if (!is.logical(require_stable) || length(require_stable) != 1L || is.na(require_stable)) {
    stop("require_stable must be a boolean.", call. = FALSE)
  }
  if (length(criterion) != 1L || !criterion %in% c("difference", "similarity", "hdi_width")) {
    stop("criterion must be 'difference', 'similarity', or 'hdi_width'.", call. = FALSE)
  }
  scalar <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  probability <- function(x) scalar(x) && x > 0 && x < 1
  if (!scalar(delta) || delta <= 0 || !scalar(max_hdi_width) || max_hdi_width <= 0 ||
      !probability(prob_threshold) || !probability(hdi_prob)) {
    stop("Choose positive d-prime and width thresholds and probabilities in (0, 1).", call. = FALSE)
  }
  if (is.null(analysis_prior)) analysis_prior <- .default_dprime_prior()
  if (!inherits(analysis_prior, "sensbayes_prior")) {
    stop("Choose a valid analysis prior.", call. = FALSE)
  }
  bounds <- .assurance_design_bounds(design_prior)
  .check_history_dim(analysis_prior, dim)
  .check_history_dim(design_prior, dim)
  if (inherits(design_prior, "sensbayes_prior")) {
    .check_history_protocol(method, analysis_prior, design_prior)
  } else {
    .check_history_protocol(method, analysis_prior)
  }

  evaluate <- function(n, hint = NULL) .assurance_at_n(
    n, method, criterion, design_prior, analysis_prior, delta, prob_threshold,
    max_hdi_width, hdi_prob, bounds, hint, dim)
  positive_count <- function(value, name) {
    value <- .check_nonneg_int(value, name)
    if (value < 1L) stop(name, " must be a positive integer.", call. = FALSE)
    value
  }
  reached <- NULL
  if (!is.null(sample_size)) {
    sample_size <- positive_count(sample_size, "sample_size")
    chosen <- evaluate(sample_size)
    n_min <- n_max <- NULL
  } else {
    if (!probability(target_assurance)) {
      stop("target_assurance must be strictly between zero and one.", call. = FALSE)
    }
    n_min <- positive_count(n_min, "n_min")
    n_max <- positive_count(n_max, "n_max")
    if (n_min > n_max) stop("Require n_min <= n_max.", call. = FALSE)
    hint <- NULL
    best <- qualifying <- NULL
    for (n in seq.int(n_min, n_max)) {
      value <- evaluate(n, hint)
      value$n <- n
      hint <- value$hint
      if (value$assurance >= target_assurance) {
        if (is.null(qualifying)) qualifying <- value
        if (!require_stable) break
      } else {
        qualifying <- NULL
      }
      if (is.null(best) || value$assurance > best$assurance) best <- value
    }
    reached <- !is.null(qualifying)
    chosen <- if (reached) qualifying else best
    sample_size <- chosen$n
  }
  if (chosen$disconnected) {
    warning("HDI-width acceptance counts are disconnected; critical_k_range is undefined.",
            call. = FALSE)
  }
  list(protocol = method, criterion = criterion, sample_size = sample_size,
       assurance = chosen$assurance, target_assurance = target_assurance,
       delta = if (criterion != "hdi_width") delta,
       prob_threshold = if (criterion != "hdi_width") prob_threshold,
       max_hdi_width = if (criterion == "hdi_width") max_hdi_width,
       hdi_prob = hdi_prob, reached_target = reached, critical_k_range = chosen$critical_k_range,
       n_min = n_min, n_max = n_max, dim = dim, require_stable = require_stable)
}
