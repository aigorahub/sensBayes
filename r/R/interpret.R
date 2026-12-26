#' Explain a sensBayes result in plain English
#'
#' Describe the fitted result, its uncertainty, and any sampling problems.
#' Set the smallest actionable difference before reading the result.
#'
#' @param x A fitted discrimination or ranking result, historical prior, or
#'   prior conflict result.
#' @param delta A finite positive action standard on the d-prime scale, used
#'   for discrimination results. The default is 1 d-prime.
#' @param prob Optional interval mass strictly between zero and one. It
#'   changes the interval for discrimination. Ranking uses its fitted interval.
#' @param ... Additional arguments passed to methods.
#' @return A single character string.
#' @export
interpret <- function(x, ...) {
  UseMethod("interpret")
}

#' @export
interpret.default <- function(x, ...) {
  stop("interpret() needs a sensBayes fit or conflict result.", call. = FALSE)
}

.interpret_number <- function(x, name) {
  if (!is.numeric(x) || is.complex(x) || length(x) != 1L || !is.finite(x)) {
    stop(paste(name, "must be a finite number."), call. = FALSE)
  }
}

.interpret_prob <- function(prob) {
  if (is.null(prob)) return(invisible(NULL))
  .interpret_number(prob, "prob")
  if (prob <= 0 || prob >= 1) {
    stop("prob must be strictly between zero and one.", call. = FALSE)
  }
}

.interpret_percent <- function(x) {
  if (x > 0 && x < .0005) return("<0.1%")
  if (x >= .9995 && x < 1) return(">99.9%")
  sprintf("%.3g%%", 100 * x)
}

.interpret_interval_percent <- function(x) {
  formatted <- sub("[.]$", "", sub("0+$", "", sprintf("%.12f", 100 * x)))
  if (formatted == "0") return("<0.000000000001%")
  if (formatted == "100") return(">99.999999999999%")
  paste0(formatted, "%")
}

.interpret_dprime <- function(x) if (abs(x) < 1e-12) "0" else sprintf("%.3g", x)

.interpret_sampling <- function(diagnostics, fallback_chains = NULL) {
  problems <- character()
  rhat <- diagnostics$max_rhat
  if (is.null(rhat) || !is.finite(rhat)) {
    problems <- c(problems, "R-hat is unavailable")
  } else if (rhat > 1.01) {
    problems <- c(problems, sprintf("R-hat reached %.4g", rhat))
  }
  divergences <- diagnostics$divergences
  if (is.null(divergences)) divergences <- diagnostics$num_divergent
  if (is.null(divergences) || !is.finite(divergences)) {
    problems <- c(problems, "the divergence count is unavailable")
  } else if (divergences > 0) {
    noun <- if (divergences == 1L) "transition" else "transitions"
    problems <- c(problems, sprintf("the sampler reported %d divergent %s", divergences, noun))
  }
  sizes <- c(diagnostics$min_ess_bulk, diagnostics$min_ess_tail)
  finite_sizes <- sizes[is.finite(sizes)]
  if (length(finite_sizes) != 2L) {
    problems <- c(problems, "effective sample size is unavailable")
  }
  chains <- diagnostics$n_chains
  if (is.null(chains)) chains <- fallback_chains
  if (is.null(chains) || !is.finite(chains) || chains < 1L) {
    problems <- c(problems, "the number of chains is unavailable")
  } else if (length(finite_sizes) && min(finite_sizes) < 100 * chains) {
    problems <- c(problems, sprintf("the effective sample size is below %d", 100 * chains))
  }
  if (!length(problems)) return("")
  paste0(" Check this fit before relying on it because ",
         paste(problems, collapse = " and "),
         ". Review R-hat, effective sample size, and divergences.")
}

.interpret_internal <- "Use historical borrowing for internal R&D decisions only."

#' @rdname interpret
#' @export
interpret.sensbayes_fit <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  cutoff <- if (is.null(delta)) 1 else delta
  .interpret_number(cutoff, "delta")
  if (cutoff <= 0) stop("delta must be greater than zero.", call. = FALSE)
  if (is.null(prob)) prob <- x$default_hdi_prob
  if (is.null(prob)) prob <- .95
  interval <- hdi(x, prob = prob)
  bounds <- x$integration_bounds$d_prime
  signed <- !is.null(bounds) && bounds[1L] < 0
  hierarchical <- isTRUE(x$is_hierarchical)
  if (hierarchical) {
    draws <- .get_draws_vec(x, "dprime_pop")
    left_tail <- if (signed) mean(draws < -cutoff) else 0
    right_tail <- mean(draws > cutoff)
    similar <- mean((if (signed) abs(draws) else draws) < cutoff)
  } else {
    upper <- .grid_probability_below(x, cutoff)
    left_tail <- if (signed) .grid_probability_below(x, -cutoff) else 0
    right_tail <- 1 - upper
    similar <- upper - left_tail
  }
  different <- left_tail + right_tail
  direction <- ""
  if (signed && different >= .80) {
    labels <- if (x$protocol == "twoac") c("favoring A", "favoring B") else
      c("a negative d-prime", "a positive d-prime")
    direction <- sprintf(paste(
      " Beyond this threshold, the chance of %s is %s",
      "and the chance of %s is %s."
    ), labels[1L], .interpret_percent(left_tail), labels[2L], .interpret_percent(right_tail))
  }
  largest <- max(different, similar)
  if (largest < .80) {
    takeaway <- "The result is inconclusive at this threshold."
  } else {
    strength <- if (largest >= .95) "strongly supports" else "leans toward"
    conclusion <- if (different > similar) "a difference large enough to matter" else
      "a difference too small to matter"
    takeaway <- paste("The result", strength, paste0(conclusion, "."))
  }
  what <- if (hierarchical) "population-median d-prime" else "d-prime"
  protocols <- c(twoafc = "2-AFC", threeafc = "3-AFC", duotrio = "duo-trio",
                 triangle = "triangle", tetrad = "tetrad", hexad = "hexad",
                 anota = "A-not-A", samediff = "same-different", twoac = "2-AC")
  threshold <- if (is.null(delta)) "the default threshold of 1 d-prime" else
    sprintf("your threshold of %.3g d-prime", cutoff)
  target <- if (signed) "the magnitude of d-prime" else "d-prime"
  message <- sprintf(paste(
    "For the %s test, the mean estimate of %s is %s.",
    "The %s highest-density interval runs from %s to %s.",
    "At %s, the chance of %s above it is %s and the chance below it is %s. %s%s"
  ), protocols[[x$protocol]], what, .interpret_dprime(x$mean),
  .interpret_interval_percent(prob), .interpret_dprime(interval[1L]),
  .interpret_dprime(interval[2L]), threshold, target, .interpret_percent(different),
  .interpret_percent(similar), takeaway, direction)
  if (hierarchical) {
    chain_ids <- x$draws[[".chain"]]
    chains <- if (length(chain_ids)) length(unique(chain_ids)) else NULL
    message <- paste0(message, .interpret_sampling(x$diagnostics, chains))
  }
  if (any(vapply(x$priors, function(prior) identical(prior$family, "mixture"), logical(1L)))) {
    message <- paste(message, .interpret_internal)
  }
  message
}

#' @rdname interpret
#' @export
interpret.sensbayes_historical_prior <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  methods <- unique(x$studies$protocol)
  if (length(methods) == 1L) {
    size <- prior_ess(x$prior, methods)
    qualifier <- if (isTRUE(attr(size, "capped"))) "at least" else "about"
    size_text <- sprintf("Its prior effective size is %s %.3g trials.", qualifier, size)
  } else {
    size_text <- "Use prior_ess() with the new test's protocol to estimate prior size."
  }
  safeguard <- if (x$robust_weight > 0) {
    sprintf("The broad component starts at %s weight to reduce borrowing when the new data disagree.",
            .interpret_percent(x$robust_weight))
  } else "The safeguard starts at zero weight and stays there."
  sprintf(paste(
    "The prior uses %d past studies. Before applying the safeguard,",
    "the predicted d-prime for a new comparable study has a mean of %s",
    "and a standard deviation of %s. %s %s %s"
  ), nrow(x$studies), .interpret_dprime(x$map_summary$mean),
  .interpret_dprime(x$map_summary$sd),
  size_text, safeguard, .interpret_internal)
}

#' @rdname interpret
#' @export
interpret.sensbayes_prior_conflict <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  verdict <- switch(x$level,
    none = "The conflict check did not flag the new study.",
    mild = "The conflict check flagged mild disagreement.",
    strong = "The conflict check flagged strong disagreement."
  )
  sprintf(paste(
    "Historical weight moves from %s before the new study to %s after it. %s",
    "The prior predictive p-value is %s. The Bayes factor for the broad component",
    "against the historical one is %.3g. %s"
  ), .interpret_percent(1 - x$prior_robust_weight),
  .interpret_percent(1 - x$posterior_robust_weight), verdict,
  .interpret_percent(x$p_predictive), x$bf_conflict, .interpret_internal)
}

.interpret_connected_ranking <- function(x) {
  tab <- x$product_summary[match(x$products, x$product_summary$product), ]
  means <- tab$product[max(tab$mean) - tab$mean <= .01]
  chances <- tab$product[max(tab$prob_best) - tab$prob_best <= 1e-12]
  mean_text <- if (length(means) > 1L) {
    sprintf("%s are closely tied on estimated location.", paste(means, collapse = ", "))
  } else sprintf("%s has the highest estimated location.", means)
  best <- .interpret_percent(max(tab$prob_best))
  chance_text <- if (length(chances) > 1L) {
    sprintf("%s tie for the highest chance of being best (%s each).",
            paste(chances, collapse = ", "), best)
  } else sprintf("%s has the highest chance of being best (%s).", chances, best)
  centered <- !x$reference %in% x$products
  reference <- if (centered) "the mean product location" else x$reference
  leader <- which.max(tab$mean)
  if (!centered && tab$product[leader] == x$reference) {
    leader <- which.max(replace(tab$mean, leader, -Inf))
  }
  row <- tab[leader, ]
  level <- if (is.null(x$hdi_prob)) "" else paste0(.interpret_interval_percent(x$hdi_prob), " ")
  sprintf(paste(
    "%s %s Relative to %s, %s's estimated location is %s d-prime",
    "with a %scredible interval from %s to %s."
  ), mean_text, chance_text, reference, row$product, .interpret_dprime(row$mean),
  level, .interpret_dprime(row$hdi_low), .interpret_dprime(row$hdi_high))
}

#' @rdname interpret
#' @export
interpret.sensbayes_ranking_fit <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  message <- if (isTRUE(x$disconnected)) {
    paste("The rankings leave some products in separate comparison groups.",
          "Cross-group comparisons rely on the prior. Collect rankings that",
          "compare products across groups before choosing an overall leader.")
  } else .interpret_connected_ranking(x)
  if (isTRUE(x$is_hierarchical)) {
    message <- paste0(message, " The model allows rankings to vary by subject.")
  }
  if (isTRUE(x$has_soft_rankings)) {
    message <- paste0(message, " The fit includes weighted soft rankings. Compare with human data alone.")
  }
  if (isTRUE(x$has_soft_rankings) || isTRUE(x$has_non_unit_weights)) {
    message <- paste0(message, " The weights make this a weighted pseudo-likelihood fit.")
  }
  if (identical(x$engine, "quadrature")) message else paste0(message, .interpret_sampling(x$diagnostics))
}

#' @rdname interpret
#' @export
interpret.sensbayes_ranking_mle <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  if (!isTRUE(x$converged)) {
    message <- switch(x$status,
      boundary_threshold = paste("The spacing between two fitted rank thresholds approached zero.",
                                 "The usual standard errors are unavailable."),
      unidentified_thresholds = paste("The fitted product locations coincide, leaving the",
                                      "rank thresholds undetermined."),
      paste0(sub("[.]$", "", x$status_message), ".")
    )
    if (identical(x$status, "disconnected")) {
      message <- paste(message, "Collect rankings that compare products across groups.")
    }
    return(paste(message, "Use ranking_bayes() to inspect a fit with explicit priors."))
  }
  tab <- x$product_summary[match(x$products, x$product_summary$product), ]
  tied <- tab$product[max(tab$estimate) - tab$estimate <= .01]
  message <- if (length(tied) > 1L) {
    sprintf("%s are closely tied by maximum likelihood.", paste(tied, collapse = ", "))
  } else sprintf("%s has the highest maximum likelihood estimate.", tied)
  if (identical(x$dependency, "equal") && !isTRUE(x$is_weighted_likelihood) &&
      !is.null(x$lrt_p) && is.finite(x$lrt_p)) {
    message <- paste(message, sprintf("The p-value for equal product locations is %.3g.", x$lrt_p))
  }
  message
}
