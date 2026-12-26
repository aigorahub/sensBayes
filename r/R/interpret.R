#' Explain a sensBayes result in plain English
#'
#' Describe the fitted result, its uncertainty, and any sampling problems.
#' Set the smallest actionable difference before reading the result.
#'
#' @param x A fitted discrimination or ranking result, historical prior, or
#'   prior conflict result.
#' @param delta A finite positive action standard on the d-prime scale, used
#'   for discrimination results.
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

.interpret_percent <- function(x) sprintf("%.3g%%", 100 * x)

.interpret_sampling <- function(diagnostics) {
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
  if (any(is.finite(sizes) & sizes < 100)) {
    problems <- c(problems, "the effective sample size is below 100")
  }
  if (!length(problems)) return("")
  paste0(" Check this fit before relying on it because ",
         paste(problems, collapse = " and "),
         ". Review R-hat, effective sample size, and divergences.")
}

.interpret_internal <- "Use historical borrowing for internal R&D decisions only."

#' @rdname interpret
#' @export
interpret.sensbayes_fit <- function(x, delta = 1, prob = NULL, ...) {
  .interpret_prob(prob)
  .interpret_number(delta, "delta")
  if (delta <= 0) stop("delta must be greater than zero.", call. = FALSE)
  if (is.null(prob)) prob <- x$default_hdi_prob
  if (is.null(prob)) prob <- .95
  interval <- hdi(x, prob = prob)
  different <- prob_different(x, delta)
  similar <- prob_similar(x, delta)
  bounds <- x$integration_bounds$d_prime
  signed <- !is.null(bounds) && bounds[1L] < 0
  smaller <- if (signed) "a d-prime below the directional cutoff" else
    "a difference too small to matter"
  if (max(different, similar) < .80) {
    takeaway <- "The result is inconclusive at this threshold."
  } else {
    strength <- if (max(different, similar) >= .95) "strongly" else "moderately"
    conclusion <- if (different > similar) "a difference large enough to matter" else smaller
    takeaway <- paste("The result", strength, "supports", paste0(conclusion, "."))
  }
  hierarchical <- isTRUE(x$is_hierarchical)
  what <- if (hierarchical) "population-median d-prime" else "d-prime"
  protocols <- c(twoafc = "2-AFC", threeafc = "3-AFC", duotrio = "duo-trio",
                 triangle = "triangle", tetrad = "tetrad", hexad = "hexad",
                 anota = "A-not-A", samediff = "same-different", twoac = "2-AC")
  message <- sprintf(paste(
    "For the %s test, the mean estimate of %s is %.3g.",
    "The %s highest-density interval runs from %.3g to %.3g.",
    "At your threshold of %.3g d-prime, the chance of d-prime above it is %s",
    "and the chance below it is %s. %s"
  ), protocols[[x$protocol]], what, x$mean, .interpret_percent(prob),
  interval[1L], interval[2L], delta, .interpret_percent(different),
  .interpret_percent(similar), takeaway)
  if (hierarchical) paste0(message, .interpret_sampling(x$diagnostics)) else message
}

#' @rdname interpret
#' @export
interpret.sensbayes_historical_prior <- function(x, delta = 1, prob = NULL, ...) {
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
    "The prior uses %d past studies. The estimated category mean is %.3g d-prime",
    "and the variation between studies is %.3g d-prime (standard deviation). %s %s %s"
  ), nrow(x$studies), x$hyper_summary$mu$mean, x$hyper_summary$sigma$mean,
  size_text, safeguard, .interpret_internal)
}

#' @rdname interpret
#' @export
interpret.sensbayes_prior_conflict <- function(x, delta = 1, prob = NULL, ...) {
  .interpret_prob(prob)
  verdict <- switch(x$level,
    none = "The conflict check did not flag the new study.",
    mild = "The conflict check flagged mild disagreement.",
    strong = "The conflict check flagged strong disagreement."
  )
  sprintf(paste(
    "Historical weight moves from %s before the new study to %s after it. %s",
    "The Bayes factor for the broad component against the historical one is %.3g. %s"
  ), .interpret_percent(1 - x$prior_robust_weight),
  .interpret_percent(1 - x$posterior_robust_weight), verdict,
  x$bf_conflict, .interpret_internal)
}

#' @rdname interpret
#' @export
interpret.sensbayes_ranking_fit <- function(x, delta = 1, prob = NULL, ...) {
  .interpret_prob(prob)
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
  level <- if (is.null(x$hdi_prob)) "" else paste0(.interpret_percent(x$hdi_prob), " ")
  message <- sprintf(paste(
    "%s %s Relative to %s, %s's estimated location is %.3g d-prime",
    "with a %scredible interval from %.3g to %.3g."
  ), mean_text, chance_text, reference, row$product, row$mean,
  level, row$hdi_low, row$hdi_high)
  if (isTRUE(x$is_hierarchical)) {
    message <- paste0(message, " The model allows rankings to vary by subject.")
  }
  if (isTRUE(x$has_soft_rankings)) {
    message <- paste0(message, " The fit includes weighted soft rankings. Compare with human data alone.")
  }
  if (identical(x$engine, "quadrature")) message else paste0(message, .interpret_sampling(x$diagnostics))
}

#' @rdname interpret
#' @export
interpret.sensbayes_ranking_mle <- function(x, delta = 1, prob = NULL, ...) {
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
