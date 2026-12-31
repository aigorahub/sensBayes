#' Explain a sensBayes result in plain English
#'
#' Describe the fitted result, its uncertainty, and any sampling problems.
#' Set the smallest actionable difference before reading the result.
#'
#' @param x A fitted discrimination or ranking result, protocol calibration, historical prior, or
#'   prior conflict result.
#' @param delta A finite positive action standard on the d-prime scale, used
#'   for discrimination results. The default is 1 d-prime.
#' @param prob Optional interval mass strictly between zero and one. It
#'   changes the interval for discrimination. Ranking uses its fitted interval.
#' @param ... Additional arguments passed to methods.
#' @return A single character string.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' interpret(fit, delta = 1.0)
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

.interpret_percent <- function(x, cutoffs = c(.80, .95), exact_endpoints = TRUE) {
  if (exact_endpoints && x == 0) return("0%")
  if (exact_endpoints && x == 1) return("100%")
  scaled <- 100 * x
  compact <- sprintf("%.3g", scaled)
  tiny <- x < .0005
  saturated <- x >= .9995
  for (cutoff in cutoffs) {
    reached <- x >= cutoff
    raw_limit <- 100 * cutoff
    shown_limit <- round(raw_limit, 12L)
    limit <- if (reached) max(raw_limit, shown_limit) else min(raw_limit, shown_limit)
    preserves <- if (tiny) !reached && limit >= .1 else
      if (saturated) reached && limit <= 99.9 else (as.numeric(compact) >= limit) == reached
    if (preserves) next
    precise <- sprintf("%.6g", scaled)
    if (!tiny && !saturated && (as.numeric(precise) >= limit) == reached) {
      return(paste0(precise, "%"))
    }
    target <- .interpret_interval_percent(cutoff)
    if (startsWith(target, "<") || startsWith(target, ">")) target <- "the target"
    return(paste(if (reached) "at least" else "just below", target))
  }
  if (tiny) return("<0.1%")
  if (saturated) return(">99.9%")
  paste0(compact, "%")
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

.interpret_forced_difference <- function(intervals, cutoff) {
  lo <- intervals[, 1L]
  hi <- intervals[, 2L]
  if (all(cutoff <= pmax(lo, -hi, 0))) return(1)
  if (all(cutoff >= pmax(abs(lo), abs(hi)))) return(0)
  NA_real_
}

.interpret_one_sided_note <- function(x, signed, prior_signed) {
  if (signed) return("")
  if (x$protocol == "twoac") {
    note <- if (prior_signed) "The integration bounds exclude preference for A." else
      "The nonnegative prior excludes preference for A."
    if (x$data$n_a > x$data$n_b) note <- paste(note, "More respondents chose A than B.")
    return(paste(note, "Refit with prior_normal(0, 1.5) to allow preference in either direction."))
  }
  if (x$protocol == "anota") {
    data <- x$data
    if (as.double(data$hits) * data$n_not_a < as.double(data$false_alarms) * data$n_a) {
      return(paste("The hit rate is lower than the false-alarm rate. Check the sample",
                   "labels or refit with a signed Normal prior."))
    }
  }
  ""
}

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
  hierarchical <- isTRUE(x$is_hierarchical)
  if (hierarchical) {
    lo <- .probability_lower_bound(x, "dprime_pop")$bound
    forced_value <- .interpret_forced_difference(matrix(c(lo, Inf), nrow = 1L), cutoff)
    source <- "The model support forces"
    signed <- prior_signed <- FALSE
  } else {
    bounds <- x$integration_bounds$d_prime
    if (is.null(bounds)) bounds <- range(x$d_grid)
    prior <- x$priors$d_prime
    prior_intervals <- if (is.null(prior)) matrix(c(-Inf, Inf), nrow = 1L) else {
      t(vapply(.prior_atoms(prior)$components, function(atom) c(atom$lower, atom$upper),
               numeric(2L)))
    }
    clipped <- cbind(pmax(prior_intervals[, 1L], bounds[1L]),
                     pmin(prior_intervals[, 2L], bounds[2L]))
    intervals <- clipped[clipped[, 1L] < clipped[, 2L], , drop = FALSE]
    signed <- any(intervals[, 1L] < 0)
    prior_signed <- any(prior_intervals[, 1L] < 0)
    forced_value <- .interpret_forced_difference(intervals, cutoff)
    source <- if (identical(.interpret_forced_difference(prior_intervals, cutoff), forced_value)) {
      "The prior support forces"
    } else if (identical(.interpret_forced_difference(matrix(bounds, nrow = 1L), cutoff), forced_value)) {
      "The integration bounds force"
    } else "The prior and integration bounds force"
  }
  forced <- !is.na(forced_value)
  left_tail <- right_tail <- 0
  if (forced) {
    different <- forced_value
    similar <- 1 - different
  } else {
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
  }
  note <- .interpret_one_sided_note(x, signed, prior_signed)
  largest <- max(different, similar)
  if (forced) {
    takeaway <- sprintf(paste(
      "%s these probabilities to %s above the threshold and %s below it."
    ), source, .interpret_percent(different), .interpret_percent(similar))
  } else if (nzchar(note) && similar >= different) {
    takeaway <- ""
  } else if (largest < .80) {
    takeaway <- "The result is inconclusive at this threshold."
  } else {
    strength <- if (largest >= .95) "strongly supports" else "leans toward"
    conclusion <- if (different > similar) "a difference large enough to matter" else
      "a difference too small to matter"
    takeaway <- paste("The result", strength, paste0(conclusion, "."))
  }
  direction <- ""
  if (!forced && signed && different >= .80) {
    labels <- if (x$protocol == "twoac") c("favoring A", "favoring B") else
      c("a negative d-prime", "a positive d-prime")
    direction <- sprintf(paste(
      "Beyond this threshold, the chance of %s is %s",
      "and the chance of %s is %s."
    ), labels[1L], .interpret_percent(left_tail, exact_endpoints = FALSE),
    labels[2L], .interpret_percent(right_tail, exact_endpoints = FALSE))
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
    "At %s, the chance of %s above it is %s and the chance below it is %s."
  ), protocols[[x$protocol]], what, .interpret_dprime(x$mean),
  .interpret_interval_percent(prob), .interpret_dprime(interval[1L]),
  .interpret_dprime(interval[2L]), threshold, target,
  .interpret_percent(different, exact_endpoints = forced),
  .interpret_percent(similar, exact_endpoints = forced))
  dimension <- trimws(.dimension_note(x$dim, x$protocol))
  sentences <- c(message, takeaway, note, direction, dimension)
  message <- paste(sentences[nzchar(sentences)], collapse = " ")
  if (hierarchical) {
    chain_ids <- x$draws[[".chain"]]
    chains <- if (length(chain_ids)) length(unique(chain_ids)) else NULL
    message <- paste0(message, .interpret_sampling(x$diagnostics, chains))
  }
  historical <- vapply(x$priors, function(prior) {
    identical(prior$family, "mixture") || isTRUE(attr(prior, "from_history"))
  }, logical(1L))
  if (any(historical)) {
    message <- paste(message, .interpret_internal)
  }
  message
}

#' @rdname interpret
#' @export
interpret.sensbayes_historical_prior <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  methods <- unique(x$studies$protocol)
  method <- x$target_method
  if (is.null(method) && length(methods) == 1L) method <- methods[[1L]]
  if (!is.null(method)) {
    size <- .prior_ess(x$prior, method, prior_half_normal(), 500L,
                       if (is.null(x$dim)) 1L else x$dim)
    qualifier <- if (isTRUE(attr(size, "capped"))) "at least" else "about"
    size_text <- sprintf("Its prior effective size is %s %.3g trials.", qualifier, size)
  } else {
    size_text <- "Use prior_ess() with the new test's protocol to estimate prior size."
  }
  safeguard <- if (x$robust_weight > 0) {
    sprintf("The broad component starts at %s weight to reduce borrowing when the new data disagree.",
            .interpret_percent(x$robust_weight))
  } else "The safeguard starts at zero weight and stays there."
  count <- nrow(x$studies)
  noun <- if (count == 1L) "study" else "studies"
  text <- sprintf(paste(
    "The prior uses %d past %s. Before applying the safeguard,",
    "the predicted d-prime for a new comparable study has a mean of %s",
    "and a standard deviation of %s. %s %s %s"
  ), count, noun, .interpret_dprime(x$map_summary$mean),
  .interpret_dprime(x$map_summary$sd),
  size_text, safeguard, .interpret_internal)
  paste0(text, .dimension_note(x$dim, methods))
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
  text <- sprintf(paste(
    "Historical weight moves from %s before the new study to %s after it. %s",
    "The prior predictive p-value is %s. The Bayes factor for the broad component",
    "against the historical one is %.3g. %s"
  ), .interpret_percent(1 - x$prior_robust_weight),
  .interpret_percent(1 - x$posterior_robust_weight,
                     exact_endpoints = x$prior_robust_weight == 0), verdict,
  .interpret_percent(x$p_predictive), x$bf_conflict, .interpret_internal)
  if (isTRUE(x$dim > 1L)) {
    labels <- c(tetrad = "Tetrad", triangle = "Triangle", duotrio = "Duo-Trio")
    text <- paste0(text, sprintf(" The new test uses %s.", labels[[x$method]]))
  }
  paste0(text, .dimension_note(x$dim, x$method))
}

.interpret_connected_ranking <- function(x) {
  tab <- x$product_summary[match(x$products, x$product_summary$product), ]
  means <- tab$product[max(tab$mean) - tab$mean <= .01]
  chances <- tab$product[max(tab$prob_best) - tab$prob_best <= 1e-12]
  mean_text <- if (length(means) > 1L) {
    sprintf("%s are closely tied on estimated location.", paste(means, collapse = ", "))
  } else sprintf("%s has the highest estimated location.", means)
  best <- .interpret_percent(max(tab$prob_best), exact_endpoints = FALSE)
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

.interpret_pvalue <- function(value) {
  if (value < 0.001) "< 0.001" else sprintf("%.3g", value)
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
    message <- paste(message, sprintf("The p-value for equal product locations is %s.",
                                      .interpret_pvalue(x$lrt_p)))
  }
  message
}

#' @rdname interpret
#' @export
interpret.sensbayes_ratings_fit <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  tab <- x$product_summary[match(x$products, x$product_summary$product), ]
  is_jar <- identical(x$scale_type, "jar")
  is_relative <- x$scale_type %in% c("jar", "relative")
  level <- if (is.null(x$hdi_prob)) "" else paste0(.interpret_interval_percent(x$hdi_prob), " ")

  if (is_jar && nrow(tab) == 1L) {
    row <- tab[1L, ]
    text <- sprintf(
      paste(
        "On the JAR scale, %s's estimated deviation from ideal is %s d-prime",
        "with a %scredible interval from %s to %s."
      ),
      row$product, .interpret_dprime(row$mean), level,
      .interpret_dprime(row$hdi_low), .interpret_dprime(row$hdi_high)
    )
  } else if (is_jar) {
    abs_m <- abs(tab$mean)
    closest <- tab$product[abs_m - min(abs_m) <= 0.01]
    chances <- tab$product[max(tab$prob_best) - tab$prob_best <= 1e-12]
    leader_text <- if (length(closest) > 1L) {
      sprintf("%s are closely tied for closest to ideal.", paste(closest, collapse = ", "))
    } else {
      sprintf("%s is closest to ideal on estimated location.", closest)
    }
    best <- .interpret_percent(max(tab$prob_best), exact_endpoints = FALSE)
    chance_text <- if (length(chances) > 1L) {
      sprintf("%s tie for the highest chance of being closest to ideal (%s each).",
              paste(chances, collapse = ", "), best)
    } else {
      sprintf("%s has the highest chance of being closest to ideal (%s).", chances, best)
    }
    row <- tab[match(closest[1L], tab$product), ]
    text <- sprintf(
      paste(
        "%s %s Relative to ideal, %s's estimated deviation is %s d-prime",
        "with a %scredible interval from %s to %s."
      ),
      leader_text, chance_text, row$product, .interpret_dprime(row$mean), level,
      .interpret_dprime(row$hdi_low), .interpret_dprime(row$hdi_high)
    )
  } else if (is_relative && nrow(tab) == 1L) {
    row <- tab[1L, ]
    text <- sprintf(
      paste(
        "On the relative scale, %s's estimated deviation from reference is %s d-prime",
        "with a %scredible interval from %s to %s."
      ),
      row$product, .interpret_dprime(row$mean), level,
      .interpret_dprime(row$hdi_low), .interpret_dprime(row$hdi_high)
    )
  } else {
    means <- tab$product[max(tab$mean) - tab$mean <= 0.01]
    chances <- tab$product[max(tab$prob_best) - tab$prob_best <= 1e-12]
    mean_text <- if (length(means) > 1L) {
      sprintf("%s are closely tied on estimated location.", paste(means, collapse = ", "))
    } else {
      sprintf("%s has the highest estimated location.", means)
    }
    best <- .interpret_percent(max(tab$prob_best), exact_endpoints = FALSE)
    chance_text <- if (length(chances) > 1L) {
      sprintf("%s tie for the largest chance of rating highest (%s each).",
              paste(chances, collapse = ", "), best)
    } else {
      sprintf("%s has the largest chance of rating highest (%s).", chances, best)
    }
    leader <- which.max(tab$mean)
    if (is_relative) {
      ref_text <- "the reference"
    } else {
      centered <- !x$reference %in% x$products
      ref_text <- if (centered) "the mean product location" else x$reference
      if (!centered && tab$product[leader] == x$reference) {
        leader <- which.max(replace(tab$mean, leader, -Inf))
      }
    }
    row <- tab[leader, ]
    text <- sprintf(
      paste(
        "%s %s Relative to %s, %s's estimated location is %s d-prime",
        "with a %scredible interval from %s to %s."
      ),
      mean_text, chance_text, ref_text, row$product, .interpret_dprime(row$mean),
      level, .interpret_dprime(row$hdi_low), .interpret_dprime(row$hdi_high)
    )
  }

  if (length(x$unobserved_products) > 0L) {
    text <- paste0(
      text,
      sprintf(" Product(s) %s had no observations and rely on the prior.",
              paste(x$unobserved_products, collapse = ", "))
    )
  }
  if (isTRUE(x$is_hierarchical)) {
    text <- paste0(text, " The model allows rating scale usage to vary by subject.")
  }
  if (isTRUE(x$has_soft_ratings)) {
    text <- paste0(text, " The fit includes weighted soft ratings. Compare with human data alone.")
  }
  if (isTRUE(x$has_soft_ratings) || isTRUE(x$has_non_unit_weights)) {
    text <- paste0(text, " The weights make this a weighted pseudo-likelihood fit.")
  }
  paste0(text, .interpret_sampling(x$diagnostics))
}

#' @rdname interpret
#' @export
interpret.sensbayes_ratings_mle <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  if (!isTRUE(x$converged)) {
    msg <- sub("[.]$", "", x$status_message)
    return(paste0(msg, ". Use ratings_bayes() to inspect a fit with explicit priors."))
  }
  tab <- x$product_summary[match(x$products, x$product_summary$product), ]
  is_jar <- identical(x$scale_type, "jar")
  is_relative <- x$scale_type %in% c("jar", "relative")

  if (is_jar && nrow(tab) == 1L) {
    text <- sprintf(
      "On the JAR scale, %s's maximum likelihood deviation from ideal is %s d-prime.",
      tab$product[1L], .interpret_dprime(tab$estimate[1L])
    )
  } else if (is_jar) {
    abs_e <- abs(tab$estimate)
    closest <- tab$product[abs_e - min(abs_e) <= 0.01]
    text <- if (length(closest) > 1L) {
      sprintf("%s are closely tied for closest to ideal by maximum likelihood.",
              paste(closest, collapse = ", "))
    } else {
      sprintf("%s is closest to ideal by maximum likelihood.", closest)
    }
  } else if (is_relative && nrow(tab) == 1L) {
    text <- sprintf(
      "On the relative scale, %s's maximum likelihood deviation from reference is %s d-prime.",
      tab$product[1L], .interpret_dprime(tab$estimate[1L])
    )
  } else {
    tied <- tab$product[max(tab$estimate) - tab$estimate <= 0.01]
    text <- if (length(tied) > 1L) {
      sprintf("%s are closely tied by maximum likelihood.", paste(tied, collapse = ", "))
    } else {
      sprintf("%s has the highest maximum likelihood estimate.", tied)
    }
  }

  if (!isTRUE(x$is_weighted_likelihood) && !is.null(x$lrt_p) && is.finite(x$lrt_p)) {
    null_desc <- if (is_jar) {
      "all products matching ideal"
    } else if (is_relative) {
      "all products matching reference"
    } else {
      "equal product locations"
    }
    text <- paste(text, sprintf("The p-value for %s is %s.", null_desc,
                                .interpret_pvalue(x$lrt_p)))
  }
  if (length(x$dropped_categories) > 0L) {
    text <- paste(text, sprintf("Empty rating categories (%s) were dropped before fitting.",
                                paste(x$dropped_categories, collapse = ", ")))
  }
  if (isTRUE(x$is_weighted_likelihood)) {
    text <- paste(text, "The weights make this a weighted pseudo-likelihood fit.")
  }
  text
}

#' @rdname interpret
#' @export
interpret.sensbayes_protocol_noise <- function(x, delta = NULL, prob = NULL, ...) {
  .interpret_prob(prob)
  dprime <- if (is.null(delta)) 1 else delta
  label <- c(twoafc = "2-AFC", threeafc = "3-AFC", duotrio = "duo-trio",
             triangle = "triangle", tetrad = "tetrad", hexad = "hexad")
  low_high <- hdi(x)
  power <- prob_target_more_powerful(x, dprime)
  message <- sprintf(
    paste("The estimated noise with %s is %.3g times the noise with %s.",
          "The %s credible interval is %.3g to %.3g."),
    label[[x$target]], x$median, label[[x$reference]],
    .interpret_interval_percent(x$hdi_prob), low_high[1L], low_high[2L]
  )
  if (!is.null(power)) {
    message <- paste(message, sprintf(
      paste("At a reference d-prime of %g, the estimated chance that %s has",
            "higher power at the same trial count is %s."),
      dprime, label[[x$target]], .interpret_percent(power)
    ))
  }
  message
}
