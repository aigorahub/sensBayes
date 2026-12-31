# S3 generics and methods for `sensbayes_fit` objects (Tier 1 and Tier 2).

.hdi_from_samples <- function(samples, prob = 0.95) {
  if (!is.numeric(prob) || length(prob) != 1L ||
      !is.finite(prob) || prob <= 0 || prob >= 1) {
    stop("`prob` must be strictly between 0 and 1.", call. = FALSE)
  }
  x <- sort(as.numeric(samples))
  n <- length(x)
  if (n < 2L) {
    val <- if (n == 1L) x[1L] else NA_real_
    return(c(val, val))
  }
  inc <- min(max(as.integer(floor(prob * n)), 1L), n - 1L)
  n_int <- n - inc
  widths <- x[(inc + 1L):n] - x[seq_len(n_int)]
  best <- which.min(widths)
  c(x[best], x[best + inc])
}

.resolve_param <- function(object, param = NULL) {
  if (!is.null(param)) return(as.character(param)[1L])
  if (isTRUE(object$is_hierarchical)) "dprime_pop" else "d_prime"
}

.panelist_parameters <- function(object) {
  labels <- object$panelist_labels
  if (!length(labels)) return(character())
  stats::setNames(
    sprintf("dprime_panelist[%d]", seq_along(labels)),
    sprintf("dprime_panelist[%s]", labels)
  )
}

.get_draws_vec <- function(object, param) {
  avail <- if (is.null(object$draws)) "d_prime" else {
    setdiff(names(object$draws), c(".chain", ".iteration", ".draw"))
  }
  mapping <- .panelist_parameters(object)
  raw <- param
  if (length(mapping) && startsWith(param, "dprime_panelist[")) {
    raw <- unname(mapping[param])
  }
  if (is.null(object$draws) || !raw %in% avail) {
    displayed <- c(setdiff(avail, unname(mapping)), names(mapping)[mapping %in% avail])
    stop(sprintf("Unknown parameter '%s'. Available: %s.",
                 param, paste(displayed, collapse = ", ")), call. = FALSE)
  }
  as.numeric(object$draws[[raw]])
}

.check_delta <- function(delta) {
  if (!is.numeric(delta) || length(delta) != 1L || !is.finite(delta)) {
    stop("`delta` must be a single finite number.", call. = FALSE)
  }
  as.numeric(delta)
}

.probability_lower_bound <- function(object, target) {
  bound <- -Inf
  label <- NULL
  nonnegative <- isTRUE(object$mu_prior_is_nonnegative)
  if (!isTRUE(object$is_hierarchical) && identical(target, "d_prime")) {
    bound <- object$d_grid[1L]
  } else if (identical(target, "dprime_pop")) {
    bound <- if (nonnegative) log(2) else 0
    if (nonnegative) label <- "log(2)"
  } else if (startsWith(target, "sigma_") ||
             (identical(target, "mu_dprime") && nonnegative) ||
             startsWith(target, "dprime_panelist[")) {
    bound <- 0
  }
  list(bound = bound, label = label)
}

.warn_probability_boundary <- function(object, target, delta, relation) {
  support <- .probability_lower_bound(object, target)
  bound <- support$bound
  label <- support$label
  if (delta <= bound) {
    warning(
      sprintf("delta=%g is at or below the lower bound %s for %s. P(%s %s delta | y) is structurally %d.",
              delta, if (is.null(label)) format(bound) else label, target, target,
              relation, as.integer(identical(relation, ">"))),
      call. = FALSE
    )
  }
}

#' Highest Density Interval (HDI)
#'
#' @param object A fitted `sensbayes_fit` object.
#' @param ... Additional arguments passed to methods.
#' @return Numeric vector `c(lower, upper)`.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' hdi(fit)
#' hdi(fit, prob = 0.89)
#' @export
hdi <- function(object, ...) {
  UseMethod("hdi")
}

#' @details For posterior draws, the Chen--Shao empirical interval follows
#'   the ArviZ convention. It minimizes the span between sorted draws separated
#'   by `floor(prob * n)` indices, bounded by 1 and `n - 1` for `n >= 2`.
#'   For small samples where that index gap spans the draws, the result is
#'   `[min, max]`.
#' @describeIn hdi Compute the `prob` Highest Density Interval for a `sensbayes_fit`.
#' @param prob Credible mass strictly in `(0, 1)`. Defaults to the fit's
#'   `default_hdi_prob` (usually `0.95`).
#' @param param Optional parameter name (`"d_prime"` for Tier 1; defaults to
#'   `"dprime_pop"` for Tier 2, or `"mu_dprime"`, `"sigma_dprime"`, etc.).
#' @importFrom stats setNames
#' @export
hdi.sensbayes_fit <- function(object, prob = NULL, param = NULL, ...) {
  eff_prob <- if (is.null(prob)) {
    if (!is.null(object$default_hdi_prob)) object$default_hdi_prob else 0.95
  } else {
    prob
  }
  if (!is.numeric(eff_prob) || length(eff_prob) != 1L ||
      !is.finite(eff_prob) || eff_prob <= 0 || eff_prob >= 1) {
    stop("`prob` must be strictly between 0 and 1.", call. = FALSE)
  }
  target <- .resolve_param(object, param)
  if (!isTRUE(object$is_hierarchical)) {
    if (!identical(target, "d_prime")) {
      stop(sprintf("Tier 1 hdi() supports param = 'd_prime', got '%s'.", target), call. = FALSE)
    }
    if (abs(eff_prob - 0.95) < 1e-12 && !is.null(object$hdi_95)) {
      return(stats::setNames(as.numeric(object$hdi_95), c("lower", "upper")))
    }
    res <- .hdi_from_grid(object$d_grid, object$d_pdf, object$d_cdf, prob = eff_prob)
    return(stats::setNames(res, c("lower", "upper")))
  }
  res <- .hdi_from_samples(.get_draws_vec(object, target), prob = eff_prob)
  stats::setNames(res, c("lower", "upper"))
}

#' Posterior Probability of Similarity `P(param < delta | y)`
#'
#' @param object A fitted `sensbayes_fit` object.
#' @param ... Additional arguments passed to methods.
#' @return Numeric scalar probability in `[0, 1]`.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' prob_similar(fit, delta = 1.0)
#' @export
prob_similar <- function(object, ...) {
  UseMethod("prob_similar")
}

#' @describeIn prob_similar Posterior similarity probability `P(param < delta | y)`.
#' @param delta Similarity threshold on the parameter scale.
#' @param param Optional parameter name (`"d_prime"` for Tier 1; defaults to
#'   `"dprime_pop"` for Tier 2).
#' @export
prob_similar.sensbayes_fit <- function(object, delta, param = NULL, ...) {
  delta_num <- .check_delta(delta)
  target <- .resolve_param(object, param)
  .warn_probability_boundary(object, target, delta_num, "<")
  if (!isTRUE(object$is_hierarchical)) {
    if (!identical(target, "d_prime")) {
      stop(sprintf("Tier 1 prob_similar() supports param = 'd_prime', got '%s'.", target), call. = FALSE)
    }
    return(.grid_probability_below(object, delta_num))
  }
  mean(.get_draws_vec(object, target) < delta_num)
}

#' Posterior Probability of Difference `P(param > delta | y)`
#'
#' @param object A fitted `sensbayes_fit` object.
#' @param ... Additional arguments passed to methods.
#' @return Numeric scalar probability in `[0, 1]`.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' prob_different(fit, delta = 1.0)
#' @export
prob_different <- function(object, ...) {
  UseMethod("prob_different")
}

#' @describeIn prob_different Posterior difference probability `P(param > delta | y)`.
#' @param delta Difference threshold on the parameter scale (default `0`).
#' @param param Optional parameter name (`"d_prime"` for Tier 1; defaults to
#'   `"dprime_pop"` for Tier 2).
#' @export
prob_different.sensbayes_fit <- function(object, delta = 0, param = NULL, ...) {
  delta_num <- .check_delta(delta)
  target <- .resolve_param(object, param)
  .warn_probability_boundary(object, target, delta_num, ">")
  if (!isTRUE(object$is_hierarchical)) {
    if (!identical(target, "d_prime")) {
      stop(sprintf("Tier 1 prob_different() supports param = 'd_prime', got '%s'.", target), call. = FALSE)
    }
    return(1 - .grid_probability_below(object, delta_num))
  }
  mean(.get_draws_vec(object, target) > delta_num)
}

#' Summarize a `sensbayes_fit` Posterior
#'
#' @param object A fitted `sensbayes_fit` object.
#' @param prob Credible interval mass for HDI bounds (defaults to the fit's
#'   `default_hdi_prob`, usually `0.95`).
#' @param include_panelists Logical; if `TRUE` on a Tier 2 hierarchical fit,
#'   include individual `dprime_panelist[label]` rows (default `FALSE`).
#'   Use those displayed labels in panelist queries and plots.
#' @param ... Unused additional arguments.
#' @return A `data.frame` summarizing posterior parameters.
#' @importFrom stats sd median
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' summary(fit)
#' @export
summary.sensbayes_fit <- function(object, prob = NULL, include_panelists = FALSE, ...) {
  eff_prob <- if (is.null(prob)) {
    if (!is.null(object$default_hdi_prob)) object$default_hdi_prob else 0.95
  } else {
    prob
  }
  if (!isTRUE(object$is_hierarchical)) {
    ci <- hdi(object, prob = eff_prob)
    df <- data.frame(
      parameter = "d_prime",
      mean = object$mean,
      sd = object$sd,
      median = object$median,
      hdi_low = unname(ci[1L]),
      hdi_high = unname(ci[2L]),
      stringsAsFactors = FALSE
    )
    if (!is.null(object$tau_summary)) {
      df <- rbind(
        df,
        data.frame(
          parameter = "tau",
          mean = object$tau_summary$mean,
          sd = object$tau_summary$sd,
          median = NA_real_,
          hdi_low = NA_real_,
          hdi_high = NA_real_,
          stringsAsFactors = FALSE
        )
      )
    }
    rownames(df) <- df$parameter
    metadata <- .dimension_metadata(object$dim, object$protocol)
    if (length(metadata)) df[names(metadata)] <- metadata
    return(df)
  }

  scalar_names <- object$scalar_params
  keep_names <- scalar_names
  if (isTRUE(include_panelists)) {
    pan_cols <- grep("^dprime_panelist\\[", names(object$draws), value = TRUE)
    keep_names <- c(keep_names, pan_cols)
  }

  mapping <- .panelist_parameters(object)
  rows <- lapply(keep_names, function(nm) {
    v <- as.numeric(object$draws[[nm]])
    ci <- .hdi_from_samples(v, prob = eff_prob)
    diag_row <- object$diagnostics$summary_table
    idx <- match(nm, diag_row$variable)
    panelist <- match(nm, unname(mapping))
    label <- if (is.na(panelist)) NA_character_ else object$panelist_labels[panelist]
    row <- data.frame(
      parameter = if (is.na(panelist)) nm else names(mapping)[panelist],
      mean = mean(v),
      sd = stats::sd(v),
      median = stats::median(v),
      hdi_low = ci[1L],
      hdi_high = ci[2L],
      rhat = if (!is.na(idx)) diag_row$rhat[idx] else NA_real_,
      ess_bulk = if (!is.na(idx)) diag_row$ess_bulk[idx] else NA_real_,
      ess_tail = if (!is.na(idx)) diag_row$ess_tail[idx] else NA_real_,
      mcse_mean = if (!is.na(idx)) diag_row$mcse_mean[idx] else NA_real_,
      mcse_sd = if (!is.na(idx)) diag_row$mcse_sd[idx] else NA_real_,
      stringsAsFactors = FALSE
    )
    if (isTRUE(include_panelists)) row$panelist_label <- label
    row
  })
  df <- do.call(rbind, rows)
  rownames(df) <- df$parameter
  metadata <- .dimension_metadata(object$dim, object$protocol)
  if (length(metadata)) df[names(metadata)] <- metadata
  df
}

#' Print a `sensbayes_fit` Object
#'
#' @param x A fitted `sensbayes_fit` object.
#' @param ... Additional arguments passed to `summary()`.
#' @return Invisibly returns `x`.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' print(fit)
#' @export
print.sensbayes_fit <- function(x, ...) {
  dimension <- if (isTRUE(x$dim > 1L)) sprintf(", dim = %d", x$dim) else ""
  cat(sprintf("sensbayes_fit(protocol = '%s', engine = '%s'%s)\n", x$protocol, x$engine, dimension))
  if (isTRUE(x$is_hierarchical)) {
    div_val <- if (!is.null(x$diagnostics$divergences)) x$diagnostics$divergences else x$diagnostics$num_divergent
    cat(sprintf(
      "  divergences = %d, max_rhat = %.4f\n",
      div_val,
      x$diagnostics$max_rhat
    ))
  }
  tbl <- summary(x, ...)
  num_cols <- vapply(tbl, is.numeric, logical(1L))
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = 4L)
  print(tbl, row.names = FALSE)
  invisible(x)
}

.density_slice <- function(grid, pdf, lo, hi) {
  endpoint <- function(x, right) {
    # Interpolate between distinct knots. At a jump, take the limit inside
    # the shaded region rather than averaging the two densities.
    index <- findInterval(x, grid)
    if (!right && index > 0L && grid[index] == x) {
      return(pdf[findInterval(x, grid, left.open = TRUE) + 1L])
    }
    if (index == 0L) return(pdf[1L])
    if (index == length(grid) || grid[index] == x) return(pdf[index])
    t <- (x - grid[index]) / (grid[index + 1L] - grid[index])
    (1 - t) * pdf[index] + t * pdf[index + 1L]
  }
  if (lo == hi) return(data.frame(x = lo, density = endpoint(lo, TRUE)))
  inside <- grid > lo & grid < hi
  data.frame(x = c(lo, grid[inside], hi),
             density = c(endpoint(lo, TRUE), pdf[inside], endpoint(hi, FALSE)))
}

#' Plot Posterior Density for a `sensbayes_fit`
#'
#' Uses `ggplot2` when installed and falls back to base R graphics otherwise.
#'
#' @param x A fitted `sensbayes_fit` object.
#' @param rope Optional numeric ROPE threshold `delta` to draw on the plot.
#' @param hdi_prob Credible mass for shaded HDI interval (defaults to the fit's
#'   `default_hdi_prob`, usually `0.95`).
#' @param param Optional parameter name (`"d_prime"` for Tier 1; defaults to
#'   `"dprime_pop"` for Tier 2).
#' @param title Optional plot title.
#' @param ... Unused additional arguments.
#' @return A `ggplot` object when `ggplot2` is installed, or invisibly returns
#'   `x` when using base R graphics.
#' @importFrom stats density approx
#' @importFrom graphics plot polygon abline lines
#' @importFrom grDevices rgb
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' plot(fit, rope = 1.0)
#' @export
plot.sensbayes_fit <- function(
    x,
    rope = NULL,
    hdi_prob = NULL,
    param = NULL,
    title = NULL,
    ...) {
  eff_prob <- if (is.null(hdi_prob)) {
    if (!is.null(x$default_hdi_prob)) x$default_hdi_prob else 0.95
  } else {
    hdi_prob
  }
  target <- .resolve_param(x, param)
  ci <- hdi(x, prob = eff_prob, param = target)

  if (!isTRUE(x$is_hierarchical)) {
    xg <- x$d_grid
    yg <- x$d_pdf
    mean_v <- x$mean
  } else {
    draws <- .get_draws_vec(x, target)
    mean_v <- mean(draws)
    dens <- stats::density(draws, n = 400L)
    xg <- dens$x
    yg <- dens$y
  }

  plot_title <- if (is.null(title)) {
    sprintf("Posterior for %s (%s, %s)", target, x$protocol, x$engine)
  } else {
    title
  }

  shaded <- .density_slice(xg, yg, ci[1L], ci[2L])
  df_hdi <- data.frame(xv = shaded$x, yv = shaded$density)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    df_curve <- data.frame(xv = xg, yv = yg)
    xv <- yv <- NULL
    p <- ggplot2::ggplot(df_curve, ggplot2::aes(x = xv, y = yv)) +
      ggplot2::geom_area(data = df_hdi, stat = "identity", position = "identity",
                         fill = "#1f77b4", alpha = 0.25) +
      ggplot2::geom_line(color = "#1f77b4", linewidth = 0.9) +
      ggplot2::geom_vline(xintercept = mean_v, linetype = "dashed", color = "#1f77b4") +
      ggplot2::labs(title = plot_title, x = target, y = "Posterior Density") +
      ggplot2::theme_minimal()
    if (!is.null(rope)) {
      p <- p + ggplot2::geom_vline(xintercept = rope, linetype = "dotted", color = "#2ca02c")
    }
    return(p)
  }

  graphics::plot(
    xg, yg,
    type = "l", col = "#1f77b4", lwd = 2,
    xlab = target, ylab = "Posterior Density", main = plot_title
  )
  graphics::polygon(
    c(ci[1L], df_hdi$xv, ci[2L]), c(0, df_hdi$yv, 0),
    col = grDevices::rgb(31 / 255, 119 / 255, 180 / 255, 0.25), border = NA
  )
  graphics::lines(xg, yg, col = "#1f77b4", lwd = 2)
  graphics::abline(v = mean_v, lty = 2, col = "#1f77b4")
  if (!is.null(rope)) {
    graphics::abline(v = rope, lty = 3, col = "#2ca02c")
  }
  invisible(x)
}
