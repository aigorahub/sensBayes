# Shared Chebyshev psychometric surrogates and closed-form link functions.

.PROTOCOLS_1D <- c("twoafc", "threeafc", "duotrio", "triangle", "tetrad", "hexad")
.PROTOCOLS_2D <- c("anota", "samediff", "twoac")
.CHEBYSHEV_PROTOCOLS <- c("triangle", "tetrad", "hexad", "threeafc")
.INV_SQRT2 <- 1 / sqrt(2)
.INV_SQRT6 <- 1 / sqrt(6)

#' Normalize a 1D or 2D sensory discrimination protocol name
#'
#' Accepts both `sensR` camelCase names (`"twoAFC"`, `"threeAFC"`, `"AnotA"`,
#' `"twoAC"`) and lowercase/hyphenated aliases (`"2-AFC"`, `"3-AFC"`,
#' `"duo-trio"`, `"triangle"`, `"tetrad"`, `"hexad"`, `"A-not-A"`,
#' `"same-different"`, `"2-AC"`).
#'
#' @param protocol Character string naming a sensory discrimination protocol.
#' @return Canonical lowercase protocol string.
#' @examples
#' normalize_protocol("3-AFC")
#' normalize_protocol("A-not-A")
#' @export
normalize_protocol <- function(protocol) {
  if (!is.character(protocol) || length(protocol) != 1L ||
      is.na(protocol) || !nzchar(trimws(protocol))) {
    stop("`protocol` must be a single non-empty character string.", call. = FALSE)
  }
  key <- tolower(gsub("[-_ ]+", "", trimws(protocol)))
  aliases <- c(
    "2afc" = "twoafc",
    "twoafc" = "twoafc",
    "3afc" = "threeafc",
    "threeafc" = "threeafc",
    "duotrio" = "duotrio",
    "duo" = "duotrio",
    "triangle" = "triangle",
    "tri" = "triangle",
    "tetrad" = "tetrad",
    "hexad" = "hexad",
    "anota" = "anota",
    "samediff" = "samediff",
    "samedifferent" = "samediff",
    "2ac" = "twoac",
    "twoac" = "twoac"
  )
  if (!key %in% names(aliases)) {
    stop(
      sprintf(
        "Unknown protocol '%s'. Supported protocols: %s.",
        protocol,
        paste(c(.PROTOCOLS_1D, .PROTOCOLS_2D), collapse = ", ")
      ),
      call. = FALSE
    )
  }
  unname(aliases[[key]])
}

#' @noRd
.load_chebyshev_data <- function() {
  if (!is.null(.sensbayes_env$chebyshev)) {
    return(.sensbayes_env$chebyshev)
  }
  path <- system.file("extdata", "chebyshev_coeffs.json", package = "sensBayes")
  if (!nzchar(path) || !file.exists(path)) {
    stop("Could not locate packaged inst/extdata/chebyshev_coeffs.json.", call. = FALSE)
  }
  parsed <- jsonlite::fromJSON(path, simplifyVector = TRUE)
  .sensbayes_env$chebyshev <- parsed
  parsed
}

.validate_dim <- function(dim, protocol = NULL) {
  if (!is.numeric(dim) || length(dim) != 1L || !is.null(base::dim(dim)) ||
      !is.finite(dim) || !dim %in% 1:3) {
    stop("`dim` must be a whole numeric or integer scalar in {1, 2, 3}.", call. = FALSE)
  }
  if (dim != 1 && !is.null(protocol)) {
    if (protocol == "hexad") stop("Multidimensional hexad is not yet supported.", call. = FALSE)
    if (!protocol %in% c("triangle", "duotrio", "tetrad", "samediff")) {
      stop(sprintf("Protocol '%s' is single-axis and requires dim=1.", protocol), call. = FALSE)
    }
  }
  as.integer(dim)
}

.dimension_metadata <- function(dim, protocols) {
  if (!isTRUE(dim > 1L)) return(list())
  result <- list(dim = dim)
  if ("tetrad" %in% protocols) {
    result$decision_rule <- "Summed squared distances (maximum pair-centroid separation)."
  }
  result
}

.dimension_note <- function(dim, protocols) {
  if (!isTRUE(dim > 1L)) return("")
  text <- sprintf(" This model uses %d sensory dimensions.", dim)
  if ("tetrad" %in% protocols) {
    text <- paste0(text, " For Tetrad it minimizes summed squared distances, ",
                   "which maximizes the separation between pair centroids.")
  } else if ("samediff" %in% protocols) {
    text <- paste0(text, " It calls a pair the same when distance < tau.")
  }
  text
}

#' Get a Psychometric Chebyshev Specification
#'
#' @param protocol Character string naming a discrimination protocol.
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid. Dimensions
#'   2 and 3 support Tetrad, Triangle, and Duo-Trio.
#' @return A list containing the coefficients, domain and exponential tail.
#'   For dimensions 2 and 3, coefficients approximate the log failure probability.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' spec <- get_surrogate_spec("triangle")
#' spec$p_guess
#' spec_2d <- get_surrogate_spec("tetrad", dim = 2L)
#' length(spec_2d$coeffs)
#' @export
get_surrogate_spec <- function(protocol, dim = 1L) {
  canon <- normalize_protocol(protocol)
  dim <- .validate_dim(dim, canon)
  if (dim == 1L && !canon %in% .CHEBYSHEV_PROTOCOLS) {
    stop(sprintf("Protocol '%s' is not a Chebyshev protocol.", protocol), call. = FALSE)
  }
  data <- .load_chebyshev_data()
  raw <- if (dim == 1L) data$protocols[[canon]] else data$multidimensional[[canon]][[as.character(dim)]]
  if (is.null(raw)) {
    stop(sprintf("Protocol '%s' has no Chebyshev surrogate for dim=%d.", canon, dim), call. = FALSE)
  }
  spec <- list(
    name = canon,
    p_guess = as.numeric(raw$p_guess),
    domain_low = as.numeric(raw$domain[1L]),
    domain_high = as.numeric(raw$domain[2L]),
    p_max = as.numeric(raw$p_max),
    deriv_max = as.numeric(raw$deriv_max),
    tail_rate = as.numeric(raw$tail_rate),
    coeffs = as.numeric(raw$coeffs)
  )
  if (dim > 1L) spec$log_q_max <- raw$log_q_max
  spec
}

.get_surrogate_spec <- get_surrogate_spec

#' Return chance guessing probability for a 1D protocol
#'
#' @param protocol Character string naming a 1D discrimination protocol.
#' @return Numeric chance guessing probability `p_guess`.
#' @examples
#' p_guess("triangle")
#' p_guess("2-AFC")
#' @export
p_guess <- function(protocol) {
  canon <- normalize_protocol(protocol)
  if (canon %in% c("twoafc", "duotrio")) return(0.5)
  if (canon %in% c("triangle", "threeafc", "tetrad")) return(1 / 3)
  if (canon == "hexad") return(0.1)
  stop(sprintf("Protocol '%s' is a 2D protocol without a single p_guess.", protocol), call. = FALSE)
}

#' @noRd
.clenshaw_vec <- function(d_prime, coeffs, dom_lo = 0, dom_hi = 8) {
  t <- (2 * d_prime - (dom_lo + dom_hi)) / (dom_hi - dom_lo)
  two_t <- 2 * t
  b_next <- numeric(length(t))
  b_next2 <- numeric(length(t))
  k_max <- length(coeffs)
  for (idx in seq.int(k_max, 2L, by = -1L)) {
    b_cur <- coeffs[idx] + two_t * b_next - b_next2
    b_next2 <- b_next
    b_next <- b_cur
  }
  coeffs[1L] + t * b_next - b_next2
}

.multidim_log_failure <- function(d, protocol, dim) {
  spec <- get_surrogate_spec(protocol, dim)
  inside <- .clenshaw_vec(pmin(pmax(d, 0), spec$domain_high), spec$coeffs,
                          spec$domain_low, spec$domain_high)
  tail <- spec$log_q_max - spec$tail_rate * pmax(d - spec$domain_high, 0)
  chance <- log1p(-spec$p_guess)
  ifelse(d <= 0, chance, pmin(ifelse(d <= spec$domain_high, inside, tail), chance))
}

#' Evaluate Psychometric Probability Psi(d')
#'
#' Evaluates the Thurstonian psychometric function `Psi(d')` for any supported
#' 1D protocol using exact closed forms (`twoAFC`, `duotrio`) or degree-32
#' Chebyshev surrogates (`triangle`, `threeAFC`, `tetrad`, `hexad`) on `[0, 8]`
#' with a C1-smooth exponential tail approaching `1.0` for `d' > 8`.
#'
#' @param d_prime Numeric vector of sensitivity values `d'`.
#' @param protocol Character string naming a 1D protocol (accepts `sensR`
#'   camelCase names such as `"twoAFC"` / `"threeAFC"` and aliases such as
#'   `"2-AFC"` / `"3-AFC"`).
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid. Dimensions
#'   2 and 3 support Tetrad, Triangle, and Duo-Trio.
#' @return Numeric vector of probabilities `Psi(d')`.
#' @importFrom stats pnorm
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' psi(c(0, 1, 2), "triangle")
#' psi(c(0, 1, 2), "tetrad", dim = 2L)
#' @export
psi <- function(d_prime, protocol, dim = 1L) {
  canon <- normalize_protocol(protocol)
  dim <- .validate_dim(dim, canon)
  d <- as.numeric(d_prime)
  if (dim != 1L && canon %in% .PROTOCOLS_1D) {
    return(ifelse(d <= 0, p_guess(canon), -expm1(.multidim_log_failure(d, canon, dim))))
  }
  d_pos <- pmax(d, 0)

  if (canon == "twoafc") {
    out <- ifelse(d <= 0, 0.5, stats::pnorm(d_pos * .INV_SQRT2))
    return(pmin(pmax(out, 0.5), 1))
  }
  if (canon == "duotrio") {
    p2 <- stats::pnorm(d_pos * .INV_SQRT2)
    p6 <- stats::pnorm(d_pos * .INV_SQRT6)
    val <- 1 - p2 - p6 + 2 * p2 * p6
    out <- ifelse(d <= 0, 0.5, val)
    return(pmin(pmax(out, 0.5), 1))
  }
  if (!canon %in% .CHEBYSHEV_PROTOCOLS) {
    stop(sprintf("`psi()` only supports 1D protocols, got '%s'.", protocol), call. = FALSE)
  }

  spec <- get_surrogate_spec(canon)
  d_clamped <- pmin(pmax(d_pos, spec$domain_low), spec$domain_high)
  p_cheb <- .clenshaw_vec(d_clamped, spec$coeffs, spec$domain_low, spec$domain_high)
  d_excess <- pmax(d_pos - spec$domain_high, 0)
  p_tail <- 1 - (1 - spec$p_max) * exp(-spec$tail_rate * d_excess)
  val <- ifelse(d_pos <= spec$domain_high, p_cheb, p_tail)
  out <- ifelse(d <= 0, spec$p_guess, val)
  pmin(pmax(out, spec$p_guess), 1)
}

#' Evaluate log(1 - Psi(d')) Stably at Large d'
#'
#' Computes `log(1 - Psi(d'))` directly in log-space for closed-form protocols
#' and via the analytic C1 tail `log(1 - p_max) - tail_rate * (d' - 8)` above
#' `d' = 8` for Chebyshev protocols, avoiding `-Inf` or `NaN` in log-likelihoods.
#'
#' @param d_prime Numeric vector of sensitivity values `d'`.
#' @param protocol Character string naming a 1D protocol.
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid. Dimensions
#'   2 and 3 support Tetrad, Triangle, and Duo-Trio.
#' @return Numeric vector of finite `log(1 - Psi(d'))` values.
#' @importFrom stats pnorm
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' log1m_psi(c(0, 1, 2, 10), "triangle")
#' @export
log1m_psi <- function(d_prime, protocol, dim = 1L) {
  canon <- normalize_protocol(protocol)
  dim <- .validate_dim(dim, canon)
  d <- as.numeric(d_prime)
  if (dim != 1L && canon %in% .PROTOCOLS_1D) return(.multidim_log_failure(d, canon, dim))
  d_pos <- pmax(d, 0)

  if (canon == "twoafc") {
    return(ifelse(d <= 0, log(0.5), stats::pnorm(-d_pos * .INV_SQRT2, log.p = TRUE)))
  }
  if (canon == "duotrio") {
    lt1 <- stats::pnorm(d_pos * .INV_SQRT2, log.p = TRUE) +
      stats::pnorm(-d_pos * .INV_SQRT6, log.p = TRUE)
    lt2 <- stats::pnorm(-d_pos * .INV_SQRT2, log.p = TRUE) +
      stats::pnorm(d_pos * .INV_SQRT6, log.p = TRUE)
    m <- pmax(lt1, lt2)
    valid <- is.finite(m)
    val <- m
    val[valid] <- m[valid] + log(exp(lt1[valid] - m[valid]) + exp(lt2[valid] - m[valid]))
    return(ifelse(d <= 0, log(0.5), val))
  }
  if (!canon %in% .CHEBYSHEV_PROTOCOLS) {
    stop(sprintf("`log1m_psi()` only supports 1D protocols, got '%s'.", protocol), call. = FALSE)
  }

  spec <- get_surrogate_spec(canon)
  d_clamped <- pmin(pmax(d_pos, spec$domain_low), spec$domain_high)
  p_cheb <- .clenshaw_vec(d_clamped, spec$coeffs, spec$domain_low, spec$domain_high)
  log1m_int <- log(pmax(1 - p_cheb, 1e-300))
  d_excess <- pmax(d_pos - spec$domain_high, 0)
  log1m_tail <- log(1 - spec$p_max) - spec$tail_rate * d_excess
  val <- ifelse(d_pos <= spec$domain_high, log1m_int, log1m_tail)
  ifelse(d <= 0, log(1 - spec$p_guess), val)
}
