# Tier 1 exact deterministic Bayesian inference via vectorized mode-centered
# adaptive composite Gauss-Legendre quadrature (pure base R, zero C++).

.GOLDEN_RATIO <- 0.5 * (sqrt(5) - 1)

# Cubic Hermite CDF evaluation & inversion (matches Python sensbayes/results.py).
.interp_cdf_hermite <- function(x_val, grid, pdf, cdf) {
  n <- length(grid)
  if (x_val <= grid[1L]) return(0)
  if (x_val >= grid[n]) return(1)
  idx <- findInterval(x_val, grid)
  if (idx < 1L) idx <- 1L
  if (idx >= n) idx <- n - 1L
  x0 <- grid[idx]
  x1 <- grid[idx + 1L]
  h <- x1 - x0
  if (h <= 0) return(cdf[idx])
  t <- (x_val - x0) / h
  t2 <- t * t
  t3 <- t2 * t
  val <- (2 * t3 - 3 * t2 + 1) * cdf[idx] +
    (t3 - 2 * t2 + t) * h * pdf[idx] +
    (-2 * t3 + 3 * t2) * cdf[idx + 1L] +
    (t3 - t2) * h * pdf[idx + 1L]
  min(max(val, cdf[idx]), cdf[idx + 1L])
}

.invert_cdf_and_pdf_hermite <- function(target_p, grid, pdf, cdf, index = NULL) {
  n <- length(grid)
  if (target_p <= 0) return(c(grid[1L], pdf[1L]))
  if (target_p >= 1) return(c(grid[n], pdf[n]))
  idx <- if (is.null(index)) findInterval(target_p, cdf) else index
  if (idx < 1L) idx <- 1L
  if (idx >= n) idx <- n - 1L
  x0 <- grid[idx]
  x1 <- grid[idx + 1L]
  f0 <- cdf[idx]
  f1 <- cdf[idx + 1L]
  d0 <- pdf[idx]
  d1 <- pdf[idx + 1L]
  h <- x1 - x0
  if (h <= 0 || f1 <= f0) return(c(x0, d0))

  t_lo <- 0
  t_hi <- 1
  t <- min(max((target_p - f0) / (f1 - f0), 0), 1)
  deriv <- 0.5 * h * (d0 + d1)
  for (iter in seq_len(12L)) {
    t2 <- t * t
    t3 <- t2 * t
    val <- (2 * t3 - 3 * t2 + 1) * f0 +
      (t3 - 2 * t2 + t) * h * d0 +
      (-2 * t3 + 3 * t2) * f1 +
      (t3 - t2) * h * d1
    deriv <- (6 * t2 - 6 * t) * f0 +
      (3 * t2 - 4 * t + 1) * h * d0 +
      (-6 * t2 + 6 * t) * f1 +
      (3 * t2 - 2 * t) * h * d1
    err <- val - target_p
    if (abs(err) < 1e-13) break
    if (err < 0) t_lo <- t else t_hi <- t
    if (deriv > 1e-15) {
      t_new <- t - err / deriv
      t <- if (t_new > t_lo && t_new < t_hi) t_new else 0.5 * (t_lo + t_hi)
    } else {
      t <- 0.5 * (t_lo + t_hi)
    }
  }
  c(x0 + t * h, deriv / h)
}

# Project the component's CDF and its Hermite derivative onto the mixture grid.
.project_marginal <- function(x, right, grid, pdf, cdf) {
  n <- length(grid)
  i <- pmax(1L, pmin(n - 1L, findInterval(x, grid)))
  h <- grid[i + 1L] - grid[i]
  t <- pmin(1, pmax(0, (x - grid[i]) / h))
  t2 <- t * t
  t3 <- t2 * t
  f0 <- cdf[i]
  change <- cdf[i + 1L] - f0
  d0 <- pdf[i]
  d1 <- pdf[i + 1L]
  value <- f0 + (3 * t2 - 2 * t3) * change +
    (t3 - 2 * t2 + t) * h * d0 + (t3 - t2) * h * d1
  density <- pmax(0, 6 * t * (1 - t) * change / h +
                    (3 * t2 - 4 * t + 1) * d0 + (3 * t2 - 2 * t) * d1)
  flat <- change == 0
  density[flat] <- (1 - t[flat]) * d0[flat] + t[flat] * d1[flat]
  value <- pmin(cdf[i + 1L], pmax(f0, value))
  value[x <= grid[1L]] <- 0
  value[x >= grid[n]] <- 1
  density[x < grid[1L] | (x == grid[1L] & !right) |
            x > grid[n] | (x == grid[n] & right)] <- 0
  list(cdf = value, pdf = density)
}

.inverse_cdf_vec <- function(p, grid, pdf, cdf, right) {
  n <- length(grid)
  index <- findInterval(p, cdf)
  edge <- if (right) index else n - findInterval(-p, -rev(cdf)) + 1L
  edge <- pmin(n, pmax(1L, edge))
  exact <- cdf[edge] == p
  i <- pmax(1L, pmin(n - 1L, index))
  h <- grid[i + 1L] - grid[i]
  f0 <- cdf[i]
  f1 <- cdf[i + 1L]
  d0 <- pdf[i]
  d1 <- pdf[i + 1L]
  active <- !exact & h > 0 & f1 > f0
  t <- deriv <- numeric(length(p))
  t[active] <- (p[active] - f0[active]) / (f1[active] - f0[active])
  lo <- numeric(length(p))
  hi <- rep(1, length(p))
  for (iteration in seq_len(14L)) {
    j <- which(active)
    if (!length(j)) break
    tj <- t[j]
    t2 <- tj * tj
    t3 <- t2 * tj
    value <- (2 * t3 - 3 * t2 + 1) * f0[j] +
      (t3 - 2 * t2 + tj) * h[j] * d0[j] +
      (-2 * t3 + 3 * t2) * f1[j] + (t3 - t2) * h[j] * d1[j]
    deriv[j] <- (6 * t2 - 6 * tj) * f0[j] +
      (3 * t2 - 4 * tj + 1) * h[j] * d0[j] +
      (-6 * t2 + 6 * tj) * f1[j] + (3 * t2 - 2 * tj) * h[j] * d1[j]
    err <- value - p[j]
    active[j] <- abs(err) >= 1e-13
    k <- j[active[j]]
    delta <- err[active[j]]
    left <- delta < 0
    lo[k[left]] <- t[k[left]]
    hi[k[!left]] <- t[k[!left]]
    updated <- t[k] - delta / ifelse(deriv[k] > 1e-15, deriv[k], Inf)
    t[k] <- ifelse(deriv[k] > 1e-15 & updated > lo[k] & updated < hi[k],
                   updated, 0.5 * (lo[k] + hi[k]))
  }
  location <- grid[i] + t * h
  density <- deriv / pmax(h, .Machine$double.xmin)
  location[exact] <- grid[edge[exact]]
  density[exact] <- pdf[edge[exact]]
  list(x = location, density = density)
}

# An equal-CDF run represents a range of valid inverses. For the
# shortest interval use its right edge for the lower endpoint and vice versa.
.one_sided_inverse <- function(p, grid, pdf, cdf, right) {
  n <- length(cdf)
  if (p == cdf[1L] && (!right || cdf[2L] > p)) return(c(grid[1L], pdf[1L]))
  if (p == cdf[n] && (right || cdf[n - 1L] < p)) return(c(grid[n], pdf[n]))
  edge <- findInterval(p, cdf)
  if (edge > 0L && cdf[edge] == p) {
    if (!right && edge > 1L && cdf[edge - 1L] == p) {
      edge <- findInterval(p, cdf, left.open = TRUE) + 1L
    }
    return(c(grid[edge], pdf[edge]))
  }
  .invert_cdf_and_pdf_hermite(p, grid, pdf, cdf, index = edge)
}

.hdi_from_grid <- function(grid, pdf, cdf, prob = 0.95) {
  if (!is.numeric(prob) || length(prob) != 1L || !is.finite(prob) || prob <= 0 || prob >= 1) {
    stop("`prob` must be strictly between 0 and 1.", call. = FALSE)
  }
  last <- 1 - prob
  if (last == 1) stop("HDI probability is below float64 CDF resolution.", call. = FALSE)
  # The atomic solver encodes sub-ULP mass at its lower support endpoint.
  if (length(grid) == 3L && cdf[1L] == 0 && cdf[2L] == 1 && cdf[3L] == 1 &&
      pdf[1L] > 0 && pdf[2L] == 0 && pdf[3L] == 0 && grid[2L] > grid[1L]) {
    midpoint <- grid[1L] + 0.5 * (grid[2L] - grid[1L])
    if (midpoint == grid[1L] || midpoint == grid[2L]) return(rep(grid[1L], 2L))
  }
  tolerance <- 1e-10 * max(pdf)
  changes <- diff(pdf)
  falling <- which(changes < -tolerance)
  rising <- which(changes > tolerance)
  flat <- which(diff(cdf) == 0 & cdf[-1L] > 0 & cdf[-1L] < 1)
  # A positive-width gap or a duplicated knot with a density jump can
  # make the width minimum occur away from the first density balance.
  span <- grid[flat + 1L] - grid[flat]
  gap_or_jump <- (span == 0 & changes[flat] != 0) |
    (span > 0 & ((cdf[flat] > 1e-12 & cdf[flat] < 1 - 1e-12) |
      (pdf[flat] == 0 & pdf[flat + 1L] == 0)))
  inverse <- function(p, right) .one_sided_inverse(p, grid, pdf, cdf, right)
  validate_width <- function(width) {
    if (any(!is.finite(width) | width <= 0)) {
      stop("HDI endpoints are unresolved at float64 resolution.", call. = FALSE)
    }
  }
  candidate <- function(p) {
    upper_p <- p + prob
    if (upper_p <= p) stop("HDI probability is below float64 CDF resolution.", call. = FALSE)
    lo <- inverse(p, TRUE)
    hi <- inverse(upper_p, FALSE)
    validate_width(hi[1L] - lo[1L])
    c(lo[1L], hi[1L], hi[2L] - lo[2L])
  }
  if (!any(gap_or_jump) && (!length(falling) || !length(rising) || min(falling) > max(rising))) {
    left <- candidate(0)
    if (left[3L] < -tolerance) return(left[1:2])
    # An equal-density shoulder can hide a shorter interval elsewhere.
    if (left[3L] > tolerance) {
      right <- candidate(last)
      if (right[3L] > tolerance) return(right[1:2])
      if (right[3L] < -tolerance) {
        balance <- function(p) candidate(p)[3L]
        p <- stats::uniroot(balance, c(0, last), f.lower = left[3L],
                            f.upper = right[3L], tol = 1e-13)$root
        return(candidate(p)[1:2])
      }
    }
  }
  knots <- sort(unique(c(seq(0, last, length.out = 257L),
                         pmin(cdf, last), pmax(cdf - prob, 0))))
  candidates <- function(p) {
    upper_p <- p + prob
    if (any(upper_p <= p)) stop("HDI probability is below float64 CDF resolution.", call. = FALSE)
    lo <- .inverse_cdf_vec(p, grid, pdf, cdf, TRUE)
    hi <- .inverse_cdf_vec(upper_p, grid, pdf, cdf, FALSE)
    width <- hi$x - lo$x
    validate_width(width)
    list(lo = lo$x, hi = hi$x, width = width, sign = hi$density - lo$density)
  }
  knots_result <- candidates(knots)
  widths <- knots_result$width
  shortest <- which.min(widths)
  # Keep the first position when intervals are equally short to float precision.
  rounding <- 4 * .Machine$double.eps * pmax(abs(knots_result$lo), abs(knots_result$hi),
    abs(knots_result$lo[shortest]), abs(knots_result$hi[shortest]))
  first <- which(widths <= widths[shortest] + rounding)[1L]
  best <- c(knots_result$lo[first], knots_result$hi[first])
  signs <- knots_result$sign
  interval <- function(p) candidate(p)[1:2]
  roots <- which(utils::head(signs, -1L) * utils::tail(signs, -1L) < 0)
  for (root in roots) {
    a <- knots[root]
    b <- knots[root + 1L]
    sign <- signs[root]
    for (iteration in seq_len(48L)) {
      mid <- (a + b) / 2
      if (mid <= a || mid >= b) break
      difference <- candidate(mid)[3L]
      if (difference * sign > 0) a <- mid else b <- mid
    }
    limits <- interval((a + b) / 2)
    if (diff(limits) + 1e-13 < diff(best)) best <- limits
  }
  # Refine local width minima as well as density roots, since a plateau
  # changes the available interval abruptly at either CDF knot.
  n <- length(knots)
  minima <- which(widths <= c(Inf, widths[-n]) & widths <= c(widths[-1L], Inf))
  minima <- utils::head(minima[order(widths[minima])], 4L)
  for (index in minima) {
    limits <- knots[c(max(1L, index - 1L), min(n, index + 1L))]
    optimum <- stats::optimize(function(p) diff(interval(p)), limits, tol = 1e-11)
    if (optimum$objective + 1e-13 < diff(best)) best <- interval(optimum$minimum)
  }
  best
}

.build_panels_asym <- function(lo, hi, mode, sigma_l, sigma_r, mult_in = 3, mult_out = 10, extra = numeric(0)) {
  span <- hi - lo
  m <- mode
  if (m - lo < 0.02 * sigma_l) m <- lo
  if (hi - m < 0.02 * sigma_r) m <- hi
  out_l <- m - mult_out * sigma_l
  if (m != hi && out_l > lo && (out_l - lo) < 1.5 * sigma_l && (m - mult_in * sigma_l) > lo) {
    out_l <- lo
  }
  out_r <- m + mult_out * sigma_r
  if (m != lo && out_r < hi && (hi - out_r) < 1.5 * sigma_r && (m + mult_in * sigma_r) < hi) {
    out_r <- hi
  }
  pts <- c(
    lo,
    if (m == hi) m - 20 * sigma_l,
    out_l,
    m - mult_in * sigma_l,
    m,
    m + mult_in * sigma_r,
    out_r,
    if (m == lo) m + 20 * sigma_r,
    extra,
    hi
  )
  pts <- sort(pmin(pmax(pts, lo), hi))
  tol <- max(1e-9 * span, 1e-12)
  out <- pts[1L]
  for (v in pts[-1L]) {
    if (v - out[length(out)] > tol) {
      out <- c(out, v)
    }
  }
  if (length(out) < 2L) {
    return(c(lo, hi))
  }
  out[1L] <- lo
  out[length(out)] <- hi
  out
}

.expand_gl_panels <- function(edges, gl_rule) {
  n_p <- length(edges) - 1L
  a <- edges[seq_len(n_p)]
  b <- edges[seq_len(n_p) + 1L]
  mid <- 0.5 * (a + b)
  half <- 0.5 * (b - a)
  x_mat <- outer(gl_rule$x, half, "*") + rep(mid, each = length(gl_rule$x))
  w_mat <- outer(gl_rule$w, half, "*")
  list(
    x = as.numeric(x_mat),
    w = as.numeric(w_mat),
    half = half,
    n_panels = n_p
  )
}

.spectral_cdf_from_panels <- function(pdf_int, edges, gl_rule) {
  m <- length(gl_rule$x)
  n_p <- length(edges) - 1L
  half <- 0.5 * (edges[seq_len(n_p) + 1L] - edges[seq_len(n_p)])
  P_mat <- matrix(pdf_int, nrow = m, ncol = n_p)
  local_cdf <- sweep(gl_rule$q %*% P_mat, 2L, half, "*")
  panel_masses <- colSums(sweep(P_mat, 1L, gl_rule$w, "*")) * half
  cum_base <- c(0, cumsum(panel_masses)[-n_p])
  cdf_int <- as.numeric(sweep(local_cdf, 2L, cum_base, "+"))
  cdf_int <- pmin(pmax(cdf_int, 0), 1)
  cdf <- c(0, cdf_int, 1)
  cummax(cdf)
}

.minimum_width <- function(lo, hi) {
  max(1e-12, 16 * .Machine$double.eps * max(1, abs(lo), abs(hi)))
}

.resolved_support <- function(bounds) {
  width <- diff(bounds)
  if (width <= 0) return(FALSE)
  if (width <= .minimum_width(bounds[1L], bounds[2L])) {
    stop("unresolved positive-width component on integration bounds.", call. = FALSE)
  }
  TRUE
}

.intersect_bounds <- function(bounds, prior, name, min_lower = NULL) {
  if (!is.numeric(bounds) || length(bounds) != 2L || any(!is.finite(bounds)) ||
      bounds[1L] >= bounds[2L]) {
    stop(sprintf("`%s` must be a finite length-2 numeric vector with lo < hi.", name), call. = FALSE)
  }
  lo <- as.numeric(bounds[1L])
  hi <- as.numeric(bounds[2L])
  if (!is.null(min_lower) && lo < min_lower) {
    stop(sprintf("`%s` lower bound must be >= %g, got %g.", name, min_lower, lo), call. = FALSE)
  }
  eff_lo <- if (is.finite(prior$lower)) max(lo, prior$lower) else lo
  eff_hi <- if (is.finite(prior$upper)) min(hi, prior$upper) else hi
  if (!is.null(min_lower)) {
    eff_lo <- max(eff_lo, min_lower)
  }
  if (!is.finite(eff_lo) || !is.finite(eff_hi) || eff_lo >= eff_hi) {
    stop(
      sprintf(
        "Prior support [%g, %g] has empty intersection with `%s` = [%g, %g].",
        prior$lower, prior$upper, name, lo, hi
      ),
      call. = FALSE
    )
  }
  width <- eff_hi - eff_lo
  minimum <- .minimum_width(eff_lo, eff_hi)
  if (!is.finite(width) || width <= minimum) {
    stop(sprintf("`%s` integration width must be greater than %g.", name, minimum), call. = FALSE)
  }
  c(eff_lo, eff_hi)
}

.quadrature_prior <- function(prior, bounds) {
  if (prior$family == "half_normal") prior$loc <- 0
  if (prior$family %in% c("normal", "truncated_normal") ||
      (prior$family == "half_normal" && bounds[1L] > 0)) {
    endpoint <- min(max(prior$loc, bounds[1L]), bounds[2L])
    if (endpoint != prior$loc &&
        !(prior$loc < bounds[1L] && bounds[1L] > 1e4 * max(1, diff(bounds)))) {
      # Use a lower bound on the spacing to the next representable interior value.
      min_positive <- .Machine$double.xmin * .Machine$double.eps
      spacing <- max(min_positive, abs(endpoint) * (.Machine$double.eps / 2))
      step <- spacing / prior$scale
      distance <- abs(prior$loc - endpoint) / prior$scale
      if (!is.finite(distance) || step * (distance + 0.5 * step) > -log(min_positive)) {
        stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
      }
    }
    prior$family <- "truncated_normal"
    prior$lower <- bounds[1L]
    prior$upper <- bounds[2L]
  }
  prior
}

.narrow_prior_edges <- function(prior, bounds) {
  if (prior$family == "uniform") return(numeric())
  loc <- .prior_location(prior)
  center <- min(max(loc, bounds[1L]), bounds[2L])
  width <- prior$scale / max(1, abs(loc - center) / prior$scale)
  if (width >= 1e-3 * diff(bounds)) return(numeric())
  .prior_support_edges(prior, bounds)
}

.warn_truncation <- function(prior, bounds, name) {
  mass <- .prior_mass_outside(bounds, prior)
  if (mass > 1e-3) {
    warning(
      sprintf("%s prior has %.2f%% mass outside integration bounds [%g, %g].",
              name, 100 * mass, bounds[1L], bounds[2L]),
      call. = FALSE
    )
  }
}

.solve_1d_grid <- function(k, n, canon, d_prior, lo, hi, dim = 1L) {
  d_prior <- .quadrature_prior(d_prior, c(lo, hi))
  log_post_vec <- function(d) {
    lp <- .log_prior_vec(d, d_prior)
    p <- psi(d, canon, dim)
    l1m <- log1m_psi(d, canon, dim)
    ll <- numeric(length(d))
    if (k > 0L) ll <- ll + k * log(pmax(p, 1e-300))
    if (n - k > 0L) ll <- ll + (n - k) * l1m
    lp + ll
  }

  span <- hi - lo
  # 3-pass vectorized zoom to locate posterior mode cleanly on arbitrary bounded domains.
  g1 <- seq(lo, hi, length.out = 65L)
  lp1 <- log_post_vec(g1)
  if (!is.finite(max(lp1))) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }
  lp_lo <- lp1[1L]
  lp_hi <- lp1[65L]
  i1 <- which.max(lp1)
  step1 <- span / 64
  a2 <- max(lo, g1[i1] - step1)
  b2 <- min(hi, g1[i1] + step1)
  g2 <- seq(a2, b2, length.out = 33L)
  lp2 <- log_post_vec(g2)
  i2 <- which.max(lp2)
  step2 <- (b2 - a2) / 32
  a3 <- max(lo, g2[i2] - step2)
  b3 <- min(hi, g2[i2] + step2)
  g3 <- seq(a3, b3, length.out = 33L)
  lp3 <- log_post_vec(g3)
  i3 <- which.max(lp3)
  mode <- g3[i3]
  lp_mode <- lp3[i3]
  if (lp_lo >= lp_mode) {
    mode <- lo
    lp_mode <- lp_lo
  }
  if (lp_hi > lp_mode) {
    mode <- hi
    lp_mode <- lp_hi
  }

  # Local curvature + 2-point drop check (vectorized), falling back to 2-pass
  # vectorized 9-point zoom (zero scalar loops) for boundary or flat modes.
  sigma_l <- -1
  sigma_r <- -1
  h <- min(1e-4 * span, 1e-4)
  if (mode > lo + 2 * h && mode < hi - 2 * h) {
    v_h <- log_post_vec(c(mode - h, mode + h))
    d2 <- (v_h[2L] - 2 * lp_mode + v_h[1L]) / (h * h)
    if (is.finite(d2) && d2 < -1e-3) {
      s_est <- 1 / sqrt(-d2)
      xl <- max(lo, mode - 2 * s_est)
      xr <- min(hi, mode + 2 * s_est)
      v_lr <- log_post_vec(c(xl, xr))
      if (xl <= lo + 1e-12 * span) {
        if (lp_mode - lp_lo <= 2) sigma_l <- mode - lo
      } else {
        drop_l <- lp_mode - v_lr[1L]
        if (drop_l > 0.35 && drop_l < 12) sigma_l <- (mode - xl) / sqrt(2 * drop_l)
      }
      if (xr >= hi - 1e-12 * span) {
        if (lp_mode - lp_hi <= 2) sigma_r <- hi - mode
      } else {
        drop_r <- lp_mode - v_lr[2L]
        if (drop_r > 0.35 && drop_r < 12) sigma_r <- (xr - mode) / sqrt(2 * drop_r)
      }
    }
  }

  target_lp <- lp_mode - 2
  if (sigma_l <= 0) {
    if (mode <= lo + 1e-12 * span) {
      sigma_l <- span
    } else if (lp_lo >= target_lp) {
      sigma_l <- mode - lo
    } else {
      # Bracket from g1 then 2 vectorized 17-point zooms (~4e-5 relative accuracy).
      below <- which(g1 < mode & lp1 < target_lp)
      bl <- if (length(below) > 0L) g1[max(below)] else lo
      bh <- if (length(below) > 0L) min(mode, g1[max(below)] + step1) else mode
      for (pass in 1L:2L) {
        zg <- seq(bl, bh, length.out = 17L)
        zv <- log_post_vec(zg)
        idx_b <- which(zv < target_lp)
        if (length(idx_b) == 0L) break
        k_b <- max(idx_b)
        bl <- zg[k_b]
        bh <- if (k_b < 17L) zg[k_b + 1L] else bh
      }
      sigma_l <- 0.5 * (mode - 0.5 * (bl + bh))
    }
  }
  sigma_l <- max(sigma_l, 1e-6 * span)

  if (sigma_r <= 0) {
    if (mode >= hi - 1e-12 * span) {
      sigma_r <- span
    } else if (lp_hi >= target_lp) {
      sigma_r <- hi - mode
    } else {
      below <- which(g1 > mode & lp1 < target_lp)
      bh <- if (length(below) > 0L) g1[min(below)] else hi
      bl <- if (length(below) > 0L) max(mode, g1[min(below)] - step1) else mode
      for (pass in 1L:2L) {
        zg <- seq(bl, bh, length.out = 17L)
        zv <- log_post_vec(zg)
        idx_b <- which(zv < target_lp)
        if (length(idx_b) == 0L) break
        k_b <- min(idx_b)
        bh <- zg[k_b]
        bl <- if (k_b > 1L) zg[k_b - 1L] else bl
      }
      sigma_r <- 0.5 * (0.5 * (bl + bh) - mode)
    }
  }
  sigma_r <- max(sigma_r, 1e-6 * span)

  if (d_prior$family != "uniform") {
    center <- min(max(d_prior$loc, lo), hi)
    width <- d_prior$scale / max(1, abs(d_prior$loc - center) / d_prior$scale)
    spacing <- 2^(floor(log2(lo)) - 52)
    if (center == lo && lo > 1e4 * max(1, span) && width < spacing) {
      probe <- min(hi, lo + 256 * spacing)
      resolved <- min(width, (probe - lo) / max(1, lp_lo - log_post_vec(probe)))
      if (resolved <= 0) stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
      return(list(grid = c(lo, lo + spacing, hi), weights = c(resolved, 0, 0),
                  pdf = c(1 / resolved, 0, 0), cdf = c(0, 1, 1), mean = lo,
                  sd = resolved, log_kernel = log(resolved), likelihood_anchor = lp_lo))
    }
  } else width <- span

  gl <- .sensbayes_env$gl24
  edges <- .build_panels_asym(lo, hi, mode, sigma_l, sigma_r, mult_in = 3, mult_out = 10)
  if (width < 1e-3 * span) {
    edges <- sort(unique(c(edges, .prior_support_edges(d_prior, c(lo, hi)))))
  }
  if (width < 1e-2 * span && (center == lo || center == hi)) {
    # Retain the scan cuts to resolve a secondary interior mode.
    scan <- g1[-c(1L, length(g1))]
    gap <- abs(outer(scan, edges, "-"))
    keep <- rowSums(gap <= max(1e-12, 1e-10 * span)) == 0L
    edges <- sort(c(edges, scan[keep]))
  }
  pan <- .expand_gl_panels(edges, gl)

  grid <- c(lo, pan$x, hi)
  weights <- c(0, pan$w, 0)
  log_p <- log_post_vec(grid)
  max_lp <- max(log_p)
  if (!is.finite(max_lp) || max_lp <= -1e299) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }
  unnorm <- exp(log_p - max_lp)
  z_norm <- sum(weights * unnorm)
  if (!is.finite(z_norm) || z_norm <= 0) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }
  pdf <- unnorm / z_norm
  pdf_int <- pdf[2L:(length(pdf) - 1L)]

  mean_val <- lo + sum(pan$w * (pan$x - lo) * pdf_int)
  var_val <- sum(pan$w * (pan$x - mean_val)^2 * pdf_int)
  sd_val <- sqrt(max(var_val, 0))
  cdf <- .spectral_cdf_from_panels(pdf_int, edges, gl)

  list(
    grid = grid,
    weights = weights,
    pdf = pdf,
    cdf = cdf,
    mean = mean_val,
    sd = sd_val,
    log_kernel = max_lp + log(z_norm)
  )
}

.pnorm <- stats::pnorm
.qnorm <- stats::qnorm
.pchisq <- stats::pchisq

# Element-wise Phi(z2) - Phi(z1) avoiding catastrophic cancellation near 1.
.norm_diff_mat <- function(z1, z2) {
  out <- .pnorm(z2) - .pnorm(z1)
  pos <- z1 > 0
  if (any(pos)) {
    out[pos] <- .pnorm(-z1[pos]) - .pnorm(-z2[pos])
  }
  out[out < 0] <- 0
  out
}

# Element-wise 2D log-likelihood + tau log-prior on (nd x nt) tau_mat with column-major d_vec recycling.
.cond_tau_log_post_mat <- function(d_vec, tau_mat, canon, c0, c1, c2, c3, t_prior) {
  nr <- length(d_vec)
  nc <- ncol(tau_mat)
  ll <- matrix(0, nrow = nr, ncol = nc)

  if (canon == "anota") {
    dm <- d_vec - tau_mat
    if (c0 > 0L) ll <- ll + c0 * .pnorm(dm, log.p = TRUE)
    if (c1 > 0L) ll <- ll + c1 * .pnorm(-dm, log.p = TRUE)
    if (c2 > 0L) ll <- ll + c2 * .pnorm(-tau_mat, log.p = TRUE)
    if (c3 > 0L) ll <- ll + c3 * .pnorm(tau_mat, log.p = TRUE)
  } else if (canon == "samediff") {
    tau_s <- tau_mat * .INV_SQRT2
    if (c0 > 0L || c1 > 0L) {
      pz <- .pnorm(tau_s)
      if (c0 > 0L) {
        p_ss <- 2 * pz - 1
        if (min(tau_mat) < 1e-4) {
          small_t <- tau_mat < 1e-4
          ts_m <- tau_mat[small_t]
          p_ss[small_t] <- .pchisq(0.5 * ts_m * ts_m, df = 1)
        }
        p_ss[p_ss < 1e-300] <- 1e-300
        ll <- ll + c0 * log(p_ss)
      }
      if (c1 > 0L) {
        q_ss <- 2 * (1 - pz)
        if (max(tau_s) > 5) {
          hi_m <- tau_s > 5
          q_ss[hi_m] <- 2 * .pnorm(-tau_s[hi_m])
        }
        q_ss[q_ss < 1e-300] <- 1e-300
        ll <- ll + c1 * log(q_ss)
      }
    }
    if (c2 > 0L || c3 > 0L) {
      z1 <- (-tau_mat - d_vec) * .INV_SQRT2
      z2 <- (tau_mat - d_vec) * .INV_SQRT2
      # For samediff (d >= 0, tau > 0): z1 < 0 always and z2 <= 5 / sqrt(2) < 4,
      # so pnorm(z1) and pnorm(z2) suffer zero cancellation near 1.
      p1 <- .pnorm(z1)
      p2 <- .pnorm(z2)
      if (c2 > 0L) {
        p_sd <- p2 - p1
        if (max(z1) > 0) {
          pos <- z1 > 0
          p_sd[pos] <- .pnorm(-z1[pos]) - .pnorm(-z2[pos])
        }
        p_sd[p_sd < 1e-300] <- 1e-300
        ll <- ll + c2 * log(p_sd)
      }
      if (c3 > 0L) {
        q_sd <- p1 + (1 - p2)
        if (max(z2) > 5) {
          hi2 <- z2 > 5
          q_sd[hi2] <- p1[hi2] + .pnorm(-z2[hi2])
        }
        q_sd[q_sd < 1e-300] <- 1e-300
        ll <- ll + c3 * log(q_sd)
      }
    }
  } else {
    z1 <- (-tau_mat - d_vec) * .INV_SQRT2
    z2 <- (tau_mat - d_vec) * .INV_SQRT2
    p1 <- .pnorm(z1)
    p2 <- .pnorm(-z2)
    if (c0 > 0L) {
      p1_c <- p1
      p1_c[p1_c < 1e-300] <- 1e-300
      lp1 <- log(p1_c)
      if (min(z1) < -5) {
        lo1 <- z1 < -5
        lp1[lo1] <- .pnorm(z1[lo1], log.p = TRUE)
      }
      ll <- ll + c0 * lp1
    }
    if (c1 > 0L) {
      p_np <- 1 - p1 - p2
      if (max(p1 + p2) > 0.9) {
        tight <- (p1 + p2) > 0.9
        p_np[tight] <- .norm_diff_mat(z1[tight], z2[tight])
      }
      p_np[p_np < 1e-300] <- 1e-300
      ll <- ll + c1 * log(p_np)
    }
    if (c2 > 0L) {
      p2_c <- p2
      p2_c[p2_c < 1e-300] <- 1e-300
      lp2 <- log(p2_c)
      if (max(z2) > 5) {
        hi2 <- z2 > 5
        lp2[hi2] <- .pnorm(-z2[hi2], log.p = TRUE)
      }
      ll <- ll + c2 * lp2
    }
  }

  # Conditional nodes are already bounded. For the default near-zero
  # threshold, the centered Gaussian is a quadratic plus a constant.
  lp_t <- if (t_prior$family == "truncated_normal" && t_prior$loc == 0 &&
              t_prior$lower >= 0 && t_prior$lower <= 1e-5 && t_prior$scale >= 0.1) {
    -0.5 * (tau_mat / t_prior$scale)^2 + 0.5 * (t_prior$lower / t_prior$scale)^2
  } else .log_prior_vec(tau_mat, t_prior)
  out <- ll + lp_t
  out[!is.finite(out)] <- -Inf
  out
}

# Vectorized immediate neighbor brackets [a_g, b_g] around best_t from a candidate matrix.
.row_neighbor_brackets <- function(cand_mat, best_t, lo, hi, tol) {
  nr <- nrow(cand_mat)
  idx_r <- seq_len(nr)
  left_cand <- cand_mat
  left_cand[(best_t - cand_mat) <= tol] <- lo
  a_g <- left_cand[cbind(idx_r, max.col(left_cand, ties.method = "first"))]
  right_cand <- cand_mat
  right_cand[(cand_mat - best_t) <= tol] <- hi
  b_g <- right_cand[cbind(idx_r, max.col(-right_cand, ties.method = "first"))]
  list(a = a_g, b = b_g)
}

# Top-level helper for Step 4 conditional tau GL panel evaluation (avoids per-call JIT closure recompile).
.eval_tau_panels <- function(
    d_sub, pa_mat, pb_mat, tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior, compute_moments) {
  nr_s <- length(d_sub)
  n_p <- ncol(pa_mat)
  mid_m <- 0.5 * (pa_mat + pb_mat)
  half_m <- 0.5 * (pb_mat - pa_mat)
  half_m[(pb_mat - pa_mat) <= tol] <- 0
  col_rep <- rep(seq_len(n_p), each = m_t)
  mid_e <- mid_m[, col_rep, drop = FALSE]
  half_e <- half_m[, col_rep, drop = FALSE]
  gx_e <- rep(rep(gx, times = n_p), each = nr_s)
  gw_e <- rep(rep(gw, times = n_p), each = nr_s)
  tau_m <- mid_e + half_e * gx_e
  w_m <- half_e * gw_e
  lp_m <- .cond_tau_log_post_mat(d_sub, tau_m, canon, c0, c1, c2, c3, t_prior)
  lp_pos <- lp_m
  lp_pos[w_m <= 0] <- -Inf
  rm_s <- lp_pos[cbind(seq_len(nr_s), max.col(lp_pos, ties.method = "first"))]
  rm_finite <- rm_s
  rm_finite[!is.finite(rm_finite)] <- 0
  wt_m <- w_m * exp(lp_pos - rm_finite)
  s0_s <- rowSums(wt_m)
  if (compute_moments) {
    s1_s <- rowSums(wt_m * tau_m)
    s2_s <- rowSums(wt_m * (tau_m * tau_m))
  } else {
    s1_s <- numeric(nr_s)
    s2_s <- numeric(nr_s)
  }
  list(rm = rm_s, s0 = s0_s, s1 = s1_s, s2 = s2_s)
}

# Top-level helper to merge an extra conditional tau panel into (row_max, s0, s1, s2).
.merge_tau_panel <- function(
    state, rows, d_vec, pa_vec, pb_vec, tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior) {
  if (length(rows) == 0L) return(state)
  ex <- .eval_tau_panels(
    d_vec[rows], matrix(pa_vec, ncol = 1L), matrix(pb_vec, ncol = 1L),
    tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior, TRUE
  )
  ok_e <- (ex$s0 > 0) & is.finite(ex$rm) & (ex$rm > -1e299)
  if (!any(ok_e)) return(state)
  r_ok <- rows[ok_e]
  rm_e <- ex$rm[ok_e]
  old_rm <- state$rm[r_ok]
  new_max <- pmax.int(old_rm, rm_e)
  sc_old <- ifelse(old_rm > -1e299, exp(old_rm - new_max), 0)
  sc_new <- exp(rm_e - new_max)
  state$s0[r_ok] <- state$s0[r_ok] * sc_old + ex$s0[ok_e] * sc_new
  state$s1[r_ok] <- state$s1[r_ok] * sc_old + ex$s1[ok_e] * sc_new
  state$s2[r_ok] <- state$s2[r_ok] * sc_old + ex$s2[ok_e] * sc_new
  state$rm[r_ok] <- new_max
  state
}

# Top-level helper for outer d' 2-unit drop bracket check (avoids per-call JIT closure recompile).
.bracket_d_side <- function(is_left, d_vec_s, lp_vec_s, dm, lpm, d_lo, d_hi, d_span, lp_lo, lp_hi) {
  tgt <- lpm - 2
  if (is_left) {
    if (dm <= d_lo + 1e-12 * d_span) return(list(done = TRUE, width = d_span))
    if (lp_lo >= tgt) return(list(done = TRUE, width = dm - d_lo))
    idx_l <- which(d_vec_s < dm)
    below <- idx_l[lp_vec_s[idx_l] < tgt]
    if (length(below) == 0L) return(list(done = TRUE, width = dm - d_lo))
    kb <- max(below)
    x0 <- d_vec_s[kb]
    y0 <- lp_vec_s[kb]
    x1 <- d_vec_s[kb + 1L]
    y1 <- lp_vec_s[kb + 1L]
    if (x1 - x0 <= 0.70 * max(dm - x0, 1e-8) || x1 - x0 <= 1e-9 * d_span) {
      frac <- if (is.finite(y1) && is.finite(y0) && y1 > y0) {
        min(max((tgt - y0) / (y1 - y0), 0), 1)
      } else {
        0.5
      }
      return(list(done = TRUE, width = 0.5 * (dm - (x0 + frac * (x1 - x0)))))
    }
    return(list(done = FALSE, lo = x0, hi = x1))
  } else {
    if (dm >= d_hi - 1e-12 * d_span) return(list(done = TRUE, width = d_span))
    if (lp_hi >= tgt) return(list(done = TRUE, width = d_hi - dm))
    idx_r <- which(d_vec_s > dm)
    below <- idx_r[lp_vec_s[idx_r] < tgt]
    if (length(below) == 0L) return(list(done = TRUE, width = d_hi - dm))
    kb <- min(below)
    x1 <- d_vec_s[kb]
    y1 <- lp_vec_s[kb]
    x0 <- d_vec_s[kb - 1L]
    y0 <- lp_vec_s[kb - 1L]
    if (x1 - x0 <= 0.70 * max(x1 - dm, 1e-8) || x1 - x0 <= 1e-9 * d_span) {
      frac <- if (is.finite(y0) && is.finite(y1) && y0 > y1) {
        min(max((y0 - tgt) / (y0 - y1), 0), 1)
      } else {
        0.5
      }
      return(list(done = TRUE, width = 0.5 * ((x0 + frac * (x1 - x0)) - dm)))
    }
    return(list(done = FALSE, lo = x0, hi = x1))
  }
}

# Vectorized per-d' conditional adaptive tau integration in pure base R.
.eval_log_marg_d_vec <- function(
    d_vec, canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
    z_hint1, z_hint2, gl_t, compute_moments = FALSE) {
  nd <- length(d_vec)
  span <- t_hi - t_lo
  lpd <- .log_prior_vec(d_vec, d_prior)
  tol_nbr <- max(1e-12 * span, 1e-14)
  idx_nd <- seq_len(nd)

  # Step 1: Uniform scan + small-tau log probes + analytic ridge hints + prior center.
  base_t <- seq(t_lo, t_hi, length.out = 5L)
  if (canon != "anota" && t_lo < 0.1) {
    small_t <- t_lo + c(1e-4, 3e-3, 5e-2)
    small_t <- small_t[small_t < t_hi]
    base_t <- c(base_t, small_t)
  }
  if (t_prior$family %in% c("normal", "truncated_normal") &&
      t_prior$loc > t_lo && t_prior$loc < t_hi) {
    base_t <- c(base_t, t_prior$loc)
  }
  base_t <- sort(unique(c(t_lo, base_t, t_hi)))
  n_base <- length(base_t)

  if (canon == "anota") {
    c1_t <- d_vec - z_hint1
    c2_t <- rep(-z_hint2, nd)
    c3_t <- 0.5 * (c1_t + c2_t)
  } else if (canon == "samediff") {
    c1_t <- rep(z_hint1, nd)
    c2_t <- d_vec + z_hint2
    c3_t <- 0.5 * (c1_t + c2_t)
  } else {
    # twoac: z_hint1 = za, z_hint2 = zb
    c1_t <- rep(max(t_lo, 0.5 * (z_hint2 - z_hint1)), nd)
    c2_t <- d_vec + z_hint2
    c3_t <- -d_vec - z_hint1
  }

  cand_mat <- cbind(
    matrix(rep(base_t, each = nd), nrow = nd, ncol = n_base),
    pmin.int(pmax.int(c1_t, t_lo), t_hi),
    pmin.int(pmax.int(c2_t, t_lo), t_hi),
    pmin.int(pmax.int(c3_t, t_lo), t_hi)
  )
  lp_cand <- .cond_tau_log_post_mat(d_vec, cand_mat, canon, c0, c1, c2, c3, t_prior)
  lp_lo <- lp_cand[, 1L]
  lp_hi <- lp_cand[, n_base]
  best_j <- max.col(lp_cand, ties.method = "first")
  t_mode <- cand_mat[cbind(idx_nd, best_j)]
  lp_mode <- lp_cand[cbind(idx_nd, best_j)]
  valid <- is.finite(lp_mode) & is.finite(lpd)
  if (!all(valid)) {
    result <- list(log_marg = rep(-Inf, nd), tau_m1 = rep(t_lo, nd),
                   tau_m2 = rep(t_lo * t_lo, nd))
    if (any(valid)) {
      filtered <- .eval_log_marg_d_vec(
        d_vec[valid], canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
        z_hint1, z_hint2, gl_t, compute_moments
      )
      for (name in names(result)) result[[name]][valid] <- filtered[[name]]
    }
    return(result)
  }

  br <- .row_neighbor_brackets(cand_mat, t_mode, t_lo, t_hi, tol_nbr)
  a_g <- br$a
  b_g <- br$b

  # Step 2: Adaptive vectorized zoom + safeguarded Newton polish ONLY on active rows
  # until every row converges (fast on typical slices, exact on n=10,000 narrow ridges).
  d2_cache <- rep(NA_real_, nd)
  frac7 <- seq(0, 1, length.out = 7L)
  active <- idx_nd
  max_iter <- if (compute_moments) 12L else 7L
  grad_tol <- if (compute_moments) 3e-4 else 5e-3
  step_tol <- if (compute_moments) 0.10 else 0.30

  for (iter in seq_len(max_iter)) {
    tol_w <- pmax.int(1e-7 * span, 1e-7 * abs(t_mode[active]), 1e-10)
    at_bnd_done <- ((t_mode[active] <= t_lo + tol_nbr) & (b_g[active] - t_lo <= 2e-5 * span)) |
      ((t_mode[active] >= t_hi - tol_nbr) & (t_hi - a_g[active] <= 2e-5 * span))
    active <- active[((b_g[active] - a_g[active]) > tol_w) & !at_bnd_done]
    if (length(active) == 0L) break

    tm_a <- t_mode[active]
    ag_a <- a_g[active]
    bg_a <- b_g[active]
    is_int <- (tm_a - ag_a > 1e-11 * span) & (bg_a - tm_a > 1e-11 * span)

    need_zoom <- active[!is_int]
    if (any(is_int)) {
      idx_i <- active[is_int]
      tm_i <- t_mode[idx_i]
      lpm_i <- lp_mode[idx_i]
      h_i <- pmin.int(
        1e-5 * span,
        0.05 * (tm_i - a_g[idx_i]),
        0.05 * (b_g[idx_i] - tm_i),
        1e-5 * pmax.int(1, abs(tm_i))
      )
      fmp <- .cond_tau_log_post_mat(
        d_vec[idx_i], cbind(tm_i - h_i, tm_i + h_i), canon, c0, c1, c2, c3, t_prior
      )
      d1 <- (fmp[, 2L] - fmp[, 1L]) / (2 * h_i)
      d2 <- (fmp[, 2L] - 2 * lpm_i + fmp[, 1L]) / (h_i * h_i)
      ok_c <- is.finite(d2) & (d2 < -1e-6)
      s_est <- rep(NA_real_, length(idx_i))
      s_est[ok_c] <- 1 / sqrt(-d2[ok_c])
      conv <- ok_c & (abs(d1) * s_est < grad_tol) & (lpm_i >= fmp[, 1L]) & (lpm_i >= fmp[, 2L])
      d2_cache[idx_i[conv]] <- d2[conv]

      t_new <- rep(NA_real_, length(idx_i))
      t_new[ok_c] <- tm_i[ok_c] - d1[ok_c] / d2[ok_c]
      in_br <- ok_c & is.finite(t_new) & (t_new > a_g[idx_i]) & (t_new < b_g[idx_i]) &
        (abs(t_new - tm_i) > 1e-14 * pmax.int(1, abs(tm_i)))

      next_active_i <- integer(0)
      if (any(in_br)) {
        k_nb <- which(in_br)
        idx_nb <- idx_i[k_nb]
        tn_nb <- t_new[k_nb]
        lp_nb <- .cond_tau_log_post_mat(
          d_vec[idx_nb], matrix(tn_nb, ncol = 1L), canon, c0, c1, c2, c3, t_prior
        )[, 1L]
        imp <- lp_nb > lp_mode[idx_nb]
        go_r <- tn_nb > t_mode[idx_nb]
        if (any(imp & go_r)) a_g[idx_nb[imp & go_r]] <- t_mode[idx_nb[imp & go_r]]
        if (any(imp & !go_r)) b_g[idx_nb[imp & !go_r]] <- t_mode[idx_nb[imp & !go_r]]
        if (any(imp)) {
          t_mode[idx_nb[imp]] <- tn_nb[imp]
          lp_mode[idx_nb[imp]] <- lp_nb[imp]
        }
        if (any(!imp & go_r)) b_g[idx_nb[!imp & go_r]] <- tn_nb[!imp & go_r]
        if (any(!imp & !go_r)) a_g[idx_nb[!imp & !go_r]] <- tn_nb[!imp & !go_r]

        # Quadratic Newton convergence: a step < step_tol * s_est already lands within O(step_tol^2).
        step_small <- imp & (abs(tn_nb - tm_i[k_nb]) < step_tol * s_est[k_nb])
        if (any(step_small)) d2_cache[idx_nb[step_small]] <- d2[k_nb[step_small]]
        done_nb <- conv[k_nb] | step_small
        still_newton <- idx_nb[imp & !done_nb]
        fall_zoom <- idx_nb[!imp & !done_nb]
        next_active_i <- c(next_active_i, still_newton)
        need_zoom <- c(need_zoom, fall_zoom)
      }
      bad_newton <- idx_i[!conv & !in_br]
      need_zoom <- c(need_zoom, bad_newton)
    } else {
      next_active_i <- integer(0)
    }

    if (length(need_zoom) > 0L) {
      w_z <- b_g[need_zoom] - a_g[need_zoom]
      t_zoom <- cbind(outer(w_z, frac7, "*") + a_g[need_zoom], t_mode[need_zoom])
      lp_zoom <- cbind(
        .cond_tau_log_post_mat(
          d_vec[need_zoom], t_zoom[, 1L:7L, drop = FALSE], canon, c0, c1, c2, c3, t_prior
        ),
        lp_mode[need_zoom]
      )
      j_z <- max.col(lp_zoom, ties.method = "first")
      t_best_z <- t_zoom[cbind(seq_along(need_zoom), j_z)]
      lp_best_z <- lp_zoom[cbind(seq_along(need_zoom), j_z)]
      t_mode[need_zoom] <- t_best_z
      lp_mode[need_zoom] <- lp_best_z
      d2_cache[need_zoom] <- NA_real_
      br_z <- .row_neighbor_brackets(t_zoom, t_best_z, t_lo, t_hi, tol_nbr)
      a_g[need_zoom] <- br_z$a
      b_g[need_zoom] <- br_z$b
    }

    active <- c(next_active_i, need_zoom)
    if (length(active) == 0L) break
  }

  at_lo <- lp_lo >= lp_mode
  if (any(at_lo)) {
    t_mode[at_lo] <- t_lo
    lp_mode[at_lo] <- lp_lo[at_lo]
    d2_cache[at_lo] <- NA_real_
  }
  at_hi <- lp_hi > lp_mode
  if (any(at_hi)) {
    t_mode[at_hi] <- t_hi
    lp_mode[at_hi] <- lp_hi[at_hi]
    d2_cache[at_hi] <- NA_real_
  }

  # Step 3: Scale-aware curvature + 2-point drop verification with bracket-narrowed
  # vectorized 11-point zoom fallback (no Laplace shortcut!).
  st_l <- rep(-1, nd)
  st_r <- rep(-1, nd)
  bl_l_init <- rep(t_lo, nd)
  bh_l_init <- t_mode
  bl_r_init <- t_mode
  bh_r_init <- rep(t_hi, nd)

  interior <- (t_mode > t_lo + 1e-12 * span) & (t_mode < t_hi - 1e-12 * span)
  need_d2 <- which(interior & is.na(d2_cache))
  if (length(need_d2) > 0L) {
    tm_i <- t_mode[need_d2]
    lpm_i <- lp_mode[need_d2]
    h_i <- pmin.int(
      1e-5 * span, 0.05 * (tm_i - t_lo), 0.05 * (t_hi - tm_i),
      1e-5 * pmax.int(1, abs(tm_i))
    )
    fmp <- .cond_tau_log_post_mat(
      d_vec[need_d2], cbind(tm_i - h_i, tm_i + h_i), canon, c0, c1, c2, c3, t_prior
    )
    d2_v <- (fmp[, 2L] - 2 * lpm_i + fmp[, 1L]) / (h_i * h_i)
    ok_v <- is.finite(d2_v) & (d2_v < -1e-6)
    d2_cache[need_d2[ok_v]] <- d2_v[ok_v]
  }

  idx_ok <- which(interior & is.finite(d2_cache) & (d2_cache < -1e-6))
  if (length(idx_ok) > 0L) {
    s_est <- 1 / sqrt(-d2_cache[idx_ok])
    if (!compute_moments) {
      # Fast outer search: local curvature width is accurate enough for 8*st panels;
      # skewed/boundary rows (not in idx_ok) still go through bisection below.
      st_l[idx_ok] <- s_est
      st_r[idx_ok] <- s_est
    } else {
      tl <- pmax.int(t_lo, t_mode[idx_ok] - 2 * s_est)
      tr <- pmin.int(t_hi, t_mode[idx_ok] + 2 * s_est)
      f_lr <- .cond_tau_log_post_mat(
        d_vec[idx_ok], cbind(tl, tr), canon, c0, c1, c2, c3, t_prior
      )
      drop_l <- lp_mode[idx_ok] - f_lr[, 1L]
      drop_r <- lp_mode[idx_ok] - f_lr[, 2L]

      hit_lo <- tl <= t_lo + 1e-12 * span
      good_l <- (!hit_lo) & is.finite(drop_l) & (drop_l > 0.35) & (drop_l < 12)
      st_l[idx_ok[good_l]] <- (t_mode[idx_ok[good_l]] - tl[good_l]) / sqrt(2 * drop_l[good_l])
      flat_lo <- hit_lo & (lp_mode[idx_ok] - lp_lo[idx_ok] <= 2)
      st_l[idx_ok[flat_lo]] <- t_mode[idx_ok[flat_lo]] - t_lo
      steep_l <- (!hit_lo) & is.finite(drop_l) & (drop_l >= 12)
      bl_l_init[idx_ok[steep_l]] <- tl[steep_l]
      wide_l <- (!hit_lo) & is.finite(drop_l) & (drop_l > 0) & (drop_l <= 0.35)
      bh_l_init[idx_ok[wide_l]] <- tl[wide_l]

      hit_hi <- tr >= t_hi - 1e-12 * span
      good_r <- (!hit_hi) & is.finite(drop_r) & (drop_r > 0.35) & (drop_r < 12)
      st_r[idx_ok[good_r]] <- (tr[good_r] - t_mode[idx_ok[good_r]]) / sqrt(2 * drop_r[good_r])
      flat_hi <- hit_hi & (lp_mode[idx_ok] - lp_hi[idx_ok] <= 2)
      st_r[idx_ok[flat_hi]] <- t_hi - t_mode[idx_ok[flat_hi]]
      steep_r <- (!hit_hi) & is.finite(drop_r) & (drop_r >= 12)
      bh_r_init[idx_ok[steep_r]] <- tr[steep_r]
      wide_r <- (!hit_hi) & is.finite(drop_r) & (drop_r > 0) & (drop_r <= 0.35)
      bl_r_init[idx_ok[wide_r]] <- tr[wide_r]
    }
  }

  target_lp <- lp_mode - 2
  n_bpass <- if (compute_moments) 3L else 2L
  frac11 <- seq(0, 1, length.out = 11L)
  joint_conv_w <- lpd + lp_mode
  live_w <- is.finite(joint_conv_w) & (joint_conv_w > (max(joint_conv_w) - 55))

  need_l <- which(st_l <= 0)
  if (length(need_l) > 0L) {
    st_l[need_l] <- span
    has_l <- need_l[live_w[need_l] & (t_mode[need_l] > t_lo + 1e-12 * span)]
    if (length(has_l) > 0L) {
      bis_l <- has_l[lp_lo[has_l] < target_lp[has_l]]
      nobis_l <- has_l[lp_lo[has_l] >= target_lp[has_l]]
      if (length(nobis_l) > 0L) st_l[nobis_l] <- t_mode[nobis_l] - t_lo
      if (length(bis_l) > 0L) {
        nb <- length(bis_l)
        idx_nb <- seq_len(nb)
        cm_sub <- cand_mat[bis_l, , drop = FALSE]
        lc_sub <- lp_cand[bis_l, , drop = FALSE]
        bl <- bl_l_init[bis_l]
        bh <- bh_l_init[bis_l]
        is_lt <- cm_sub < t_mode[bis_l]
        cand_bl <- cm_sub
        cand_bl[!(is_lt & (lc_sub < target_lp[bis_l]))] <- t_lo
        bl <- pmax.int(bl, cand_bl[cbind(idx_nb, max.col(cand_bl, ties.method = "first"))])
        cand_bh <- cm_sub
        cand_bh[!(is_lt & (lc_sub >= target_lp[bis_l]))] <- t_hi
        bh <- pmin.int(bh, cand_bh[cbind(idx_nb, max.col(-cand_bh, ties.method = "first"))])
        bh <- pmax.int(bh, bl)
        for (pass in seq_len(n_bpass)) {
          zm <- outer(bh - bl, frac11, "*") + bl
          fv <- .cond_tau_log_post_mat(d_vec[bis_l], zm, canon, c0, c1, c2, c3, t_prior)
          k_b <- max.col(cbind(TRUE, fv < target_lp[bis_l]), ties.method = "last") - 1L
          k_b[k_b < 1L] <- 1L
          bl <- zm[cbind(idx_nb, k_b)]
          bh <- zm[cbind(idx_nb, pmin.int(k_b + 1L, 11L))]
        }
        st_l[bis_l] <- 0.5 * (t_mode[bis_l] - 0.5 * (bl + bh))
      }
    }
  }
  st_l <- pmax.int(st_l, 1e-8 * span)

  need_r <- which(st_r <= 0)
  if (length(need_r) > 0L) {
    st_r[need_r] <- span
    has_r <- need_r[live_w[need_r] & (t_mode[need_r] < t_hi - 1e-12 * span)]
    if (length(has_r) > 0L) {
      bis_r <- has_r[lp_hi[has_r] < target_lp[has_r]]
      nobis_r <- has_r[lp_hi[has_r] >= target_lp[has_r]]
      if (length(nobis_r) > 0L) st_r[nobis_r] <- t_hi - t_mode[nobis_r]
      if (length(bis_r) > 0L) {
        nb <- length(bis_r)
        idx_nb <- seq_len(nb)
        cm_sub <- cand_mat[bis_r, , drop = FALSE]
        lc_sub <- lp_cand[bis_r, , drop = FALSE]
        bl <- bl_r_init[bis_r]
        bh <- bh_r_init[bis_r]
        is_gt <- cm_sub > t_mode[bis_r]
        cand_bh <- cm_sub
        cand_bh[!(is_gt & (lc_sub < target_lp[bis_r]))] <- t_hi
        bh <- pmin.int(bh, cand_bh[cbind(idx_nb, max.col(-cand_bh, ties.method = "first"))])
        cand_bl <- cm_sub
        cand_bl[!(is_gt & (lc_sub >= target_lp[bis_r]))] <- t_lo
        bl <- pmax.int(bl, cand_bl[cbind(idx_nb, max.col(cand_bl, ties.method = "first"))])
        bl <- pmin.int(bl, bh)
        for (pass in seq_len(n_bpass)) {
          zm <- outer(bh - bl, frac11, "*") + bl
          fv <- .cond_tau_log_post_mat(d_vec[bis_r], zm, canon, c0, c1, c2, c3, t_prior)
          k_b <- max.col(cbind(fv < target_lp[bis_r], TRUE), ties.method = "first")
          k_b[k_b > 11L] <- 11L
          bh <- zm[cbind(idx_nb, k_b)]
          bl <- zm[cbind(idx_nb, pmax.int(k_b - 1L, 1L))]
        }
        st_r[bis_r] <- 0.5 * (0.5 * (bl + bh) - t_mode[bis_r])
      }
    }
  }
  st_r <- pmax.int(st_r, 1e-8 * span)

  # Step 4: Core 2-panel GL quadrature on all rows + per-row outer panels (+/-9*st, +/-25*st)
  # evaluated ONLY on converged-active rows with active tails (> -28 log-units),
  # combined via exact row-wise actual-max log-sum-exp (zero clipping, zero overflow).
  e_l2 <- pmax.int(t_lo, t_mode - 25 * st_l)
  e_l1 <- pmax.int(t_lo, t_mode - 9 * st_l)
  e_m <- t_mode
  e_r1 <- pmin.int(t_hi, t_mode + 9 * st_r)
  e_r2 <- pmin.int(t_hi, t_mode + 25 * st_r)
  tol <- max(1e-12 * span, 1e-14)
  m_t <- length(gl_t$x)
  gx <- gl_t$x
  gw <- gl_t$w

  prior_edges <- .narrow_prior_edges(t_prior, c(t_lo, t_hi))
  if (length(prior_edges)) {
    edges <- cbind(e_l2, e_l1, e_m, e_r1, e_r2,
                   matrix(rep(c(t_lo, prior_edges, t_hi), each = nd), nrow = nd))
    edges <- vapply(seq_len(nd), function(i) sort(edges[i, ]), numeric(ncol(edges)))
    edges <- matrix(edges, ncol = nd)
    core <- .eval_tau_panels(
      d_vec, t(edges[-nrow(edges), , drop = FALSE]), t(edges[-1L, , drop = FALSE]),
      0, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior, compute_moments
    )
  } else {
    core <- .eval_tau_panels(
      d_vec, cbind(e_l1, e_m), cbind(e_m, e_r1),
      tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior, compute_moments
    )
  }

  if (compute_moments && !length(prior_edges)) {
    # Check outer tail panels only on rows whose converged mode is within 50 log-units of peak.
    joint_conv <- lpd + lp_mode
    live <- is.finite(joint_conv) & (joint_conv > (max(joint_conv) - 50))
    need_chk <- which(live & ((e_l1 - e_l2 > tol) | (e_r2 - e_r1 > tol)))
    if (length(need_chk) > 0L) {
      e1_lp <- .cond_tau_log_post_mat(
        d_vec[need_chk], cbind(e_l1[need_chk], e_r1[need_chk]), canon, c0, c1, c2, c3, t_prior
      )
      rows_ml <- need_chk[(e_l1[need_chk] - e_l2[need_chk] > tol) & (e1_lp[, 1L] - lp_mode[need_chk] > -28)]
      rows_mr <- need_chk[(e_r2[need_chk] - e_r1[need_chk] > tol) & (e1_lp[, 2L] - lp_mode[need_chk] > -28)]
      if (length(rows_ml) > 0L) {
        core <- .merge_tau_panel(
          core, rows_ml, d_vec, e_l2[rows_ml], e_l1[rows_ml],
          tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior
        )
        cand_fl <- rows_ml[e_l2[rows_ml] - t_lo > tol]
        if (length(cand_fl) > 0L) {
          el2_lp <- .cond_tau_log_post_mat(
            d_vec[cand_fl], matrix(e_l2[cand_fl], ncol = 1L), canon, c0, c1, c2, c3, t_prior
          )[, 1L]
          rows_fl <- cand_fl[el2_lp - lp_mode[cand_fl] > -28]
          if (length(rows_fl) > 0L) {
            core <- .merge_tau_panel(
              core, rows_fl, d_vec, rep(t_lo, length(rows_fl)), e_l2[rows_fl],
              tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior
            )
          }
        }
      }
      if (length(rows_mr) > 0L) {
        core <- .merge_tau_panel(
          core, rows_mr, d_vec, e_r1[rows_mr], e_r2[rows_mr],
          tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior
        )
        cand_fr <- rows_mr[t_hi - e_r2[rows_mr] > tol]
        if (length(cand_fr) > 0L) {
          er2_lp <- .cond_tau_log_post_mat(
            d_vec[cand_fr], matrix(e_r2[cand_fr], ncol = 1L), canon, c0, c1, c2, c3, t_prior
          )[, 1L]
          rows_fr <- cand_fr[er2_lp - lp_mode[cand_fr] > -28]
          if (length(rows_fr) > 0L) {
            core <- .merge_tau_panel(
              core, rows_fr, d_vec, e_r2[rows_fr], rep(t_hi, length(rows_fr)),
              tol, gx, gw, m_t, canon, c0, c1, c2, c3, t_prior
            )
          }
        }
      }
    }
  }

  row_max <- core$rm
  s0 <- core$s0
  s1 <- core$s1
  s2 <- core$s2

  valid <- (s0 > 0) & is.finite(s0) & is.finite(lpd) & is.finite(row_max) & (row_max > -1e299)
  log_marg <- rep(-Inf, nd)
  log_marg[valid] <- lpd[valid] + row_max[valid] + log(s0[valid])

  if (compute_moments) {
    m1 <- t_mode
    m2 <- t_mode * t_mode
    m1[valid] <- s1[valid] / s0[valid]
    m2[valid] <- s2[valid] / s0[valid]
    return(list(log_marg = log_marg, tau_m1 = m1, tau_m2 = m2))
  }
  list(log_marg = log_marg, tau_m1 = t_mode, tau_m2 = t_mode * t_mode)
}

.solve_2d_grid <- function(canon, c0, c1, c2, c3, d_prior, t_prior, d_bounds, t_bounds) {
  d_prior <- .quadrature_prior(d_prior, d_bounds)
  t_prior <- .quadrature_prior(t_prior, t_bounds)
  d_lo <- d_bounds[1L]
  d_hi <- d_bounds[2L]
  t_lo <- t_bounds[1L]
  t_hi <- t_bounds[2L]
  d_span <- d_hi - d_lo

  # Analytic ridge hints matching Python grid.py.
  if (canon == "anota") {
    p1 <- (c0 + 0.5) / (c0 + c1 + 1)
    p2 <- (c2 + 0.5) / (c2 + c3 + 1)
    z_hint1 <- .qnorm(p1)
    z_hint2 <- .qnorm(p2)
    d_hint <- z_hint1 - z_hint2
  } else if (canon == "samediff") {
    p_ss <- (c0 + 0.5) / (c0 + c1 + 1)
    z_hint1 <- sqrt(2) * .qnorm(0.5 + 0.5 * p_ss)
    p_sd <- (c2 + 0.5) / (c2 + c3 + 1)
    z_hint2 <- sqrt(2) * .qnorm(min(max(p_sd, 1e-4), 1 - 1e-4))
    d_hint <- max(0, z_hint1 - z_hint2)
  } else {
    tot <- c0 + c1 + c2 + 1.5
    p_a <- (c0 + 0.5) / tot
    p_b <- (c2 + 0.5) / tot
    za <- sqrt(2) * .qnorm(p_a)
    zb <- sqrt(2) * .qnorm(1 - p_b)
    z_hint1 <- za
    z_hint2 <- zb
    d_hint <- -0.5 * (za + zb)
  }

  gl_t_fast <- .sensbayes_env$gl6
  gl_t_full <- .sensbayes_env$gl10
  gl_d <- .sensbayes_env$gl14

  # Batch Call 1: Uniform scan + targeted boundary log-probes + d_hint + prior center + ridge-exit cliffs.
  d_base <- seq(d_lo, d_hi, length.out = 13L)
  d_edge_probes <- numeric(0)
  if (d_hint <= d_lo + 0.05 * d_span) {
    d_edge_probes <- c(d_edge_probes, d_lo + c(1e-4, 2e-3, 2e-2) * d_span)
  } else {
    d_edge_probes <- c(d_edge_probes, d_lo + 2e-2 * d_span)
  }
  if (d_hint >= d_hi - 0.05 * d_span) {
    d_edge_probes <- c(d_edge_probes, d_hi - c(1e-4, 2e-3, 2e-2) * d_span)
  }
  cand_ex <- numeric(0)
  if (canon == "anota") {
    for (ex in c(t_lo + z_hint1, t_hi + z_hint1)) {
      if (ex > d_lo + 1e-6 * d_span && ex < d_hi - 1e-6 * d_span) cand_ex <- c(cand_ex, ex)
    }
  } else if (canon == "samediff") {
    ex <- t_hi - z_hint2
    if (ex > d_lo + 1e-6 * d_span && ex < d_hi - 1e-6 * d_span) cand_ex <- c(cand_ex, ex)
  } else {
    for (ex in c(t_hi - z_hint2, -t_hi - z_hint1)) {
      if (ex > d_lo + 1e-6 * d_span && ex < d_hi - 1e-6 * d_span) cand_ex <- c(cand_ex, ex)
    }
  }
  d_extra <- c(
    if (d_hint > d_lo && d_hint < d_hi) d_hint,
    if (d_prior$family %in% c("normal", "truncated_normal") &&
        d_prior$loc > d_lo && d_prior$loc < d_hi) d_prior$loc
  )
  d_init <- sort(unique(c(d_lo, d_base, d_edge_probes, d_extra, cand_ex, d_hi)))
  init_res <- .eval_log_marg_d_vec(
    d_init, canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
    z_hint1, z_hint2, gl_t_fast, compute_moments = FALSE
  )
  lp_init <- init_res$log_marg
  if (!is.finite(max(lp_init))) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }

  d_all <- d_init
  lp_all <- lp_init
  lp_lo <- lp_all[1L]
  lp_hi <- lp_all[length(lp_all)]
  ex_idx <- if (length(cand_ex) > 0L) {
    vapply(cand_ex, function(ex) which.min(abs(d_init - ex)), integer(1L))
  } else {
    integer(0)
  }
  lp_ex <- if (length(ex_idx) > 0L) lp_init[ex_idx] else numeric(0)
  tau_ex <- if (length(ex_idx) > 0L) init_res$tau_m1[ex_idx] else numeric(0)

  # Adaptive 7-point bracket zoom around best mode (NEVER updates d_mode without exact lp_mode!).
  for (z_iter in seq_len(5L)) {
    im <- which.max(lp_all)
    d_mode <- d_all[im]
    lp_mode <- lp_all[im]
    a_g <- if (im > 1L) d_all[im - 1L] else d_lo
    b_g <- if (im < length(d_all)) d_all[im + 1L] else d_hi
    if (b_g - a_g <= max(1e-5 * d_span, 1e-5 * abs(d_mode), 1e-7)) break
    if (im > 1L && im < length(d_all)) {
      drop_l <- lp_mode - lp_all[im - 1L]
      drop_r <- lp_mode - lp_all[im + 1L]
      if (is.finite(drop_l) && is.finite(drop_r) &&
          drop_l > 0 && drop_l < 0.30 && drop_r > 0 && drop_r < 0.30) {
        break
      }
    }
    dz <- seq(a_g, b_g, length.out = 7L)[2L:6L]
    lv <- .eval_log_marg_d_vec(
      dz, canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
      z_hint1, z_hint2, gl_t_fast, compute_moments = FALSE
    )$log_marg
    d_all <- c(d_all, dz)
    lp_all <- c(lp_all, lv)
    ord <- order(d_all)
    d_all <- d_all[ord]
    lp_all <- lp_all[ord]
  }
  im <- which.max(lp_all)
  d_mode <- d_all[im]
  lp_mode <- lp_all[im]

  # Exact iterative batched bracket refinement for left/right 2-unit drop widths.
  for (w_iter in seq_len(5L)) {
    bl_info <- .bracket_d_side(TRUE, d_all, lp_all, d_mode, lp_mode, d_lo, d_hi, d_span, lp_lo, lp_hi)
    br_info <- .bracket_d_side(FALSE, d_all, lp_all, d_mode, lp_mode, d_lo, d_hi, d_span, lp_lo, lp_hi)
    if (bl_info$done && br_info$done) break
    probes <- numeric(0)
    if (!bl_info$done) probes <- c(probes, seq(bl_info$lo, bl_info$hi, length.out = 7L)[2L:6L])
    if (!br_info$done) probes <- c(probes, seq(br_info$lo, br_info$hi, length.out = 7L)[2L:6L])
    lp_pr <- .eval_log_marg_d_vec(
      probes, canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
      z_hint1, z_hint2, gl_t_fast, compute_moments = FALSE
    )$log_marg
    d_all <- c(d_all, probes)
    lp_all <- c(lp_all, lp_pr)
    ord <- order(d_all)
    d_all <- d_all[ord]
    lp_all <- lp_all[ord]
    im <- which.max(lp_all)
    d_mode <- d_all[im]
    lp_mode <- lp_all[im]
  }
  bl_info <- .bracket_d_side(TRUE, d_all, lp_all, d_mode, lp_mode, d_lo, d_hi, d_span, lp_lo, lp_hi)
  br_info <- .bracket_d_side(FALSE, d_all, lp_all, d_mode, lp_mode, d_lo, d_hi, d_span, lp_lo, lp_hi)
  sd_l <- if (bl_info$done) bl_info$width else 0.5 * (d_mode - 0.5 * (bl_info$lo + bl_info$hi))
  sd_r <- if (br_info$done) br_info$width else 0.5 * (0.5 * (br_info$lo + br_info$hi) - d_mode)
  sd_l <- max(sd_l, 1e-8 * d_span)
  sd_r <- max(sd_r, 1e-8 * d_span)

  # Active ridge-exit cliff breakpoints (already evaluated in Batch Call 1!).
  extra_d <- numeric(0)
  if (length(cand_ex) > 0L) {
    for (idx_e in seq_along(cand_ex)) {
      ex <- cand_ex[idx_e]
      if (lp_ex[idx_e] - lp_mode > -25) {
        if (canon == "anota") {
          extra_d <- c(extra_d, ex)
          sh <- if (ex < d_mode) max(ex - 0.15, d_lo) else min(ex + 0.15, d_hi)
          if (sh > d_lo + 1e-6 * d_span && sh < d_hi - 1e-6 * d_span) extra_d <- c(extra_d, sh)
        } else if (tau_ex[idx_e] > t_lo + 0.85 * (t_hi - t_lo)) {
          # Only split when the conditional tau ridge actually exits the upper tau boundary.
          extra_d <- c(extra_d, ex)
          sh_l <- ex - 0.18
          if (sh_l > d_lo + 1e-6 * d_span) extra_d <- c(extra_d, sh_l)
          sh_r <- ex + 0.18
          if (sh_r < d_hi - 1e-6 * d_span) extra_d <- c(extra_d, sh_r)
        }
      }
    }
  }

  d_edges <- .build_panels_asym(d_lo, d_hi, d_mode, sd_l, sd_r, mult_in = 2.5, mult_out = 9, extra = extra_d)
  d_edges <- sort(unique(c(d_edges, .narrow_prior_edges(d_prior, d_bounds))))
  d_pan <- .expand_gl_panels(d_edges, gl_d)
  d_grid <- c(d_lo, d_pan$x, d_hi)
  d_weights <- c(0, d_pan$w, 0)

  res <- .eval_log_marg_d_vec(
    d_grid, canon, c0, c1, c2, c3, d_prior, t_prior, t_lo, t_hi,
    z_hint1, z_hint2, gl_t_full, compute_moments = TRUE
  )
  log_marg_d <- res$log_marg
  max_ld <- max(log_marg_d)
  if (!is.finite(max_ld) || max_ld <= -1e299) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }
  unnorm <- exp(log_marg_d - max_ld)
  z_norm <- sum(d_weights * unnorm)
  if (!is.finite(z_norm) || z_norm <= 0) {
    stop("Posterior normalization failed (zero probability mass on support).", call. = FALSE)
  }
  pdf <- unnorm / z_norm
  idx_int <- 2L:(length(pdf) - 1L)
  pdf_int <- pdf[idx_int]
  w_int <- d_pan$w * pdf_int

  d_mean <- sum(w_int * d_pan$x)
  d_var <- sum(w_int * (d_pan$x - d_mean)^2)
  d_sd <- sqrt(max(d_var, 0))
  cdf <- .spectral_cdf_from_panels(pdf_int, d_edges, gl_d)

  t_mean <- sum(w_int * res$tau_m1[idx_int])
  t_ex2 <- sum(w_int * res$tau_m2[idx_int])
  t_sd <- sqrt(max(t_ex2 - t_mean * t_mean, 0))

  list(
    grid = d_grid,
    weights = d_weights,
    pdf = pdf,
    cdf = cdf,
    mean = d_mean,
    sd = d_sd,
    tau_summary = list(mean = t_mean, sd = t_sd),
    log_kernel = max_ld + log(z_norm)
  )
}

.check_nonneg_int <- function(val, name) {
  if (is.null(val) || !is.numeric(val) || length(val) != 1L ||
      !is.finite(val) || val < 0 || val > .Machine$integer.max || val != floor(val)) {
    stop(sprintf("`%s` must be a single non-negative integer.", name), call. = FALSE)
  }
  as.integer(val)
}

.mixture_fit <- function(dp, tp, db, tb, prob, solve, warn_d = TRUE, warn_t = FALSE) {
  ds <- .prior_atoms(dp)
  ts <- .prior_atoms(tp)
  records <- list()
  for (i in seq_along(ds$components)) {
    d <- ds$components[[i]]
    dc <- .prior_clip(d, db)
    if (!.resolved_support(dc)) next
    for (j in seq_along(ts$components)) {
      t <- ts$components[[j]]
      tc <- if (is.null(t)) NULL else .prior_clip(t, tb)
      if (!is.null(tc) && !.resolved_support(tc)) next
      fit <- withCallingHandlers(
        solve(d, t, dc, tc),
        warning = function(w) {
          if (grepl("prior has .* mass outside integration bounds", conditionMessage(w))) {
            invokeRestart("muffleWarning")
          }
        }
      )
      records[[length(records) + 1L]] <- list(
        i = i, j = j, fit = fit, evidence = fit$.evidence_parts,
        log_weight = ds$log_weights[i] + ts$log_weights[j],
        likelihood_anchor = if (is.null(fit$.likelihood_anchor)) 0 else fit$.likelihood_anchor
      )
    }
  }
  if (!length(records)) stop("Posterior normalization failed (zero probability mass).", call. = FALSE)
  if (warn_d) .warn_truncation(dp, db, "d-prime")
  if (warn_t) .warn_truncation(tp, tb, "tau")
  evidence <- vapply(records, "[[", numeric(3), "evidence")
  ref <- apply(evidence[1:2, , drop = FALSE], 1L, min)
  likelihood <- vapply(records, "[[", numeric(1L), "likelihood_anchor")
  largest_likelihood <- max(likelihood)
  unweighted <- (likelihood - largest_likelihood) + evidence[3L, ] +
    vapply(evidence[1L, ], .prior_quadratic_difference, numeric(1), ref[1L]) +
    vapply(evidence[2L, ], .prior_quadratic_difference, numeric(1), ref[2L])
  anchor <- max(unweighted)
  relative <- (unweighted - anchor) + vapply(records, "[[", numeric(1L), "log_weight")
  normalizer <- .prior_logsumexp(relative)
  combined <- anchor + normalizer
  weights <- exp(relative - normalizer)
  posterior <- matrix(0, length(ds$components), length(ts$components))
  for (k in seq_along(records)) posterior[records[[k]]$i, records[[k]]$j] <- weights[k]
  active <- weights > 0
  fits <- lapply(records[active], "[[", "fit")
  weights <- weights[active]
  base <- fits[[1L]]
  means <- vapply(fits, "[[", numeric(1), "mean")
  sds <- vapply(fits, "[[", numeric(1), "sd")
  origin <- base$mean
  base$mean <- origin + sum(weights * (means - origin))
  base$sd <- sqrt(sum(weights * (sds^2 + (means - base$mean)^2)))
  if (!is.null(tp)) {
    taus <- lapply(fits, "[[", "tau_summary")
    tm <- vapply(taus, "[[", numeric(1), "mean")
    tv <- vapply(taus, "[[", numeric(1), "sd")^2
    tau_mean <- sum(weights * tm)
    base$tau_summary <- list(mean = tau_mean,
                             sd = sqrt(sum(weights * (tv + (tm - tau_mean)^2))))
  }
  collapsed <- all(vapply(fits, function(fit) !is.null(fit$.likelihood_anchor) &&
    identical(fit$d_grid, base$d_grid), logical(1L)))
  if ((!collapsed && length(fits) > 1L) || !identical(base$integration_bounds$d_prime, db)) {
    panel_order <- if (is.null(tp)) 24L else if (isTRUE(base$dim > 1L)) 32L else 14L
    edge <- function(fit) {
      x <- fit$d_grid
      w <- fit$d_weights[-c(1L, length(x))]
      inside <- if (length(w) >= panel_order) {
        px <- matrix(x[-c(1L, length(x))], nrow = panel_order)
        pw <- matrix(w, nrow = panel_order)
        utils::head(0.5 * (px[1L, ] + px[panel_order, ]) + 0.5 * colSums(pw), -1L)
      } else numeric()
      c(x[1L], inside, x[length(x)])
    }
    component_grids <- lapply(fits, "[[", "d_grid")
    if (any(vapply(component_grids, function(x) any(diff(x) <= 0), logical(1L)))) {
      stop("Mixture quadrature panel is unresolved at float64 resolution.", call. = FALSE)
    }
    boundaries <- unique(unlist(lapply(component_grids, range)))
    boundaries <- boundaries[boundaries > db[1L] & boundaries < db[2L]]
    edges <- .prior_merge_edges(c(db, unlist(lapply(fits, edge))))
    panel <- .expand_gl_panels(edges, .historical_gl(32L))
    panel_nodes <- matrix(panel$x, nrow = 32L)
    if (any(diff(panel$x) <= 0) || any(panel_nodes[1L, ] <= utils::head(edges, -1L)) ||
        any(panel_nodes[32L, ] >= edges[-1L])) {
      stop("Mixture quadrature panel is unresolved at float64 resolution.", call. = FALSE)
    }
    # Keep both density limits at a support boundary without adding mass.
    grid <- sort(c(unique(c(edges, panel$x, unlist(component_grids))), boundaries))
    right <- c(diff(grid) > 0, FALSE)
    quad <- numeric(length(grid))
    quad[match(panel$x, grid)] <- panel$w
    pdf <- cdf <- numeric(length(grid))
    for (i in seq_along(fits)) {
      fit <- fits[[i]]
      projected <- .project_marginal(grid, right, fit$d_grid, fit$d_pdf, fit$d_cdf)
      pdf <- pdf + weights[i] * projected$pdf
      cdf <- cdf + weights[i] * projected$cdf
    }
    pdf <- pdf / sum(quad * pdf)
    cdf[grid >= max(vapply(component_grids, max, numeric(1L)))] <- 1
    cdf <- cummax(pmin(1, pmax(0, cdf)))
    base$d_grid <- grid
    base$d_weights <- quad
    base$d_pdf <- pdf
    base$d_cdf <- cdf
    base$median <- .invert_cdf_and_pdf_hermite(.5, grid, pdf, cdf)[1L]
    base$hdi_95 <- .hdi_from_grid(grid, pdf, cdf)
  }
  base$default_hdi_prob <- prob
  base$priors <- list(d_prime = dp)
  base$integration_bounds <- list(d_prime = db)
  if (!is.null(tp)) {
    base$priors$tau <- tp
    base$integration_bounds$tau <- tb
  }
  base$.marginal_components <- list(weights = weights, fits = fits)
  base$.evidence_parts <- c(ref, combined)
  base$.likelihood_anchor <- if (largest_likelihood != 0 || collapsed) largest_likelihood else NULL
  base$log_marginal_likelihood <- largest_likelihood + combined + sum(vapply(ref, .prior_quadratic_difference, numeric(1), 0))
  if (dp$family == "mixture") {
    base$prior_component_weights <- dp$weights
    base$posterior_component_weights <- rowSums(posterior)
  }
  if (!is.null(tp) && tp$family == "mixture") {
    base$tau_prior_component_weights <- tp$weights
    base$tau_posterior_component_weights <- colSums(posterior)
    if (dp$family == "mixture") {
      base$joint_prior_component_weights <- outer(dp$weights, tp$weights)
      base$joint_posterior_component_weights <- posterior
    }
  }
  base
}

.grid_probability_below <- function(object, delta) {
  components <- object$.marginal_components
  if (is.null(components)) return(.interp_cdf_hermite(delta, object$d_grid, object$d_pdf, object$d_cdf))
  sum(components$weights * vapply(components$fits, .grid_probability_below, numeric(1), delta))
}

#' Exact Bayesian Inference for Unreplicated Sensory Discrimination Tests (Tier 1)
#'
#' Computes exact deterministic posteriors in pure base R using mode-centered
#' adaptive composite Gauss-Legendre quadrature (no MCMC or C++ toolchain
#' required). Supports all six 1D protocols (`"twoAFC"`, `"threeAFC"`,
#' `"duotrio"`, `"triangle"`, `"tetrad"`, `"hexad"`) and all three 2D protocols
#' (`"AnotA"`, `"samediff"`, `"twoAC"`).
#'
#' For `method = "AnotA"` (`"anota"` / `"A-not-A"`), arguments follow
#' `sensR::AnotA(x1, n1, x2, n2)` semantics: `x1` (`hits`) is the number of
#' "A"-answers on A-samples out of `n1` (`n_a`), and `x2` (`false_alarms`) is
#' the number of "A"-answers on Not-A samples out of `n2` (`n_not_a`).
#'
#' @param correct Integer number of correct responses (1D protocols).
#' @param total Integer total number of trials (1D protocols).
#' @param method Character string naming the protocol (default `"triangle"`).
#' @param x1,n1,x2,n2 Counts for `A-not-A` following `sensR::AnotA`:
#'   `x1` = hits out of `n1` A-samples; `x2` = false alarms out of `n2`
#'   Not-A samples.
#' @param hits,n_a,false_alarms,n_not_a Explicit aliases for `x1, n1, x2, n2`.
#' @param data Integer vector of counts for `same-different`
#'   `c(ss, ds, sd, dd)` or `2-AC` `c(n_a, n_no_pref, n_b)`.
#' @param nsamesame,ndiffsame,nsamediff,ndiffdiff Named same-different counts
#'   corresponding to `ss, ds, sd, dd`. Supply the four counts or `data`.
#' @param dprime_prior A `sensbayes_prior` for `d'` (default
#'   `prior_half_normal(1.5)`).
#' @param tau_prior A `sensbayes_prior` for `tau` in 2D protocols (default
#'   `prior_normal(0, 2)` for `A-not-A` and `prior_half_normal(2)` for
#'   `same-different` and `2-AC`).
#' @param dprime_bounds Optional numeric length-2 integration bounds for `d'`.
#' @param tau_bounds Optional numeric length-2 integration bounds for `tau`.
#' @param hdi_prob Credible mass for default HDI (default `0.95`). Note that
#'   `fit$hdi_95` always stores the 95% HDI regardless of `hdi_prob`.
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid.
#'   Dimensions 2 and 3 support Tetrad, Triangle, Duo-Trio, and Same-Different.
#' @return An object of class `"sensbayes_fit"`, a list containing posterior
#'   summaries (`mean`, `sd`, `median`, `hdi_95`), quadrature grid (`d_grid`,
#'   `d_weights`, `d_pdf`, `d_cdf`), `log_marginal_likelihood`, protocol
#'   metadata, and prior/bound settings.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' fit <- discrim_bayes(18, 30, method = "triangle")
#' summary(fit)
#'
#' fit_anota <- discrim_bayes(
#'   method = "AnotA", hits = 16, n_a = 20, false_alarms = 4, n_not_a = 20
#' )
#' summary(fit_anota)
#' @export
discrim_bayes <- function(
    correct = NULL,
    total = NULL,
    method = "triangle",
    x1 = NULL,
    n1 = NULL,
    x2 = NULL,
    n2 = NULL,
    hits = NULL,
    n_a = NULL,
    false_alarms = NULL,
    n_not_a = NULL,
    data = NULL,
    dprime_prior = NULL,
    tau_prior = NULL,
    dprime_bounds = NULL,
    tau_bounds = NULL,
    hdi_prob = 0.95, dim = 1L,
    nsamesame = NULL, ndiffsame = NULL, nsamediff = NULL, ndiffdiff = NULL) {
  if (inherits(dprime_prior, "sensbayes_prior") &&
      (length(.history_field(dprime_prior, "history_protocols")) ||
       !is.null(.history_field(dprime_prior, "history_target_method")))) {
    .check_history_protocol(normalize_protocol(method), dprime_prior)
  }
  .discrim_bayes(correct, total, method, x1, n1, x2, n2, hits, n_a,
                false_alarms, n_not_a, data, dprime_prior, tau_prior,
                dprime_bounds, tau_bounds, hdi_prob, dim,
                nsamesame, ndiffsame, nsamediff, ndiffdiff)
}

.discrim_bayes <- function(
    correct = NULL,
    total = NULL,
    method = "triangle",
    x1 = NULL,
    n1 = NULL,
    x2 = NULL,
    n2 = NULL,
    hits = NULL,
    n_a = NULL,
    false_alarms = NULL,
    n_not_a = NULL,
    data = NULL,
    dprime_prior = NULL,
    tau_prior = NULL,
    dprime_bounds = NULL,
    tau_bounds = NULL,
    hdi_prob = 0.95, dim = 1L,
    nsamesame = NULL, ndiffsame = NULL, nsamediff = NULL, ndiffdiff = NULL) {
  if (!is.numeric(hdi_prob) || length(hdi_prob) != 1L ||
      !is.finite(hdi_prob) || hdi_prob <= 0 || hdi_prob >= 1) {
    stop("`hdi_prob` must be a single finite number strictly between 0 and 1.", call. = FALSE)
  }
  canon <- normalize_protocol(method)
  dim <- .validate_dim(dim, canon)
  dp_prior <- if (is.null(dprime_prior)) .default_dprime_prior() else dprime_prior
  if (!inherits(dp_prior, "sensbayes_prior")) {
    stop("`dprime_prior` must be a `sensbayes_prior` created with prior_*().", call. = FALSE)
  }

  .check_history_dim(dp_prior, dim)
  if (canon %in% .PROTOCOLS_1D) {
    k <- .check_nonneg_int(correct, "correct")
    n <- .check_nonneg_int(total, "total")
    if (n <= 0L) stop("`total` must be a positive integer.", call. = FALSE)
    if (k > n) stop("`correct` cannot exceed `total`.", call. = FALSE)
    raw_b <- if (is.null(dprime_bounds)) c(0, 8) else dprime_bounds
    bounds <- .intersect_bounds(raw_b, dp_prior, "dprime_bounds", min_lower = 0)

    if (dp_prior$family == "mixture") {
      return(.mixture_fit(dp_prior, NULL, bounds, NULL, hdi_prob,
        function(d, t, db, tb) .discrim_bayes(k, n, method = canon,
                                             dprime_prior = d, dprime_bounds = db, dim = dim)))
    }
    sol <- .solve_1d_grid(k, n, canon, dp_prior, bounds[1L], bounds[2L], dim)
    anchored <- .prior_density_anchor(dp_prior, bounds)
    remainder <- sol$log_kernel + anchored[2L] + lchoose(n, k)
    if (!is.null(dprime_prior) || !is.null(dprime_bounds)) {
      .warn_truncation(dp_prior, bounds, "d-prime")
    }
    med <- .invert_cdf_and_pdf_hermite(0.5, sol$grid, sol$pdf, sol$cdf)[1L]
    hdi_95 <- .hdi_from_grid(sol$grid, sol$pdf, sol$cdf, prob = 0.95)

    return(structure(
      list(
        protocol = canon,
        dim = dim,
        engine = "grid",
        is_hierarchical = FALSE,
        mean = sol$mean,
        median = med,
        sd = sol$sd,
        hdi_95 = hdi_95,
        default_hdi_prob = as.numeric(hdi_prob),
        d_grid = sol$grid,
        d_weights = sol$weights,
        d_pdf = sol$pdf,
        d_cdf = sol$cdf,
        tau_summary = NULL,
        data = list(correct = k, total = n),
        priors = list(d_prime = dp_prior),
        integration_bounds = list(d_prime = bounds),
        mu_prior_is_nonnegative = isTRUE(dp_prior$is_nonnegative),
        .evidence_parts = c(anchored[1L], 0, remainder),
        .likelihood_anchor = sol$likelihood_anchor,
        log_marginal_likelihood = remainder + .prior_quadratic_difference(anchored[1L], 0) +
          if (is.null(sol$likelihood_anchor)) 0 else sol$likelihood_anchor
      ),
      class = "sensbayes_fit"
    ))
  }

  if (!is.null(correct) || !is.null(total)) {
    stop(canon, " does not accept correct or total.", call. = FALSE)
  }
  t_prior <- if (is.null(tau_prior)) .default_tau_prior(canon) else tau_prior
  .check_prior_role(t_prior, "tau_prior")
  if (!inherits(t_prior, "sensbayes_prior")) {
    stop("`tau_prior` must be a `sensbayes_prior` created with prior_*().", call. = FALSE)
  }

  if (canon == "anota") {
    if (!is.null(data)) {
      stop("anota uses named counts (hits, n_a, false_alarms, n_not_a).", call. = FALSE)
    }
    h_val <- .check_nonneg_int(if (!is.null(hits)) hits else x1, "hits/x1")
    na_val <- .check_nonneg_int(if (!is.null(n_a)) n_a else n1, "n_a/n1")
    fa_val <- .check_nonneg_int(if (!is.null(false_alarms)) false_alarms else x2, "false_alarms/x2")
    nna_val <- .check_nonneg_int(if (!is.null(n_not_a)) n_not_a else n2, "n_not_a/n2")
    if (na_val <= 0L || nna_val <= 0L) {
      stop("`n_a`/`n1` and `n_not_a`/`n2` must be positive integers.", call. = FALSE)
    }
    if (h_val > na_val || fa_val > nna_val) {
      stop("`hits` cannot exceed `n_a` and `false_alarms` cannot exceed `n_not_a`.", call. = FALSE)
    }
    c0 <- h_val
    c1 <- na_val - h_val
    c2 <- fa_val
    c3 <- nna_val - fa_val
    raw_d <- if (is.null(dprime_bounds)) {
      if (isTRUE(dp_prior$is_nonnegative)) c(0, 8) else c(-8, 8)
    } else {
      dprime_bounds
    }
    raw_t <- if (is.null(tau_bounds)) c(-5, 5) else tau_bounds
    d_b <- .intersect_bounds(raw_d, dp_prior, "dprime_bounds")
    t_b <- .intersect_bounds(raw_t, t_prior, "tau_bounds")
    data_meta <- list(hits = h_val, n_a = na_val, false_alarms = fa_val, n_not_a = nna_val)
  } else if (canon == "samediff") {
    named_counts <- list(nsamesame, ndiffsame, nsamediff, ndiffdiff)
    if (!is.null(data)) {
      if (!all(vapply(named_counts, is.null, logical(1L)))) {
        stop("Pass samediff data or named counts, not both.", call. = FALSE)
      }
      if (length(data) != 4L) {
        stop("`samediff` requires `data = c(ss, ds, sd, dd)` of length 4.", call. = FALSE)
      }
      named_counts <- as.list(data)
    }
    c0 <- .check_nonneg_int(named_counts[[1L]], "nsamesame")
    c1 <- .check_nonneg_int(named_counts[[2L]], "ndiffsame")
    c2 <- .check_nonneg_int(named_counts[[3L]], "nsamediff")
    c3 <- .check_nonneg_int(named_counts[[4L]], "ndiffdiff")
    if (c0 + c1 + c2 + c3 <= 0L) stop("`samediff` counts must sum to > 0.", call. = FALSE)
    raw_d <- if (is.null(dprime_bounds)) c(0, 8) else dprime_bounds
    raw_t <- if (is.null(tau_bounds)) c(1e-6, 5) else tau_bounds
    if (!is.numeric(raw_t) || length(raw_t) != 2L || any(!is.finite(raw_t)) || raw_t[1L] >= raw_t[2L]) {
      stop("`tau_bounds` must be a finite length-2 numeric vector with lo < hi.", call. = FALSE)
    }
    d_b <- .intersect_bounds(raw_d, dp_prior, "dprime_bounds", min_lower = 0)
    t_b <- .intersect_bounds(c(max(raw_t[1L], 1e-6), raw_t[2L]), t_prior, "tau_bounds", min_lower = 1e-6)
    data_meta <- list(ss = c0, ds = c1, sd = c2, dd = c3)
  } else {
    if (is.null(data) || length(data) != 3L) {
      stop("`twoac` requires `data = c(n_a, n_no_pref, n_b)` of length 3.", call. = FALSE)
    }
    c0 <- .check_nonneg_int(data[1L], "n_a")
    c1 <- .check_nonneg_int(data[2L], "n_no_pref")
    c2 <- .check_nonneg_int(data[3L], "n_b")
    c3 <- 0L
    if (c0 + c1 + c2 <= 0L) stop("`twoac` counts must sum to > 0.", call. = FALSE)
    raw_d <- if (is.null(dprime_bounds)) {
      if (isTRUE(dp_prior$is_nonnegative)) c(0, 8) else c(-8, 8)
    } else {
      dprime_bounds
    }
    raw_t <- if (is.null(tau_bounds)) c(1e-6, 5) else tau_bounds
    if (!is.numeric(raw_t) || length(raw_t) != 2L || any(!is.finite(raw_t)) || raw_t[1L] >= raw_t[2L]) {
      stop("`tau_bounds` must be a finite length-2 numeric vector with lo < hi.", call. = FALSE)
    }
    d_b <- .intersect_bounds(raw_d, dp_prior, "dprime_bounds")
    t_b <- .intersect_bounds(c(max(raw_t[1L], 1e-6), raw_t[2L]), t_prior, "tau_bounds", min_lower = 1e-6)
    data_meta <- list(n_a = c0, n_no_pref = c1, n_b = c2)
  }

  if (dp_prior$family == "mixture" || t_prior$family == "mixture") {
    solve <- function(d, t, db, tb) {
      if (canon == "anota") {
        .discrim_bayes(method = canon, hits = c0, n_a = c0 + c1,
                      false_alarms = c2, n_not_a = c2 + c3,
                      dprime_prior = d, tau_prior = t, dprime_bounds = db, tau_bounds = tb)
      } else {
        counts <- if (canon == "samediff") c(c0, c1, c2, c3) else c(c0, c1, c2)
        .discrim_bayes(method = canon, data = counts, dprime_prior = d, tau_prior = t, dim = dim,
                      dprime_bounds = db, tau_bounds = tb)
      }
    }
    return(.mixture_fit(dp_prior, t_prior, d_b, t_b, hdi_prob, solve,
                        warn_d = !is.null(dprime_prior) || !is.null(dprime_bounds),
                        warn_t = !is.null(tau_prior) || !is.null(tau_bounds)))
  }
  sol <- if (dim > 1L) {
    .solve_samediff_multidimensional(c(c0, c1, c2, c3), dim, dp_prior, t_prior, d_b, t_b)
  } else .solve_2d_grid(canon, c0, c1, c2, c3, dp_prior, t_prior, d_b, t_b)
  da <- .prior_density_anchor(dp_prior, d_b)
  ta <- .prior_density_anchor(t_prior, t_b)
  combinatorial <- if (canon == "twoac") {
    lchoose(sum(c(c0, c1, c2)), c0) + lchoose(sum(c(c1, c2)), c1)
  } else lchoose(sum(c(c0, c1)), c0) + lchoose(sum(c(c2, c3)), c2)
  remainder <- sol$log_kernel + da[2L] + ta[2L] + combinatorial
  if (!is.null(dprime_prior) || !is.null(dprime_bounds)) {
    .warn_truncation(dp_prior, d_b, "d-prime")
  }
  if (!is.null(tau_prior) || !is.null(tau_bounds)) {
    .warn_truncation(t_prior, t_b, "tau")
  }
  med <- .invert_cdf_and_pdf_hermite(0.5, sol$grid, sol$pdf, sol$cdf)[1L]
  hdi_95 <- .hdi_from_grid(sol$grid, sol$pdf, sol$cdf, prob = 0.95)

  structure(
    list(
      protocol = canon,
      dim = dim,
      engine = "grid",
      is_hierarchical = FALSE,
      mean = sol$mean,
      median = med,
      sd = sol$sd,
      hdi_95 = hdi_95,
      default_hdi_prob = as.numeric(hdi_prob),
      d_grid = sol$grid,
      d_weights = sol$weights,
      d_pdf = sol$pdf,
      d_cdf = sol$cdf,
      tau_summary = sol$tau_summary,
      data = data_meta,
      priors = list(d_prime = dp_prior, tau = t_prior),
      integration_bounds = list(d_prime = d_b, tau = t_b),
      mu_prior_is_nonnegative = isTRUE(dp_prior$is_nonnegative),
      .evidence_parts = c(da[1L], ta[1L], remainder),
      log_marginal_likelihood = remainder + .prior_quadratic_difference(da[1L], 0) +
        .prior_quadratic_difference(ta[1L], 0)
    ),
    class = "sensbayes_fit"
  )
}
