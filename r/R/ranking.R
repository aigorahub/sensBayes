# Rank-induced Thurstonian likelihood, deterministic inference and Stan bridge.

.ranking_cache <- new.env(parent = emptyenv())
.ranking_epsilon <- 1e-30
.ranking_likelihood_cuts <- c(0, .25, 1, 3, 7, 15)
.ranking_signed_cuts <- c(-rev(.ranking_likelihood_cuts[-1L]), .ranking_likelihood_cuts)

.ranking_size <- function(t) {
  if (t < 2L || t > 12L) {
    stop("Ranking block size must be 2 through 12 due to O(t^2 2^t) scaling. ",
         "Consider incomplete blocks of size at most 8.", call. = FALSE)
  }
}

.ranking_order <- function(order) {
  if (length(order) != 1L || !order %in% c("low_to_high", "high_to_low")) {
    stop("order must be 'low_to_high' or 'high_to_low'.", call. = FALSE)
  }
  order
}

.ranking_items <- function(x) {
  if (is.factor(x)) x <- as.character(x)
  if ((!is.character(x) && !is.numeric(x)) || !is.null(dim(x)) ||
      anyNA(x) || (is.numeric(x) && any(!is.finite(x)))) {
    stop("Ranking labels must be non-missing strings or finite numbers.", call. = FALSE)
  }
  if (is.character(x) && any(!nzchar(trimws(x, whitespace = "[\\h\\v]")))) {
    stop("Product and subject labels must not be blank.", call. = FALSE)
  }
  if (anyDuplicated(x)) stop("Duplicate items or ties are invalid.", call. = FALSE)
  unname(x)
}

.ranking_rows <- function(x) {
  if (is.null(x)) return(list())
  if (is.data.frame(x)) stop("Rankings must be a list of vectors or a matrix.", call. = FALSE)
  if (is.matrix(x)) return(lapply(seq_len(nrow(x)), function(i) x[i, ]))
  if (!is.list(x)) stop("Rankings must be a list of vectors or a matrix.", call. = FALSE)
  x
}

.ranking_helmert <- function(m) {
  q <- matrix(0, m, m - 1L)
  for (k in seq_len(m - 1L)) {
    denom <- sqrt(k * (k + 1))
    q[seq_len(k), k] <- -1 / denom
    q[k + 1L, k] <- k / denom
  }
  q
}

.ranking_layers <- function(t) {
  key <- paste0("layers_", t)
  if (exists(key, .ranking_cache, inherits = FALSE)) return(.ranking_cache[[key]])
  bits <- bitwShiftL(1L, seq_len(t) - 1L)
  lookup <- integer(t * 2^t)
  lookup[bits * t + seq_len(t)] <- seq_len(t)
  layers <- vector("list", t - 1L)
  for (step in seq_len(t - 1L)) {
    subsets <- utils::combn(t, step + 1L)
    masks <- colSums(matrix(bits[subsets], nrow = step + 1L))
    n <- ncol(subsets) * (step + 1L)
    parent <- from <- to <- matrix(0L, n, step)
    next_lookup <- integer(length(lookup))
    for (last in seq_len(step + 1L)) {
      i <- seq.int(last, n, by = step + 1L)
      v <- subsets[last, ]
      u <- t(subsets[-last, , drop = FALSE])
      parent[i, ] <- lookup[(masks - bits[v]) * t + u]
      from[i, ] <- u
      to[i, ] <- v
      next_lookup[masks * t + v] <- i
    }
    layers[[step]] <- list(parent = parent, from = from, to = to)
    lookup <- next_lookup
  }
  .ranking_cache[[key]] <- layers
  layers
}

.ranking_logsum <- function(x) {
  a <- max(x)
  if (!is.finite(a)) return(a)
  a + log(sum(exp(x - a)))
}

.ranking_rowlogsum <- function(x) {
  peak <- x[, 1L]
  if (ncol(x) > 1L) {
    for (j in 2:ncol(x)) peak <- pmax(peak, x[, j])
  }
  safe_peak <- ifelse(is.finite(peak), peak, 0)
  safe_peak + log(rowSums(exp(x - safe_peak)))
}

.ranking_edge <- function(mu, delta) {
  diff <- outer(mu, mu, function(left, right) right - left)
  lapply(delta, function(d) stats::pnorm(diff / sqrt(2 * d + .ranking_epsilon), log.p = TRUE))
}

.ranking_dp <- function(edge, t) {
  state <- numeric(t)
  layers <- .ranking_layers(t)
  for (j in seq_along(layers)) {
    layer <- layers[[j]]
    v <- state[as.vector(layer$parent)] + edge[[j]][as.vector(layer$from + t * (layer$to - 1L))]
    state <- .ranking_rowlogsum(matrix(v, nrow(layer$from)))
  }
  .ranking_logsum(state)
}

.ranking_means <- function(mu) {
  if (!is.numeric(mu) || !is.null(dim(mu)) || any(!is.finite(mu))) {
    stop("mu must be a vector of finite means.", call. = FALSE)
  }
  .ranking_size(length(mu))
}

#' Exact rank-induced Thurstonian probabilities
#'
#' The log normalizer uses a subset dynamic program with time complexity
#' `O(t^2 2^t)`. Displayed probabilities may underflow in very deep tails.
#' The matching log probabilities preserve information in those tails.
#'
#' @param mu Numeric vector of product locations.
#' @param delta Nonnegative simplex increments between rank thresholds.
#' @param r Optional nondecreasing thresholds from zero to one, in canonical
#'   lowest-to-highest rank order. Defaults to equal spacing.
#' @param products Optional unique product labels, aligned with `mu`.
#' @param order Order of input and returned permutations.
#' @param permutation Optional single permutation of `products`. Required
#'   for probability evaluation of blocks with more than eight products.
#' @return `ranking_log_z()` returns one log normalizer. `ranking_probs()`
#'   returns permutations, probabilities, log probabilities, and the normalizer.
#' @examples
#' ranking_log_z(c(0, 0.5, 1.0), c(0.5, 0.5))
#' ranking_probs(c(0, 0.5, 1.0), products = c("A", "B", "C"))
#' @export
ranking_log_z <- function(mu, delta) {
  .ranking_means(mu)
  mu <- as.double(mu)
  t <- length(mu)
  if (!is.numeric(delta) || !is.null(dim(delta)) || length(delta) != t - 1L ||
      any(!is.finite(delta)) || any(delta < 0) || abs(sum(delta) - 1) > 1e-6) {
    stop("delta must contain t-1 nonnegative increments summing to 1.", call. = FALSE)
  }
  .ranking_dp(.ranking_edge(mu, delta), t)
}

.ranking_permutations <- function(t) {
  key <- paste0("paths_", t)
  if (exists(key, .ranking_cache, inherits = FALSE)) return(.ranking_cache[[key]])
  permute <- function(x) {
    if (length(x) == 1L) return(matrix(x, 1L, 1L))
    do.call(rbind, lapply(seq_along(x), function(i) cbind(x[i], permute(x[-i]))))
  }
  .ranking_cache[[key]] <- permute(seq_len(t))
  .ranking_cache[[key]]
}

#' @rdname ranking_log_z
#' @export
ranking_probs <- function(mu, r = NULL, products = NULL,
                          order = "low_to_high", permutation = NULL) {
  order <- .ranking_order(order)
  .ranking_means(mu)
  mu <- as.double(mu)
  t <- length(mu)
  labels <- if (is.null(products)) seq_len(t) else .ranking_items(products)
  if (length(labels) != t) stop("products must align with mu.", call. = FALSE)
  if (is.null(r)) r <- seq(0, 1, length.out = t)
  if (!is.numeric(r) || !is.null(dim(r)) || length(r) != t ||
      any(!is.finite(r)) || r[1L] != 0 || r[t] != 1 || any(diff(r) < 0)) {
    stop("r must be nondecreasing from 0 to 1 and have length t.", call. = FALSE)
  }
  if (is.null(permutation)) {
    if (t > 8L) stop("For t > 8 pass permutation= to evaluate one permutation.", call. = FALSE)
    paths <- .ranking_permutations(t)
  } else {
    path <- .ranking_items(permutation)
    if (!setequal(path, labels)) {
      stop("permutation must order every product exactly once.", call. = FALSE)
    }
    paths <- matrix(match(path, labels), 1L, t)
  }
  indices <- if (order == "high_to_low") t:1L else seq_len(t)
  low_to_high <- paths[, indices, drop = FALSE]
  edge <- .ranking_edge(mu, diff(r))
  z <- .ranking_dp(edge, t)
  logp <- rep(-z, nrow(paths))
  for (j in seq_len(t - 1L)) {
    logp <- logp + edge[[j]][cbind(low_to_high[, j], low_to_high[, j + 1L])]
  }
  list(permutations = matrix(labels[paths], nrow(paths), t), probs = exp(logp),
       log_probs = logp, log_z = z, Z = exp(z))
}

.ranking_weight <- function(x) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 0) {
    stop("weights must be finite nonnegative numbers.", call. = FALSE)
  }
  as.double(x)
}

.ranking_prepare <- function(rankings, counts, weights, soft_pmfs, products, reference,
                             dependency, order, hierarchical = FALSE, subject_id = NULL,
                             warn_disconnected = TRUE, reject_soft_underflow = FALSE) {
  order <- .ranking_order(order)
  dependency <- match.arg(dependency, c("equal", "free"))
  declared <- if (is.null(products)) NULL else .ranking_items(products)
  hard <- .ranking_rows(rankings)
  n <- length(hard)
  counts <- if (is.null(counts)) rep(1L, n) else counts
  weights <- if (is.null(weights)) rep(1, n) else weights
  ids <- if (is.null(subject_id)) rep(NA, n) else subject_id
  if (length(counts) != n || length(weights) != n || length(ids) != n) {
    stop("counts, weights and subject_id must align with hard rankings.", call. = FALSE)
  }
  if (n && (!is.numeric(counts) || any(!is.finite(counts)) ||
            any(counts != floor(counts)) || any(counts < 0 | counts > .Machine$integer.max))) {
    stop("counts must be integers in 0..INT32_MAX.", call. = FALSE)
  }
  make_row <- function(block, paths, probs, mass, subject, weighted) {
    .ranking_size(length(block))
    if (!is.null(declared) && !all(block %in% declared)) {
      stop("A ranking contains an unknown product.", call. = FALSE)
    }
    if (hierarchical) {
      subject <- .ranking_items(subject)
      if (length(subject) != 1L) {
        stop("A hierarchical record requires a valid subject_id.", call. = FALSE)
      }
    }
    if (!is.finite(mass)) stop("Effective row weight overflows.", call. = FALSE)
    if (order == "high_to_low") paths <- lapply(paths, rev)
    list(items = block, paths = paths, probs = probs, mass = mass,
         subject = if (hierarchical) subject else "aggregate", weighted = weighted)
  }
  rows <- lapply(seq_len(n), function(j) {
    block <- .ranking_items(hard[[j]])
    w <- .ranking_weight(weights[[j]])
    make_row(block, list(block), 1, as.double(counts[[j]]) * w, ids[[j]], w != 1)
  })
  if (!is.null(soft_pmfs)) {
    if (!is.list(soft_pmfs)) stop("soft_pmfs must be a list of records.", call. = FALSE)
    rows <- c(rows, lapply(soft_pmfs, function(record) {
      if (!is.list(record)) stop("Invalid soft PMF record.", call. = FALSE)
      allowed <- c("items", "permutations", "probs", "weight", "subject_id")
      if (is.null(names(record)) || anyDuplicated(names(record)) ||
          any(!names(record) %in% allowed)) {
        stop("Unknown or duplicate soft PMF record keys.", call. = FALSE)
      }
      block <- .ranking_items(record[["items"]])
      paths <- lapply(.ranking_rows(record[["permutations"]]), .ranking_items)
      if (any(!vapply(paths, setequal, logical(1L), y = block))) {
        stop("Each soft permutation must order the full presented block.", call. = FALSE)
      }
      if (anyDuplicated(paths)) stop("Duplicate soft permutation.", call. = FALSE)
      probs <- record[["probs"]]
      if (!is.numeric(probs) || length(probs) != length(paths) ||
          any(!is.finite(probs)) || any(probs < 0) || abs(sum(probs) - 1) > 1e-6) {
        stop("Soft probabilities must sum to 1.", call. = FALSE)
      }
      weight <- if (is.null(record[["weight"]])) 1 else .ranking_weight(record[["weight"]])
      active <- probs > 0
      normalized <- probs[active] / sum(probs)
      if (reject_soft_underflow && weight > 0 && any(weight * normalized == 0)) {
        stop("Positive soft PMF mass underflows float64.", call. = FALSE)
      }
      make_row(block, paths[active], normalized, weight, record[["subject_id"]], TRUE)
    }))
  }
  hard_rows <- rows[seq_len(n)]
  has_non_unit_weights <- any(vapply(hard_rows, function(row) row$mass > 0 && row$weighted, logical(1L)))
  soft_rows <- rows[seq_along(rows) > n]
  has_soft_rankings <- any(vapply(soft_rows, function(row) row$mass > 0, logical(1L)))
  rows <- Filter(function(row) row$mass > 0, rows)
  if (!length(rows)) stop("At least one positive effective weight is required.", call. = FALSE)
  sizes <- sort(unique(vapply(rows, function(row) length(row$items), integer(1L))))
  if (dependency == "free" && (length(sizes) != 1L || sizes[1L] < 3L)) {
    stop("dependency='free' requires a uniform active block size of at least 3.", call. = FALSE)
  }
  labels <- if (is.null(declared)) unique(unlist(lapply(rows, "[[", "items"))) else declared
  subjects <- unique(unlist(lapply(rows, "[[", "subject")))
  if (hierarchical && length(subjects) < 2L) {
    stop("Hierarchical ranking requires at least two active subjects.", call. = FALSE)
  }
  m <- length(labels)
  if (!is.null(reference)) reference <- .ranking_items(reference)
  center <- identical(reference, "mean")
  if (center && "mean" %in% labels) {
    stop("reference='mean' is ambiguous. Rename product 'mean' or use reference=NULL.", call. = FALSE)
  }
  ref <- if (center) NULL else if (is.null(reference)) 1L else match(reference, labels)
  if (!center && (length(ref) != 1L || is.na(ref))) stop("Unknown reference product.", call. = FALSE)

  neighbors <- lapply(seq_len(m), function(i) i)
  entries <- new.env(parent = emptyenv())
  keys <- character()
  for (row in rows) {
    items <- sort(match(row$items, labels))
    sid <- match(row$subject, subjects)
    key <- paste(c(sid, items), collapse = ":")
    t <- length(items)
    g <- entries[[key]]
    if (is.null(g)) {
      keys <- c(keys, key)
      g <- list(items = items, subject = sid, weight = 0,
                mass = array(0, c(t - 1L, t, t)))
      for (i in items) neighbors[[i]] <- union(neighbors[[i]], items)
    }
    g$weight <- g$weight + row$mass
    for (j in seq_along(row$paths)) {
      p <- match(match(row$paths[[j]], labels), items)
      index <- cbind(seq_len(t - 1L), p[-t], p[-1L])
      g$mass[index] <- g$mass[index] + row$mass * row$probs[j]
    }
    entries[[key]] <- g
  }
  remaining <- seq_len(m)
  components <- list()
  while (length(remaining)) {
    seen <- remaining[1L]
    repeat {
      next_seen <- sort(unique(unlist(neighbors[seen])))
      if (identical(seen, next_seen)) break
      seen <- next_seen
    }
    components[[length(components) + 1L]] <- labels[seen]
    remaining <- setdiff(remaining, seen)
  }
  if (warn_disconnected && length(components) > 1L) {
    warning("Disconnected comparison graph: ",
            paste(vapply(components, paste, collapse = ", ", FUN.VALUE = ""), collapse = " | "),
            ". Relative component offsets are prior-driven.", call. = FALSE)
  }
  groups <- lapply(keys, function(key) {
    g <- entries[[key]]
    ix <- which(g$mass > 0, arr.ind = TRUE)
    g$observed <- ix
    g$mass <- g$mass[ix]
    g
  })
  if (!is.finite(sum(vapply(groups, "[[", numeric(1L), "weight")))) {
    stop("Total effective weight overflows.", call. = FALSE)
  }
  list(labels = labels, subjects = subjects, groups = groups, ref = ref,
       q = .ranking_helmert(m), dependency = dependency, order = order,
       sizes = sizes, hierarchical = hierarchical, has_soft_rankings = has_soft_rankings,
       has_non_unit_weights = has_non_unit_weights, disconnected = length(components) > 1L,
       weighted = any(vapply(rows, "[[", logical(1L), "weighted")))
}

.ranking_core_ll <- function(mu, data) {
  n <- nrow(mu)
  ans <- numeric(n)
  for (g in data$groups) {
    t <- length(g$items)
    local <- mu[, g$items, drop = FALSE]
    denom <- sqrt(2 / (t - 1L) + .ranking_epsilon)
    edge <- array(0, c(n, t, t))
    for (u in seq_len(t)) {
      for (v in seq_len(t)) {
        if (u != v) edge[, u, v] <- stats::pnorm((local[, v] - local[, u]) / denom, log.p = TRUE)
      }
    }
    if (t == 3L) {
      paths <- .ranking_permutations(t)
      by_perm <- vapply(seq_len(nrow(paths)), function(i) {
        p <- paths[i, ]
        edge[, p[1L], p[2L]] + edge[, p[2L], p[3L]]
      }, numeric(n))
      ans <- ans - g$weight * .ranking_rowlogsum(matrix(by_perm, nrow = n))
    }
    if (t > 3L) {
      ans <- ans - g$weight * vapply(seq_len(n), function(i) {
        .ranking_dp(rep(list(edge[i, , ]), t - 1L), t)
      }, numeric(1L))
    }
    for (j in seq_len(nrow(g$observed))) {
      uv <- g$observed[j, 2:3]
      ans <- ans + g$mass[j] * edge[, uv[1L], uv[2L]]
    }
  }
  ans
}

.ranking_centered_core <- function(data, anchor) {
  # Center each log-CDF before applying counts so the local variation survives
  # even when the absolute likelihood is several billion log units from zero.
  paths <- .ranking_permutations(3L)
  rule <- .make_gl_rule(4L)
  groups <- lapply(data$groups, function(g) {
    t <- length(g$items)
    g$denom <- sqrt(2 / (t - 1L))
    g$x0 <- outer(anchor[g$items], anchor[g$items], function(u, v) (v - u) / g$denom)
    g$base <- stats::pnorm(g$x0, log.p = TRUE)
    if (t == 3L) {
      log_paths <- g$base[paths[, 1:2]] + g$base[paths[, 2:3]]
      g$path_mass <- log_paths - .ranking_logsum(log_paths)
    }
    g
  })
  function(mu_delta) {
    n <- nrow(mu_delta)
    ans <- numeric(n)
    for (g in groups) {
      t <- length(g$items)
      local <- mu_delta[, g$items, drop = FALSE]
      edge <- array(0, c(n, t, t))
      for (u in seq_len(t)) {
        for (v in setdiff(seq_len(t), u)) {
          dx <- (local[, v] - local[, u]) / g$denom
          x0 <- g$x0[u, v]
          diff <- stats::pnorm(x0 + dx, log.p = TRUE) - g$base[u, v]
          # Integrate the inverse Mills ratio on short shifts.
          near <- abs(dx) < .05 & dx != 0
          if (any(near)) {
            half <- dx[near] / 2
            x <- x0 + outer(half, 1 + rule$x)
            mills <- exp(stats::dnorm(x, log = TRUE) - stats::pnorm(x, log.p = TRUE))
            diff[near] <- half * drop(mills %*% rule$w)
          }
          edge[, u, v] <- diff
        }
      }
      for (j in seq_len(nrow(g$observed))) {
        uv <- g$observed[j, 2:3]
        ans <- ans + g$mass[j] * edge[, uv[1L], uv[2L]]
      }
      if (t == 3L) {
        change <- vapply(seq_len(nrow(paths)), function(i) {
          p <- paths[i, ]
          edge[, p[1L], p[2L]] + edge[, p[2L], p[3L]]
        }, numeric(n))
        change <- matrix(change, nrow = n)
        normalizer <- .ranking_rowlogsum(sweep(change, 2L, g$path_mass, "+"))
        near <- rowSums(abs(change) >= .1) == 0L
        normalizer[near] <- log1p(drop(expm1(change[near, , drop = FALSE]) %*% exp(g$path_mass)))
        ans <- ans - g$weight * normalizer
      }
    }
    ans
  }
}

.ranking_legendre <- function(x, degree) {
  p <- cbind(1, x, matrix(0, length(x), degree - 1L))
  for (j in 2:degree) {
    p[, j + 1L] <- ((2 * j - 1) * x * p[, j] - (j - 1) * p[, j - 1L]) / j
  }
  p
}

.ranking_rule <- function() {
  if (is.null(.ranking_cache$rule)) {
    gl <- .make_gl_rule(16L)
    dense <- seq(-1, 1, length.out = 129L)
    p <- .ranking_legendre(dense, 16L)
    antiderivative <- cbind(dense + 1, sweep(
      p[, 3:17, drop = FALSE] - p[, 1:15, drop = FALSE],
      2L, seq(3, 31, by = 2), "/"
    ))
    .ranking_cache$rule <- list(
      x = gl$x, w = gl$w, dense = dense,
      values = p[, 1:16], integral = antiderivative,
      coefficients = solve(.ranking_legendre(gl$x, 15L))
    )
  }
  .ranking_cache$rule
}

.ranking_transition_offsets <- c(-4, -2, -1, -.5, 0, .5, 1, 2, 4)

.ranking_merge_transition <- function(points) {
  ordered <- sort(as.numeric(points))
  if (length(ordered) < 2L) return(ordered)
  gap <- 64 * .Machine$double.eps * pmax(1, abs(ordered[-1L]))
  ordered[c(TRUE, diff(ordered) > gap)]
}

.ranking_transition_cuts <- function(max_weights, sizes, scale, separated) {
  minimum <- if (scale > 5) 50 else if (separated) 500 else 10000
  active <- max_weights >= minimum
  centers <- -stats::qnorm(.5 / max_weights[active]) * sqrt(2 / (sizes[active] - 1L))
  list(cuts = .ranking_merge_transition(abs(outer(centers, .ranking_transition_offsets, "+"))),
       centers = centers)
}

.ranking_integration_moments <- function(nodes, weights) {
  if (is.null(dim(nodes))) {
    mean <- sum(nodes * weights)
    return(c(mean, sqrt(sum((nodes - mean)^2 * weights))))
  }
  mean <- colSums(nodes * weights)
  c(mean, sqrt(colSums(sweep(nodes, 2L, mean, "-")^2 * weights)))
}

.ranking_outer_converged <- function(log_integral, moments, ref_integral, ref_moments) {
  abs(log_integral - ref_integral) <= 1e-7 && .ranking_moments_agree(moments, ref_moments, 1e-7)
}

.ranking_moments_agree <- function(moments, reference, tolerance) {
  n <- length(reference) %/% 2L
  sds <- pmax(1, reference[n + seq_len(n)])
  all(abs(moments - reference) <= tolerance * rep(sds, 2L))
}

.ranking_panels <- function(edges) {
  gl <- .ranking_rule()
  half <- diff(edges) / 2
  list(x = (utils::head(edges, -1L) + half) + outer(half, gl$x),
       w = outer(half, gl$w))
}

.ranking_split <- function(edges, refinement) {
  if (refinement == 1L) return(edges)
  unique(unlist(lapply(seq_len(length(edges) - 1L), function(i) {
    seq(edges[i], edges[i + 1L], length.out = refinement + 1L)
  })))
}

.ranking_cuts <- function(lo, hi, mode, sd, extra = numeric(), refinement = 1L) {
  points <- c(mode + sd * c(-7, -3, -1, 0, 1, 3, 7), extra)
  .ranking_split(sort(unique(c(lo, points[points > lo & points < hi], hi))), refinement)
}

.ranking_outer_cuts <- function(fn, mode, sd, prior_sd, extra, refinement, expansion,
                                bounds = NULL) {
  if (!is.null(bounds)) return(.ranking_cuts(bounds[1L], bounds[2L], mode, sd, extra, refinement))
  lo <- min(mode - 12 * sd, -12 * prior_sd) * expansion
  hi <- max(mode + 12 * sd, 12 * prior_sd) * expansion
  peak <- fn(mode)
  for (i in seq_len(12L)) {
    ends <- fn(c(lo, hi))
    if (max(ends) < peak - 40) return(.ranking_cuts(lo, hi, mode, sd, extra, refinement))
    if (ends[1L] >= peak - 40) lo <- lo - (hi - lo)
    if (ends[2L] >= peak - 40) hi <- hi + (hi - lo)
  }
  stop("Ranking quadrature tails did not converge.", call. = FALSE)
}

.ranking_marginal <- function(edges, fn) {
  rule <- .ranking_rule()
  panels <- .ranking_panels(edges)
  logpdf <- matrix(fn(as.vector(panels$x)), nrow(panels$x))
  peak <- max(logpdf)
  if (!is.finite(peak)) stop("Ranking quadrature encountered zero posterior mass.", call. = FALSE)
  centered <- logpdf - peak
  integral <- .ranking_logsum(centered + log(panels$w))
  pdf <- exp(centered - integral)
  weights <- panels$w * pdf
  correction <- sum(weights)
  pdf <- pdf / correction
  weights <- weights / correction
  evidence <- peak + integral
  coef <- pdf %*% t(rule$coefficients)
  half <- diff(edges) / 2
  dense_pdf <- pmax(coef %*% t(rule$values), 0)
  partial <- (coef %*% t(rule$integral)) * half
  mass <- rowSums(weights)
  cdf <- pmin(pmax(partial, 0), mass) + utils::head(c(0, cumsum(mass)), -1L)
  x <- utils::head(edges, -1L) + outer(half, rule$dense + 1)
  n <- length(rule$dense)
  dense_x <- c(as.vector(t(x[, -n, drop = FALSE])), utils::tail(edges, 1L))
  dense_p <- c(as.vector(t(dense_pdf[, -n, drop = FALSE])), dense_pdf[nrow(x), n])
  dense_f <- cummax(c(as.vector(t(cdf[, -n, drop = FALSE])), 1))
  keep <- c(TRUE, diff(dense_x) > 0)
  list(nodes = as.vector(panels$x), weights = as.vector(weights), evidence = evidence,
       x = dense_x[keep], pdf = dense_p[keep], cdf = dense_f[keep])
}

.ranking_m2 <- function(a, b, scale, delta, refinement = 1L, expansion = 1, bounds = NULL) {
  log_density <- function(x) {
    d <- x / sqrt(2)
    stats::dnorm(x, sd = scale, log = TRUE) +
      a * stats::pnorm(d, log.p = TRUE) + b * stats::pnorm(-d, log.p = TRUE)
  }
  gradient <- function(x) {
    d <- x / sqrt(2)
    log_phi <- stats::dnorm(d, log = TRUE)
    -(x / scale) / scale +
      (a * exp(log_phi - stats::pnorm(d, log.p = TRUE)) -
       b * exp(log_phi - stats::pnorm(-d, log.p = TRUE))) / sqrt(2)
  }
  span <- min(16, 4 * scale)
  while (gradient(-span) < 0 || gradient(span) > 0) {
    span <- span * 2
    if (!is.finite(span)) stop("Could not bracket the signed ranking mode.", call. = FALSE)
  }
  mode <- stats::uniroot(gradient, c(-span, span), tol = min(5e-15, scale * 1e-12))$root
  h <- min(scale, max(abs(mode), 1) * 1e-4)
  sd <- sqrt(2 * h / (gradient(mode - h) - gradient(mode + h)))
  peak <- log_density(mode)
  centered <- function(x) {
    out <- log_density(x) - peak
    if (a + b >= 1e7) {
      near <- which(abs(x - mode) < .05)
      if (length(near)) {
        half <- (x[near] - mode) / 2
        rule <- .ranking_rule()
        nodes <- mode + outer(half, 1 + rule$x)
        out[near] <- half * drop(matrix(gradient(nodes), nrow = length(near)) %*% rule$w)
      }
    }
    out
  }
  prior_knots <- scale * c(-8, -4, -2, -1, -.5, -.25, -.125, .125, .25, .5, 1, 2, 4, 8)
  transitions <- .ranking_signed_cuts
  if (a >= 25) {
    transitions <- c(transitions, -sqrt(2) * stats::qnorm(.5 / a) + .ranking_transition_offsets)
  }
  if (b >= 25) {
    transitions <- c(transitions, sqrt(2) * stats::qnorm(.5 / b) + .ranking_transition_offsets)
  }
  extra <- c(prior_knots, .ranking_merge_transition(transitions), -as.numeric(delta), delta)
  cuts <- .ranking_outer_cuts(centered, mode, sd, scale, extra, 1L, expansion, bounds)
  result <- .ranking_marginal(.ranking_split(cuts, refinement), centered)
  if (refinement == 1L) {
    converged <- FALSE
    for (n in c(2L, 4L, 8L)) {
      fine <- .ranking_marginal(.ranking_split(cuts, n), centered)
      u <- sum(result$nodes * result$weights)
      v <- sum(fine$nodes * fine$weights)
      spread <- sqrt(sum((fine$nodes - v)^2 * fine$weights))
      previous_sd <- sqrt(sum((result$nodes - u)^2 * result$weights))
      error <- max(abs(u - v), abs(previous_sd - spread))
      # Compare the log-integrals relative to the same peak before adding it back.
      log_integral_error <- abs(result$evidence - fine$evidence)
      if (log_integral_error <= 1e-8 && error <= 1e-10 * max(1, spread)) {
        converged <- TRUE
        break
      }
      result <- fine
    }
    if (!converged) stop("M=2 ranking quadrature did not converge.", call. = FALSE)
  }
  result$evidence <- result$evidence + peak
  result
}

.ranking_mode <- function(posterior, prior_sd) {
  fn <- function(x) -posterior(matrix(x, 1L))
  h <- min(1e-4, prior_sd * 1e-3)
  fit <- stats::optim(c(0, 0), fn, method = "BFGS",
                      control = list(ndeps = rep(h, 2L), reltol = 1e-14))
  cov <- .ranking_mode_covariance(posterior, prior_sd, fit$par)
  mode <- fit$par
  if (sqrt(sum(mode^2)) < 1e-7 * min(1, prior_sd)) mode[] <- 0
  list(mode = mode, cov = cov)
}

.ranking_mode_covariance <- function(posterior, prior_sd, mode) {
  fn <- function(x) -posterior(matrix(x, 1L))
  h <- min(1e-4, prior_sd * 1e-3)
  hess <- stats::optimHess(mode, fn, control = list(ndeps = rep(h, 2L)))
  eig <- eigen(hess, symmetric = TRUE)
  tcrossprod(sweep(eig$vectors, 2L, sqrt(pmax(eig$values, .01 / prior_sd^2)), "/"))
}

.ranking_local_cov <- function(posterior, mode, cov) {
  # Measure the local width along each axis, including quartic directions
  # whose scale cannot be inferred from the Hessian.
  eig <- eigen(cov, symmetric = TRUE)
  scales <- sqrt(eig$values)
  for (i in seq_along(scales)) {
    axis <- eig$vectors[, i]
    log_drop <- function(distance) max(posterior(rbind(mode - distance * axis,
                                                       mode + distance * axis))) + .5
    right <- scales[i]
    for (step in seq_len(20L)) {
      if (log_drop(right) <= 0) {
        scales[i] <- stats::uniroot(log_drop, c(0, right), tol = right * 1e-10)$root
        break
      }
      right <- right * 2
    }
  }
  tcrossprod(sweep(eig$vectors, 2L, scales, "*"))
}

.ranking_axis <- function(posterior, loc, cov, contrast, prior_sd, delta, refinement, expansion, q,
                          transition_cuts = numeric(), transition_centers = numeric(),
                          check_outer = TRUE) {
  norm <- sqrt(sum(contrast^2))
  e1 <- contrast / norm
  e2 <- c(-e1[2L], e1[1L])
  y0 <- sum(contrast * loc)
  v0 <- sum(e2 * loc)
  yvar <- drop(contrast %*% cov %*% contrast)
  coupling <- drop(e2 %*% cov %*% contrast) / yvar
  vsd <- sqrt(max(drop(e2 %*% cov %*% e2) - coupling^2 * yvar, 1e-14 * prior_sd^2))
  prior <- prior_sd * c(-12, -8, -4, -2, -1, -.5, 0, .5, 1, 2, 4, 8, 12)
  h <- max(12 * vsd, 12 * prior_sd) * expansion
  offsets <- vsd * c(-12, -7, -3, -1, 0, 1, 3, 7, 12)
  lines <- q[c(2L, 3L, 3L), ] - q[c(1L, 1L, 2L), ]
  slopes <- drop(lines %*% e2)
  active <- abs(slopes) > 1e-12
  crossings <- -drop(lines[active, , drop = FALSE] %*% e1) / (norm * slopes[active])
  signed <- c(-transition_cuts, transition_cuts)
  transition_offsets <- outer(1 / abs(slopes[active]), signed)

  density <- function(y) {
    out <- numeric(length(y))
    for (j in seq_along(y)) {
      vc <- v0 + coupling * (y[j] - y0)
      origin <- y[j] / norm * e1
      slice <- function(v) posterior(outer(v, e2) + rep(1, length(v)) %o% origin)
      intersections <- y[j] * crossings
      lo <- -h + min(vc, 0)
      hi <- h + max(vc, 0)
      knots <- c(vc + offsets, prior,
                 as.vector(outer(intersections, .ranking_signed_cuts, "+")),
                 as.vector(transition_offsets + intersections))
      peak <- max(slice(c(vc, 0, pmin(pmax(knots, lo), hi))))
      for (step in seq_len(12L)) {
        tails <- slice(c(lo, hi))
        peak <- max(peak, tails)
        extend <- tails - peak >= -40
        if (!any(extend)) break
        if (step == 12L) stop("Ranking marginal inner tails did not converge.", call. = FALSE)
        width <- hi - lo
        lo <- lo - width * extend[1L]
        hi <- hi + width * extend[2L]
      }
      cuts <- sort(unique(c(lo, hi, knots[knots > lo & knots < hi])))
      panels <- .ranking_panels(.ranking_split(cuts, refinement))
      logf <- slice(as.vector(panels$x))
      peak <- max(logf)
      out[j] <- peak + .ranking_logsum(logf - peak + log(as.vector(panels$w))) - log(norm)
    }
    out
  }
  narrow <- sqrt(min(eigen(cov, symmetric = TRUE, only.values = TRUE)$values))
  # A slice changes where two comparison transitions cross. Project the
  # intersections onto the outer contrast, including sums of adjacent gaps.
  projections <- numeric()
  if (length(transition_centers)) {
    levels <- c(-transition_centers, 0, transition_centers)
    projections <- apply(utils::combn(3L, 2L), 2L, function(pair) {
      coeff <- solve(t(lines[pair, , drop = FALSE]), contrast)
      as.vector(outer(coeff[1L] * levels, coeff[2L] * levels, "+"))
    })
  }
  cuts <- .ranking_outer_cuts(
    density, y0, sqrt(yvar), norm * prior_sd,
    c(norm * narrow * c(-7, -3, -1, 0, 1, 3, 7), norm * prior, norm * .ranking_signed_cuts,
      norm / sqrt(2) * signed, .ranking_merge_transition(projections), -as.numeric(delta), delta),
    1L, expansion
  )
  result <- .ranking_marginal(.ranking_split(cuts, refinement), density)
  if (refinement > 1L || !check_outer) return(result)
  moments <- .ranking_integration_moments(result$nodes, result$weights)
  for (n in c(2L, 4L, 8L, 16L)) {
    fine <- .ranking_marginal(.ranking_split(cuts, n), density)
    ref <- .ranking_integration_moments(fine$nodes, fine$weights)
    if (.ranking_outer_converged(result$evidence, moments, fine$evidence, ref)) return(result)
    result <- fine
    moments <- ref
  }
  stop("M=3 ranking marginal outer panels did not converge.", call. = FALSE)
}

.ranking_cones <- function(posterior, loc, cov, q, scale, refinement, expansion,
                           transition_cuts, transition_centers, check_outer = TRUE) {
  paths <- .ranking_permutations(3L)
  prior <- c(0, .05, .25, .75, 2, 4.5, 9, 16) * scale / 2.5
  upper <- max(16 * scale, 25, 2 * max(abs(q %*% loc))) * expansion
  # The two coordinates are the outer gap s and the inner gap a.
  transform <- matrix(c(-1, -1, -1, 2, 2, -1), 3L, 2L, byrow = TRUE) / 3
  peak <- posterior(matrix(loc, 1L))
  likelihood_cuts <- .ranking_merge_transition(c(.ranking_likelihood_cuts, transition_cuts))
  narrow <- sqrt(2 * min(eigen(cov, symmetric = TRUE, only.values = TRUE)$values))
  corner_cuts <- narrow * c(1, 3, 7, 12)
  sums <- outer(transition_centers, transition_centers, "+")
  crossing_cuts <- .ranking_merge_transition(outer(sums[upper.tri(sums, diag = TRUE)],
                                                   .ranking_transition_offsets, "+"))
  integrate_cones <- function(outer_refinement) {
    all <- lapply(seq_len(nrow(paths)), function(j) {
      path <- paths[j, ]
      basis <- q[path, , drop = FALSE]
      coordinate <- rbind(basis[3L, ] - basis[1L, ], basis[2L, ] - basis[1L, ])
      location <- drop(coordinate %*% loc)
      sigma <- coordinate %*% cov %*% t(coordinate)
      slope <- sigma[2L, 1L] / sigma[1L, 1L]
      outer_sd <- sqrt(sigma[1L, 1L])
      inner_sd <- sqrt(max(sigma[2L, 2L] - slope^2 * sigma[1L, 1L], 1e-14 * scale^2))
      mapping <- t(transform) %*% basis
      slice <- function(gap) {
        center <- min(max(location[2L] + slope * (gap - location[1L]), 0), gap)
        cuts <- .ranking_cuts(0, gap, center, inner_sd,
                              c(likelihood_cuts, gap - likelihood_cuts), refinement)
        .ranking_panels(cuts)
      }
      right <- upper
      for (i in seq_len(12L)) {
        aa <- as.vector(slice(right)$x)
        if (max(posterior(cbind(right, aa) %*% mapping)) < peak - 40) break
        if (i == 12L) stop("Ranking cone quadrature tails did not converge.", call. = FALSE)
        right <- right * 2
      }
      short <- rbind(coordinate[2L, ], coordinate[1L, ] - coordinate[2L, ])
      short_sd <- sqrt(diag(short %*% cov %*% t(short)))
      knots <- c(prior, likelihood_cuts, corner_cuts, crossing_cuts, as.vector(
        abs(drop(short %*% loc)) + outer(short_sd, c(-7, -3, -1, 0, 1, 3, 7))
      ))
      cuts <- .ranking_cuts(0, right, max(0, location[1L]), outer_sd, knots, outer_refinement)
      outer <- .ranking_panels(cuts)
      nodes <- as.vector(outer$x)
      outer_weights <- as.vector(outer$w)
      pieces <- lapply(seq_along(nodes), function(k) {
        inner <- slice(nodes[k])
        cbind(nodes[k], as.vector(inner$x), outer_weights[k] * as.vector(inner$w))
      })
      grid <- do.call(rbind, pieces)
      z <- grid[, 1:2] %*% mapping
      mass <- (posterior(z) - peak) + log(grid[, 3L]) - log(3) / 2
      list(mu = z %*% t(q), log_mass = mass,
           rank = matrix(rep(rev(path), each = nrow(z)), nrow(z), 3L))
    })
    log_mass <- unlist(lapply(all, "[[", "log_mass"))
    evidence <- .ranking_logsum(log_mass)
    weights <- exp(log_mass - evidence)
    list(mu = do.call(rbind, lapply(all, "[[", "mu")), weights = weights / sum(weights),
         rank = do.call(rbind, lapply(all, "[[", "rank")), evidence = evidence)
  }
  result <- integrate_cones(refinement)
  if (refinement == 1L && check_outer) {
    moments <- .ranking_integration_moments(result$mu, result$weights)
    converged <- FALSE
    for (n in c(2L, 4L, 8L, 16L)) {
      fine <- integrate_cones(n)
      ref <- .ranking_integration_moments(fine$mu, fine$weights)
      if (.ranking_outer_converged(result$evidence, moments, fine$evidence, ref)) {
        converged <- TRUE
        break
      }
      result <- fine
      moments <- ref
    }
    if (!converged) stop("M=3 ranking cone outer panels did not converge.", call. = FALSE)
  }
  result$evidence <- peak + result$evidence
  result
}

.ranking_interval <- function(grid, prob) {
  mean <- sum(grid$nodes * grid$weights)
  hdi <- .hdi_from_grid(grid$x, grid$pdf, grid$cdf, prob)
  c(mean = mean, sd = sqrt(sum((grid$nodes - mean)^2 * grid$weights)),
    median = .invert_cdf_and_pdf_hermite(.5, grid$x, grid$pdf, grid$cdf)[1L],
    hdi_low = hdi[1L], hdi_high = hdi[2L])
}

.ranking_draw_interval <- function(x, prob) {
  range <- .hdi_from_samples(x, prob)
  c(mean = mean(x), sd = if (length(x) > 1L) stats::sd(x) else 0,
    median = stats::median(x), hdi_low = range[1L], hdi_high = range[2L])
}

.ranking_predict <- function(values, weights, data, delta) {
  blocks <- unique(lapply(data$groups, "[[", "items"))
  width <- nchar(length(data$labels))
  keys <- vapply(blocks, function(i) paste(sprintf("%0*d", width, i), collapse = ""),
                 character(1L))
  blocks <- blocks[order(keys, method = "radix")]
  out <- lapply(Filter(function(items) length(items) <= 8L, blocks), function(items) {
    t <- length(items)
    paths <- .ranking_permutations(t)
    order <- if (data$order == "low_to_high") seq_len(t) else t:1L
    mean <- numeric(nrow(paths))
    local <- values[, items, drop = FALSE]
    # Accumulate posterior predictive probabilities without a draws x t! array.
    active <- which(weights > 0)
    batch <- max(1L, floor(180000 / nrow(paths)))
    a <- rep(seq_len(t), t)
    b <- rep(seq_len(t), each = t)
    observed <- lapply(seq_len(t - 1L), function(i) paths[, i] + t * (paths[, i + 1L] - 1L))
    for (start in seq.int(1L, length(active), by = batch)) {
      j <- active[start:min(start + batch - 1L, length(active))]
      diff <- local[j, b, drop = FALSE] - local[j, a, drop = FALSE]
      lp <- matrix(0, length(j), nrow(paths))
      for (i in seq_len(t - 1L)) {
        step <- if (is.null(delta)) 1 / (t - 1L) else as.numeric(delta[j, i])
        edges <- stats::pnorm(diff / sqrt(2 * step + .ranking_epsilon), log.p = TRUE)
        lp <- lp + edges[, observed[[i]], drop = FALSE]
      }
      peaks <- apply(lp, 1L, max)
      p <- exp(lp - peaks)
      mean <- mean + colSums(p * (weights[j] / rowSums(p)))
    }
    labels <- data$labels[items]
    prob <- data.frame(probability = mean / sum(mean))
    prob$block <- rep(list(labels), nrow(paths))
    prob$permutation <- lapply(seq_len(nrow(paths)), function(j) labels[paths[j, order]])
    prob[, c("block", "permutation", "probability")]
  })
  if (!length(out)) {
    return(data.frame(block = I(list()), permutation = I(list()), probability = numeric()))
  }
  do.call(rbind, out)
}

.ranking_report <- function(data, mu, weights, rank, delta, prob, engine,
                            marginal = NULL, evidence = NULL,
                            steps = NULL, diagnostics = list(), tau = NULL, subject = NULL) {
  m <- length(data$labels)
  ranked <- t(vapply(seq_len(m), function(i) colSums((rank == i) * weights), numeric(m)))
  ranked <- ranked / rowSums(ranked)
  dimnames(ranked) <- list(as.character(data$labels), as.character(seq_len(m)))
  basis <- diag(m)
  reported <- if (is.null(data$ref)) basis else sweep(basis, 2L, basis[data$ref, ], "-")
  summarize <- function(c) {
    if (!any(c != 0)) {
      return(list(stat = c(mean = 0, sd = 0, median = 0, hdi_low = 0, hdi_high = 0)))
    }
    if (is.null(marginal)) {
      x <- drop(mu %*% c)
      return(list(stat = .ranking_draw_interval(x, prob), x = x, mass = weights))
    }
    grid <- marginal(c)
    list(stat = .ranking_interval(grid, prob), x = grid$nodes, mass = grid$weights)
  }
  tbl <- lapply(seq_len(m), function(i) summarize(reported[i, ])$stat)
  product <- data.frame(product = data$labels, do.call(rbind, tbl), prob_best = ranked[, 1L],
                        row.names = NULL)
  pairs <- utils::combn(m, 2L)
  pairwise <- lapply(seq_len(ncol(pairs)), function(i) {
    a <- pairs[1L, i]
    b <- pairs[2L, i]
    s <- summarize(basis[a, ] - basis[b, ])
    row <- data.frame(product_a = data$labels[a], product_b = data$labels[b], as.list(s$stat),
                      prob_greater = sum(s$mass[s$x > 0]))
    if (!is.null(delta)) {
      row$prob_similar <- sum(s$mass[abs(s$x) <= delta])
      far <- abs(s$x) > delta
      row$prob_different <- sum(s$mass[far])
    }
    row
  })
  r_summary <- correlation <- NULL
  if (length(data$sizes) == 1L) {
    t <- data$sizes[1L]
    inc <- if (is.null(steps)) matrix(1 / (t - 1L), 1L, t - 1L) else steps
    threshold <- matrix(0, nrow(inc), t)
    for (i in 2:t) threshold[, i] <- threshold[, i - 1L] + inc[, i - 1L]
    threshold[, t] <- 1
    names <- c(paste0("r_", seq_len(t)), paste0("delta_", seq_len(t - 1L)))
    params <- cbind(threshold, inc)
    r_summary <- data.frame(parameter = names,
                            t(vapply(seq_along(names), function(i) {
                              .ranking_draw_interval(params[, i], prob)
                            }, numeric(5L))), row.names = NULL)
    r_summary <- stats::setNames(r_summary, c("parameter", names(.ranking_draw_interval(0, prob))))
    r_mean <- colMeans(threshold)
    correlation <- 1 - abs(outer(r_mean, r_mean, "-"))
  }
  tau_summary <- if (is.null(tau)) NULL else as.data.frame(as.list(.ranking_draw_interval(tau, prob)))
  subject_summary <- NULL
  if (!is.null(subject)) {
    subject_summary <- do.call(rbind, lapply(seq_along(data$subjects), function(j) {
      values <- matrix(subject[, j, ], nrow(mu), m) %*% t(reported)
      tbl <- t(vapply(seq_len(m), function(i) .ranking_draw_interval(values[, i], prob), numeric(5L)))
      data.frame(subject_id = data$subjects[j], product = data$labels, tbl)
    }))
  }
  reference <- if (is.null(data$ref)) "mean" else data$labels[data$ref]
  structure(list(products = data$labels, reference = reference, dependency = data$dependency,
                 order = data$order, engine = engine,
                 sampler = if (engine == "cmdstan") "nuts" else NULL,
                 is_hierarchical = data$hierarchical, is_weighted_likelihood = data$weighted,
                 product_summary = product, pairwise_summary = do.call(rbind, pairwise),
                 rank_probabilities = ranked, r_summary = r_summary,
                 correlation_matrix = correlation, tau_mu_summary = tau_summary,
                 subject_summary = subject_summary, predicted_probs = .ranking_predict(mu, weights, data, steps),
                 log_marginal_likelihood = evidence, diagnostics = diagnostics,
                 hdi_prob = prob, has_soft_rankings = data$has_soft_rankings,
                 has_non_unit_weights = data$has_non_unit_weights, disconnected = data$disconnected),
            class = "sensbayes_ranking_fit")
}

.ranking_base_geometry_agrees <- function(cones, marginal, centered_reference) {
  basis <- diag(3L)
  pairs <- utils::combn(3L, 2L)
  contrasts <- basis[pairs[1L, ], ] - basis[pairs[2L, ], ]
  if (centered_reference) contrasts <- rbind(contrasts, basis)
  for (i in seq_len(nrow(contrasts))) {
    contrast <- contrasts[i, ]
    axis <- marginal(contrast)
    projection <- drop(cones$mu %*% contrast)
    cone_moments <- .ranking_integration_moments(projection, cones$weights)
    axis_moments <- .ranking_integration_moments(axis$nodes, axis$weights)
    cone_positive <- if (i <= ncol(pairs)) sum(cones$weights[projection > 0]) else 0
    axis_positive <- if (i <= ncol(pairs)) sum(axis$weights[axis$nodes > 0]) else 0
    if (abs(cones$evidence - axis$evidence) > 1e-8 ||
        !.ranking_moments_agree(cone_moments, axis_moments, 1e-8) ||
        abs(cone_positive - axis_positive) > 1e-8) return(FALSE)
  }
  TRUE
}

.ranking_quadrature <- function(data, scale, delta, prob, refinement = 1L, expansion = 1) {
  if (scale < 1e-100 || scale > 1e12) {
    stop("Prior scale is outside the resolved ranking quadrature range.", call. = FALSE)
  }
  m <- length(data$labels)
  if (m == 2L) {
    g <- data$groups[[1L]]
    direction <- g$observed[, 2L] == 1L
    fit <- .ranking_m2(sum(g$mass[direction]), sum(g$mass[!direction]),
                       scale, delta, refinement, expansion)
    mu <- cbind(-fit$nodes, fit$nodes) / 2
    rank <- cbind(ifelse(fit$nodes > 0, 2L, 1L), ifelse(fit$nodes > 0, 1L, 2L))
    marginal <- function(c) {
      factor <- (c[2L] - c[1L]) / 2
      result <- fit
      result$nodes <- factor * result$nodes
      result$x <- factor * result$x
      result$pdf <- result$pdf / abs(factor)
      if (factor < 0) {
        result$x <- rev(result$x)
        result$pdf <- rev(result$pdf)
        result$cdf <- 1 - rev(result$cdf)
      }
      result
    }
    return(.ranking_report(data, mu, fit$weights, rank, delta, prob, "quadrature",
                           marginal, fit$evidence))
  }
  posterior <- function(z) {
    .ranking_core_ll(z %*% t(data$q), data) -
      log(pi) - 2 * log(scale) - rowSums((z / scale)^2)
  }
  prior_sd <- scale / sqrt(2)
  mode <- .ranking_mode(posterior, prior_sd)
  weights <- vapply(data$groups, "[[", numeric(1L), "weight")
  sizes <- lengths(lapply(data$groups, "[[", "items"))
  max_weights <- vapply(data$sizes, function(t) max(weights[sizes == t]), numeric(1L))
  total_weight <- sum(weights)
  peak <- posterior(matrix(mode$mode, 1L))
  if (total_weight >= 1e7 && peak < -1e7) {
    center_at <- function(anchor) {
      force(anchor)
      ll_difference <- .ranking_centered_core(data, drop(data$q %*% anchor))
      function(z) {
        dz <- sweep(z, 2L, anchor, "-")
        prior_difference <- rowSums((dz / scale) * (sweep(z, 2L, anchor, "+") / scale))
        ll_difference(dz %*% t(data$q)) - prior_difference
      }
    }
    initial_centered <- center_at(mode$mode)
    fit <- stats::optim(mode$mode, function(z) -initial_centered(matrix(z, 1L)), method = "BFGS",
                        control = list(ndeps = rep(1e-8, 2L), reltol = 1e-14))
    gain <- initial_centered(matrix(fit$par, 1L))
    if (is.finite(gain) && gain >= 0) {
      mode$mode <- fit$par
      peak <- peak + gain
    }
    centered <- center_at(mode$mode)
    mode$cov <- .ranking_mode_covariance(centered, prior_sd, mode$mode)
  } else {
    centered <- function(z) posterior(z) - peak
  }
  separated <- max(abs(data$q %*% mode$mode)) > 3
  transition <- .ranking_transition_cuts(max_weights, data$sizes, scale, separated)
  wide_or_separated <- scale > 5 || separated
  if (total_weight >= 1e5) mode$cov <- .ranking_local_cov(centered, mode$mode, mode$cov)
  geometry <- function(check_outer) {
    cones <- .ranking_cones(centered, mode$mode, mode$cov, data$q, scale, refinement, expansion,
                            transition$cuts, transition$centers, check_outer)
    marginals <- new.env(parent = emptyenv())
    marginal <- function(c) {
      key <- paste(c, collapse = ":")
      if (!is.null(marginals[[key]])) return(marginals[[key]])
      opposite <- marginals[[paste(-c, collapse = ":")]]
      if (is.null(opposite)) {
        result <- .ranking_axis(centered, mode$mode, mode$cov, drop(c %*% data$q),
                                prior_sd, delta, refinement, expansion, data$q,
                                transition$cuts, transition$centers, check_outer)
      } else {
        # A signed contrast and its negation share the same integral.
        result <- opposite
        result$nodes <- -opposite$nodes
        result$x <- -rev(opposite$x)
        result$pdf <- rev(opposite$pdf)
        result$cdf <- 1 - rev(opposite$cdf)
      }
      marginals[[key]] <- result
      result
    }
    list(cones = cones, marginal = marginal)
  }
  # Let two independent grids certify ordinary fits before subdividing.
  check_outer <- wide_or_separated || length(transition$centers) > 0L
  fit <- geometry(check_outer)
  if (refinement == 1L && !check_outer &&
      !.ranking_base_geometry_agrees(fit$cones, fit$marginal, is.null(data$ref))) {
    fit <- geometry(TRUE)
  }
  cones <- fit$cones
  .ranking_report(data, cones$mu, cones$weights, cones$rank, delta, prob, "quadrature",
                  fit$marginal, cones$evidence + peak)
}

.ranking_stan_data <- function(data, scale, sigma_scale, concentration) {
  n_states <- n_edges <- n_layers <- 0L
  size_n_states <- size_layer_offset <- size_final_start <- size_final_end <- integer()
  layer_start <- layer_end <- state_edge_start <- state_edge_end <- integer()
  edge_prev_state <- edge_u <- edge_v <- integer()
  for (t in data$sizes) {
    layers <- .ranking_layers(t)
    size_layer_offset <- c(size_layer_offset, n_layers + 1L)
    state_edge_start <- c(state_edge_start, rep(n_edges + 1L, t))
    state_edge_end <- c(state_edge_end, rep(n_edges, t))
    base <- n_states
    previous <- n_states
    n_states <- n_states + t
    for (j in seq_along(layers)) {
      layer <- layers[[j]]
      n <- nrow(layer$parent)
      start <- n_states + 1L
      n_states <- n_states + n
      n_layers <- n_layers + 1L
      layer_start <- c(layer_start, start)
      layer_end <- c(layer_end, n_states)
      state_edge_start <- c(state_edge_start, n_edges + 1L + j * (seq_len(n) - 1L))
      state_edge_end <- c(state_edge_end, n_edges + j * seq_len(n))
      edge_prev_state <- c(edge_prev_state, previous + as.vector(t(layer$parent)))
      edge_u <- c(edge_u, as.vector(t(layer$from)))
      edge_v <- c(edge_v, as.vector(t(layer$to)))
      n_edges <- n_edges + n * j
      previous <- start - 1L
    }
    size_n_states <- c(size_n_states, n_states - base)
    size_final_start <- c(size_final_start, utils::tail(layer_start, 1L))
    size_final_end <- c(size_final_end, n_states)
  }
  block_size <- vapply(data$groups, function(g) length(g$items), integer(1L))
  block_items <- unlist(lapply(data$groups, "[[", "items"))
  n_obs <- vapply(data$groups, function(g) length(g$mass), integer(1L))
  obs <- do.call(rbind, lapply(data$groups, "[[", "observed"))
  list(
    M = length(data$labels), Q = data$q, prior_scale = scale, sigma_scale = sigma_scale,
    concentration = concentration, free_dependency = as.integer(data$dependency == "free"),
    delta_dim = if (data$dependency == "free") data$sizes[1L] - 1L else 1L,
    S = length(data$subjects), K_sizes = length(data$sizes), block_t = array(data$sizes),
    n_states_total = n_states, n_edges_total = n_edges, n_layers_total = n_layers,
    size_n_states = array(size_n_states), size_layer_offset = array(size_layer_offset),
    layer_start = array(layer_start), layer_end = array(layer_end),
    state_edge_start = array(state_edge_start), state_edge_end = array(state_edge_end),
    edge_prev_state = array(edge_prev_state), edge_u = array(edge_u), edge_v = array(edge_v),
    size_final_start = array(size_final_start), size_final_end = array(size_final_end),
    G = length(data$groups), block_size_idx = array(match(block_size, data$sizes)),
    block_weight = array(vapply(data$groups, "[[", numeric(1L), "weight")),
    block_subject = array(vapply(data$groups, "[[", integer(1L), "subject")),
    n_items_total = length(block_items), block_items = array(block_items),
    block_item_offset = array(cumsum(block_size) - block_size + 1L),
    block_obs_start = array(cumsum(n_obs) - n_obs + 1L), block_obs_end = array(cumsum(n_obs)),
    E_obs = sum(n_obs), obs_step = array(obs[, 1L]), obs_u = array(obs[, 2L]),
    obs_v = array(obs[, 3L]), obs_weight = array(unlist(lapply(data$groups, "[[", "mass")))
  )
}

.ranking_stan <- function(data, scale, sigma_scale, concentration, delta, prob,
                          iter_warmup, iter_sampling, chains, parallel_chains,
                          adapt_delta, seed, refresh) {
  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    stop("Install cmdstanr and CmdStan to use backend='cmdstan'.", call. = FALSE)
  }
  name <- if (data$hierarchical) "hierarchical_ranking_rid" else "ranking_rid"
  path <- tryCatch(cmdstanr::cmdstan_path(), error = function(e) "")
  if (!nzchar(path) || !dir.exists(path)) stop("CmdStan is unavailable.", call. = FALSE)
  compiled <- .get_compiled_stan_model(name, paste0(name, ".stan"))
  start <- proc.time()[["elapsed"]]
  fit <- compiled$model$sample(
    data = .ranking_stan_data(data, scale, sigma_scale, concentration),
    iter_warmup = iter_warmup, iter_sampling = iter_sampling, chains = chains,
    parallel_chains = if (is.null(parallel_chains)) chains else parallel_chains,
    adapt_delta = adapt_delta, seed = seed, refresh = refresh,
    show_messages = FALSE, show_exceptions = FALSE
  )
  elapsed <- proc.time()[["elapsed"]] - start
  raw <- posterior::as_draws_array(fit$draws())
  divergence <- as.integer(sum(fit$diagnostic_summary(quiet = TRUE)$num_divergent))
  .ranking_stan_report(data, raw, divergence, chains, delta, prob, compiled$compile_sec, elapsed)
}

.ranking_stan_report <- function(data, raw, divergence, requested_chains, delta, prob,
                                 compile_sec = 0, sample_sec = 0) {
  iterations <- dim(raw)[1L]
  chains <- dim(raw)[2L]
  if (chains < requested_chains) {
    warning(sprintf("CmdStan returned %d of %d requested chains.", chains, requested_chains),
            call. = FALSE)
  }
  draws <- unclass(posterior::as_draws_matrix(raw))
  n <- nrow(draws)
  m <- length(data$labels)
  prefix <- if (data$hierarchical) "z_pop" else "z"
  z <- draws[, sprintf("%s[%d]", prefix, seq_len(m - 1L)), drop = FALSE]
  mu <- z %*% t(data$q)
  steps <- NULL
  monitored <- colnames(z)
  if (data$dependency == "free") {
    step_names <- sprintf("delta[%d]", seq_len(data$sizes[1L] - 1L))
    steps <- draws[, step_names, drop = FALSE]
    monitored <- c(monitored, step_names)
  }
  tau <- subject <- NULL
  if (data$hierarchical) {
    tau <- as.numeric(draws[, "tau_mu"])
    monitored <- c(monitored, "tau_mu", grep("^z_subject\\[", colnames(draws), value = TRUE))
    subject <- array(0, c(n, length(data$subjects), m))
    for (j in seq_along(data$subjects)) {
      offsets <- draws[, sprintf("z_subject[%d,%d]", j, seq_len(m - 1L)), drop = FALSE]
      subject[, j, ] <- mu + (tau / sqrt(2)) * (offsets %*% t(data$q))
    }
  }

  # Keep the actual CmdStan chain IDs and iteration layout for every statistic.
  diagnostic_draws <- unclass(raw)[, , monitored, drop = FALSE]
  add_mu <- function(samples, key) {
    active <- seq_len(ncol(samples))
    if (!is.null(data$ref)) {
      samples <- samples - samples[, data$ref]
      active <- setdiff(active, data$ref)
    }
    array(samples[, active, drop = FALSE], c(iterations, chains, length(active)),
          dimnames = list(dimnames(raw)[[1L]], dimnames(raw)[[2L]], sprintf(key, active)))
  }
  location_draws <- list(add_mu(mu, "mu[%d]"))
  if (!is.null(subject)) {
    for (j in seq_along(data$subjects)) {
      location_draws[[j+1L]] <- add_mu(matrix(subject[, j, ], nrow = n),
                                       sprintf("mu_subject[%d,%%d]", j))
    }
  }
  pieces <- c(list(diagnostic_draws), location_draws)
  var_names <- unlist(lapply(pieces, function(x) dimnames(x)[[3L]]))
  diag_array <- array(unlist(pieces), c(iterations, chains, length(var_names)),
                      dimnames = list(dimnames(raw)[[1L]], dimnames(raw)[[2L]], var_names))
  if (iterations >= 4L) {
    diag <- posterior::summarise_draws(
      posterior::as_draws_array(diag_array),
      rhat = if (chains > 1L) posterior::rhat else function(x) NA_real_,
      ess_bulk = posterior::ess_bulk, ess_tail = posterior::ess_tail,
      mcse_mean = posterior::mcse_mean, mcse_sd = posterior::mcse_sd
    )
  } else {
    diag <- data.frame(variable = character(), rhat = numeric(),
                       ess_bulk = numeric(), ess_tail = numeric(), mcse_mean = numeric(),
                       mcse_sd = numeric())
  }
  .warn_headline_diagnostics(diag, divergence, chains)
  max_rhat <- .safe_max_r(diag$rhat)
  diagnostics <- list(summary_table = diag, max_rhat = max_rhat, max_rhat_all = max_rhat,
                      n_chains = chains,
                      min_ess_bulk = .safe_min_r(diag$ess_bulk), min_ess_tail = .safe_min_r(diag$ess_tail),
                      divergences = divergence, num_divergent = divergence,
                      compile_sec = compile_sec, sample_sec = sample_sec)
  rank <- t(vapply(seq_len(n), function(j) order(mu[j, ], decreasing = TRUE), integer(m)))
  .ranking_report(data, mu, rep(1/n, n), rank, delta, prob, "cmdstan",
                  steps = steps, diagnostics = diagnostics, tau = tau, subject = subject)
}

.ranking_fit <- function(data, prior, sigma, r_concentration, delta, hdi_prob, backend,
                         iter_warmup, iter_sampling, chains, parallel_chains,
                         adapt_delta, seed, refresh) {
  backend <- match.arg(backend, c("auto", "quadrature", "cmdstan"))
  if (is.null(prior)) prior <- prior_normal(0, 2.5)
  if (!inherits(prior, "sensbayes_prior") || prior$family != "normal" || prior$loc != 0) {
    stop("The contrast prior must be Normal(0, positive scale).", call. = FALSE)
  }
  if (is.null(sigma)) sigma <- prior_half_normal(.5)
  if (!inherits(sigma, "sensbayes_prior") || sigma$family != "half_normal") {
    stop("sigma_prior must be HalfNormal(positive scale).", call. = FALSE)
  }
  scalar <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  if (!scalar(r_concentration) || r_concentration <= 0) {
    stop("r_concentration must be positive and finite.", call. = FALSE)
  }
  if (!is.null(delta) && (!scalar(delta) || delta <= 0)) {
    stop("delta must be positive and finite.", call. = FALSE)
  }
  if (!scalar(hdi_prob) || hdi_prob <= 0 || hdi_prob >= 1) {
    stop("hdi_prob must be strictly between zero and one.", call. = FALSE)
  }
  is_count <- function(x, min) scalar(x) && x >= min && x <= .Machine$integer.max && x == floor(x)
  if (!is.null(seed) && !is_count(seed, 0)) {
    stop("seed must be NULL or a nonnegative integer.", call. = FALSE)
  }
  if (!is_count(refresh, 0)) stop("refresh must be a nonnegative integer.", call. = FALSE)
  quadrature <- !data$hierarchical && data$dependency == "equal" && length(data$labels) %in% 2:3
  if (backend == "auto") backend <- if (quadrature) "quadrature" else "cmdstan"
  if (backend == "quadrature") {
    if (!quadrature) stop("Quadrature requires an aggregate equal-dependency fit with 2 or 3 products.",
                          call. = FALSE)
    return(.ranking_quadrature(data, prior$scale, delta, hdi_prob))
  }
  if (!is_count(iter_warmup, 0) || !is_count(iter_sampling, 2) || !is_count(chains, 1) ||
      (!is.null(parallel_chains) && !is_count(parallel_chains, 1)) ||
      !scalar(adapt_delta) || adapt_delta <= 0 || adapt_delta >= 1) {
    stop("Invalid CmdStan iteration, chain, or adapt_delta controls.", call. = FALSE)
  }
  .ranking_stan(data, prior$scale, sigma$scale, r_concentration, delta, hdi_prob,
                iter_warmup, iter_sampling, chains, parallel_chains, adapt_delta, seed, refresh)
}

#' Fit Bayesian Thurstonian ranking models
#'
#' Fits rank-induced dependencies to complete rankings of each presented
#' block. A block can be a subset of the declared products. Hard observations
#' and weighted ranking distributions share one likelihood.
#'
#' @param rankings List of vectors or matrix of complete block rankings.
#' @param counts Optional nonnegative integer counts for hard observations.
#' @param weights Optional nonnegative weights for hard observations.
#' @param soft_pmfs Optional list with `items`, `permutations`, `probs`, and
#'   optional `weight` per record. Hierarchical records also require
#'   `subject_id`.
#' @param products Optional vector of declared product labels.
#' @param reference Label of the reference product. `NULL` uses the first
#'   active product when `products` is omitted. `"mean"` uses zero-sum
#'   reporting.
#' @param dependency `"equal"` fixes equal increments within each block size.
#'   `"free"` infers a shared simplex for blocks of one size, at least three.
#' @param order `"low_to_high"` or `"high_to_low"`.
#' @param dprime_prior A zero-centered `prior_normal()` for pairwise contrasts.
#' @param mu_prior A zero-centered `prior_normal()` for population contrasts.
#' @param sigma_prior A `prior_half_normal()` for between-subject contrast SD.
#' @param subject_id Subject labels aligned with hard rankings.
#' @param r_concentration Scalar symmetric Dirichlet concentration.
#' @param delta Optional positive threshold for absolute pairwise differences.
#' @param hdi_prob Probability mass of shortest posterior intervals.
#' @param backend `"auto"`, `"quadrature"`, or `"cmdstan"`.
#' @param iter_warmup,iter_sampling Iterations per chain.
#' @param chains,parallel_chains Number of chains and maximum parallel chains.
#' @param adapt_delta Target acceptance probability for NUTS.
#' @param seed Random seed for CmdStan.
#' @param refresh Progress update interval in iterations.
#' @return An object of class `sensbayes_ranking_fit` containing product and
#'   pairwise summaries, rank and predictive probabilities, and diagnostics.
#' @examples
#' fit <- ranking_bayes(
#'   list(c("A", "B"), c("B", "A")),
#'   counts = c(16L, 8L),
#'   delta = 0.5
#' )
#' summary(fit)
#'
#' \dontrun{
#' if (requireNamespace("cmdstanr", quietly = TRUE)) {
#'   hfit <- hierarchical_ranking_bayes(
#'     list(c("A", "B", "C"), c("A", "C", "B"), c("B", "A", "C"), c("A", "B", "C")),
#'     subject_id = c("S1", "S1", "S2", "S2"),
#'     counts = c(4L, 2L, 3L, 3L),
#'     chains = 2L,
#'     parallel_chains = 2L,
#'     iter_warmup = 200L,
#'     iter_sampling = 200L,
#'     seed = 42L
#'   )
#'   summary(hfit)
#' }
#' }
#' @export
ranking_bayes <- function(rankings = NULL, counts = NULL, weights = NULL,
                          soft_pmfs = NULL, products = NULL, reference = NULL,
                          dependency = "equal", order = "low_to_high", dprime_prior = NULL,
                          r_concentration = 2, delta = NULL, hdi_prob = .95, backend = "auto",
                          iter_warmup = 1000L, iter_sampling = 2000L, chains = 4L,
                          parallel_chains = NULL, adapt_delta = .95, seed = NULL, refresh = 0L) {
  data <- .ranking_prepare(rankings, counts, weights, soft_pmfs, products, reference,
                           dependency, order)
  .ranking_fit(data, dprime_prior, NULL, r_concentration, delta, hdi_prob, backend,
                iter_warmup, iter_sampling, chains, parallel_chains, adapt_delta, seed, refresh)
}

#' @rdname ranking_bayes
#' @export
hierarchical_ranking_bayes <- function(rankings = NULL, subject_id = NULL, counts = NULL,
                                       weights = NULL, soft_pmfs = NULL, products = NULL,
                                       reference = NULL, dependency = "equal",
                                       order = "low_to_high", mu_prior = NULL, sigma_prior = NULL,
                                       r_concentration = 2, delta = NULL, hdi_prob = .95,
                                       backend = "cmdstan", iter_warmup = 1000L,
                                       iter_sampling = 2000L, chains = 4L,
                                       parallel_chains = NULL, adapt_delta = .95,
                                       seed = NULL, refresh = 0L) {
  data <- .ranking_prepare(rankings, counts, weights, soft_pmfs, products, reference,
                           dependency, order, TRUE, subject_id)
  .ranking_fit(data, mu_prior, sigma_prior, r_concentration, delta, hdi_prob, backend,
                iter_warmup, iter_sampling, chains, parallel_chains, adapt_delta, seed, refresh)
}

#' Published rank-induced Thurstonian ranking data
#'
#' `ennis2013_table3()` returns the 1,000 simulated rankings from Table 3 of
#' Ennis and Ennis (2013). `mckeon_gifts()` returns the 178 single-gift
#' preferences reported in their Table 4c.
#'
#' @return A list with the permutation matrix, counts, products, rank order, and
#'   bibliographic source.
#' @examples
#' tbl <- ennis2013_table3()
#' sum(tbl$counts)
#' gifts <- mckeon_gifts()
#' sum(gifts$counts)
#' @export
ennis2013_table3 <- function() {
  paths <- .ranking_permutations(4L)
  list(rankings = matrix(as.character(paths[nrow(paths):1L, ]), 24L, 4L),
       counts = c(22L, 25L, 18L, 32L, 21L, 32L, 24L, 25L, 19L, 50L, 23L, 54L,
                  29L, 37L, 27L, 55L, 52L, 78L, 42L, 50L, 43L, 77L, 68L, 97L),
       products = as.character(1:4), order = "low_to_high",
       source = "Ennis & Ennis (2013), Table 3, p. 141")
}

#' @rdname ennis2013_table3
#' @export
mckeon_gifts <- function() {
  paths <- .ranking_permutations(4L)
  list(rankings = matrix(as.character(paths[, 4:1]), 24L, 4L),
       counts = c(13L, 3L, 10L, 7L, 5L, 4L, 14L, 9L, 15L, 13L, 2L, 5L,
                  4L, 4L, 7L, 9L, 8L, 9L, 6L, 6L, 4L, 10L, 4L, 7L),
       products = as.character(1:4), order = "low_to_high",
       source = "Ennis & Ennis (2013), Table 4c, pp. 142-143")
}

#' @export
summary.sensbayes_ranking_fit <- function(object, ...) {
  object$product_summary
}

#' @export
print.sensbayes_ranking_fit <- function(x, ...) {
  cat("Bayesian Thurstonian ranking (", x$engine, ")\n", sep = "")
  print(x$product_summary, row.names = FALSE, ...)
  invisible(x)
}

#' @export
plot.sensbayes_ranking_fit <- function(x, ..., xlim = NULL) {
  tab <- x$product_summary
  ii <- seq_len(nrow(tab))
  if (is.null(xlim)) xlim <- range(tab$hdi_low, tab$hdi_high)
  graphics::plot(tab$mean, ii, yaxt = "n", ylab = "", xlab = "Product location (d-prime scale)",
                 xlim = xlim, ...)
  graphics::axis(2L, at = ii, labels = tab$product, las = 1L)
  graphics::segments(tab$hdi_low, ii, tab$hdi_high, ii)
  invisible(x)
}


.ranking_mills <- function(a) {
  tail <- a < -8
  upper <- a > 40
  middle <- a >= -8 & a <= 40
  m <- h <- a
  m[upper] <- h[upper] <- 0
  x <- -a[tail]
  cf <- numeric(length(x))
  for (k in 30:1) cf <- k / (x + cf)
  m[tail] <- x + cf
  finite <- is.finite(x)
  tail_h <- rep(1, length(x))
  tail_h[finite] <- (x[finite] + cf[finite]) * cf[finite]
  h[tail] <- tail_h
  mid <- a[middle]
  ratio <- exp(stats::dnorm(mid, log = TRUE) - stats::pnorm(mid, log.p = TRUE))
  m[middle] <- ratio
  h[middle] <- ratio * (mid + ratio)
  list(m = m, h = h)
}

.ranking_dp_logz_and_grad <- function(mu, delta) {
  t <- length(mu)
  if (t == 2L) return(list(log_z = 0, mu = c(0, 0), delta = 0))
  inv <- 1 / sqrt(2 * delta + .ranking_epsilon)
  diff <- outer(mu, mu, function(u, v) v - u)
  layers <- .ranking_layers(t)
  key <- paste0("mle_index_", t)
  inds <- .ranking_cache[[key]]
  if (is.null(inds)) {
    inds <- lapply(layers, function(layer) {
      parent <- as.vector(layer$parent)
      edge <- as.vector(layer$from + t * (layer$to - 1L))
      list(parent = parent, edge = edge, parent_order = unique(parent),
           edge_order = unique(edge), n = nrow(layer$parent))
    })
    .ranking_cache[[key]] <- inds
  }
  forward <- vector("list", t)
  forward[[1L]] <- numeric(t)
  scores <- vector("list", t - 1L)
  for (j in seq_len(t - 1L)) {
    ix <- inds[[j]]
    edge <- stats::pnorm(diff * inv[j], log.p = TRUE)
    scores[[j]] <- forward[[j]][ix$parent] + edge[ix$edge]
    forward[[j + 1L]] <- .ranking_rowlogsum(matrix(scores[[j]], nrow = ix$n))
  }
  total <- .ranking_logsum(forward[[t]])
  adjoint <- exp(forward[[t]] - total)
  gmu <- numeric(t)
  gd <- numeric(t - 1L)
  for (j in (t - 1L):1L) {
    ix <- inds[[j]]
    values <- adjoint * exp(scores[[j]] - forward[[j + 1L]])
    adjoint <- numeric(length(forward[[j]]))
    adjoint[ix$parent_order] <- rowsum(values, ix$parent, reorder = FALSE)[, 1L]
    edge_mass <- matrix(0, t, t)
    edge_mass[ix$edge_order] <- rowsum(values, ix$edge, reorder = FALSE)[, 1L]
    a <- diff * inv[j]
    m <- .ranking_mills(a)$m
    score <- edge_mass * m
    gmu <- gmu + (colSums(score) - rowSums(score)) * inv[j]
    gd[j] <- -sum(score * a) * inv[j]^2
  }
  list(log_z = total, mu = gmu, delta = gd)
}

.ranking_mle_steps <- function(t, eta) {
  if (!length(eta)) return(list(delta = rep(1 / (t - 1L), t - 1L),
                                jac = matrix(numeric(), t - 1L, 0L)))
  eta <- c(0, eta)
  steps <- exp(eta - max(eta))
  steps <- steps / sum(steps)
  jac <- steps * sweep(diag(t - 1L)[, -1L, drop = FALSE], 2L, steps[-1L])
  list(delta = steps, jac = jac)
}

.ranking_mle_blocks <- function(data) {
  lapply(data$groups, function(g) {
    t <- length(g$items)
    g$contrast <- diag(t)[g$observed[, 3L], , drop = FALSE] -
      diag(t)[g$observed[, 2L], , drop = FALSE]
    g
  })
}

.ranking_mle_norm_hessian <- function(local, eta) {
  t <- length(local)
  point <- c(local, eta)
  gradient <- function(x) {
    update <- .ranking_mle_steps(t, x[-seq_len(t)])
    dp <- .ranking_dp_logz_and_grad(x[seq_len(t)], update$delta)
    c(dp$mu, drop(crossprod(dp$delta, update$jac)))
  }
  h <- vapply(seq_along(point), function(j) {
    offset <- numeric(length(point))
    offset[j] <- 1e-6
    (gradient(point + offset) - gradient(point - offset)) / 2e-6
  }, numeric(length(point)))
  ix <- seq_len(t)
  # Remove local translation directions on both the pure and cross blocks.
  h[ix, ] <- sweep(h[ix, , drop = FALSE], 2L, colMeans(h[ix, , drop = FALSE]))
  h[, ix] <- h[, ix, drop = FALSE] - rowMeans(h[, ix, drop = FALSE])
  h
}

.ranking_mle_objective <- function(data, blocks, free) {
  q <- data$q
  nz <- ncol(q)
  ne <- if (free) data$sizes[1L] - 2L else 0L
  w <- sum(vapply(blocks, "[[", numeric(1L), "weight"))
  sz <- seq_len(nz)
  se <- nz + seq_len(ne)

  evaluate <- function(theta, hessian = FALSE) {
    mu <- drop(q %*% theta[sz])
    eta <- theta[se]
    m <- length(mu)
    grad_mu <- numeric(m)
    grad_eta <- numeric(ne)
    loss <- numeric(length(blocks))
    full_h <- if (hessian) matrix(0, m + ne, m + ne) else NULL
    for (i in seq_along(blocks)) {
      b <- blocks[[i]]
      ix <- b$items
      t <- length(ix)
      k <- b$observed[, 1L]
      local <- mu[ix]
      update <- .ranking_mle_steps(t, eta)
      steps <- update$delta
      jac <- update$jac
      inv <- 1 / sqrt(2 * steps[k] + .ranking_epsilon)
      a <- (local[b$observed[, 3L]] - local[b$observed[, 2L]]) * inv
      dmu <- b$contrast * inv
      mills <- .ranking_mills(a)
      mass <- b$mass / w
      ratio <- b$weight / w
      da_step <- -a * inv^2
      deta <- jac[k, , drop = FALSE] * da_step
      norm <- .ranking_dp_logz_and_grad(local, steps)
      loss[i] <- ratio * norm$log_z - sum(mass * stats::pnorm(a, log.p = TRUE))
      grad_mu[ix] <- grad_mu[ix] + ratio * norm$mu - drop(crossprod(mass * mills$m, dmu))
      grad_eta <- grad_eta + ratio * drop(crossprod(norm$delta, jac)) -
        drop(crossprod(mass * mills$m, deta))

      if (hessian) {
        da <- cbind(dmu, deta)
        observed <- crossprod(da, da * (mass * mills$h))
        if (ne) {
          loc <- seq_len(t)
          sl <- t + seq_len(ne)
          cross <- crossprod(dmu, jac[k, , drop = FALSE] * (mass * mills$m * inv^2))
          observed[loc, sl] <- observed[loc, sl] + cross
          observed[sl, loc] <- observed[sl, loc] + t(cross)
          softmax_cov <- diag(steps[-1L], ne) - tcrossprod(steps[-1L])
          for (l in seq_along(k)) {
            j <- k[l]
            j_outer <- tcrossprod(jac[j, ])
            second <- if (steps[j] > 0) j_outer / steps[j] - steps[j] * softmax_cov else j_outer
            observed[sl, sl] <- observed[sl, sl] - mass[l] * mills$m[l] *
              (3 * a[l] * inv[l]^4 * j_outer + da_step[l] * second)
          }
        }
        if (t > 2L) observed <- observed + ratio * .ranking_mle_norm_hessian(local, eta)
        where <- c(ix, m + seq_len(ne))
        full_h[where, where] <- full_h[where, where] + observed
      }
    }
    if (hessian) {
      basis <- matrix(0, m + ne, nz + ne)
      basis[seq_len(m), sz] <- q
      if (ne) basis[m + seq_len(ne), se] <- diag(ne)
      full_h <- crossprod(basis, full_h %*% basis)
      full_h <- (full_h + t(full_h)) / 2
    }
    list(loss = sum(loss), gradient = c(drop(crossprod(q, grad_mu)), grad_eta), h = full_h)
  }

  difference <- function(theta, baseline, null = FALSE) {
    fit <- drop(q %*% theta[sz])
    start <- drop(q %*% baseline[sz])
    sum(vapply(blocks, function(b) {
      t <- length(b$items)
      mu <- fit[b$items]
      mu0 <- start[b$items]
      step <- .ranking_mle_steps(t, theta[se])$delta
      step0 <- .ranking_mle_steps(t, baseline[se])$delta
      edges <- .ranking_edge(mu, step)
      edges0 <- .ranking_edge(mu0, step0)
      log_z <- log_z0 <- 0
      if (t != 2L) {
        log_z <- .ranking_dp(edges, t)
        log_z0 <- .ranking_dp(edges0, t)
      }
      obs <- b$observed
      terms <- vapply(seq_len(nrow(obs)), function(i) {
        k <- obs[i, 1L]
        u <- obs[i, 2L]
        v <- obs[i, 3L]
        edges[[k]][u, v] - edges0[[k]][u, v]
      }, numeric(1L))
      if (null) {
        a <- (mu[obs[, 3L]] - mu[obs[, 2L]]) /
          sqrt(2 * step[obs[, 1L]] + .ranking_epsilon)
        near <- abs(a) < 1
        terms[near] <- log1p(.ranking_mle_erf(a[near] / sqrt(2)))
      }
      log_ratio <- log_z - log_z0
      if (null && t > 2L) {
        diff <- outer(mu, mu, function(u, v) v - u)
        edge_a <- lapply(sqrt(4 * step + 2 * .ranking_epsilon), function(scale) diff / scale)
        if (max(abs(unlist(edge_a))) < .01) {
          log_ratio <- .ranking_mle_near_null_log_z(lapply(edge_a, .ranking_mle_erf), t)
        }
      }
      sum(b$mass * (terms - log_ratio / (t - 1L)))
    }, numeric(1L)))
  }
  list(evaluate = evaluate, difference = difference, nz = nz, ne = ne,
       size = nz + ne, weight = w, q = q, sz = sz, se = se)
}

.ranking_mle_erf <- function(x) sign(x) * stats::pgamma(x^2, .5)

.ranking_mle_near_null_log_z <- function(relative_edge, t) {
  # Normalize each state by its uniform mass and retain only its deviation from one.
  dev <- numeric(t)
  layers <- .ranking_layers(t)
  for (step in seq_along(layers)) {
    layer <- layers[[step]]
    old <- dev[layer$parent]
    edge <- relative_edge[[step]][as.vector(layer$from + t * (layer$to - 1L))]
    dev <- rowMeans(matrix(old + edge + old * edge, nrow(layer$parent)))
  }
  log1p(mean(dev))
}

.ranking_mle_certified <- function(h) {
  if (any(!is.finite(h))) return(FALSE)
  values <- eigen(h, symmetric = TRUE, only.values = TRUE)$values
  low <- min(values)
  high <- max(values)
  low > 1e-10 * max(1, high) && high / low <= 1e12
}

.ranking_mle_search <- function(start, evaluate) {
  last <- NULL
  result <- NULL
  cached <- function(x) {
    if (!identical(last, x)) {
      result <<- evaluate(x)
      last <<- x
    }
    result
  }
  tryCatch(
    stats::nlminb(start, function(x) cached(x)$loss,
                  function(x) cached(x)$gradient,
                  control = list(iter.max = 500L, eval.max = 1000L,
                                 rel.tol = .Machine$double.eps, x.tol = 1e-10)),
    error = function(e) NULL
  )
}

.ranking_mle_step <- function(h, gradient) {
  if (any(!is.finite(h)) || any(!is.finite(gradient))) return(NULL)
  values <- eigen(h, symmetric = TRUE, only.values = TRUE)$values
  if (min(values) <= 1e-12 * max(1, values)) return(NULL)
  step <- tryCatch(-drop(solve(h, gradient, tol = 0)), error = function(e) NULL)
  if (any(!is.finite(step))) NULL else step
}

.ranking_mle_boundary_beats <- function(obj, point, loss) {
  steps <- .ranking_mle_steps(obj$ne + 2L, point[obj$se])$delta
  for (i in seq_along(steps)) {
    # Profile the locations on a near-boundary slice through this increment.
    near <- steps
    near[i] <- 0
    near <- near * ((1 - 1e-5) / sum(near))
    near[i] <- 1e-5
    eta <- log(near[-1L] / near[1L])
    profile <- function(z) {
      evaluated <- obj$evaluate(c(z, eta))
      list(loss = evaluated$loss, gradient = evaluated$gradient[obj$sz])
    }
    fit <- .ranking_mle_search(point[obj$sz], profile)
    if (!is.null(fit) && all(is.finite(fit$par)) && is.finite(fit$objective) &&
        fit$objective < loss - 64 * .Machine$double.eps * max(1, abs(loss))) return(TRUE)
  }
  FALSE
}

.ranking_mle_fit <- function(obj, starts) {
  evaluate <- obj$evaluate
  best <- starts[[1L]]
  best_loss <- evaluate(best)$loss
  search <- function(starts) {
    for (start in starts) {
      opt <- .ranking_mle_search(start, evaluate)
      if (!is.null(opt) && all(is.finite(opt$par)) && is.finite(opt$objective) &&
          opt$objective < best_loss) {
        best <<- opt$par
        best_loss <<- opt$objective
      }
    }
  }
  search(starts)
  at <- evaluate(best, TRUE)
  if (obj$ne && max(abs(at$gradient)) <= 1e-5 && all(is.finite(at$h))) {
    eig <- eigen(at$h, symmetric = TRUE)
    j <- which.min(eig$values)
    if (eig$values[j] < -1e-8) {
      offset <- 0.05 * eig$vectors[, j]
      search(list(best + offset, best - offset))
      at <- evaluate(best, TRUE)
    }
  }
  for (i in seq_len(8L)) {
    step <- .ranking_mle_step(at$h, at$gradient)
    if (is.null(step)) break
    score <- max(abs(at$gradient))
    if (max(score, abs(step)) <= 1e-12) break
    accepted <- FALSE
    for (backtrack in 0:23) {
      next_point <- best + 0.5^backtrack * step
      if (any(!is.finite(next_point))) next
      next_at <- evaluate(next_point)
      if (!is.finite(next_at$loss) || any(!is.finite(next_at$gradient))) next
      if (max(abs(next_at$gradient)) < score &&
          next_at$loss <= at$loss + 8 * .Machine$double.eps * max(1, abs(at$loss))) {
        best <- next_point
        at <- evaluate(best, TRUE)
        accepted <- TRUE
        break
      }
    }
    if (!accepted) break
  }
  stationary <- max(abs(at$gradient)) <= 1e-7
  pd <- .ranking_mle_certified(at$h)
  status <- "did_not_converge"
  if (obj$ne && min(.ranking_mle_steps(obj$ne + 2L, best[obj$se])$delta) < 1e-4) {
    status <- "boundary_threshold"
  } else if (obj$ne && max(abs(obj$q %*% best[obj$sz])) < 1e-6 && !pd) {
    status <- "unidentified_thresholds"
  } else if (stationary && !pd) {
    status <- "non_pd_hessian"
  } else if (stationary && pd) {
    step <- .ranking_mle_step(at$h, at$gradient)
    if (!is.null(step) && max(abs(step)) <= 1e-7) {
      status <- if (obj$ne && .ranking_mle_boundary_beats(obj, best, at$loss))
        "boundary_threshold" else "ok"
    }
  }
  list(point = best, loss = at$loss, h = at$h, status = status)
}

.ranking_mle_graph <- function(data, blocks) {
  m <- length(data$labels)
  arcs <- matrix(FALSE, m, m)
  presented <- diag(TRUE, m)
  for (b in blocks) {
    arcs[cbind(b$items[b$observed[, 2L]], b$items[b$observed[, 3L]])] <- TRUE
    presented[b$items, b$items] <- TRUE
  }
  reachable <- function(x) {
    diag(x) <- TRUE
    for (j in seq_len(m)) x <- x | outer(x[, j], x[j, ], "&")
    x
  }
  if (!all(reachable(presented))) {
    return(list(status = "disconnected",
                message = paste("The comparison graph is disconnected.",
                                "Relative locations across groups are unidentified.")))
  }
  paths <- reachable(arcs)
  if (all(paths)) return(list(status = "ok", message = ""))
  remaining <- seq_len(m)
  sinks <- sources <- character()
  while (length(remaining)) {
    first <- remaining[1L]
    members <- which(paths[first, ] & paths[, first])
    remaining <- setdiff(remaining, members)
    labels <- paste(data$labels[members], collapse = ", ")
    phrase <- function(direction) {
      if (length(members) == 1L) paste(labels, "was never ranked", direction, "another product")
      else paste0("no product in {", labels, "} was ever ranked ", direction,
                  " a product outside that group")
    }
    if (sum(paths[first, ]) == length(members)) sinks <- c(sinks, phrase("below"))
    if (sum(paths[, first]) == length(members)) sources <- c(sources, phrase("above"))
  }
  message <- paste0("The frequentist MLE does not exist for these data because the rankings ",
                    "are separated: ", paste(c(sinks, sources), collapse = "; "), ".")
  list(status = "separated", message = message)
}

.ranking_mle_messages <- c(
  ok = "",
  boundary_threshold = paste("A free rank-threshold increment approached zero, so interior Wald",
                             "standard errors are unavailable. Try Equal dependency or the Bayesian model."),
  unidentified_thresholds = "Rank thresholds are unidentified when product locations coincide.",
  non_pd_hessian = paste("The observed Fisher information is singular or ill-conditioned, so",
                         "Wald standard errors are unavailable."),
  did_not_converge = "The likelihood optimization did not converge."
)

.ranking_mle_weight_note <- paste("Weighted rankings use a pseudo-likelihood.",
                                 "The standard errors and intervals are model-based.")

.ranking_mle_report <- function(data, obj, blocks, fit, status, message,
                                level, delta, dependency_test = NULL) {
  labels <- data$labels
  m <- length(labels)
  pairs <- utils::combn(m, 2L)
  n_pairs <- ncol(pairs)
  means <- product_se <- rep(NA_real_, m)
  diff <- diff_se <- rep(NA_real_, n_pairs)
  critical <- stats::qnorm((1 - level) / 2, lower.tail = FALSE)
  r_summary <- correlation <- NULL
  prediction <- data.frame(block = I(list()), permutation = I(list()), probability = numeric())
  ll <- null_ll <- aic <- bic <- NA_real_
  lrt <- wald <- dep <- rep(NA_real_, 3L)
  dep_note <- NULL

  interval <- function(x, se) {
    data.frame(estimate = x, se = se, ci_low = x - critical * se,
               ci_high = x + critical * se)
  }
  inference <- function(x, se) {
    out <- interval(x, se)
    score <- rep(NA_real_, length(x))
    positive <- which(se > 0)
    if (!data$weighted) score[positive] <- x[positive] / se[positive]
    out$z_stat <- score
    out$p_value <- 2 * stats::pnorm(-abs(score))
    out
  }
  threshold_names <- function(t) c(paste0("r_", seq_len(t)), paste0("delta_", seq_len(t - 1L)))
  if (status == "ok") {
    z <- fit$point[obj$sz]
    eta <- fit$point[obj$se]
    location <- drop(data$q %*% z)
    ll <- -obj$weight * fit$loss
    null_ll <- -sum(vapply(blocks, function(b) b$weight * lgamma(length(b$items) + 1), numeric(1L)))
    chol_h <- chol(fit$h)
    standard_errors <- function(jac) {
      whitened <- forwardsolve(t(chol_h), t(jac))
      sqrt(colSums(whitened^2)) / sqrt(obj$weight)
    }
    basis <- data$q
    if (!is.null(data$ref)) basis <- sweep(basis, 2L, basis[data$ref, ])
    means <- drop(basis %*% z)
    product_se <- standard_errors(cbind(basis, matrix(0, m, obj$ne)))
    contrasts <- data$q[pairs[1L, ], , drop = FALSE] -
      data$q[pairs[2L, ], , drop = FALSE]
    diff <- drop(contrasts %*% z)
    diff_se <- standard_errors(cbind(contrasts, matrix(0, n_pairs, obj$ne)))
    steps <- NULL
    if (length(data$sizes) == 1L) {
      t <- data$sizes[1L]
      update <- .ranking_mle_steps(t, eta)
      steps <- update$delta
      r <- c(0, cumsum(steps))
      r[t] <- 1
      r_jac <- matrix(0, t, obj$ne)
      if (obj$ne) {
        for (j in seq_len(obj$ne)) r_jac[-1L, j] <- cumsum(update$jac[, j])
        r_jac[t, ] <- 0
      }
      jac <- cbind(matrix(0, 2L * t - 1L, obj$nz), rbind(r_jac, update$jac))
      r_summary <- cbind(parameter = threshold_names(t),
                         interval(c(r, steps), standard_errors(jac)))
      correlation <- 1 - abs(outer(r, r, "-"))
    }
    prediction <- .ranking_predict(matrix(location, nrow = 1L), 1, data,
                                   if (obj$ne) matrix(steps, nrow = 1L) else NULL)
    if (!data$weighted) {
      aic <- 2 * obj$size - 2 * ll
      bic <- log(obj$weight) * obj$size - 2 * ll
      if (data$dependency == "equal") {
        lr <- max(0, 2 * obj$difference(fit$point, numeric(obj$size), null = TRUE))
        wt <- drop(crossprod(z, fit$h %*% z)) * obj$weight
        lrt <- c(lr, obj$nz, stats::pchisq(lr, obj$nz, lower.tail = FALSE))
        wald <- c(wt, obj$nz, stats::pchisq(wt, obj$nz, lower.tail = FALSE))
      } else if (!is.null(dependency_test)) {
        dep <- c(dependency_test, obj$ne, stats::pchisq(dependency_test, obj$ne, lower.tail = FALSE))
      } else {
        dep_note <- paste("The equal-vs-free likelihood ratio test requires a regular",
                          "equal fit with differing products.")
      }
    }
  } else if (length(data$sizes) == 1L) {
    t <- data$sizes[1L]
    missing <- rep(NA_real_, 2L * t - 1L)
    r_summary <- cbind(parameter = threshold_names(t), interval(missing, missing))
  }
  product <- cbind(product = labels, inference(means, product_se))
  pairwise <- cbind(product_a = labels[pairs[1L, ]], product_b = labels[pairs[2L, ]],
                    inference(diff, diff_se))
  if (!is.null(delta)) {
    pairwise$p_similar <- if (data$weighted) NA_real_ else
      stats::pnorm((abs(diff) - delta) / diff_se)
  }
  structure(list(products = labels, reference = if (is.null(data$ref)) "mean" else labels[data$ref],
                 dependency = data$dependency, order = data$order, conf_level = level,
                 is_weighted_likelihood = data$weighted, converged = status == "ok",
                 status = status, status_message = message, product_summary = product,
                 pairwise_summary = pairwise, r_summary = r_summary, correlation_matrix = correlation,
                 predicted_probs = prediction, log_likelihood = ll, null_log_likelihood = null_ll,
                 n_params = obj$size, total_weight = obj$weight, aic = aic, bic = bic,
                 lrt_stat = lrt[1L], lrt_df = as.integer(lrt[2L]), lrt_p = lrt[3L],
                 wald_stat = wald[1L], wald_df = as.integer(wald[2L]), wald_p = wald[3L],
                 dependency_lrt_stat = dep[1L], dependency_lrt_df = as.integer(dep[2L]),
                 dependency_lrt_p = dep[3L], dependency_lrt_note = dep_note),
            class = "sensbayes_ranking_mle")
}

#' Maximum likelihood estimates for Thurstonian rankings
#'
#' Fits aggregate hard rankings, soft ranking probabilities, or both. The fit
#' reports structured status information and observed-information Wald intervals
#' when the estimates are certified. Weighted fits report model-based standard
#' errors and intervals and omit p-values and model comparison statistics.
#'
#' @inheritParams ranking_bayes
#' @param soft_pmfs Optional list of aggregate soft ranking records. Each record
#'   contains `items`, `permutations`, `probs`, and an optional `weight`.
#' @param conf_level Coverage of the Wald confidence intervals, strictly between
#'   zero and one.
#' @param x A ranking MLE fit.
#' @param object A ranking MLE fit.
#' @param ... Additional arguments for S3 methods.
#' @return An object of class `sensbayes_ranking_mle` with product, pairwise, and
#'   rank-threshold summaries, plug-in permutation probabilities, likelihood
#'   statistics, and a convergence status.
#' @examples
#' tbl <- ennis2013_table3()
#' fit <- ranking_mle(
#'   tbl$rankings, counts = tbl$counts, products = tbl$products, order = tbl$order
#' )
#' summary(fit)
#' @export
ranking_mle <- function(rankings = NULL, counts = NULL, weights = NULL,
                        soft_pmfs = NULL, products = NULL, reference = NULL,
                        dependency = c("equal", "free"),
                        order = c("low_to_high", "high_to_low"),
                        delta = NULL, conf_level = 0.95) {
  dependency <- match.arg(dependency)
  order <- match.arg(order)
  if (!is.numeric(conf_level) || length(conf_level) != 1L || !is.finite(conf_level) ||
      conf_level <= 0 || conf_level >= 1) {
    stop("conf_level must be finite and in (0, 1).", call. = FALSE)
  }
  if (!is.null(delta) && (!is.numeric(delta) || length(delta) != 1L ||
      !is.finite(delta) || delta <= 0)) {
    stop("delta must be finite and positive.", call. = FALSE)
  }
  data <- .ranking_prepare(rankings, counts, weights, soft_pmfs, products, reference,
                           dependency, order, warn_disconnected = FALSE,
                           reject_soft_underflow = TRUE)
  blocks <- .ranking_mle_blocks(data)
  obj <- .ranking_mle_objective(data, blocks, dependency == "free")
  graph <- .ranking_mle_graph(data, blocks)
  if (graph$status != "ok") {
    return(.ranking_mle_report(data, obj, blocks, NULL, graph$status, graph$message, conf_level, delta))
  }
  equal <- .ranking_mle_objective(data, blocks, FALSE)
  eq_fit <- .ranking_mle_fit(equal, list(numeric(equal$size)))
  if (eq_fit$status == "ok") {
    rows <- lapply(seq_len(nrow(equal$q)), function(i) equal$q[i, ])
    eq_fit <- .ranking_mle_fit(equal, c(list(eq_fit$point, -eq_fit$point), rows, lapply(rows, `-`)))
  }
  fit <- eq_fit
  test <- NULL
  if (obj$ne) {
    nested <- c(eq_fit$point, numeric(obj$ne))
    starts <- list(nested, numeric(obj$size))
    for (j in seq_len(obj$ne + 1L)) {
      for (skew in c(-3, 3, -8, 8)) {
        logits <- numeric(obj$ne + 1L)
        logits[j] <- skew
        starts[[length(starts) + 1L]] <- c(eq_fit$point, logits[-1L] - logits[1L])
      }
    }
    fit <- .ranking_mle_fit(obj, starts)
    improvement <- obj$difference(fit$point, nested)
    tolerance <- max(1e-10, 64 * .Machine$double.eps * max(1, abs(eq_fit$loss * obj$weight)))
    if (!is.finite(improvement) || improvement < -tolerance) fit$status <- "did_not_converge"
    if (fit$status == "ok" && eq_fit$status == "ok" && !data$weighted &&
        max(abs(data$q %*% eq_fit$point)) > 1e-5 &&
        .ranking_mle_certified(obj$evaluate(nested, TRUE)$h)) {
      test <- max(0, 2 * improvement)
    }
  }
  if (data$weighted && fit$status == "ok") warning(.ranking_mle_weight_note, call. = FALSE)
  .ranking_mle_report(data, obj, blocks, fit, fit$status, .ranking_mle_messages[[fit$status]],
                      conf_level, delta, test)
}

#' @rdname ranking_mle
#' @export
print.sensbayes_ranking_mle <- function(x, ...) {
  if (x$converged) print(x$product_summary, ...) else cat(x$status_message, "\n", sep = "")
  invisible(x)
}

#' @rdname ranking_mle
#' @export
summary.sensbayes_ranking_mle <- function(object, ...) object$product_summary
