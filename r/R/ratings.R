# Thurstonian ordered-category ratings analysis (MLE and Bayesian via Stan).

.ratings_sqrt2 <- sqrt(2)
.ratings_inv_sqrt2 <- 1 / sqrt(2)
.ratings_log_sqrt_2pi <- 0.5 * log(2 * pi)
.ratings_log_2 <- log(2)

.ratings_mle_messages <- c(
  ok = "",
  boundary = paste(
    "Category boundaries collapsed or diverged, so interior Wald standard",
    "errors are unavailable."
  ),
  singular = paste(
    "The observed Fisher information is singular or ill-conditioned, so",
    "Wald standard errors are unavailable."
  ),
  insufficient_data = paste(
    "Insufficient active categories or product observations to identify",
    "the ordered-category model."
  ),
  did_not_converge = "The likelihood optimization did not converge."
)

.ratings_mle_weight_note <- paste(
  "Weighted ratings use a pseudo-likelihood.",
  "The standard errors and intervals are model-based."
)

.ratings_scale_type <- function(scale_type) {
  if (!is.character(scale_type) || length(scale_type) != 1L || is.na(scale_type)) {
    stop("scale_type must be 'standard', 'jar', or 'relative'.", call. = FALSE)
  }
  canon <- tolower(trimws(scale_type))
  if (!canon %in% c("standard", "jar", "relative")) {
    stop("scale_type must be 'standard', 'jar', or 'relative'.", call. = FALSE)
  }
  canon
}

.ratings_unique_labels <- function(x, name) {
  if (is.factor(x)) x <- as.character(x)
  if ((!is.character(x) && !is.numeric(x)) || !is.null(dim(x)) ||
      length(x) == 0L || anyNA(x) || (is.numeric(x) && any(!is.finite(x)))) {
    stop(sprintf("%s must be a non-empty vector of strings or finite numbers.", name),
         call. = FALSE)
  }
  if (is.character(x) && any(!nzchar(trimws(x, whitespace = "[\\h\\v]")))) {
    stop(sprintf("%s must not contain blank labels.", name), call. = FALSE)
  }
  if (anyDuplicated(x)) {
    stop(sprintf("%s must not contain duplicate labels.", name), call. = FALSE)
  }
  unname(x)
}

.ratings_scalar_label <- function(x, name) {
  if (is.factor(x)) x <- as.character(x)
  if ((!is.character(x) && !is.numeric(x)) || !is.null(dim(x)) ||
      length(x) != 1L || is.na(x) || (is.numeric(x) && !is.finite(x))) {
    stop(sprintf("%s must be a non-missing string or finite number.", name),
         call. = FALSE)
  }
  if (is.character(x) && !nzchar(trimws(x, whitespace = "[\\h\\v]"))) {
    stop(sprintf("%s must not be blank.", name), call. = FALSE)
  }
  unname(x)
}

.ratings_check_count_int <- function(x, name = "counts") {
  if (!is.numeric(x) || is.logical(x) || any(!is.finite(x)) ||
      any(x != floor(x)) || any(x < 0 | x > .Machine$integer.max)) {
    stop(sprintf("%s must contain integers in 0..INT32_MAX.", name), call. = FALSE)
  }
  as.double(x)
}

.ratings_check_weight <- function(x) {
  if (!is.numeric(x) || is.logical(x) || length(x) != 1L || !is.finite(x) || x < 0) {
    stop("weights must be finite nonnegative numbers.", call. = FALSE)
  }
  as.double(x)
}

.ratings_prepare <- function(counts = NULL, data = NULL, product = NULL, rating = NULL,
                             subject_id = NULL, weights = NULL, soft_pmfs = NULL,
                             products = NULL, categories = NULL, n_categories = NULL,
                             reference = NULL, scale_type = "standard",
                             hierarchical = FALSE, reject_soft_underflow = FALSE) {
  canon_scale <- .ratings_scale_type(scale_type)
  is_relative <- canon_scale %in% c("jar", "relative")

  if (is_relative && !is.null(reference)) {
    stop("reference cannot be set for scale_type='jar' or 'relative'; ",
         "the middle category anchors ideal/reference at 0.", call. = FALSE)
  }

  declared_products <- if (is.null(products)) NULL else .ratings_unique_labels(products, "products")
  declared_categories <- if (is.null(categories)) NULL else .ratings_unique_labels(categories, "categories")

  k_declared <- NULL
  if (!is.null(n_categories)) {
    if (!is.numeric(n_categories) || is.logical(n_categories) ||
        length(n_categories) != 1L || !is.finite(n_categories) ||
        n_categories != floor(n_categories) || n_categories < 2) {
      stop("n_categories must be an integer >= 2.", call. = FALSE)
    }
    k_declared <- as.integer(n_categories)
    if (!is.null(declared_categories) && length(declared_categories) != k_declared) {
      stop("length(categories) must match n_categories.", call. = FALSE)
    }
  } else if (!is.null(declared_categories)) {
    k_declared <- length(declared_categories)
  }

  has_counts <- !is.null(counts)
  has_data <- !is.null(data)
  has_long <- !is.null(product) || !is.null(rating)

  if (sum(c(has_counts, has_data, has_long)) > 1L) {
    stop("Specify at most one hard-data input: counts, data, or product/rating.",
         call. = FALSE)
  }
  if (hierarchical && has_counts) {
    stop("Hierarchical ratings require individual-level observations with subject_id ",
         "(pass data, product/rating, or soft_pmfs with subject_id).", call. = FALSE)
  }
  if (has_long && (is.null(product) || is.null(rating))) {
    stop("Both product and rating must be provided together.", call. = FALSE)
  }

  long_counts <- NULL
  if (has_data) {
    if (!is.data.frame(data)) stop("data must be a data.frame.", call. = FALSE)
    if (!all(c("product", "rating") %in% names(data))) {
      stop("data must contain 'product' and 'rating' columns.", call. = FALSE)
    }
    if (!is.null(weights) && any(c("weight", "weights") %in% names(data))) {
      stop("Pass weights either as an argument or a data column, not both.", call. = FALSE)
    }
    if (!is.null(subject_id) && "subject_id" %in% names(data)) {
      stop("Pass subject_id either as an argument or a data column, not both.", call. = FALSE)
    }
    product <- data[["product"]]
    rating <- data[["rating"]]
    if ("subject_id" %in% names(data)) subject_id <- data[["subject_id"]]
    if ("weight" %in% names(data) && "weights" %in% names(data)) {
      stop("data cannot contain both 'weight' and 'weights' columns.", call. = FALSE)
    }
    if ("count" %in% names(data) && "counts" %in% names(data)) {
      stop("data cannot contain both 'count' and 'counts' columns.", call. = FALSE)
    }
    if ("weight" %in% names(data)) {
      weights <- data[["weight"]]
    } else if ("weights" %in% names(data)) {
      weights <- data[["weights"]]
    }
    if ("count" %in% names(data)) {
      long_counts <- .ratings_check_count_int(data[["count"]], "count")
    } else if ("counts" %in% names(data)) {
      long_counts <- .ratings_check_count_int(data[["counts"]], "counts")
    }
    has_long <- TRUE
  }

  if (hierarchical && has_long && is.null(subject_id)) {
    stop("Hierarchical ratings require subject_id aligned with hard observations.",
         call. = FALSE)
  }

  inferred_products <- character()
  inferred_categories <- declared_categories
  count_matrix <- NULL
  count_row_products <- NULL
  has_non_unit_weights <- FALSE

  if (has_counts) {
    if (is.data.frame(counts)) {
      rn <- attr(counts, "row.names")
      has_explicit_rn <- is.character(rn) && !identical(rn, as.character(seq_len(nrow(counts))))
      if (is.null(declared_products) && has_explicit_rn) {
        count_row_products <- .ratings_unique_labels(rn, "counts rownames")
      }
      if (is.null(inferred_categories) && !is.null(colnames(counts))) {
        inferred_categories <- .ratings_unique_labels(colnames(counts), "counts colnames")
      }
      raw_mat <- as.matrix(counts)
    } else if (is.matrix(counts)) {
      if (is.null(declared_products) && !is.null(rownames(counts))) {
        count_row_products <- .ratings_unique_labels(rownames(counts), "counts rownames")
      }
      if (is.null(inferred_categories) && !is.null(colnames(counts))) {
        inferred_categories <- .ratings_unique_labels(colnames(counts), "counts colnames")
      }
      raw_mat <- counts
    } else if (is.numeric(counts) && is.null(dim(counts))) {
      if (!is_relative) {
        stop("counts must be a 2D product-by-category matrix for scale_type='standard'.",
             call. = FALSE)
      }
      if (is.null(inferred_categories) && !is.null(names(counts))) {
        inferred_categories <- .ratings_unique_labels(names(counts), "counts names")
      }
      raw_mat <- matrix(counts, nrow = 1L)
    } else {
      stop("counts must be a 2D product-by-category matrix or data.frame.", call. = FALSE)
    }

    p_mat <- nrow(raw_mat)
    k_mat <- ncol(raw_mat)
    if (p_mat < 1L || k_mat < 2L) {
      stop("counts must have at least 1 product and 2 categories.", call. = FALSE)
    }
    if (!is.null(k_declared) && k_mat != k_declared) {
      stop(sprintf("counts has %d columns, expected %d categories.", k_mat, k_declared),
           call. = FALSE)
    }
    k_declared <- k_mat
    validated <- matrix(.ratings_check_count_int(raw_mat, "counts"), nrow = p_mat, ncol = k_mat)

    if (!is.null(weights)) {
      if (!is.numeric(weights) || is.logical(weights) || !is.null(dim(weights)) ||
          length(weights) != p_mat || any(!is.finite(weights)) || any(weights < 0)) {
        stop("weights must be finite nonnegative numbers matching the number of products.",
             call. = FALSE)
      }
      w_vec <- as.double(weights)
      for (i in seq_len(p_mat)) {
        rs <- sum(validated[i, ])
        if (rs > 0 && w_vec[i] > 0) {
          if (!is.finite(rs * w_vec[i])) stop("Effective row weight overflows.", call. = FALSE)
          if (w_vec[i] != 1) has_non_unit_weights <- TRUE
        }
        validated[i, ] <- validated[i, ] * w_vec[i]
      }
    }

    if (!is.null(declared_products)) {
      if (length(declared_products) != p_mat) {
        stop(sprintf("products has length %d, but counts has %d rows.",
                     length(declared_products), p_mat), call. = FALSE)
      }
      count_row_products <- as.character(declared_products)
    } else if (is.null(count_row_products)) {
      count_row_products <- paste0("P", seq_len(p_mat))
    } else {
      count_row_products <- as.character(count_row_products)
    }
    inferred_products <- c(inferred_products, count_row_products)
    count_matrix <- validated
  }

  hard_prod <- character()
  hard_rat <- list()
  hard_mass <- numeric()
  hard_subj <- character()

  if (has_long) {
    if (is.factor(product)) product <- as.character(product)
    if (is.factor(rating)) rating <- as.character(rating)
    if (is.factor(subject_id)) subject_id <- as.character(subject_id)
    n_obs <- length(product)
    if (length(rating) != n_obs) {
      stop("product and rating must have equal length.", call. = FALSE)
    }
    w_vec <- if (is.null(weights)) rep(1, n_obs) else weights
    s_vec <- if (is.null(subject_id)) rep(NA_character_, n_obs) else subject_id
    c_vec <- if (is.null(long_counts)) rep(1, n_obs) else long_counts
    if (length(w_vec) != n_obs || length(s_vec) != n_obs || length(c_vec) != n_obs) {
      stop("weights and subject_id must align with product and rating.", call. = FALSE)
    }
    if (!is.numeric(w_vec) || is.logical(w_vec) || any(!is.finite(w_vec)) || any(w_vec < 0)) {
      stop("weights must be finite nonnegative numbers.", call. = FALSE)
    }
    decl_prod_chr <- if (is.null(declared_products)) NULL else as.character(declared_products)
    cat_chr <- if (is.null(inferred_categories)) NULL else as.character(inferred_categories)

    for (j in seq_len(n_obs)) {
      plab <- as.character(.ratings_scalar_label(product[[j]], "product"))
      if (!is.null(decl_prod_chr) && !plab %in% decl_prod_chr) {
        stop(sprintf("Unknown product '%s' not in declared products.", plab), call. = FALSE)
      }
      w_val <- as.double(w_vec[[j]])
      mass <- as.double(c_vec[[j]]) * w_val
      if (!is.finite(mass)) stop("Effective observation weight overflows.", call. = FALSE)
      slab <- if (hierarchical) {
        as.character(.ratings_scalar_label(s_vec[[j]], "subject_id"))
      } else {
        NA_character_
      }
      r_val <- rating[[j]]
      if (!is.null(cat_chr)) {
        rlab <- as.character(.ratings_scalar_label(r_val, "rating"))
        if (!rlab %in% cat_chr) {
          stop(sprintf("Rating '%s' not in declared categories.", rlab), call. = FALSE)
        }
        r_parsed <- rlab
      } else {
        if (!is.numeric(r_val) || is.logical(r_val) || length(r_val) != 1L ||
            !is.finite(r_val) || r_val != floor(r_val) ||
            r_val < 1 || r_val > .Machine$integer.max) {
          stop("When categories is omitted, ratings must be positive integers in 1..K.",
               call. = FALSE)
        }
        r_int <- as.integer(r_val)
        if (!is.null(k_declared) && r_int > k_declared) {
          stop(sprintf("Rating %d exceeds n_categories=%d.", r_int, k_declared),
               call. = FALSE)
        }
        r_parsed <- r_int
      }
      if (mass > 0) {
        if (w_val != 1) has_non_unit_weights <- TRUE
        hard_prod <- c(hard_prod, plab)
        hard_rat[[length(hard_rat) + 1L]] <- r_parsed
        hard_mass <- c(hard_mass, mass)
        hard_subj <- c(hard_subj, slab)
        inferred_products <- c(inferred_products, plab)
      }
    }
  }

  soft_prod <- character()
  soft_probs <- list()
  soft_weight <- numeric()
  soft_subj <- character()
  has_soft_ratings <- FALSE

  if (!is.null(soft_pmfs)) {
    if (!is.list(soft_pmfs)) stop("soft_pmfs must be a list of records.", call. = FALSE)
    allowed <- c("product", "probs", "weight", "subject_id")
    decl_prod_chr <- if (is.null(declared_products)) NULL else as.character(declared_products)
    for (rec in soft_pmfs) {
      if (!is.list(rec) || is.null(names(rec)) || anyDuplicated(names(rec)) ||
          any(!names(rec) %in% allowed)) {
        stop("Unknown or duplicate soft PMF record keys.", call. = FALSE)
      }
      if (!all(c("product", "probs") %in% names(rec))) {
        stop("Each soft PMF record requires 'product' and 'probs'.", call. = FALSE)
      }
      plab <- as.character(.ratings_scalar_label(rec[["product"]], "product"))
      if (!is.null(decl_prod_chr) && !plab %in% decl_prod_chr) {
        stop(sprintf("Unknown product '%s' not in declared products.", plab), call. = FALSE)
      }
      probs <- rec[["probs"]]
      if (!is.numeric(probs) || is.logical(probs) || !is.null(dim(probs)) ||
          length(probs) < 2L || any(!is.finite(probs)) || any(probs < 0)) {
        stop("soft_pmfs 'probs' must be a finite nonnegative numeric vector of length >= 2.",
             call. = FALSE)
      }
      if (is.null(k_declared)) {
        k_declared <- length(probs)
      } else if (length(probs) != k_declared) {
        stop(sprintf("soft_pmfs 'probs' length %d does not match K=%d categories.",
                     length(probs), k_declared), call. = FALSE)
      }
      ps <- sum(probs)
      if (!is.finite(ps) || abs(ps - 1) > 1e-6) {
        stop("Soft probabilities must sum to 1.", call. = FALSE)
      }
      probs_norm <- as.double(probs) / ps
      w_val <- if (is.null(rec[["weight"]])) 1 else .ratings_check_weight(rec[["weight"]])
      slab <- if (hierarchical) {
        if (is.null(rec[["subject_id"]])) {
          stop("Hierarchical soft_pmfs records require 'subject_id'.", call. = FALSE)
        }
        as.character(.ratings_scalar_label(rec[["subject_id"]], "subject_id"))
      } else {
        NA_character_
      }
      if (reject_soft_underflow && w_val > 0 && any(w_val * probs_norm[probs_norm > 0] == 0)) {
        stop("Positive soft PMF mass underflows float64.", call. = FALSE)
      }
      if (w_val > 0) {
        has_soft_ratings <- TRUE
        soft_prod <- c(soft_prod, plab)
        soft_probs[[length(soft_probs) + 1L]] <- probs_norm
        soft_weight <- c(soft_weight, w_val)
        soft_subj <- c(soft_subj, slab)
        inferred_products <- c(inferred_products, plab)
      }
    }
  }

  if (is.null(k_declared)) {
    if (is_relative) {
      stop(sprintf(
        "For scale_type='%s' with long rating data, specify n_categories or categories so the middle (ideal/reference) category is fixed unambiguously.",
        canon_scale
      ), call. = FALSE)
    }
    if (length(hard_rat) > 0L) {
      k_declared <- max(unlist(hard_rat))
      if (k_declared < 2L) {
        stop("At least 2 categories are required; pass n_categories or categories.",
             call. = FALSE)
      }
    } else {
      stop("At least one observation with positive effective weight is required.",
           call. = FALSE)
    }
  }
  if (k_declared < 2L) stop("At least 2 ordered categories are required.", call. = FALSE)
  if (is_relative && (k_declared < 3L || k_declared %% 2L == 0L)) {
    stop(sprintf("scale_type='%s' requires an odd number of categories K >= 3 (got K=%d).",
                 canon_scale, k_declared), call. = FALSE)
  }

  cat_labels <- if (is.null(inferred_categories)) {
    seq_len(k_declared)
  } else {
    if (length(inferred_categories) != k_declared) {
      stop(sprintf("categories length (%d) does not match K=%d.",
                   length(inferred_categories), k_declared), call. = FALSE)
    }
    inferred_categories
  }
  cat_chr <- as.character(cat_labels)

  prod_labels <- if (!is.null(declared_products)) {
    as.character(declared_products)
  } else {
    unique(inferred_products)
  }
  if (length(prod_labels) == 0L) {
    stop("At least one observation with positive effective weight is required.", call. = FALSE)
  }
  if (!is_relative && length(prod_labels) < 2L) {
    stop("scale_type='standard' requires at least 2 products.", call. = FALSE)
  }
  n_prod <- length(prod_labels)

  if (is_relative) {
    ref <- NULL
  } else {
    if (!is.null(reference)) reference <- as.character(.ratings_scalar_label(reference, "reference"))
    center <- identical(reference, "mean")
    if (center && "mean" %in% prod_labels) {
      stop("reference='mean' is ambiguous. Rename product 'mean' or use reference=NULL.",
           call. = FALSE)
    }
    ref <- if (center) NULL else if (is.null(reference)) 1L else match(reference, prod_labels)
    if (!center && (length(ref) != 1L || is.na(ref))) {
      stop(sprintf("Unknown reference product '%s'.", reference), call. = FALSE)
    }
  }

  cell_mass <- matrix(0, nrow = n_prod, ncol = k_declared)
  if (!is.null(count_matrix)) {
    for (i in seq_along(count_row_products)) {
      p_idx <- match(count_row_products[i], prod_labels)
      cell_mass[p_idx, ] <- cell_mass[p_idx, ] + count_matrix[i, ]
    }
  }

  hier_env <- new.env(parent = emptyenv())
  hier_keys <- character()
  subjects_order <- character()

  add_hier <- function(slab, p_idx, vec) {
    if (!slab %in% subjects_order) subjects_order <<- c(subjects_order, slab)
    key <- paste0(slab, "\r", p_idx)
    cur <- hier_env[[key]]
    if (is.null(cur)) {
      hier_keys <<- c(hier_keys, key)
      hier_env[[key]] <- list(subj = slab, prod = p_idx, vec = vec)
    } else {
      cur$vec <- cur$vec + vec
      hier_env[[key]] <- cur
    }
  }

  for (j in seq_along(hard_prod)) {
    p_idx <- match(hard_prod[j], prod_labels)
    c_idx <- if (!is.null(declared_categories)) {
      match(as.character(hard_rat[[j]]), cat_chr)
    } else {
      r_int_val <- as.integer(hard_rat[[j]])
      if (r_int_val > k_declared) {
        stop(sprintf("Rating %d exceeds K=%d categories.", r_int_val, k_declared),
             call. = FALSE)
      }
      r_int_val
    }
    cell_mass[p_idx, c_idx] <- cell_mass[p_idx, c_idx] + hard_mass[j]
    if (hierarchical) {
      vec <- numeric(k_declared)
      vec[c_idx] <- hard_mass[j]
      add_hier(hard_subj[j], p_idx, vec)
    }
  }

  for (j in seq_along(soft_prod)) {
    p_idx <- match(soft_prod[j], prod_labels)
    wvec <- soft_weight[j] * soft_probs[[j]]
    cell_mass[p_idx, ] <- cell_mass[p_idx, ] + wvec
    if (hierarchical) add_hier(soft_subj[j], p_idx, wvec)
  }

  total_mass <- sum(cell_mass)
  if (!is.finite(total_mass)) stop("Total effective weight overflows.", call. = FALSE)
  if (total_mass <= 0) {
    stop("At least one observation with positive effective weight is required.", call. = FALSE)
  }

  if (hierarchical) {
    if (length(subjects_order) < 2L) {
      stop("Hierarchical ratings require at least two active subjects.", call. = FALSE)
    }
    n_h <- length(hier_keys)
    h_subj <- integer(n_h)
    h_prod <- integer(n_h)
    h_mass <- matrix(0, nrow = n_h, ncol = k_declared)
    for (idx in seq_len(n_h)) {
      entry <- hier_env[[hier_keys[idx]]]
      h_subj[idx] <- match(entry$subj, subjects_order)
      h_prod[idx] <- entry$prod
      h_mass[idx, ] <- entry$vec
    }
  } else {
    h_subj <- integer()
    h_prod <- integer()
    h_mass <- matrix(numeric(), 0L, k_declared)
  }

  row_totals <- rowSums(cell_mass)
  cat_scores <- seq_len(k_declared)
  rating_means <- rep(NA_real_, n_prod)
  pos <- row_totals > 0
  rating_means[pos] <- drop(cell_mass[pos, , drop = FALSE] %*% cat_scores) / row_totals[pos]
  unobserved <- prod_labels[!pos]

  q <- if (is_relative) matrix(numeric(), 0L, 0L) else .ranking_helmert(n_prod)
  baseline_base <- if (canon_scale == "jar") "Ideal" else "Reference"
  baseline_label <- baseline_base
  if (baseline_label %in% prod_labels) {
    baseline_label <- paste0(baseline_base, " (0)")
    suffix <- 2L
    while (baseline_label %in% prod_labels) {
      baseline_label <- paste0(baseline_base, " (0, ", suffix, ")")
      suffix <- suffix + 1L
    }
  }
  reference_label <- if (canon_scale == "jar") {
    "ideal"
  } else if (canon_scale == "relative") {
    "reference"
  } else if (is.null(ref)) {
    "mean"
  } else {
    prod_labels[ref]
  }

  list(
    products = prod_labels,
    categories = cat_labels,
    subjects = subjects_order,
    scale_type = canon_scale,
    is_relative = is_relative,
    sigma = if (is_relative) .ratings_sqrt2 else 1,
    ref = ref,
    reference_label = reference_label,
    baseline_label = baseline_label,
    q = q,
    cell_mass = cell_mass,
    rating_means = rating_means,
    hier_subject = h_subj,
    hier_product = h_prod,
    hier_mass = h_mass,
    hierarchical = hierarchical,
    weighted = has_soft_ratings || has_non_unit_weights,
    has_soft_ratings = has_soft_ratings,
    has_non_unit_weights = has_non_unit_weights,
    unobserved_products = unobserved
  )
}

.ratings_log_phi_diff <- function(lo, hi) {
  if (!is.finite(lo)) return(stats::pnorm(hi, log.p = TRUE))
  if (!is.finite(hi)) return(stats::pnorm(-lo, log.p = TRUE))
  if (lo >= 0) {
    lp_b <- stats::pnorm(-lo, log.p = TRUE)
    lp_a <- stats::pnorm(-hi, log.p = TRUE)
    diff <- lp_b - lp_a
    if (diff <= 0) return(-Inf)
    return(lp_b + if (diff <= .ratings_log_2) log(-expm1(-diff)) else log1p(-exp(-diff)))
  }
  if (hi <= 0) {
    lp_b <- stats::pnorm(hi, log.p = TRUE)
    lp_a <- stats::pnorm(lo, log.p = TRUE)
    diff <- lp_b - lp_a
    if (diff <= 0) return(-Inf)
    return(lp_b + if (diff <= .ratings_log_2) log(-expm1(-diff)) else log1p(-exp(-diff)))
  }
  tail_sum <- stats::pnorm(-hi) + stats::pnorm(lo)
  if (tail_sum < 0.5) return(log1p(-tail_sum))
  # 0.5 * (erf(hi / sqrt(2)) + erf(-lo / sqrt(2))) = (pnorm(hi) - 0.5) + (0.5 - pnorm(lo))
  erf_hi <- 2 * stats::pnorm(hi) - 1
  erf_neg_lo <- 2 * stats::pnorm(-lo) - 1
  log(0.5 * (erf_hi + erf_neg_lo))
}

.ratings_cell_derivs <- function(lo, hi) {
  if (!is.finite(lo)) {
    lp <- stats::pnorm(hi, log.p = TRUE)
    mh <- .ranking_mills(hi)
    return(list(lp = lp, rl = 0, ru = mh$m, hll = 0, hlu = 0, huu = mh$h))
  }
  if (!is.finite(hi)) {
    lp <- stats::pnorm(-lo, log.p = TRUE)
    mh <- .ranking_mills(-lo)
    return(list(lp = lp, rl = mh$m, ru = 0, hll = mh$h, hlu = 0, huu = 0))
  }
  lp <- .ratings_log_phi_diff(lo, hi)
  ru <- exp(-.ratings_log_sqrt_2pi - 0.5 * hi * hi - lp)
  rl <- exp(-.ratings_log_sqrt_2pi - 0.5 * lo * lo - lp)
  list(lp = lp, rl = rl, ru = ru, hll = rl * (rl - lo), hlu = -ru * rl, huu = ru * (ru + hi))
}

.ratings_probit_probs <- function(deltas, boundaries, sigma) {
  n_prod <- length(deltas)
  n_cat <- length(boundaries) + 1L
  b_full <- c(-Inf, boundaries, Inf)
  out <- matrix(0, nrow = n_prod, ncol = n_cat)
  for (i in seq_len(n_prod)) {
    for (c in seq_len(n_cat)) {
      lo <- (b_full[c] - deltas[i]) / sigma
      hi <- (b_full[c + 1L] - deltas[i]) / sigma
      out[i, c] <- exp(.ratings_log_phi_diff(lo, hi))
    }
    out[i, ] <- out[i, ] / sum(out[i, ])
  }
  out
}

.ratings_mle_identifiability <- function(mass, products, scale_type) {
  n_prod <- nrow(mass)
  n_cat <- ncol(mass)
  row_totals <- rowSums(mass)
  unobs <- products[row_totals <= 0]
  if (length(unobs) > 0L) {
    return(list(
      status = "insufficient_data",
      message = sprintf(
        "Product(s) {%s} have zero effective observations, so their locations are unidentified by MLE.",
        paste(unobs, collapse = ", ")
      )
    ))
  }

  col_totals <- colSums(mass)
  is_relative <- scale_type %in% c("jar", "relative")

  if (!is_relative) {
    if (n_cat < 2L) {
      return(list(
        status = "insufficient_data",
        message = "Fewer than two active categories remain after dropping empty categories."
      ))
    }
    lows <- vapply(seq_len(n_prod), function(i) which(mass[i, ] > 0)[1L], integer(1L))
    highs <- vapply(seq_len(n_prod), function(i) utils::tail(which(mass[i, ] > 0), 1L), integer(1L))
    ext_low <- products[highs == 1L]
    ext_high <- products[lows == n_cat]
    if (length(ext_low) > 0L || length(ext_high) > 0L) {
      parts <- character()
      if (length(ext_low) > 0L) {
        parts <- c(parts, sprintf("{%s} received only the lowest active category",
                                  paste(ext_low, collapse = ", ")))
      }
      if (length(ext_high) > 0L) {
        parts <- c(parts, sprintf("{%s} received only the highest active category",
                                  paste(ext_high, collapse = ", ")))
      }
      return(list(
        status = "separated",
        message = paste0(
          "The frequentist MLE does not exist because the ratings are separated: ",
          paste(parts, collapse = "; "), "."
        )
      ))
    }
    if (n_cat > 2L) {
      for (c in 2:(n_cat - 1L)) {
        if (!any(lows < c & highs > c)) {
          return(list(
            status = "separated",
            message = sprintf(
              "The frequentist MLE does not exist because the ratings are separated: no product spans strictly across category position %d.",
              c
            )
          ))
        }
      }
    }
    return(list(status = "ok", message = ""))
  }

  m <- (n_cat - 1L) %/% 2L
  mid <- m + 1L
  if (col_totals[mid] <= 0) {
    return(list(
      status = "boundary",
      message = paste(
        "The middle (ideal/reference) category has zero observations, so",
        "the inner symmetric boundary collapses to zero."
      )
    ))
  }
  for (j in seq_len(m)) {
    if (col_totals[mid - j] <= 0 && col_totals[mid + j] <= 0) {
      return(list(
        status = "boundary",
        message = sprintf(
          "Both symmetric categories (%d and %d) have zero observations, leaving the symmetric boundary unidentified.",
          mid - j, mid + j
        )
      ))
    }
  }

  lows <- vapply(seq_len(n_prod), function(i) which(mass[i, ] > 0)[1L], integer(1L))
  highs <- vapply(seq_len(n_prod), function(i) utils::tail(which(mass[i, ] > 0), 1L), integer(1L))
  ext_low <- products[highs == 1L]
  ext_high <- products[lows == n_cat]
  if (length(ext_low) > 0L || length(ext_high) > 0L) {
    parts <- character()
    if (length(ext_low) > 0L) {
      parts <- c(parts, sprintf("{%s} received only the lowest category",
                                paste(ext_low, collapse = ", ")))
    }
    if (length(ext_high) > 0L) {
      parts <- c(parts, sprintf("{%s} received only the highest category",
                                paste(ext_high, collapse = ", ")))
    }
    return(list(
      status = "separated",
      message = paste0(
        "The frequentist MLE does not exist because the ratings are separated: ",
        paste(parts, collapse = "; "), "."
      )
    ))
  }

  if (!any(lows < mid & highs > mid)) {
    return(list(
      status = "separated",
      message = paste(
        "The frequentist MLE does not exist because no product has ratings",
        "both below and above the middle (ideal/reference) category."
      )
    ))
  }
  if (m >= 2L) {
    for (s in 2:m) {
      c_minus <- mid + 1L - s
      c_plus <- mid - 1L + s
      if (!any((lows < c_minus & highs > c_minus) | (lows < c_plus & highs > c_plus))) {
        return(list(
          status = "separated",
          message = sprintf(
            "The frequentist MLE does not exist because the ratings are separated across symmetric category pair (%d, %d).",
            c_minus, c_plus
          )
        ))
      }
    }
  }
  list(status = "ok", message = "")
}

.ratings_mle_objective <- function(mass, q, is_relative) {
  n_prod <- nrow(mass)
  n_cat <- ncol(mass)
  sigma <- if (is_relative) .ratings_sqrt2 else 1
  inv_s <- 1 / sigma
  inv_s2 <- inv_s * inv_s
  total_weight <- sum(mass)
  nz <- if (is_relative) n_prod else n_prod - 1L
  nt <- if (is_relative) (n_cat - 1L) %/% 2L else n_cat - 1L
  size <- nz + nt
  nz_idx <- which(mass > 0, arr.ind = TRUE)
  nz_i <- nz_idx[, 1L]
  nz_c <- nz_idx[, 2L]
  nz_w <- mass[nz_idx] / total_weight

  boundary_map <- function(b_pos) {
    # b_pos is 1-based index into b_full of length n_cat + 1
    if (b_pos <= 1L || b_pos >= n_cat + 1L) return(c(0L, 0))
    if (!is_relative) return(c(b_pos - 1L, 1))
    # b_full = c(-Inf, -t_m, ..., -t_1, +t_1, ..., +t_m, +Inf)
    inner <- b_pos - 1L # 1..(2m)
    if (inner <= nt) return(c(nt - inner + 1L, -1))
    c(inner - nt, 1)
  }

  unpack <- function(eta) {
    z <- eta[seq_len(nz)]
    t_raw <- eta[nz + seq_len(nt)]
    if (!is_relative) {
      t1 <- t_raw[1L]
      taus <- if (nt == 1L) t1 else c(t1, t1 + cumsum(exp(t_raw[-1L])))
    } else {
      taus <- cumsum(exp(t_raw))
    }
    list(z = z, taus = taus)
  }

  pack <- function(z, taus) {
    if (!is_relative) {
      if (nt == 1L) return(c(z, taus))
      return(c(z, taus[1L], log(diff(taus))))
    }
    c(z, log(c(taus[1L], diff(taus))))
  }

  eval_constrained <- function(z, taus, hessian = FALSE) {
    if (!is_relative) {
      deltas <- drop(q %*% z)
      b_full <- c(-Inf, taus, Inf)
    } else {
      deltas <- z
      b_full <- c(-Inf, -rev(taus), taus, Inf)
    }

    grad_delta <- numeric(n_prod)
    grad_tau <- numeric(nt)
    h_dd <- numeric(n_prod)
    h_dt <- matrix(0, nrow = n_prod, ncol = nt)
    h_tt <- matrix(0, nrow = nt, ncol = nt)
    loss_acc <- 0

    for (idx in seq_along(nz_w)) {
      i <- nz_i[idx]
      c <- nz_c[idx]
      w <- nz_w[idx]
      lo <- (b_full[c] - deltas[i]) * inv_s
      hi <- (b_full[c + 1L] - deltas[i]) * inv_s
      d <- .ratings_cell_derivs(lo, hi)
      loss_acc <- loss_acc - w * d$lp
      grad_delta[i] <- grad_delta[i] + w * (d$ru - d$rl) * inv_s

      lo_m <- boundary_map(c)
      hi_m <- boundary_map(c + 1L)
      lo_idx <- as.integer(lo_m[1L])
      lo_sgn <- lo_m[2L]
      hi_idx <- as.integer(hi_m[1L])
      hi_sgn <- hi_m[2L]

      if (lo_idx > 0L) grad_tau[lo_idx] <- grad_tau[lo_idx] + w * d$rl * lo_sgn * inv_s
      if (hi_idx > 0L) grad_tau[hi_idx] <- grad_tau[hi_idx] - w * d$ru * hi_sgn * inv_s

      if (hessian) {
        h_dd[i] <- h_dd[i] + w * (d$hll + 2 * d$hlu + d$huu) * inv_s2
        if (lo_idx > 0L) {
          h_dt[i, lo_idx] <- h_dt[i, lo_idx] - w * (d$hll + d$hlu) * lo_sgn * inv_s2
          h_tt[lo_idx, lo_idx] <- h_tt[lo_idx, lo_idx] + w * d$hll * inv_s2
        }
        if (hi_idx > 0L) {
          h_dt[i, hi_idx] <- h_dt[i, hi_idx] - w * (d$hlu + d$huu) * hi_sgn * inv_s2
          h_tt[hi_idx, hi_idx] <- h_tt[hi_idx, hi_idx] + w * d$huu * inv_s2
        }
        if (lo_idx > 0L && hi_idx > 0L) {
          cross <- w * d$hlu * lo_sgn * hi_sgn * inv_s2
          h_tt[lo_idx, hi_idx] <- h_tt[lo_idx, hi_idx] + cross
          h_tt[hi_idx, lo_idx] <- h_tt[hi_idx, lo_idx] + cross
        }
      }
    }

    grad_z <- if (is_relative) grad_delta else drop(crossprod(q, grad_delta))
    grad <- c(grad_z, grad_tau)
    if (!hessian) return(list(loss = loss_acc, gradient = grad, hessian = NULL))

    h_out <- matrix(0, nrow = size, ncol = size)
    sz <- seq_len(nz)
    st <- nz + seq_len(nt)
    if (is_relative) {
      h_out[sz, sz] <- diag(h_dd, nz)
      h_out[sz, st] <- h_dt
      h_out[st, sz] <- t(h_dt)
    } else {
      h_out[sz, sz] <- crossprod(q, q * h_dd)
      qt_hdt <- crossprod(q, h_dt)
      h_out[sz, st] <- qt_hdt
      h_out[st, sz] <- t(qt_hdt)
    }
    h_out[st, st] <- h_tt
    h_out <- 0.5 * (h_out + t(h_out))
    list(loss = loss_acc, gradient = grad, hessian = h_out)
  }

  eval_unconstrained <- function(eta) {
    t_raw <- eta[nz + seq_len(nt)]
    if (any(!is.finite(eta)) || any(abs(t_raw) > 40)) {
      return(list(loss = Inf, gradient = rep(0, size)))
    }
    u <- unpack(eta)
    if (any(!is.finite(u$taus))) return(list(loss = Inf, gradient = rep(0, size)))
    ev <- eval_constrained(u$z, u$taus, FALSE)
    if (!is.finite(ev$loss) || any(!is.finite(ev$gradient))) {
      return(list(loss = Inf, gradient = rep(0, size)))
    }
    gz <- ev$gradient[seq_len(nz)]
    gt <- ev$gradient[nz + seq_len(nt)]
    if (!is_relative) {
      if (nt == 1L) {
        g_eta_t <- gt
      } else {
        cum_gt <- rev(cumsum(rev(gt)))
        g_eta_t <- c(cum_gt[1L], cum_gt[-1L] * exp(t_raw[-1L]))
      }
    } else {
      cum_gt <- rev(cumsum(rev(gt)))
      g_eta_t <- cum_gt * exp(t_raw)
    }
    list(loss = ev$loss, gradient = c(gz, g_eta_t))
  }

  list(
    mass = mass, q = q, is_relative = is_relative, n_prod = n_prod, n_cat = n_cat,
    sigma = sigma, total_weight = total_weight, nz = nz, nt = nt, size = size,
    unpack = unpack, pack = pack,
    eval_constrained = eval_constrained, eval_unconstrained = eval_unconstrained
  )
}

.ratings_initial_starts <- function(obj) {
  pooled <- colSums(obj$mass)
  n_tot <- sum(pooled)
  if (!obj$is_relative) {
    cum <- cumsum(pooled[-obj$n_cat]) / n_tot
    cum <- pmin(pmax(cum, 0.5 / (n_tot + 1)), 1 - 0.5 / (n_tot + 1))
    taus <- stats::qnorm(cum)
    if (length(taus) > 1L) {
      for (k in 2:length(taus)) {
        if (taus[k] <= taus[k - 1L] + 0.05) taus[k] <- taus[k - 1L] + 0.05
      }
    }
    row_t <- rowSums(obj$mass)
    row_cum <- t(apply(obj$mass[, -obj$n_cat, drop = FALSE], 1L, cumsum)) / row_t
    if (obj$n_cat == 2L) row_cum <- matrix(row_cum, ncol = 1L)
    lo_c <- 0.5 / (row_t + 1)
    row_cum <- pmin(pmax(row_cum, lo_c), 1 - lo_c)
    est_delta <- rowMeans(sweep(-stats::qnorm(row_cum), 2L, taus, "+"))
    est_delta <- est_delta - mean(est_delta)
    z_emp <- drop(crossprod(obj$q, est_delta))
    return(list(obj$pack(z_emp, taus), obj$pack(numeric(obj$nz), taus)))
  }

  m <- obj$nt
  mid <- m + 1L
  sym_p <- numeric(m)
  for (j in seq_len(m)) {
    sym_p[j] <- 0.5 * (pooled[mid - j] + pooled[mid + j]) / n_tot
  }
  taus <- numeric(m)
  running <- pooled[mid] / n_tot
  for (j in seq_len(m)) {
    q_val <- min(max(0.5 + 0.5 * running, 0.5 + 0.25 / (n_tot + 1)), 1 - 0.5 / (n_tot + 1))
    t_val <- .ratings_sqrt2 * stats::qnorm(q_val)
    if (j > 1L && t_val <= taus[j - 1L] + 0.05) t_val <- taus[j - 1L] + 0.05
    taus[j] <- max(t_val, 0.05)
    running <- running + 2 * sym_p[j]
  }
  scores <- seq(-m, m)
  emp_delta <- drop(obj$mass %*% scores) / rowSums(obj$mass) * 0.5
  list(obj$pack(emp_delta, taus), obj$pack(numeric(obj$nz), taus))
}

.ratings_valid_taus <- function(taus, is_relative) {
  if (any(!is.finite(taus))) return(FALSE)
  if (is_relative && taus[1L] <= 1e-12) return(FALSE)
  if (length(taus) > 1L && any(diff(taus) <= 1e-12)) return(FALSE)
  TRUE
}

.ratings_fit_mle_objective <- function(obj) {
  starts <- .ratings_initial_starts(obj)
  best_eta <- starts[[1L]]
  best_loss <- obj$eval_unconstrained(best_eta)$loss

  for (start in starts) {
    last_x <- NULL
    last_val <- NULL
    cached <- function(x) {
      if (!identical(last_x, x)) {
        last_val <<- obj$eval_unconstrained(x)
        last_x <<- x
      }
      last_val
    }
    opt <- tryCatch(
      stats::nlminb(
        start,
        function(x) cached(x)$loss,
        function(x) cached(x)$gradient,
        control = list(iter.max = 500L, eval.max = 1000L,
                       rel.tol = .Machine$double.eps, x.tol = 1e-10)
      ),
      error = function(e) NULL
    )
    if (!is.null(opt) && all(is.finite(opt$par)) && is.finite(opt$objective) &&
        opt$objective < best_loss) {
      best_eta <- opt$par
      best_loss <- opt$objective
    }
  }

  u <- obj$unpack(best_eta)
  z <- u$z
  taus <- u$taus
  at <- obj$eval_constrained(z, taus, TRUE)

  for (iter in seq_len(25L)) {
    grad_norm <- max(abs(at$gradient))
    if (grad_norm <= 1e-13) break
    if (any(!is.finite(at$hessian))) break
    eigvals <- eigen(at$hessian, symmetric = TRUE, only.values = TRUE)$values
    if (min(eigvals) <= 1e-12 * max(1, max(eigvals))) break
    step <- tryCatch(-drop(solve(at$hessian, at$gradient, tol = 0)), error = function(e) NULL)
    if (is.null(step) || any(!is.finite(step))) break
    if (max(grad_norm, abs(step)) <= 1e-12) break
    alpha <- 1
    accepted <- FALSE
    for (bt in seq_len(30L)) {
      z_new <- z + alpha * step[seq_len(obj$nz)]
      t_new <- taus + alpha * step[obj$nz + seq_len(obj$nt)]
      if (.ratings_valid_taus(t_new, obj$is_relative)) {
        cand <- obj$eval_constrained(z_new, t_new, FALSE)
        if (is.finite(cand$loss) && all(is.finite(cand$gradient))) {
          if (cand$loss <= at$loss + 16 * .Machine$double.eps * max(1, abs(at$loss)) &&
              (max(abs(cand$gradient)) < grad_norm || cand$loss < at$loss)) {
            z <- z_new
            taus <- t_new
            at <- obj$eval_constrained(z, taus, TRUE)
            accepted <- TRUE
            break
          }
        }
      }
      alpha <- alpha * 0.5
    }
    if (!accepted) break
  }

  stationary <- max(abs(at$gradient)) <= 1e-7
  certified <- .ranking_mle_certified(at$hessian)
  min_gap <- if (length(taus) > 1L) min(diff(taus)) else Inf
  boundary_ok <- (!obj$is_relative || taus[1L] > 1e-10) && min_gap > 1e-10

  status <- if (!boundary_ok) {
    "boundary"
  } else if (stationary && !certified) {
    "singular"
  } else if (stationary && certified) {
    "ok"
  } else {
    "did_not_converge"
  }

  list(z = z, taus = taus, loss = at$loss, hessian = at$hessian, status = status)
}

.ratings_null_probs <- function(mass, is_relative) {
  pooled <- colSums(mass)
  n_tot <- sum(pooled)
  if (!is_relative) {
    return(pooled / n_tot)
  }
  n_cat <- length(pooled)
  m <- (n_cat - 1L) %/% 2L
  mid <- m + 1L
  p0 <- numeric(n_cat)
  p0[mid] <- pooled[mid] / n_tot
  for (j in seq_len(m)) {
    p_sym <- (pooled[mid - j] + pooled[mid + j]) / (2 * n_tot)
    p0[mid - j] <- p_sym
    p0[mid + j] <- p_sym
  }
  p0
}

.ratings_null_ll <- function(mass, is_relative) {
  pooled <- colSums(mass)
  p0 <- .ratings_null_probs(mass, is_relative)
  pos <- pooled > 0
  sum(pooled[pos] * log(p0[pos]))
}

.ratings_centered_lrt <- function(mass, pred_probs, is_relative) {
  p0 <- .ratings_null_probs(mass, is_relative)
  row_totals <- rowSums(mass)
  total <- 0
  for (i in seq_len(nrow(mass))) {
    n_i <- row_totals[i]
    if (n_i <= 0) next
    for (c in seq_len(ncol(mass))) {
      m_ic <- mass[i, c]
      p_hat <- pred_probs[i, c]
      p_null <- p0[c]
      diff <- p_hat - p_null
      if (m_ic == 0) {
        total <- total - n_i * diff
        next
      }
      if (p_null <= 0 || p_hat <= 0) next
      u <- diff / p_null
      if (abs(u) < 1e-4) {
        log1p_minus_u <- -(u^2) * (0.5 - u / 3 + (u^2) * 0.25 - (u^3) * 0.2 + (u^4) / 6)
        total <- total + (m_ic - n_i * p_null) * u + m_ic * log1p_minus_u
      } else if (abs(u) < 0.5) {
        total <- total + m_ic * log1p(u) - n_i * diff
      } else {
        total <- total + m_ic * (log(p_hat) - log(p_null)) - n_i * diff
      }
    }
  }
  max(0, 2 * total)
}

.ratings_mle_report <- function(data, active_mass, active_cats, dropped_cats,
                                obj, opt, status, message, conf_level, delta) {
  labels <- data$products
  n_prod <- length(labels)
  n_cat_active <- length(active_cats)
  n_bounds <- max(0L, n_cat_active - 1L)
  boundary_names <- if (n_bounds > 0L) paste0("tau_", seq_len(n_bounds)) else character()
  critical <- stats::qnorm((1 - conf_level) / 2, lower.tail = FALSE)

  pair_a <- character()
  pair_b <- character()
  if (data$is_relative) {
    pair_a <- c(pair_a, labels)
    pair_b <- c(pair_b, rep(data$baseline_label, n_prod))
  }
  if (n_prod >= 2L) {
    cm <- utils::combn(n_prod, 2L)
    pair_a <- c(pair_a, labels[cm[1L, ]])
    pair_b <- c(pair_b, labels[cm[2L, ]])
  }
  n_pairs <- length(pair_a)

  prod_est <- prod_se <- rep(NA_real_, n_prod)
  bound_est <- bound_se <- rep(NA_real_, n_bounds)
  pair_est <- pair_se <- rep(NA_real_, n_pairs)

  row_totals <- rowSums(active_mass)
  obs_probs <- matrix(NA_real_, nrow = n_prod, ncol = n_cat_active)
  pos_rows <- row_totals > 0
  if (any(pos_rows)) {
    obs_probs[pos_rows, ] <- active_mass[pos_rows, , drop = FALSE] / row_totals[pos_rows]
  }
  pred_probs_mat <- matrix(NA_real_, nrow = n_prod, ncol = n_cat_active)
  ideal_df <- if (data$is_relative) {
    data.frame(category = active_cats, probability = rep(NA_real_, n_cat_active),
               stringsAsFactors = FALSE)
  } else {
    NULL
  }

  ll <- null_ll <- aic <- bic <- NA_real_
  lrt_stat <- lrt_p <- wald_stat <- wald_p <- NA_real_
  lrt_df <- wald_df <- NA_integer_
  total_weight <- sum(data$cell_mass)
  n_params <- if (!is.null(obj)) obj$size else 0L

  if (!is.null(opt) && !is.null(obj) && status == "ok") {
    z <- opt$z
    taus <- opt$taus
    ll <- -obj$total_weight * opt$loss
    null_ll <- .ratings_null_ll(active_mass, data$is_relative)

    chol_h <- chol(opt$hessian)
    standard_errors <- function(jac) {
      whitened <- forwardsolve(t(chol_h), t(jac))
      sqrt(colSums(whitened^2)) / sqrt(obj$total_weight)
    }

    if (!data$is_relative) {
      deltas_cen <- drop(data$q %*% z)
      if (is.null(data$ref)) {
        basis <- data$q
        ref_row <- numeric(obj$nz)
        shift <- 0
      } else {
        ref_row <- data$q[data$ref, ]
        basis <- sweep(data$q, 2L, ref_row, "-")
        shift <- deltas_cen[data$ref]
      }
      prod_est <- drop(basis %*% z)
      prod_se <- standard_errors(cbind(basis, matrix(0, n_prod, obj$nt)))
      if (!is.null(data$ref)) {
        prod_est[data$ref] <- 0
        prod_se[data$ref] <- 0
      }
      bound_est <- taus - shift
      bound_jac <- cbind(matrix(rep(-ref_row, each = obj$nt), nrow = obj$nt),
                         diag(obj$nt))
      bound_se <- standard_errors(bound_jac)

      if (n_pairs > 0L) {
        cm <- utils::combn(n_prod, 2L)
        pair_rows <- data$q[cm[1L, ], , drop = FALSE] - data$q[cm[2L, ], , drop = FALSE]
        pair_est <- drop(pair_rows %*% z)
        pair_se <- standard_errors(cbind(pair_rows, matrix(0, n_pairs, obj$nt)))
      }
      pred_probs_mat <- .ratings_probit_probs(deltas_cen, taus, 1)
    } else {
      deltas_rep <- z
      prod_est <- deltas_rep
      prod_se <- standard_errors(cbind(diag(n_prod), matrix(0, n_prod, obj$nt)))

      m <- obj$nt
      bound_est <- c(-rev(taus), taus)
      sym_t_jac <- matrix(0, nrow = 2L * m, ncol = m)
      for (idx_b in seq_len(m)) {
        sym_t_jac[idx_b, m - idx_b + 1L] <- -1
        sym_t_jac[m + idx_b, idx_b] <- 1
      }
      bound_jac <- cbind(matrix(0, nrow = 2L * m, ncol = n_prod), sym_t_jac)
      bound_se <- standard_errors(bound_jac)

      pair_mat <- diag(n_prod)
      if (n_prod >= 2L) {
        cm <- utils::combn(n_prod, 2L)
        extra <- matrix(0, nrow = ncol(cm), ncol = n_prod)
        for (k in seq_len(ncol(cm))) {
          extra[k, cm[1L, k]] <- 1
          extra[k, cm[2L, k]] <- -1
        }
        pair_mat <- rbind(pair_mat, extra)
      }
      pair_est <- drop(pair_mat %*% deltas_rep)
      pair_se <- standard_errors(cbind(pair_mat, matrix(0, n_pairs, obj$nt)))

      pred_probs_mat <- .ratings_probit_probs(deltas_rep, bound_est, .ratings_sqrt2)
      ideal_probs <- .ratings_probit_probs(0, bound_est, .ratings_sqrt2)[1L, ]
      ideal_df <- data.frame(category = active_cats, probability = ideal_probs,
                             stringsAsFactors = FALSE)
    }

    if (!data$weighted) {
      aic <- 2 * n_params - 2 * ll
      bic <- log(obj$total_weight) * n_params - 2 * ll
      lr <- .ratings_centered_lrt(active_mass, pred_probs_mat, obj$is_relative)
      lrt_stat <- lr
      lrt_df <- as.integer(obj$nz)
      lrt_p <- stats::pchisq(lr, obj$nz, lower.tail = FALSE)

      cov_full <- chol2inv(chol_h) / obj$total_weight
      cov_zz <- cov_full[seq_len(obj$nz), seq_len(obj$nz), drop = FALSE]
      w_stat <- drop(crossprod(z, solve(cov_zz, z)))
      wald_stat <- max(0, w_stat)
      wald_df <- as.integer(obj$nz)
      wald_p <- stats::pchisq(wald_stat, obj$nz, lower.tail = FALSE)
    }
  }

  wald_table <- function(est, se) {
    z_stat <- rep(NA_real_, length(est))
    pos <- which(is.finite(se) & se > 0)
    if (!data$weighted && length(pos) > 0L) z_stat[pos] <- est[pos] / se[pos]
    data.frame(
      estimate = est,
      se = se,
      ci_low = est - critical * se,
      ci_high = est + critical * se,
      z_stat = z_stat,
      p_value = 2 * stats::pnorm(-abs(z_stat)),
      stringsAsFactors = FALSE
    )
  }

  product_df <- cbind(
    data.frame(product = labels, rating_mean = data$rating_means, stringsAsFactors = FALSE),
    wald_table(prod_est, prod_se)
  )
  boundary_df <- data.frame(
    boundary = boundary_names,
    estimate = bound_est,
    se = bound_se,
    ci_low = bound_est - critical * bound_se,
    ci_high = bound_est + critical * bound_se,
    stringsAsFactors = FALSE
  )
  pairwise_df <- cbind(
    data.frame(product_a = pair_a, product_b = pair_b, stringsAsFactors = FALSE),
    wald_table(pair_est, pair_se)
  )
  if (!is.null(delta)) {
    sim <- rep(NA_real_, n_pairs)
    pos <- which(is.finite(pair_se) & pair_se > 0)
    if (!data$weighted && length(pos) > 0L) {
      sim[pos] <- (abs(pair_est[pos]) - delta) / pair_se[pos]
    }
    pairwise_df$p_similar <- stats::pnorm(sim)
  }

  pred_df <- data.frame(
    product = rep(labels, each = n_cat_active),
    category = rep(active_cats, times = n_prod),
    observed_prob = as.vector(t(obs_probs)),
    predicted_prob = as.vector(t(pred_probs_mat)),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      products = labels,
      categories = data$categories,
      active_categories = active_cats,
      dropped_categories = dropped_cats,
      scale_type = data$scale_type,
      reference = data$reference_label,
      conf_level = conf_level,
      is_weighted_likelihood = data$weighted,
      has_soft_ratings = data$has_soft_ratings,
      has_non_unit_weights = data$has_non_unit_weights,
      converged = identical(status, "ok"),
      status = status,
      status_message = message,
      product_summary = product_df,
      boundary_summary = boundary_df,
      pairwise_summary = pairwise_df,
      predicted_probs = pred_df,
      ideal_proportions = ideal_df,
      log_likelihood = ll,
      null_log_likelihood = null_ll,
      n_params = as.integer(n_params),
      total_weight = total_weight,
      aic = aic,
      bic = bic,
      lrt_stat = lrt_stat,
      lrt_df = lrt_df,
      lrt_p = lrt_p,
      wald_stat = wald_stat,
      wald_df = wald_df,
      wald_p = wald_p
    ),
    class = "sensbayes_ratings_mle"
  )
}

#' Maximum likelihood estimates for Thurstonian ordered-category ratings
#'
#' Fits standard ordered-category rating scales (`scale_type = "standard"`)
#' and Just-About-Right / Relative scales (`scale_type = "jar"` or `"relative"`)
#' using exact analytical gradients and exact observed Fisher information.
#'
#' @param counts Optional product-by-category count matrix or `data.frame`
#'   (rows = products, columns = ordered categories `1..K`). For
#'   `scale_type = "jar"` or `"relative"`, a length-`K` vector for a single
#'   product is also accepted.
#' @param data Optional long `data.frame` with columns `product` and `rating`
#'   (and optional `weight` and `count`).
#' @param product,rating Optional equal-length vectors of individual product
#'   labels and ordered ratings.
#' @param weights Optional finite nonnegative observation or product weights.
#' @param soft_pmfs Optional list of probabilistic rating records, each a list
#'   with `product`, `probs` (length-`K` vector summing to 1), and optional
#'   `weight`.
#' @param products Optional vector of declared product labels.
#' @param categories Optional vector of ordered category labels of length `K`.
#' @param n_categories Optional integer number of categories `K >= 2`. Required
#'   (unless `categories` or `soft_pmfs` fixes `K`) for `scale_type = "jar"` or
#'   `"relative"` with long rating data, and useful with standard long data when
#'   extreme categories were unobserved.
#' @param reference Reference product label for `scale_type = "standard"`.
#'   `NULL` anchors the first product at 0; `"mean"` uses zero-sum reporting.
#'   Must be `NULL` for `"jar"` and `"relative"` (middle category anchors ideal
#'   or reference at 0).
#' @param scale_type `"standard"` (unit perceptual variance, `K >= 2`),
#'   `"jar"`, or `"relative"` (odd `K >= 3`, symmetric boundaries, difference
#'   variance 2).
#' @param delta Optional positive action standard on the d-prime scale for
#'   pairwise similarity p-values.
#' @param conf_level Coverage of Wald confidence intervals in `(0, 1)`.
#' @param x,object A fitted `sensbayes_ratings_mle` object.
#' @param xlim Optional numeric x-axis limits for `plot()`.
#' @param ... Additional arguments passed to S3 methods.
#' @return An object of class `sensbayes_ratings_mle` containing
#'   `product_summary`, `boundary_summary`, `pairwise_summary`,
#'   `predicted_probs`, `ideal_proportions` (for JAR/relative), likelihood and
#'   omnibus test statistics (`log_likelihood`, `aic`, `bic`, `lrt_stat`,
#'   `lrt_p`, `wald_stat`, `wald_p`), and convergence status fields.
#' @examples
#' counts <- matrix(c(2, 4, 3, 5, 8, 5, 7,
#'                    4, 5, 3, 2, 3, 1, 3), nrow = 2, byrow = TRUE)
#' fit <- ratings_mle(counts, products = c("Ref", "Test"), delta = 0.5)
#' summary(fit)
#'
#' jar_fit <- ratings_mle(c(10, 15, 20, 25, 18), scale_type = "jar")
#' jar_fit$product_summary
#' jar_fit$ideal_proportions
#' @export
ratings_mle <- function(counts = NULL, data = NULL, product = NULL, rating = NULL,
                        weights = NULL, soft_pmfs = NULL, products = NULL,
                        categories = NULL, n_categories = NULL, reference = NULL,
                        scale_type = c("standard", "jar", "relative"),
                        delta = NULL, conf_level = 0.95) {
  scale_type <- .ratings_scale_type(if (length(scale_type) > 1L) scale_type[1L] else scale_type)
  if (!is.numeric(conf_level) || is.logical(conf_level) || length(conf_level) != 1L ||
      !is.finite(conf_level) || conf_level <= 0 || conf_level >= 1) {
    stop("conf_level must be finite and in (0, 1).", call. = FALSE)
  }
  if (!is.null(delta) && (!is.numeric(delta) || is.logical(delta) ||
      length(delta) != 1L || !is.finite(delta) || delta <= 0)) {
    stop("delta must be finite and positive.", call. = FALSE)
  }

  prep <- .ratings_prepare(
    counts = counts, data = data, product = product, rating = rating,
    weights = weights, soft_pmfs = soft_pmfs, products = products,
    categories = categories, n_categories = n_categories,
    reference = reference, scale_type = scale_type,
    hierarchical = FALSE, reject_soft_underflow = TRUE
  )

  active_mass <- prep$cell_mass
  active_cats <- prep$categories
  dropped_cats <- prep$categories[0L]
  if (!prep$is_relative) {
    keep <- colSums(active_mass) > 0
    if (!all(keep)) {
      dropped_cats <- prep$categories[!keep]
      active_cats <- prep$categories[keep]
      active_mass <- active_mass[, keep, drop = FALSE]
      warning("Dropped empty rating categories for standard scale MLE: ",
              paste(dropped_cats, collapse = ", "), ".", call. = FALSE)
    }
  }

  ident <- .ratings_mle_identifiability(active_mass, prep$products, prep$scale_type)
  if (!identical(ident$status, "ok")) {
    return(.ratings_mle_report(
      prep, active_mass, active_cats, dropped_cats,
      NULL, NULL, ident$status, ident$message, conf_level, delta
    ))
  }

  obj <- .ratings_mle_objective(active_mass, prep$q, prep$is_relative)
  opt <- .ratings_fit_mle_objective(obj)
  if (prep$weighted && identical(opt$status, "ok")) {
    warning(.ratings_mle_weight_note, call. = FALSE)
  }
  .ratings_mle_report(
    prep, active_mass, active_cats, dropped_cats,
    obj, opt, opt$status, .ratings_mle_messages[[opt$status]], conf_level, delta
  )
}

#' @rdname ratings_mle
#' @export
summary.sensbayes_ratings_mle <- function(object, ...) object$product_summary

#' @rdname ratings_mle
#' @export
print.sensbayes_ratings_mle <- function(x, ...) {
  if (isTRUE(x$converged)) {
    cat("Frequentist Thurstonian ratings MLE (", x$scale_type, ")\n", sep = "")
    print(x$product_summary, row.names = FALSE, ...)
  } else {
    cat(x$status_message, "\n", sep = "")
  }
  invisible(x)
}

#' @rdname ratings_mle
#' @export
plot.sensbayes_ratings_mle <- function(x, ..., xlim = NULL) {
  tab <- x$product_summary
  ii <- seq_len(nrow(tab))
  finite_vals <- c(tab$ci_low, tab$ci_high, tab$estimate, 0)
  finite_vals <- finite_vals[is.finite(finite_vals)]
  if (is.null(xlim)) xlim <- range(finite_vals)
  xlab <- if (identical(x$scale_type, "jar")) {
    "Deviation from ideal (d-prime scale)"
  } else if (identical(x$scale_type, "relative")) {
    "Deviation from reference (d-prime scale)"
  } else {
    "Product location (d-prime scale)"
  }
  graphics::plot(tab$estimate, ii, yaxt = "n", ylab = "", xlab = xlab, xlim = xlim, ...)
  graphics::axis(2L, at = ii, labels = tab$product, las = 1L)
  graphics::abline(v = 0, lty = 2, col = "gray")
  graphics::segments(tab$ci_low, ii, tab$ci_high, ii)
  invisible(x)
}

.ratings_sample_summary <- function(samples, prob) {
  ci <- .hdi_from_samples(samples, prob)
  c(
    mean = mean(samples),
    sd = stats::sd(samples),
    median = stats::median(samples),
    hdi_low = ci[1L],
    hdi_high = ci[2L]
  )
}

.ratings_bayes_report <- function(data, deltas, boundaries, delta, prob,
                                  diagnostics, tau_subject = NULL,
                                  subject_shifts = NULL) {
  n_draws <- nrow(deltas)
  n_prod <- ncol(deltas)
  n_cat <- length(data$categories)

  if (!data$is_relative && !is.null(data$ref)) {
    shift <- deltas[, data$ref]
    rep_deltas <- sweep(deltas, 1L, shift, "-")
    rep_bounds <- sweep(boundaries, 1L, shift, "-")
  } else {
    rep_deltas <- deltas
    rep_bounds <- boundaries
  }

  winners <- if (identical(data$scale_type, "jar")) {
    max.col(-abs(deltas), ties.method = "first")
  } else {
    max.col(deltas, ties.method = "first")
  }
  prob_best <- tabulate(winners, nbins = n_prod) / n_draws

  prod_rows <- lapply(seq_len(n_prod), function(i) {
    st <- if (!data$is_relative && identical(data$ref, i)) {
      c(mean = 0, sd = 0, median = 0, hdi_low = 0, hdi_high = 0)
    } else {
      .ratings_sample_summary(rep_deltas[, i], prob)
    }
    data.frame(
      product = data$products[i],
      rating_mean = data$rating_means[i],
      mean = st[["mean"]],
      sd = st[["sd"]],
      median = st[["median"]],
      hdi_low = st[["hdi_low"]],
      hdi_high = st[["hdi_high"]],
      prob_best = prob_best[i],
      stringsAsFactors = FALSE
    )
  })
  product_df <- do.call(rbind, prod_rows)

  bound_rows <- lapply(seq_len(n_cat - 1L), function(k) {
    st <- .ratings_sample_summary(rep_bounds[, k], prob)
    data.frame(
      boundary = paste0("tau_", k),
      mean = st[["mean"]],
      sd = st[["sd"]],
      median = st[["median"]],
      hdi_low = st[["hdi_low"]],
      hdi_high = st[["hdi_high"]],
      stringsAsFactors = FALSE
    )
  })
  boundary_df <- do.call(rbind, bound_rows)

  make_pair_row <- function(a_lab, b_lab, contrast) {
    st <- .ratings_sample_summary(contrast, prob)
    row <- data.frame(
      product_a = a_lab,
      product_b = b_lab,
      mean = st[["mean"]],
      sd = st[["sd"]],
      median = st[["median"]],
      hdi_low = st[["hdi_low"]],
      hdi_high = st[["hdi_high"]],
      prob_greater = mean(contrast > 0),
      stringsAsFactors = FALSE
    )
    if (!is.null(delta)) {
      row$prob_similar <- mean(abs(contrast) <= delta)
      row$prob_different <- mean(abs(contrast) > delta)
    }
    row
  }

  pair_list <- list()
  if (data$is_relative) {
    for (i in seq_len(n_prod)) {
      pair_list[[length(pair_list) + 1L]] <- make_pair_row(
        data$products[i], data$baseline_label, deltas[, i]
      )
    }
  }
  if (n_prod >= 2L) {
    cm <- utils::combn(n_prod, 2L)
    for (k in seq_len(ncol(cm))) {
      a <- cm[1L, k]
      b <- cm[2L, k]
      pair_list[[length(pair_list) + 1L]] <- make_pair_row(
        data$products[a], data$products[b], deltas[, a] - deltas[, b]
      )
    }
  }
  pairwise_df <- do.call(rbind, pair_list)

  inv_s_pred <- if (!is.null(tau_subject)) {
    1 / sqrt(data$sigma^2 + tau_subject^2)
  } else {
    rep(1 / data$sigma, n_draws)
  }
  row_totals <- rowSums(data$cell_mass)
  obs_probs <- matrix(NA_real_, nrow = n_prod, ncol = n_cat)
  pos_rows <- row_totals > 0
  if (any(pos_rows)) {
    obs_probs[pos_rows, ] <- data$cell_mass[pos_rows, , drop = FALSE] / row_totals[pos_rows]
  }
  pred_mean <- matrix(0, nrow = n_prod, ncol = n_cat)
  for (i in seq_len(n_prod)) {
    cdfs <- stats::pnorm(sweep(sweep(boundaries, 1L, deltas[, i], "-"), 1L, inv_s_pred, "*"))
    p_mat <- matrix(0, nrow = n_draws, ncol = n_cat)
    p_mat[, 1L] <- cdfs[, 1L]
    if (n_cat > 2L) {
      for (c in 2:(n_cat - 1L)) {
        p_mat[, c] <- pmax(0, cdfs[, c] - cdfs[, c - 1L])
      }
    }
    p_mat[, n_cat] <- pmax(0, 1 - cdfs[, n_cat - 1L])
    mp <- colMeans(p_mat)
    pred_mean[i, ] <- mp / sum(mp)
  }
  predicted_df <- data.frame(
    product = rep(data$products, each = n_cat),
    category = rep(data$categories, times = n_prod),
    observed_prob = as.vector(t(obs_probs)),
    predicted_prob = as.vector(t(pred_mean)),
    stringsAsFactors = FALSE
  )

  ideal_df <- NULL
  if (data$is_relative) {
    cdfs_id <- stats::pnorm(sweep(boundaries, 1L, inv_s_pred, "*"))
    ideal_mat <- matrix(0, nrow = n_draws, ncol = n_cat)
    ideal_mat[, 1L] <- cdfs_id[, 1L]
    if (n_cat > 2L) {
      for (c in 2:(n_cat - 1L)) {
        ideal_mat[, c] <- pmax(0, cdfs_id[, c] - cdfs_id[, c - 1L])
      }
    }
    ideal_mat[, n_cat] <- pmax(0, 1 - cdfs_id[, n_cat - 1L])
    ideal_rows <- lapply(seq_len(n_cat), function(c) {
      st <- .ratings_sample_summary(ideal_mat[, c], prob)
      data.frame(
        category = data$categories[c],
        mean = st[["mean"]],
        sd = st[["sd"]],
        median = st[["median"]],
        hdi_low = st[["hdi_low"]],
        hdi_high = st[["hdi_high"]],
        stringsAsFactors = FALSE
      )
    })
    ideal_df <- do.call(rbind, ideal_rows)
  }

  tau_subj_df <- if (is.null(tau_subject)) {
    NULL
  } else {
    st <- .ratings_sample_summary(tau_subject, prob)
    data.frame(
      mean = st[["mean"]], sd = st[["sd"]], median = st[["median"]],
      hdi_low = st[["hdi_low"]], hdi_high = st[["hdi_high"]],
      stringsAsFactors = FALSE
    )
  }
  subj_df <- if (is.null(subject_shifts)) {
    NULL
  } else {
    do.call(rbind, lapply(seq_along(data$subjects), function(s) {
      st <- .ratings_sample_summary(subject_shifts[, s], prob)
      data.frame(
        subject_id = data$subjects[s],
        mean = st[["mean"]], sd = st[["sd"]], median = st[["median"]],
        hdi_low = st[["hdi_low"]], hdi_high = st[["hdi_high"]],
        stringsAsFactors = FALSE
      )
    }))
  }

  structure(
    list(
      products = data$products,
      categories = data$categories,
      scale_type = data$scale_type,
      reference = data$reference_label,
      engine = "cmdstan",
      sampler = NULL,
      is_hierarchical = data$hierarchical,
      is_weighted_likelihood = data$weighted,
      product_summary = product_df,
      boundary_summary = boundary_df,
      pairwise_summary = pairwise_df,
      predicted_probs = predicted_df,
      ideal_proportions = ideal_df,
      tau_subject_summary = tau_subj_df,
      subject_summary = subj_df,
      diagnostics = diagnostics,
      hdi_prob = prob,
      has_soft_ratings = data$has_soft_ratings,
      has_non_unit_weights = data$has_non_unit_weights,
      unobserved_products = data$unobserved_products
    ),
    class = "sensbayes_ratings_fit"
  )
}

.ratings_stan <- function(data, dprime_scale, tau_scale, sigma_scale, delta, prob,
                          iter_warmup, iter_sampling, chains, parallel_chains,
                          adapt_delta, seed, refresh) {
  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    stop(
      "Bayesian ratings models require the optional 'cmdstanr' package and CmdStan.\n",
      "Install with:\n",
      "  install.packages('cmdstanr', repos = c('https://stan-dev.r-universe.dev', getOption('repos')))\n",
      "  cmdstanr::install_cmdstan(cores = 2)",
      call. = FALSE
    )
  }

  n_prod <- length(data$products)
  n_cat <- length(data$categories)
  is_rel_int <- if (data$is_relative) 1L else 0L
  n_z <- if (data$is_relative) 0L else n_prod - 1L
  n_delta_rel <- if (data$is_relative) n_prod else 0L
  n_tau_std <- if (data$is_relative) 0L else n_cat - 1L
  n_tau_pos <- if (data$is_relative) (n_cat - 1L) %/% 2L else 0L
  q_mat <- if (data$is_relative) matrix(0, nrow = n_prod, ncol = 0L) else data$q

  if (data$hierarchical) {
    nz <- which(data$hier_mass > 0, arr.ind = TRUE)
    stan_data <- list(
      P = n_prod,
      K = n_cat,
      S = length(data$subjects),
      is_relative = is_rel_int,
      n_z = n_z,
      n_delta_rel = n_delta_rel,
      n_tau_std = n_tau_std,
      n_tau_pos = n_tau_pos,
      Q = q_mat,
      dprime_scale = dprime_scale,
      tau_scale = tau_scale,
      sigma_scale = sigma_scale,
      E_obs = nrow(nz),
      obs_subj = as.array(as.integer(data$hier_subject[nz[, 1L]])),
      obs_prod = as.array(as.integer(data$hier_product[nz[, 1L]])),
      obs_cat = as.array(as.integer(nz[, 2L])),
      obs_mass = as.array(as.double(data$hier_mass[nz]))
    )
    compiled <- .get_compiled_stan_model(
      "hierarchical_ratings_ord", "hierarchical_ratings_ord.stan"
    )
  } else {
    nz <- which(data$cell_mass > 0, arr.ind = TRUE)
    stan_data <- list(
      P = n_prod,
      K = n_cat,
      is_relative = is_rel_int,
      n_z = n_z,
      n_delta_rel = n_delta_rel,
      n_tau_std = n_tau_std,
      n_tau_pos = n_tau_pos,
      Q = q_mat,
      dprime_scale = dprime_scale,
      tau_scale = tau_scale,
      E_obs = nrow(nz),
      obs_prod = as.array(as.integer(nz[, 1L])),
      obs_cat = as.array(as.integer(nz[, 2L])),
      obs_mass = as.array(as.double(data$cell_mass[nz]))
    )
    compiled <- .get_compiled_stan_model("ratings_ord", "ratings_ord.stan")
  }

  eff_parallel <- if (is.null(parallel_chains)) chains else min(chains, parallel_chains)
  t0 <- proc.time()[["elapsed"]]
  fit <- compiled$model$sample(
    data = stan_data,
    chains = chains,
    parallel_chains = eff_parallel,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    adapt_delta = adapt_delta,
    seed = seed,
    refresh = refresh,
    show_messages = FALSE,
    show_exceptions = FALSE
  )
  sample_sec <- proc.time()[["elapsed"]] - t0

  diag_sum <- fit$diagnostic_summary(quiet = TRUE)
  divergences <- as.integer(sum(diag_sum$num_divergent))

  raw <- fit$draws(format = "draws_array")
  draws_mat <- posterior::as_draws_matrix(raw)
  iterations <- dim(raw)[1L]
  n_chains_actual <- dim(raw)[2L]
  n_draws <- nrow(draws_mat)

  monitored <- character()
  extra_pieces <- list()

  if (!data$is_relative) {
    z_names <- sprintf("z[%d]", seq_len(n_z))
    t_names <- sprintf("tau[%d]", seq_len(n_tau_std))
    z_mat <- unclass(draws_mat[, z_names, drop = FALSE])
    deltas <- z_mat %*% t(data$q)
    boundaries <- unclass(draws_mat[, t_names, drop = FALSE])
    monitored <- c(monitored, z_names, t_names)

    active <- seq_len(n_prod)
    rep_d <- deltas
    if (!is.null(data$ref)) {
      rep_d <- sweep(deltas, 1L, deltas[, data$ref], "-")
      active <- setdiff(active, data$ref)
    }
    extra_pieces[[length(extra_pieces) + 1L]] <- array(
      rep_d[, active, drop = FALSE],
      c(iterations, n_chains_actual, length(active)),
      dimnames = list(dimnames(raw)[[1L]], dimnames(raw)[[2L]],
                      sprintf("delta_rep[%d]", active))
    )
  } else {
    d_names <- sprintf("delta_rel[%d]", seq_len(n_delta_rel))
    tp_names <- sprintf("tau_pos[%d]", seq_len(n_tau_pos))
    deltas <- unclass(draws_mat[, d_names, drop = FALSE])
    tau_pos <- unclass(draws_mat[, tp_names, drop = FALSE])
    boundaries <- cbind(-tau_pos[, rev(seq_len(n_tau_pos)), drop = FALSE], tau_pos)
    monitored <- c(monitored, d_names, tp_names)
  }

  tau_subject <- NULL
  subject_shifts <- NULL
  if (data$hierarchical) {
    ts_vec <- as.numeric(draws_mat[, "tau_subject"])
    zs_names <- sprintf("z_subject[%d]", seq_along(data$subjects))
    zs_mat <- unclass(draws_mat[, zs_names, drop = FALSE])
    u_mat <- sweep(zs_mat, 1L, ts_vec, "*")
    monitored <- c(monitored, "tau_subject", zs_names)
    extra_pieces[[length(extra_pieces) + 1L]] <- array(
      u_mat,
      c(iterations, n_chains_actual, length(data$subjects)),
      dimnames = list(dimnames(raw)[[1L]], dimnames(raw)[[2L]],
                      sprintf("u_subject[%d]", seq_along(data$subjects)))
    )
    tau_subject <- ts_vec
    subject_shifts <- u_mat
  }

  diag_pieces <- c(list(unclass(raw)[, , monitored, drop = FALSE]), extra_pieces)
  var_names <- unlist(lapply(diag_pieces, function(arr) dimnames(arr)[[3L]]))
  diag_array <- array(
    unlist(diag_pieces),
    c(iterations, n_chains_actual, length(var_names)),
    dimnames = list(dimnames(raw)[[1L]], dimnames(raw)[[2L]], var_names)
  )

  if (iterations >= 4L) {
    diag_tbl <- posterior::summarise_draws(
      posterior::as_draws_array(diag_array),
      rhat = if (n_chains_actual > 1L) posterior::rhat else function(x) NA_real_,
      ess_bulk = posterior::ess_bulk,
      ess_tail = posterior::ess_tail,
      mcse_mean = posterior::mcse_mean,
      mcse_sd = posterior::mcse_sd
    )
  } else {
    diag_tbl <- data.frame(
      variable = character(), rhat = numeric(), ess_bulk = numeric(),
      ess_tail = numeric(), mcse_mean = numeric(), mcse_sd = numeric()
    )
  }
  .warn_headline_diagnostics(diag_tbl, divergences, n_chains_actual)
  max_rhat <- .safe_max_r(diag_tbl$rhat)
  diagnostics <- list(
    summary_table = diag_tbl,
    max_rhat = max_rhat,
    max_rhat_all = max_rhat,
    n_chains = n_chains_actual,
    min_ess_bulk = .safe_min_r(diag_tbl$ess_bulk),
    min_ess_tail = .safe_min_r(diag_tbl$ess_tail),
    divergences = divergences,
    num_divergent = divergences,
    compile_sec = compiled$compile_sec,
    sample_sec = sample_sec
  )

  .ratings_bayes_report(
    data, deltas, boundaries, delta, prob, diagnostics,
    tau_subject = tau_subject, subject_shifts = subject_shifts
  )
}

.ratings_bayes_fit <- function(data, location_prior, tau_prior, sigma_prior,
                               delta, hdi_prob, iter_warmup, iter_sampling,
                               chains, parallel_chains, adapt_delta, seed, refresh) {
  d_prior <- if (is.null(location_prior)) prior_normal(0, 2.5) else location_prior
  if (!inherits(d_prior, "sensbayes_prior") || d_prior$family != "normal" || d_prior$loc != 0) {
    stop("Location prior must be prior_normal(0, positive scale).", call. = FALSE)
  }
  if (data$is_relative) {
    t_prior <- if (is.null(tau_prior)) prior_half_normal(2.0) else tau_prior
    if (!inherits(t_prior, "sensbayes_prior") || t_prior$family != "half_normal") {
      stop("For scale_type='jar' or 'relative', tau_prior must be prior_half_normal(positive scale).",
           call. = FALSE)
    }
  } else {
    t_prior <- if (is.null(tau_prior)) prior_normal(0, 2.0) else tau_prior
    if (!inherits(t_prior, "sensbayes_prior") || t_prior$family != "normal" || t_prior$loc != 0) {
      stop("For scale_type='standard', tau_prior must be prior_normal(0, positive scale).",
           call. = FALSE)
    }
  }
  s_prior <- if (is.null(sigma_prior)) prior_half_normal(0.5) else sigma_prior
  if (!inherits(s_prior, "sensbayes_prior") || s_prior$family != "half_normal") {
    stop("sigma_prior must be prior_half_normal(positive scale).", call. = FALSE)
  }

  scalar <- function(x) is.numeric(x) && !is.logical(x) && length(x) == 1L && is.finite(x)
  if (!is.null(delta) && (!scalar(delta) || delta <= 0)) {
    stop("delta must be positive and finite.", call. = FALSE)
  }
  if (!scalar(hdi_prob) || hdi_prob <= 0 || hdi_prob >= 1) {
    stop("hdi_prob must be strictly between zero and one.", call. = FALSE)
  }
  is_count <- function(x, min_v) scalar(x) && x >= min_v && x <= .Machine$integer.max && x == floor(x)
  if (!is.null(seed) && !is_count(seed, 0)) {
    stop("seed must be NULL or a nonnegative integer.", call. = FALSE)
  }
  if (!is_count(refresh, 0) || !is_count(iter_warmup, 0) ||
      !is_count(iter_sampling, 2) || !is_count(chains, 1) ||
      (!is.null(parallel_chains) && !is_count(parallel_chains, 1)) ||
      !scalar(adapt_delta) || adapt_delta <= 0 || adapt_delta >= 1) {
    stop("Invalid CmdStan iteration, chain, refresh, or adapt_delta controls.", call. = FALSE)
  }

  if (length(data$unobserved_products) > 0L) {
    warning("Unobserved product(s) ",
            paste(data$unobserved_products, collapse = ", "),
            ": posterior locations for these products are prior-driven.",
            call. = FALSE)
  }

  if (data$weighted) {
    warning(paste(
      "Scalar weights or soft PMFs produce a tempered cross-entropy pseudo-posterior.",
      "Credible intervals depend on the chosen weights rather than an independent human sample size."
    ), call. = FALSE)
  }

  .ratings_stan(
    data, d_prior$scale, t_prior$scale, s_prior$scale, delta, hdi_prob,
    as.integer(iter_warmup), as.integer(iter_sampling), as.integer(chains),
    if (is.null(parallel_chains)) NULL else as.integer(parallel_chains),
    adapt_delta, if (is.null(seed)) NULL else as.integer(seed), as.integer(refresh)
  )
}

#' Fit Bayesian Thurstonian ordered-category ratings models
#'
#' Fits aggregate (`ratings_bayes()`) and hierarchical subject-intercept
#' (`hierarchical_ratings_bayes()`) Thurstonian ordered-category rating models
#' in Stan via `cmdstanr`. Supports standard ordered scales
#' (`scale_type = "standard"`), Just-About-Right / Relative scales
#' (`scale_type = "jar"` or `"relative"`), separated or zero-variance products,
#' empty categories, and weighted probabilistic rating distributions
#' (`soft_pmfs`). Non-unit weights and active soft PMFs trigger a warning
#' because the credible intervals depend on the chosen weights.
#'
#' @inheritParams ratings_mle
#' @param subject_id Subject identifiers aligned with individual-level ratings
#'   (required for `hierarchical_ratings_bayes()`, at least 2 active subjects).
#' @param dprime_prior Zero-centered `prior_normal()` for product locations /
#'   pairwise contrasts (default `prior_normal(0, 2.5)`).
#' @param mu_prior Zero-centered `prior_normal()` for population locations in
#'   `hierarchical_ratings_bayes()` (default `prior_normal(0, 2.5)`).
#' @param tau_prior Boundary prior: `prior_normal(0, 2)` by default for
#'   `scale_type = "standard"` (ordered normal), or `prior_half_normal(2)` by
#'   default for `"jar"` / `"relative"` (positive ordered half-normal).
#' @param sigma_prior `prior_half_normal()` for between-subject scale-usage SD
#'   `tau_subject` in `hierarchical_ratings_bayes()` (default
#'   `prior_half_normal(0.5)`).
#' @param hdi_prob Credible interval mass strictly in `(0, 1)` (default `0.95`).
#' @param iter_warmup,iter_sampling Warmup and sampling iterations per chain.
#' @param chains,parallel_chains Number of chains and parallel chains.
#' @param adapt_delta Target acceptance rate for NUTS (default `0.95`).
#' @param seed Optional nonnegative integer random seed for CmdStan.
#' @param refresh Progress update interval in iterations (default `0L`).
#' @param x,object A fitted `sensbayes_ratings_fit` object.
#' @param xlim Optional numeric x-axis limits for `plot()`.
#' @param ... Additional arguments passed to S3 methods.
#' @return An object of class `sensbayes_ratings_fit` containing
#'   `product_summary`, `boundary_summary`, `pairwise_summary`,
#'   `predicted_probs`, `ideal_proportions` (for JAR/relative),
#'   `tau_subject_summary` and `subject_summary` (for hierarchical fits), and
#'   MCMC `diagnostics`.
#' @examples
#' \donttest{
#' if (interactive() && requireNamespace("cmdstanr", quietly = TRUE)) {
#'   counts <- matrix(c(15, 5, 4, 16), nrow = 2, byrow = TRUE)
#'   fit <- ratings_bayes(counts, products = c("Not-A", "A"),
#'                        chains = 2, iter_warmup = 200, iter_sampling = 200)
#'   summary(fit)
#' }
#' }
#' @export
ratings_bayes <- function(counts = NULL, data = NULL, product = NULL, rating = NULL,
                          weights = NULL, soft_pmfs = NULL, products = NULL,
                          categories = NULL, n_categories = NULL, reference = NULL,
                          scale_type = c("standard", "jar", "relative"),
                          dprime_prior = NULL, tau_prior = NULL, delta = NULL,
                          hdi_prob = 0.95, iter_warmup = 1000L, iter_sampling = 2000L,
                          chains = 4L, parallel_chains = NULL, adapt_delta = 0.95,
                          seed = NULL, refresh = 0L) {
  scale_type <- .ratings_scale_type(if (length(scale_type) > 1L) scale_type[1L] else scale_type)
  prep <- .ratings_prepare(
    counts = counts, data = data, product = product, rating = rating,
    weights = weights, soft_pmfs = soft_pmfs, products = products,
    categories = categories, n_categories = n_categories,
    reference = reference, scale_type = scale_type, hierarchical = FALSE
  )
  .ratings_bayes_fit(
    prep, dprime_prior, tau_prior, NULL, delta, hdi_prob,
    iter_warmup, iter_sampling, chains, parallel_chains, adapt_delta, seed, refresh
  )
}

#' @rdname ratings_bayes
#' @export
hierarchical_ratings_bayes <- function(data = NULL, product = NULL, rating = NULL,
                                       subject_id = NULL, weights = NULL,
                                       soft_pmfs = NULL, products = NULL,
                                       categories = NULL, n_categories = NULL,
                                       reference = NULL,
                                       scale_type = c("standard", "jar", "relative"),
                                       mu_prior = NULL, tau_prior = NULL,
                                       sigma_prior = NULL, delta = NULL,
                                       hdi_prob = 0.95, iter_warmup = 1000L,
                                       iter_sampling = 2000L, chains = 4L,
                                       parallel_chains = NULL, adapt_delta = 0.95,
                                       seed = NULL, refresh = 0L) {
  scale_type <- .ratings_scale_type(if (length(scale_type) > 1L) scale_type[1L] else scale_type)
  prep <- .ratings_prepare(
    counts = NULL, data = data, product = product, rating = rating,
    subject_id = subject_id, weights = weights, soft_pmfs = soft_pmfs,
    products = products, categories = categories, n_categories = n_categories,
    reference = reference, scale_type = scale_type, hierarchical = TRUE
  )
  .ratings_bayes_fit(
    prep, mu_prior, tau_prior, sigma_prior, delta, hdi_prob,
    iter_warmup, iter_sampling, chains, parallel_chains, adapt_delta, seed, refresh
  )
}

#' @rdname ratings_bayes
#' @export
summary.sensbayes_ratings_fit <- function(object, ...) object$product_summary

#' @rdname ratings_bayes
#' @export
print.sensbayes_ratings_fit <- function(x, ...) {
  cat("Bayesian Thurstonian ratings (", x$scale_type, ", ", x$engine, ")\n", sep = "")
  print(x$product_summary, row.names = FALSE, ...)
  invisible(x)
}

#' @rdname ratings_bayes
#' @export
plot.sensbayes_ratings_fit <- function(x, ..., xlim = NULL) {
  tab <- x$product_summary
  ii <- seq_len(nrow(tab))
  if (is.null(xlim)) xlim <- range(c(tab$hdi_low, tab$hdi_high, 0))
  xlab <- if (identical(x$scale_type, "jar")) {
    "Deviation from ideal (d-prime scale)"
  } else if (identical(x$scale_type, "relative")) {
    "Deviation from reference (d-prime scale)"
  } else {
    "Product location (d-prime scale)"
  }
  graphics::plot(tab$mean, ii, yaxt = "n", ylab = "", xlab = xlab, xlim = xlim, ...)
  graphics::axis(2L, at = ii, labels = tab$product, las = 1L)
  graphics::abline(v = 0, lty = 2, col = "gray")
  graphics::segments(tab$hdi_low, ii, tab$hdi_high, ii)
  invisible(x)
}
