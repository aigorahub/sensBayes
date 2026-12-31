# Tier 2 non-centered hierarchical Thurstonian modeling via lazy cmdstanr.

.validate_int_vec <- function(x, name) {
  if (is.null(x) || is.factor(x) || !is.numeric(x) ||
      !is.null(dim(x)) || length(x) == 0L) {
    stop(sprintf("`%s` must be a non-empty numeric integer vector.", name), call. = FALSE)
  }
  if (any(!is.finite(x)) || any(x < 0) ||
      any(x > .Machine$integer.max) || any(x != floor(x))) {
    stop(sprintf("`%s` must contain integer counts between 0 and %d.",
                 name, .Machine$integer.max), call. = FALSE)
  }
  as.integer(x)
}

.encode_group_r <- function(values, n_obs, name) {
  if (length(values) != n_obs || !is.null(dim(values))) {
    stop(sprintf("`%s` must be a vector of length %d.", name, n_obs), call. = FALSE)
  }
  invalid <- vapply(values, function(value) {
    length(value) != 1L || is.na(value) ||
      (is.numeric(value) && !is.finite(value)) ||
      !nzchar(trimws(as.character(value)))
  }, logical(1L))
  if (any(invalid)) {
    stop(sprintf("`%s` cannot contain missing, nonfinite, or empty IDs.", name), call. = FALSE)
  }
  if (is.numeric(values) && !is.factor(values)) {
    if (any(!is.finite(values))) {
      stop(sprintf("`%s` must contain finite values.", name), call. = FALSE)
    }
    u <- sort(unique(values))
    lvls <- as.character(u)
    if (anyDuplicated(lvls)) lvls <- sprintf("%.17g", u)
    if (anyDuplicated(lvls)) {
      stop(sprintf("`%s` could not be formatted as unique IDs.", name), call. = FALSE)
    }
    idx <- match(values, u)
  } else if (is.factor(values)) {
    obs_chars <- as.character(values)
    lvls <- levels(values)[levels(values) %in% obs_chars]
    idx <- match(obs_chars, lvls)
  } else {
    obs_chars <- as.character(values)
    lvls <- sort(unique(obs_chars))
    idx <- match(obs_chars, lvls)
  }
  if (length(lvls) < 2L) {
    stop(sprintf("`%s` must have at least 2 distinct levels.", name), call. = FALSE)
  }
  list(idx = as.integer(idx), labels = lvls)
}

.safe_max_r <- function(x) {
  if (length(x) == 0L || any(!is.finite(x))) NA_real_ else max(x)
}

.safe_min_r <- function(x) {
  if (length(x) == 0L || any(!is.finite(x))) NA_real_ else min(x)
}

.warn_headline_diagnostics <- function(diag_tbl, num_div, chains) {
  problems <- character()
  if (num_div > 0L) problems <- c(problems, sprintf("%d divergences", num_div))
  rhat <- diag_tbl$rhat
  if (!length(rhat) || any(!is.finite(rhat))) {
    problems <- c(problems, "headline R-hat is undefined or non-finite")
  }
  finite_rhat <- rhat[is.finite(rhat)]
  if (length(finite_rhat) && max(finite_rhat) > 1.01) {
    problems <- c(problems, sprintf("max_rhat=%.3f exceeds 1.01", max(finite_rhat)))
  }
  ess <- c(diag_tbl$ess_bulk, diag_tbl$ess_tail)
  if (!length(ess) || any(!is.finite(ess))) {
    problems <- c(problems, "headline ESS is undefined or non-finite")
  }
  ess_floor <- 100 * chains
  if (any(ess[is.finite(ess)] < ess_floor)) {
    problems <- c(problems, sprintf("minimum bulk or tail ESS is below %d", ess_floor))
  }
  if (length(problems)) {
    warning("MCMC diagnostics: ", paste(problems, collapse = ", "), call. = FALSE)
  }
}

#' @noRd
.get_compiled_stan_model <- function(name, filename, quiet = TRUE) {
  cache_dir <- .stan_cache_dir()
  cached <- .sensbayes_env$stan_models[[name]]
  if (!is.null(cached) && identical(cache_dir, cached$directory) &&
      file.exists(cached$model$exe_file())) {
    return(list(model = cached$model, compile_sec = 0))
  }
  stan_file <- system.file("stan", filename, package = "sensBayes")
  if (!nzchar(stan_file) || !file.exists(stan_file)) {
    stop("Could not locate packaged inst/stan/", filename, ".", call. = FALSE)
  }
  old_makeflags <- Sys.getenv("MAKEFLAGS", unset = NA_character_)
  Sys.setenv(MAKEFLAGS = "-j2")
  on.exit({
    if (is.na(old_makeflags)) {
      Sys.unsetenv("MAKEFLAGS")
    } else {
      Sys.setenv(MAKEFLAGS = old_makeflags)
    }
  }, add = TRUE)

  t0 <- proc.time()[["elapsed"]]
  mod <- cmdstanr::cmdstan_model(
    stan_file,
    dir = cache_dir,
    quiet = quiet
  )
  compile_sec <- proc.time()[["elapsed"]] - t0
  .sensbayes_env$stan_models[[name]] <- list(model = mod, directory = cache_dir)
  list(model = mod, compile_sec = compile_sec)
}


.get_compiled_hierarchical_model <- function(quiet = TRUE) {
  .get_compiled_stan_model("hierarchical", "hierarchical_discrim.stan", quiet)
}

#' Fit Non-Centered Hierarchical Discrimination Model in Stan (Tier 2)
#'
#' Fits the non-centered hierarchical Thurstonian discrimination model via
#' `cmdstanr` (checked lazily so Tier 1 works without a C++ toolchain):
#'
#' - `mu_dprime ~ Normal(0, 1.5)` (default; configurable, including
#'   unconstrained `prior_normal(0, 1.5)`)
#' - `sigma_dprime ~ HalfNormal(0.5)` (configurable)
#' - `z_panelist ~ Normal(0, 1)`
#' - Optional random effects (`session_id`, `batch_id`, `product_pair`)
#' - `dprime_j = log1p_exp(eta_j)`
#' - `k_j ~ Binomial(n_j, Psi(dprime_j))`
#'
#' @param correct Integer vector of correct counts per observation.
#' @param total Integer vector of trial counts per observation.
#' @param dim A whole numeric or integer scalar: `1`, `2`, `3`, `1L`, `2L`,
#'   or `3L`. Matrices, arrays, and logical values are invalid.
#'   Dimensions 2 and 3 support Tetrad, Triangle, and Duo-Trio.
#' @param method Character string naming a 1D discrimination protocol (default
#'   `"triangle"`).
#' @param panelist_id Optional vector of panelist IDs. By default, each row has
#'   its own panelist and labels start at `"0"`.
#' @param session_id Optional vector of session IDs for an extra random effect.
#' @param batch_id Optional vector of batch IDs for an extra random effect.
#' @param product_pair Optional vector of product-pair IDs for an extra random effect.
#' @param mu_prior A `sensbayes_prior` for `mu_dprime` (`prior_half_normal()` or
#'   `prior_normal()`; default `prior_normal(0, 1.5)`).
#' @param sigma_prior A `sensbayes_prior` for `sigma_dprime`
#'   (`prior_half_normal()`; default `prior_half_normal(0.5)`).
#' @param re_prior A `sensbayes_prior` for optional random-effect SDs
#'   (`prior_half_normal()`; default `prior_half_normal(0.5)`).
#' @param chains Number of MCMC chains (default `4L`).
#' @param iter_warmup Number of warmup iterations per chain (default `1000L`).
#' @param iter_sampling Number of post-warmup draws per chain (default `2000L`).
#' @param parallel_chains Number of chains run in parallel (default `chains`).
#' @param adapt_delta NUTS target acceptance rate (default `0.95`).
#' @param seed Optional integer random seed.
#' @param refresh Progress refresh interval passed to `cmdstanr` (default `0L`).
#' @return An object of class `"sensbayes_fit"` wrapping `posterior::draws_df`
#'   and full-model convergence diagnostics.
#' @details For Tetrad in dimensions 2 and 3, the model minimizes the sum of
#'   within-pair squared distances, equivalently maximizing the separation
#'   between pair centroids. Summed unsquared distances and closest-pair-first
#'   can select other pairings. Ennis et al. (1998) is the univariate unspecified
#'   Tetrad reference, where the two summed-distance rules coincide.
#' @examples
#' \dontrun{
#' if (requireNamespace("cmdstanr", quietly = TRUE)) {
#'   fit <- hierarchical_discrim(
#'     correct = c(4L, 5L, 3L, 4L, 5L, 4L),
#'     total = rep(6L, 6L),
#'     method = "triangle",
#'     chains = 2L,
#'     parallel_chains = 2L,
#'     iter_warmup = 200L,
#'     iter_sampling = 200L,
#'     seed = 42L
#'   )
#'   summary(fit)
#' }
#' }
#' @export
hierarchical_discrim <- function(
    correct,
    total,
    method = "triangle",
    panelist_id = NULL,
    session_id = NULL,
    batch_id = NULL,
    product_pair = NULL,
    mu_prior = NULL,
    sigma_prior = NULL,
    re_prior = NULL,
    chains = 4L,
    iter_warmup = 1000L,
    iter_sampling = 2000L,
    parallel_chains = chains,
    adapt_delta = 0.95,
    seed = NULL,
    refresh = 0L, dim = 1L) {
  canon <- normalize_protocol(method)
  dim <- .validate_dim(dim, canon)
  if (!canon %in% .PROTOCOLS_1D) {
    stop(sprintf("`hierarchical_discrim()` supports 1D protocols only, got '%s'.", method), call. = FALSE)
  }

  k_int <- .validate_int_vec(correct, "correct")
  n_int <- .validate_int_vec(total, "total")
  n_obs <- length(k_int)
  if (length(n_int) != n_obs) {
    stop("`correct` and `total` must be non-empty integer vectors of equal length.", call. = FALSE)
  }
  if (any(n_int <= 0L) || any(k_int < 0L) || any(k_int > n_int)) {
    stop("Counts must satisfy 0 <= correct <= total and total > 0.", call. = FALSE)
  }

  if (is.null(panelist_id)) {
    if (n_obs < 2L) stop("`panelist_id` requires at least 2 distinct panelists.", call. = FALSE)
    pan <- list(idx = seq_len(n_obs), labels = as.character(seq_len(n_obs) - 1L))
  } else {
    pan <- .encode_group_r(panelist_id, n_obs, "panelist_id")
  }

  sess <- if (!is.null(session_id)) .encode_group_r(session_id, n_obs, "session_id") else NULL
  bat <- if (!is.null(batch_id)) .encode_group_r(batch_id, n_obs, "batch_id") else NULL
  pp <- if (!is.null(product_pair)) .encode_group_r(product_pair, n_obs, "product_pair") else NULL

  .check_prior_role(mu_prior, "mu_prior")
  .check_prior_role(sigma_prior, "sigma_prior")
  .check_prior_role(re_prior, "re_prior")
  if (any(vapply(list(mu_prior, sigma_prior, re_prior), function(prior) {
    inherits(prior, "sensbayes_prior") && prior$family == "mixture"
  }, logical(1)))) {
    stop("Mixture priors are supported by Tier 1 inference and assurance only.", call. = FALSE)
  }
  mu_p <- if (is.null(mu_prior)) .default_mu_prior() else mu_prior
  sig_p <- if (is.null(sigma_prior)) .default_sigma_prior() else sigma_prior
  re_p <- if (is.null(re_prior)) .default_sigma_prior() else re_prior
  if (!inherits(mu_p, "sensbayes_prior") || !mu_p$family %in% c("half_normal", "normal")) {
    stop("`mu_prior` must be `prior_half_normal()` or `prior_normal()`.", call. = FALSE)
  }
  if (!inherits(sig_p, "sensbayes_prior") || !identical(sig_p$family, "half_normal")) {
    stop("`sigma_prior` must be `prior_half_normal()`.", call. = FALSE)
  }
  if (!inherits(re_p, "sensbayes_prior") || !identical(re_p$family, "half_normal")) {
    stop("`re_prior` must be `prior_half_normal()`.", call. = FALSE)
  }

  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    stop(
      "Tier 2 hierarchical_discrim() requires the optional 'cmdstanr' package and CmdStan.\n",
      "Install with:\n",
      "  install.packages('cmdstanr', repos = c('https://stan-dev.r-universe.dev', getOption('repos')))\n",
      "  cmdstanr::install_cmdstan(cores = 2)",
      call. = FALSE
    )
  }

  log_q_max <- 0
  if (canon == "twoafc") {
    proto_id <- 1L
    coeffs <- 0
    dom_lo <- 0
    dom_hi <- 8
    pg <- 0.5
    p_max <- 1.0 - 1e-12
    tail_rate <- 1.0
  } else if (canon == "duotrio" && dim == 1L) {
    proto_id <- 2L
    coeffs <- 0
    dom_lo <- 0
    dom_hi <- 8
    pg <- 0.5
    p_max <- 1.0 - 1e-12
    tail_rate <- 1.0
  } else {
    proto_id <- if (dim > 1L) 4L else 3L
    spec <- .get_surrogate_spec(canon, dim)
    if (dim > 1L) log_q_max <- spec$log_q_max
    coeffs <- spec$coeffs
    dom_lo <- spec$domain_low
    dom_hi <- spec$domain_high
    pg <- spec$p_guess
    p_max <- spec$p_max
    tail_rate <- spec$tail_rate
  }

  stan_data <- list(
    N = n_obs,
    P = length(pan$labels),
    k = k_int,
    n = n_int,
    panelist = pan$idx,
    proto_id = proto_id,
    N_coeffs = length(coeffs),
    coeffs = as.array(as.numeric(coeffs)),
    dom_lo = dom_lo,
    dom_hi = dom_hi,
    p_guess = pg,
    p_max = p_max,
    log_q_max = log_q_max,
    tail_rate = tail_rate,
    mu_is_nonneg = if (identical(mu_p$family, "half_normal")) 1L else 0L,
    mu_prior_loc = mu_p$loc,
    mu_prior_scale = mu_p$scale,
    sigma_prior_scale = sig_p$scale,
    re_prior_scale = re_p$scale,
    N_session = if (!is.null(sess)) length(sess$labels) else 0L,
    session_idx = if (!is.null(sess)) sess$idx else rep(1L, n_obs),
    N_batch = if (!is.null(bat)) length(bat$labels) else 0L,
    batch_idx = if (!is.null(bat)) bat$idx else rep(1L, n_obs),
    N_product_pair = if (!is.null(pp)) length(pp$labels) else 0L,
    product_pair_idx = if (!is.null(pp)) pp$idx else rep(1L, n_obs)
  )

  compiled <- .get_compiled_hierarchical_model(quiet = TRUE)
  mod <- compiled$model

  sample_args <- list(
    data = stan_data,
    chains = as.integer(chains),
    parallel_chains = as.integer(parallel_chains),
    iter_warmup = as.integer(iter_warmup),
    iter_sampling = as.integer(iter_sampling),
    adapt_delta = as.numeric(adapt_delta),
    refresh = as.integer(refresh),
    show_messages = FALSE
  )
  if (!is.null(seed)) {
    sample_args$seed <- as.integer(seed)
  }

  t1 <- proc.time()[["elapsed"]]
  fit <- do.call(mod$sample, sample_args)
  sample_sec <- proc.time()[["elapsed"]] - t1

  draws_df <- posterior::as_draws_df(fit$draws())
  actual_chains <- posterior::nchains(draws_df)
  # Standardize optional 1-element vector names cleanly while preserving draws_df attrs.
  if ("sigma_session[1]" %in% posterior::variables(draws_df)) {
    draws_df <- posterior::rename_variables(draws_df, sigma_session = "sigma_session[1]")
  }
  if ("sigma_batch[1]" %in% posterior::variables(draws_df)) {
    draws_df <- posterior::rename_variables(draws_df, sigma_batch = "sigma_batch[1]")
  }
  if ("sigma_product_pair[1]" %in% posterior::variables(draws_df)) {
    draws_df <- posterior::rename_variables(draws_df, sigma_product_pair = "sigma_product_pair[1]")
  }

  scalar_params <- c("mu_dprime", "sigma_dprime", "dprime_pop")
  extra_names <- character(0)
  if (!is.null(sess)) {
    scalar_params <- c(scalar_params, "sigma_session")
    extra_names <- c(extra_names, "session")
  }
  if (!is.null(bat)) {
    scalar_params <- c(scalar_params, "sigma_batch")
    extra_names <- c(extra_names, "batch")
  }
  if (!is.null(pp)) {
    scalar_params <- c(scalar_params, "sigma_product_pair")
    extra_names <- c(extra_names, "product_pair")
  }

  pan_vars <- grep("^dprime_panelist\\[", names(draws_df), value = TRUE)
  headline_vars <- c(scalar_params, pan_vars)
  rhat_for_fit <- if (actual_chains > 1L) posterior::rhat else function(draws) NA_real_
  diag_tbl <- posterior::summarise_draws(
    posterior::subset_draws(draws_df, variable = headline_vars),
    "mean", "sd", "median",
    rhat = rhat_for_fit,
    ess_bulk = posterior::ess_bulk,
    ess_tail = posterior::ess_tail,
    mcse_mean = posterior::mcse_mean,
    mcse_sd = posterior::mcse_sd
  )

  sampler_diag <- fit$diagnostic_summary(quiet = TRUE)
  num_div <- as.integer(sum(sampler_diag$num_divergent))
  max_rhat <- .safe_max_r(diag_tbl$rhat)

  latent_vars <- grep("^z_", posterior::variables(draws_df), value = TRUE)
  latent_rhat <- posterior::summarise_draws(
    posterior::subset_draws(draws_df, variable = latent_vars),
    rhat = rhat_for_fit
  )
  max_rhat_all <- .safe_max_r(c(diag_tbl$rhat, latent_rhat$rhat))
  min_ess_bulk <- .safe_min_r(diag_tbl$ess_bulk)
  min_ess_tail <- .safe_min_r(diag_tbl$ess_tail)
  .warn_headline_diagnostics(diag_tbl, num_div, actual_chains)

  extra_labels <- list()
  if (!is.null(sess)) extra_labels$session <- sess$labels
  if (!is.null(bat)) extra_labels$batch <- bat$labels
  if (!is.null(pp)) extra_labels$product_pair <- pp$labels

  dpop <- as.numeric(draws_df$dprime_pop)
  hdi_95 <- .hdi_from_samples(dpop, prob = 0.95)

  structure(
    list(
      protocol = canon,
      dim = dim,
      engine = "stan",
      is_hierarchical = TRUE,
      mean = mean(dpop),
      median = stats::median(dpop),
      sd = stats::sd(dpop),
      hdi_95 = hdi_95,
      default_hdi_prob = 0.95,
      scalar_params = scalar_params,
      panelist_labels = pan$labels,
      extra_labels = extra_labels,
      draws = draws_df,
      cmdstan_fit = fit,
      diagnostics = list(
        summary_table = diag_tbl,
        divergences = num_div,
        num_divergent = num_div,
        n_chains = actual_chains,
        max_rhat = max_rhat,
        max_rhat_all = max_rhat_all,
        min_ess_bulk = min_ess_bulk,
        min_ess_tail = min_ess_tail,
        compile_sec = compiled$compile_sec,
        sample_sec = sample_sec
      ),
      data = list(
        n_obs = n_obs,
        n_panelists = length(pan$labels),
        extra_effects = extra_names,
        total_trials = sum(n_int),
        total_correct = sum(k_int)
      ),
      priors = list(
        mu_dprime = mu_p,
        sigma_dprime = sig_p,
        random_effects = if (length(extra_names) > 0L) re_p else NULL
      ),
      mu_prior_is_nonnegative = isTRUE(mu_p$is_nonnegative)
    ),
    class = "sensbayes_fit"
  )
}
