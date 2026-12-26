#!/usr/bin/env Rscript
# Sequential Stan (cmdstanr) benchmark runner matching benchmarks/run_python.py.
# Runs on identical small/medium/large datasets for triangle and tetrad from
# shared/test_cases.json with chains=4, parallel_chains=4, iter_warmup=1000,
# iter_sampling=2000, adapt_delta=0.95 (MAKEFLAGS=-j2 for C++ compilation).

library(jsonlite)
library(posterior)
library(sensBayes)

main <- function() {
  # Resolve repository root reliably regardless of working directory.
  args_all <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args_all, value = TRUE)
  script_dir <- if (length(file_arg) > 0L) {
    dirname(normalizePath(sub("^--file=", "", file_arg[1L])))
  } else {
    normalizePath("benchmarks")
  }
  repo_root <- normalizePath(file.path(script_dir, ".."))
  test_cases_path <- file.path(repo_root, "shared", "test_cases.json")
  out_csv <- file.path(repo_root, "benchmarks", "results_r.csv")

  # Compile fresh into a dedicated temp cache directory so compile_sec is measured cleanly once.
  bench_cache <- file.path(tempdir(), paste0("sensBayes_bench_stan_", Sys.getpid()))
  dir.create(bench_cache, recursive = TRUE, showWarnings = FALSE)
  original_options <- options(sensBayes.stan_cache_dir = bench_cache)
  on.exit({
    options(original_options)
    unlink(bench_cache, recursive = TRUE, force = TRUE)
  }, add = TRUE)

  cases <- jsonlite::fromJSON(test_cases_path, simplifyVector = TRUE)
  protocols <- c("triangle", "tetrad")
  sizes <- c("small", "medium", "large")
  summary_fields <- c("mean", "sd", "hdi_low", "hdi_high", "mcse_mean", "mcse_sd")

  rows <- list()
  run_idx <- 0L

  for (proto in protocols) {
    for (sz in sizes) {
      run_idx <- run_idx + 1L
      ds <- cases$hierarchical[[proto]][[sz]]
      gt <- ds$ground_truth
      cat(sprintf(
        "[stan_cmdstanr] running %s/%s (P=%d, T=%d)...\n",
        proto, sz, ds$n_panelists, ds$n_trials_per_panelist
      ))
      flush.console()

      fit <- sensBayes::hierarchical_discrim(
        correct = ds$k,
        total = ds$n,
        method = proto,
        panelist_id = ds$panelist_id,
        mu_prior = prior_normal(0, 1.5),
        chains = 4L,
        iter_warmup = 1000L,
        iter_sampling = 2000L,
        parallel_chains = 4L,
        adapt_delta = 0.95,
        seed = 34000L + run_idx,
        refresh = 0L
      )

      s_df <- summary(fit, prob = 0.95, include_panelists = TRUE)
      panelists <- s_df[paste0("dprime_panelist[", fit$panelist_labels, "]"), ]
      prior <- fit$priors$mu_dprime
      compile_sec <- as.numeric(fit$diagnostics$compile_sec)
      sample_sec <- as.numeric(fit$diagnostics$sample_sec)
      total_sec <- compile_sec + sample_sec

      ess_mu <- as.numeric(s_df["mu_dprime", "ess_bulk"])
      ess_sig <- as.numeric(s_df["sigma_dprime", "ess_bulk"])
      eps_mu <- if (sample_sec > 0) ess_mu / sample_sec else 0
      eps_sig <- if (sample_sec > 0) ess_sig / sample_sec else 0

      row <- data.frame(
        engine = "stan_cmdstanr",
        protocol = proto,
        dataset = sz,
        n_panelists = as.integer(ds$n_panelists),
        n_trials_per_panelist = as.integer(ds$n_trials_per_panelist),
        chains = 4L,
        parallel_chains = 4L,
        warmup = 1000L,
        draws = 2000L,
        compile_sec = round(compile_sec, 4L),
        sample_sec = round(sample_sec, 4L),
        total_sec = round(total_sec, 4L),
        ess_bulk_mu = round(ess_mu, 2L),
        ess_bulk_sigma = round(ess_sig, 2L),
        ess_per_sec_mu = round(eps_mu, 2L),
        ess_per_sec_sigma = round(eps_sig, 2L),
        mu_mean = round(as.numeric(s_df["mu_dprime", "mean"]), 6L),
        mu_sd = round(as.numeric(s_df["mu_dprime", "sd"]), 6L),
        mu_hdi_low = round(as.numeric(s_df["mu_dprime", "hdi_low"]), 6L),
        mu_hdi_high = round(as.numeric(s_df["mu_dprime", "hdi_high"]), 6L),
        mu_mcse_mean = round(as.numeric(s_df["mu_dprime", "mcse_mean"]), 6L),
        mu_mcse_sd = round(as.numeric(s_df["mu_dprime", "mcse_sd"]), 6L),
        mu_true = as.numeric(gt$mu_dprime),
        sigma_mean = round(as.numeric(s_df["sigma_dprime", "mean"]), 6L),
        sigma_sd = round(as.numeric(s_df["sigma_dprime", "sd"]), 6L),
        sigma_hdi_low = round(as.numeric(s_df["sigma_dprime", "hdi_low"]), 6L),
        sigma_hdi_high = round(as.numeric(s_df["sigma_dprime", "hdi_high"]), 6L),
        sigma_mcse_mean = round(as.numeric(s_df["sigma_dprime", "mcse_mean"]), 6L),
        sigma_mcse_sd = round(as.numeric(s_df["sigma_dprime", "mcse_sd"]), 6L),
        sigma_true = as.numeric(gt$sigma_dprime),
        mu_prior_family = prior$family,
        mu_prior_loc = prior$loc,
        mu_prior_scale = prior$scale,
        divergences = as.integer(fit$diagnostics$num_divergent),
        max_rhat = round(as.numeric(fit$diagnostics$max_rhat), 6L),
        stringsAsFactors = FALSE
      )
      row$dprime_panelist_labels <- jsonlite::toJSON(fit$panelist_labels)
      for (field in summary_fields) {
        row[[paste0("dprime_pop_", field)]] <- round(s_df["dprime_pop", field], 8L)
        row[[paste0("dprime_panelist_", field)]] <- jsonlite::toJSON(
          unname(panelists[[field]]), digits = 8L
        )
      }
      rows[[run_idx]] <- row
      cat(sprintf(
        "  -> total=%.2fs (compile=%.2fs, sample=%.2fs), div=%d, max_rhat=%.4f, mu=%.3f±%.3f, sigma=%.3f±%.3f\n",
        total_sec, compile_sec, sample_sec, row$divergences, row$max_rhat,
        row$mu_mean, row$mu_sd, row$sigma_mean, row$sigma_sd
      ))
      flush.console()
    }
  }

  out_df <- do.call(rbind, rows)
  utils::write.csv(out_df, out_csv, row.names = FALSE, quote = TRUE)
  cat(sprintf("\nWrote %d rows to %s\n", nrow(out_df), out_csv))
}

main()
