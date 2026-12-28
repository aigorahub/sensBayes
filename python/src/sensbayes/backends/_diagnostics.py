"""Shared ArviZ 1.x diagnostics extraction and result construction for Tier 2."""

from __future__ import annotations

import math
import warnings
from typing import Any

import arviz as az
import numpy as np
from numpy.typing import NDArray

from sensbayes.priors import Prior
from sensbayes.ranking import BayesRankingResult, _RankingData, _report
from sensbayes.ratings import BayesRatingsResult, _RatingsData, _report_ratings_bayes
from sensbayes.results import BayesDiscrimResult, _hdi_from_samples


def _extract_stat_map(stat_ds: Any, var_names: list[str]) -> dict[str, Any]:
    """Convert an ArviZ 1.x Dataset/DataTree stat result into plain floats/lists."""
    ds = (
        stat_ds["posterior"].to_dataset()
        if hasattr(stat_ds, "children") and "posterior" in stat_ds.children
        else stat_ds
    )
    if hasattr(ds, "to_dataset"):
        ds = ds.to_dataset()
    out: dict[str, Any] = {}
    for name in var_names:
        if name not in ds:
            continue
        arr = np.asarray(ds[name].values, dtype=np.float64)
        if arr.ndim == 0:
            out[name] = float(arr)
        else:
            out[name] = [float(x) for x in arr.ravel()]
    return out


def _flatten_stat_values(stat_map: dict[str, Any], keys: list[str]) -> list[float]:
    vals: list[float] = []
    for key in keys:
        item = stat_map.get(key, math.nan)
        if isinstance(item, list):
            vals.extend(float(v) for v in item)
        else:
            vals.append(float(item))
    return vals


def _safe_max(vals: list[float]) -> float:
    """Return max(vals), propagating NaN if empty or if any entry is non-finite."""
    if not vals or any(not math.isfinite(v) for v in vals):
        return math.nan
    return max(vals)


def _safe_min(vals: list[float]) -> float:
    """Return min(vals), propagating NaN if empty or if any entry is non-finite."""
    if not vals or any(not math.isfinite(v) for v in vals):
        return math.nan
    return min(vals)


def build_hierarchical_result(
    *,
    idata: Any,
    protocol: str,
    engine: str,
    sampler: str,
    k: NDArray[np.int64],
    n: NDArray[np.int64],
    panelist_labels: list[str],
    extra_effect_names: list[str],
    mu_prior: Prior,
    sigma_prior: Prior,
    re_prior: Prior,
    compile_sec: float | None = None,
    sample_sec: float | None = None,
    timing_includes_jit: bool = False,
    dim: int = 1,
) -> BayesDiscrimResult:
    """Extract standardized posterior arrays and ArviZ 1.x diagnostics."""
    post_ds = idata["posterior"].to_dataset()

    # Core variables (identical names across PyMC and NumPyro).
    scalar_vars = ["mu_dprime", "sigma_dprime", "dprime_pop"]
    for eff in extra_effect_names:
        sname = f"sigma_{eff}"
        if sname in post_ds:
            scalar_vars.append(sname)

    posterior_draws: dict[str, NDArray[np.float64]] = {}
    for var in scalar_vars:
        posterior_draws[var] = np.asarray(post_ds[var].values, dtype=np.float64)
    if "dprime_panelist" in post_ds:
        posterior_draws["dprime_panelist"] = np.asarray(
            post_ds["dprime_panelist"].values, dtype=np.float64
        )

    # Full diagnostic set: {mu_dprime, sigma_dprime, dprime_pop, dprime_panelist}
    # plus active sigma_* and latent z_* parameters when present.
    diag_vars = list(scalar_vars)
    if "dprime_panelist" in post_ds:
        diag_vars.append("dprime_panelist")
    for var_name in list(post_ds.data_vars):
        s_name = str(var_name)
        if s_name.startswith("z_") and s_name not in diag_vars:
            diag_vars.append(s_name)

    rhat_ds = az.rhat(idata, var_names=diag_vars)
    ess_bulk_ds = az.ess(idata, var_names=diag_vars, method="bulk")
    ess_tail_ds = az.ess(idata, var_names=diag_vars, method="tail")
    headline_vars = [v for v in diag_vars if not v.startswith("z_")]
    mcse_mean_ds = az.mcse(idata, var_names=headline_vars, method="mean")
    mcse_sd_ds = az.mcse(idata, var_names=headline_vars, method="sd")

    rhat_map = _extract_stat_map(rhat_ds, diag_vars)
    ess_bulk_map = _extract_stat_map(ess_bulk_ds, diag_vars)
    ess_tail_map = _extract_stat_map(ess_tail_ds, diag_vars)
    mcse_mean_map = _extract_stat_map(mcse_mean_ds, headline_vars)
    mcse_sd_map = _extract_stat_map(mcse_sd_ds, headline_vars)

    # Check divergences from sample_stats; keep None when divergence stats are absent.
    divergences: int | None = None
    if hasattr(idata, "children") and "sample_stats" in idata.children:
        ss_ds = idata["sample_stats"].to_dataset()
        if "diverging" in ss_ds:
            divergences = int(
                np.sum(np.asarray(ss_ds["diverging"].values, dtype=np.int64))
            )

    rhat_vals = _flatten_stat_values(rhat_map, headline_vars)
    all_rhat_vals = _flatten_stat_values(rhat_map, diag_vars)
    ess_bulk_vals = _flatten_stat_values(ess_bulk_map, headline_vars)
    ess_tail_vals = _flatten_stat_values(ess_tail_map, headline_vars)

    chain_count = int(post_ds.sizes["chain"])
    diagnostics: dict[str, Any] = {
        "n_chains": chain_count,
        "rhat": rhat_map,
        "max_rhat": _safe_max(rhat_vals),
        "max_rhat_all": _safe_max(all_rhat_vals),
        "ess_bulk": ess_bulk_map,
        "ess_tail": ess_tail_map,
        "min_ess_bulk": _safe_min(ess_bulk_vals),
        "min_ess_tail": _safe_min(ess_tail_vals),
        "mcse_mean": mcse_mean_map,
        "mcse_sd": mcse_sd_map,
        "divergences": divergences,
        "timing_includes_jit": bool(timing_includes_jit),
    }
    if compile_sec is not None:
        diagnostics["compile_sec"] = float(compile_sec)
    if sample_sec is not None:
        diagnostics["sample_sec"] = float(sample_sec)

    failures = []
    if divergences is not None and divergences > 0:
        failures.append(f"{divergences} divergences")
    if not rhat_vals or any(not math.isfinite(v) for v in rhat_vals):
        failures.append("headline R-hat is undefined or non-finite")
    finite_rhat = [v for v in rhat_vals if math.isfinite(v)]
    if finite_rhat and max(finite_rhat) > 1.01:
        failures.append(f"max_rhat={max(finite_rhat):.3f} exceeds 1.01")
    ess_floor = 100 * chain_count
    ess_values = ess_bulk_vals + ess_tail_vals
    if not ess_values or any(not math.isfinite(v) for v in ess_values):
        failures.append("headline ESS is undefined or non-finite")
    if any(math.isfinite(v) and v < ess_floor for v in ess_values):
        failures.append(f"minimum bulk or tail ESS is below {ess_floor}")
    if failures:
        warnings.warn(
            "MCMC diagnostics: " + ", ".join(failures),
            UserWarning,
            stacklevel=5 if engine == "numpyro" else 4,
        )

    dpop_flat = posterior_draws["dprime_pop"].ravel()
    mean_val = float(np.mean(dpop_flat))
    median_val = float(np.median(dpop_flat))
    sd_val = float(np.std(dpop_flat, ddof=1))
    hdi_95 = _hdi_from_samples(dpop_flat, prob=0.95)

    priors_meta: dict[str, Any] = {
        "mu_dprime": mu_prior.to_dict(),
        "sigma_dprime": sigma_prior.to_dict(),
    }
    if extra_effect_names:
        priors_meta["random_effects"] = re_prior.to_dict()

    return BayesDiscrimResult(
        protocol=protocol,
        dim=dim,
        engine=engine,
        sampler=sampler,
        mean=mean_val,
        median=median_val,
        sd=sd_val,
        hdi_95=hdi_95,
        data={
            "n_obs": int(len(k)),
            "n_panelists": int(len(panelist_labels)),
            "extra_effects": list(extra_effect_names),
            "total_trials": int(np.sum(n)),
            "total_correct": int(np.sum(k)),
        },
        priors=priors_meta,
        posterior_draws=posterior_draws,
        panelist_labels=list(panelist_labels),
        diagnostics=diagnostics,
        inference_data=idata,
        mu_prior_is_nonnegative=mu_prior.is_nonnegative,
    )


def build_ranking_result(
    idata: Any,
    data: _RankingData,
    engine: str,
    sampler: str,
    delta: float | None,
    prob: float,
    *,
    compile_sec: float | None = None,
    sample_sec: float | None = None,
) -> BayesRankingResult:
    """Summarize non-constant latent and reported ranking quantities."""
    post = idata["posterior"].to_dataset()
    latent = "z_pop" if data.hierarchical else "z"
    z = np.asarray(post[latent].values, dtype=np.float64)
    values = z @ data.q.T
    names = [latent]
    monitored = list(range(len(data.products)))
    reported = values
    if data.ref is not None:
        reported = values - values[..., [data.ref]]
        monitored.remove(data.ref)
    post = post.assign(
        mu=(("chain", "draw", "ranking_product"), reported[..., monitored])
    )
    names.append("mu")

    steps = None
    if data.dependency == "free":
        raw_steps = np.asarray(post["delta"].values, dtype=np.float64)
        steps = raw_steps.reshape(-1, raw_steps.shape[-1])
        names.append("delta")

    tau = None
    subject_values = None
    if data.hierarchical:
        tau_draw = np.asarray(post["tau_mu"].values, dtype=np.float64)
        offsets = np.asarray(post["z_subject"].values, dtype=np.float64)
        subject_values = values[..., None, :] + (
            tau_draw[..., None, None] / math.sqrt(2) * (offsets @ data.q.T)
        )
        subject_reported = subject_values
        if data.ref is not None:
            subject_reported = subject_values - subject_values[..., [data.ref]]
        post = post.assign(
            mu_subject=(
                ("chain", "draw", "ranking_subject", "ranking_product"),
                subject_reported[..., monitored],
            )
        )
        names += ["tau_mu", "z_subject", "mu_subject"]
        tau = tau_draw.ravel()
        subject_values = subject_values.reshape(
            -1, len(data.subjects), len(data.products)
        )

    # Only structurally fixed coordinates were excluded above. A stuck chain
    # remains in the diagnostic set and should report undefined diagnostics.
    diagnostics_post = post[names]
    chain_count, draws = z.shape[:2]
    rhat: dict[str, Any] = {}
    bulk: dict[str, Any] = {}
    tail: dict[str, Any] = {}
    mcse: dict[str, Any] = {}
    mcse_sd: dict[str, Any] = {}
    if draws >= 4:
        with np.errstate(divide="ignore", invalid="ignore"):
            if chain_count >= 2:
                rhat = _extract_stat_map(
                    az.rhat(diagnostics_post, var_names=names), names
                )
            bulk = _extract_stat_map(
                az.ess(diagnostics_post, var_names=names, method="bulk"), names
            )
            tail = _extract_stat_map(
                az.ess(diagnostics_post, var_names=names, method="tail"), names
            )
            mcse = _extract_stat_map(
                az.mcse(diagnostics_post, var_names=names, method="mean"), names
            )
            mcse_sd = _extract_stat_map(
                az.mcse(diagnostics_post, var_names=names, method="sd"), names
            )
    divergences = None
    if "sample_stats" in idata.children:
        stats = idata["sample_stats"].to_dataset()
        if "diverging" in stats:
            divergences = int(stats["diverging"].sum())
    rhat_values = _flatten_stat_values(rhat, names)
    bulk_values = _flatten_stat_values(bulk, names)
    tail_values = _flatten_stat_values(tail, names)
    max_rhat = _safe_max(rhat_values)
    diagnostics = {
        "n_chains": chain_count,
        "rhat": rhat,
        "max_rhat": max_rhat,
        "max_rhat_all": max_rhat,
        "ess_bulk": bulk,
        "min_ess_bulk": _safe_min(bulk_values),
        "ess_tail": tail,
        "min_ess_tail": _safe_min(tail_values),
        "mcse_mean": mcse,
        "mcse_sd": mcse_sd,
        "divergences": divergences,
    }
    if compile_sec is not None:
        diagnostics["compile_sec"] = compile_sec
        diagnostics["timing_includes_jit"] = engine == "pymc" and sampler == "numpyro"
    if sample_sec is not None:
        diagnostics["sample_sec"] = sample_sec
    failures = []
    if divergences:
        failures.append(f"{divergences} divergences")
    if not math.isfinite(max_rhat):
        failures.append("headline R-hat is undefined or non-finite")
    finite_rhat = [v for v in rhat_values if math.isfinite(v)]
    if finite_rhat and max(finite_rhat) > 1.01:
        failures.append(f"max_rhat={max(finite_rhat):.3f} exceeds 1.01")
    ess_values = bulk_values + tail_values
    if any(not math.isfinite(v) for v in ess_values):
        failures.append("headline ESS is undefined or non-finite")
    ess_floor = 100 * chain_count
    if any(math.isfinite(v) and v < ess_floor for v in ess_values):
        failures.append(f"minimum bulk or tail ESS is below {ess_floor}")
    if failures:
        warnings.warn(
            "MCMC diagnostics: " + ", ".join(failures), UserWarning, stacklevel=4
        )
    values = values.reshape(-1, len(data.products))
    weights = np.full(len(values), 1 / len(values))
    return _report(
        data,
        values,
        weights,
        np.argsort(-values, axis=1),
        delta,
        prob,
        engine=engine,
        sampler=sampler,
        diagnostics=diagnostics,
        steps=steps,
        tau=tau,
        subject_values=subject_values,
    )


def build_ratings_result(
    idata: Any,
    data: _RatingsData,
    engine: str,
    sampler: str,
    delta: float | None,
    prob: float,
    *,
    compile_sec: float | None = None,
    sample_sec: float | None = None,
) -> BayesRatingsResult:
    """Extract ArviZ diagnostics and construct BayesRatingsResult."""
    post = idata["posterior"].to_dataset()
    n_prod = len(data.products)
    names: list[str] = []

    if not data.is_relative:
        z = np.asarray(post["z"].values, dtype=np.float64)
        deltas = z @ data.q.T  # (chain, draw, P)
        boundaries = np.asarray(
            post["tau"].values, dtype=np.float64
        )  # (chain, draw, K-1)
        if boundaries.ndim == 2:
            boundaries = boundaries[..., None]
        names.extend(["z", "tau"])
        monitored = list(range(n_prod))
        rep_deltas = deltas
        if data.ref is not None:
            rep_deltas = deltas - deltas[..., [data.ref]]
            monitored.remove(data.ref)
        post = post.assign(
            delta_rep=(("chain", "draw", "rating_product"), rep_deltas[..., monitored])
        )
        names.append("delta_rep")
    else:
        deltas = np.asarray(post["delta"].values, dtype=np.float64)
        if deltas.ndim == 2:
            deltas = deltas[..., None]
        tau_pos = np.asarray(post["tau_pos"].values, dtype=np.float64)
        if tau_pos.ndim == 2:
            tau_pos = tau_pos[..., None]
        boundaries = np.concatenate((-tau_pos[..., ::-1], tau_pos), axis=-1)
        names.extend(["delta", "tau_pos"])

    tau_subject_flat: NDArray[np.float64] | None = None
    subject_shifts_flat: NDArray[np.float64] | None = None
    if data.hierarchical:
        tau_s = np.asarray(post["tau_subject"].values, dtype=np.float64)
        z_s = np.asarray(post["z_subject"].values, dtype=np.float64)
        u_s = tau_s[..., None] * z_s
        post = post.assign(u_subject=(("chain", "draw", "rating_subject"), u_s))
        names.extend(["tau_subject", "z_subject", "u_subject"])
        tau_subject_flat = tau_s.ravel()
        subject_shifts_flat = u_s.reshape(-1, len(data.subjects))

    diagnostics_post = post[names]
    chain_count, draws = deltas.shape[:2]
    rhat: dict[str, Any] = {}
    bulk: dict[str, Any] = {}
    tail: dict[str, Any] = {}
    mcse: dict[str, Any] = {}
    mcse_sd: dict[str, Any] = {}
    if draws >= 4:
        with np.errstate(divide="ignore", invalid="ignore"):
            if chain_count >= 2:
                rhat = _extract_stat_map(
                    az.rhat(diagnostics_post, var_names=names), names
                )
            bulk = _extract_stat_map(
                az.ess(diagnostics_post, var_names=names, method="bulk"), names
            )
            tail = _extract_stat_map(
                az.ess(diagnostics_post, var_names=names, method="tail"), names
            )
            mcse = _extract_stat_map(
                az.mcse(diagnostics_post, var_names=names, method="mean"), names
            )
            mcse_sd = _extract_stat_map(
                az.mcse(diagnostics_post, var_names=names, method="sd"), names
            )

    divergences: int | None = None
    if "sample_stats" in idata.children:
        ss = idata["sample_stats"].to_dataset()
        if "diverging" in ss:
            divergences = int(ss["diverging"].sum())

    rhat_values = _flatten_stat_values(rhat, names)
    bulk_values = _flatten_stat_values(bulk, names)
    tail_values = _flatten_stat_values(tail, names)
    max_rhat = _safe_max(rhat_values)
    diagnostics: dict[str, Any] = {
        "n_chains": chain_count,
        "rhat": rhat,
        "max_rhat": max_rhat,
        "max_rhat_all": max_rhat,
        "ess_bulk": bulk,
        "min_ess_bulk": _safe_min(bulk_values),
        "ess_tail": tail,
        "min_ess_tail": _safe_min(tail_values),
        "mcse_mean": mcse,
        "mcse_sd": mcse_sd,
        "divergences": divergences,
    }
    if compile_sec is not None:
        diagnostics["compile_sec"] = compile_sec
        diagnostics["timing_includes_jit"] = engine == "pymc" and sampler == "numpyro"
    if sample_sec is not None:
        diagnostics["sample_sec"] = sample_sec

    failures = []
    if divergences:
        failures.append(f"{divergences} divergences")
    if not math.isfinite(max_rhat):
        failures.append("headline R-hat is undefined or non-finite")
    finite_rhat = [v for v in rhat_values if math.isfinite(v)]
    if finite_rhat and max(finite_rhat) > 1.01:
        failures.append(f"max_rhat={max(finite_rhat):.3f} exceeds 1.01")
    ess_values = bulk_values + tail_values
    if any(not math.isfinite(v) for v in ess_values):
        failures.append("headline ESS is undefined or non-finite")
    ess_floor = 100 * chain_count
    if any(math.isfinite(v) and v < ess_floor for v in ess_values):
        failures.append(f"minimum bulk or tail ESS is below {ess_floor}")
    if failures:
        warnings.warn(
            "MCMC diagnostics: " + ", ".join(failures), UserWarning, stacklevel=4
        )

    deltas_flat = deltas.reshape(-1, n_prod)
    bounds_flat = boundaries.reshape(-1, len(data.categories) - 1)
    return _report_ratings_bayes(
        data,
        deltas_flat,
        bounds_flat,
        delta,
        prob,
        engine=engine,
        sampler=sampler,
        diagnostics=diagnostics,
        tau_subject=tau_subject_flat,
        subject_shifts=subject_shifts_flat,
    )
