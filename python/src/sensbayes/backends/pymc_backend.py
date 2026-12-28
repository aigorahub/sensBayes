"""PyMC 6 hierarchical backend with nutpie (Rust NUTS) and NumPyro (JAX) samplers."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from numpy.typing import NDArray
from scipy import special

from sensbayes.backends._diagnostics import (
    build_hierarchical_result,
    build_ranking_result,
    build_ratings_result,
)
from sensbayes.priors import Prior
from sensbayes.ranking import (
    _EPSILON_DELTA,
    BayesRankingResult,
    _layers,
    _RankingData,
    _Sampling,
)
from sensbayes.ratings import BayesRatingsResult, _RatingsData
from sensbayes.results import BayesDiscrimResult
from sensbayes.surrogates import CHEBYSHEV_PROTOCOLS, get_surrogate_spec, validate_dim

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT6 = 1.0 / math.sqrt(6.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _pt_ndtr(z: Any) -> Any:
    return 0.5 * pt.erfc(-z * _INV_SQRT2)


def _pt_log_ndtr(z: Any) -> Any:
    """Overflow/underflow-safe log(Phi(z)) using pure PyTensor ops."""
    z_exact = pt.maximum(z, -30.0)
    log_exact = pt.log(_pt_ndtr(z_exact))
    z_tail = pt.minimum(z, -30.0)
    t = 1.0 / (z_tail * z_tail)
    correction = t * (
        -1.0 + t * (3.0 + t * (-15.0 + t * (105.0 + t * (-945.0 + t * 10395.0))))
    )
    log_tail = (
        -0.5 * z_tail * z_tail - pt.log(-z_tail) - _LOG_SQRT_2PI + pt.log1p(correction)
    )
    return pt.where(z > -30.0, log_exact, log_tail)


def pt_psi_and_log1m_psi(d_prime: Any, protocol: str, dim: int = 1) -> tuple[Any, Any]:
    """Evaluate (Psi(d'), log(1 - Psi(d'))) in float64 PyTensor with C1 tail at d'=8.

    Both branches remain finite with well-defined autodiff gradients across all d' >= 0,
    preventing 0 * (-inf) = NaN in binomial log-likelihoods at large d'.
    """
    dim = validate_dim(dim, protocol)
    d_pos = pt.maximum(pt.as_tensor_variable(d_prime, dtype="float64"), 0.0)

    if protocol == "twoafc":
        z = d_pos * _INV_SQRT2
        p = pt.clip(_pt_ndtr(z), 0.5, 1.0)
        log1m = _pt_log_ndtr(-z)
        return p, log1m

    if protocol == "duotrio" and dim == 1:
        z2 = d_pos * _INV_SQRT2
        z6 = d_pos * _INV_SQRT6
        p2 = _pt_ndtr(z2)
        p6 = _pt_ndtr(z6)
        p = pt.clip(1.0 - p2 - p6 + 2.0 * p2 * p6, 0.5, 1.0)
        log_t1 = _pt_log_ndtr(z2) + _pt_log_ndtr(-z6)
        log_t2 = _pt_log_ndtr(-z2) + _pt_log_ndtr(z6)
        log1m = pt.logaddexp(log_t1, log_t2)
        return p, log1m

    if protocol not in CHEBYSHEV_PROTOCOLS and dim == 1:
        raise ValueError(f"Unsupported hierarchical protocol: {protocol!r}")

    spec = get_surrogate_spec(protocol, dim)
    dom_lo = float(spec.domain_low)
    dom_hi = float(spec.domain_high)
    p_guess = float(spec.p_guess)
    p_max = float(spec.p_max)
    tail_rate = float(spec.tail_rate)
    coeffs_rev = pt.as_tensor_variable(
        np.ascontiguousarray(spec.coeffs[:0:-1], dtype=np.float64),
        dtype="float64",
    )
    c0 = float(spec.coeffs[0])

    # Preserve exact left derivative at d' = dom_hi (avoid 0.5 subgradient of clip).
    d_clamped = pt.where(
        d_pos <= dom_hi,
        pt.where(d_pos >= dom_lo, d_pos, dom_lo),
        dom_hi,
    )
    t = (2.0 * d_clamped - (dom_lo + dom_hi)) / (dom_hi - dom_lo)
    two_t = 2.0 * t
    z0 = pt.zeros_like(t, dtype="float64")

    def _clenshaw_step(
        c_k: Any, b_next: Any, b_next2: Any, two_t_ns: Any
    ) -> tuple[Any, Any]:
        b_cur = c_k + two_t_ns * b_next - b_next2
        return b_cur, b_next

    b_hist = pytensor.scan(
        fn=_clenshaw_step,
        sequences=[coeffs_rev],
        outputs_info=[z0, z0],
        non_sequences=[two_t],
        strict=True,
        return_updates=False,
    )
    b1 = b_hist[0][-1]
    b2 = b_hist[1][-1]
    p_cheb = c0 + t * b1 - b2

    d_excess = pt.where(d_pos > dom_hi, d_pos - dom_hi, 0.0)
    if spec.log_q_max is not None:
        log_chance_failure = math.log1p(-p_guess)
        log1m = pt.where(
            d_pos <= dom_hi,
            pt.minimum(log_chance_failure, p_cheb),
            spec.log_q_max - tail_rate * d_excess,
        )
        log1m = pt.where(d_pos > 0.0, log1m, log_chance_failure)
        return -pt.expm1(log1m), log1m

    log1m_tail = math.log(1.0 - p_max) - tail_rate * d_excess
    p_tail = 1.0 - pt.exp(log1m_tail)

    in_dom = d_pos <= dom_hi
    p_raw = pt.where(in_dom, p_cheb, p_tail)
    p = pt.where(p_raw > 1.0, 1.0, pt.where(p_raw < p_guess, p_guess, p_raw))
    log1m_interior = pt.log(pt.maximum(1.0 - p_cheb, 1e-15))
    log1m = pt.where(in_dom, log1m_interior, log1m_tail)
    return p, log1m


def build_pymc_model(
    *,
    k: NDArray[np.int64],
    n: NDArray[np.int64],
    protocol: str,
    dim: int = 1,
    panelist_idx: NDArray[np.int64],
    panelist_labels: list[str],
    extra_effects: dict[str, tuple[NDArray[np.int64], list[str]]],
    mu_prior: Prior,
    sigma_prior: Prior,
    re_prior: Prior,
) -> pm.Model:
    """Build the PyMC 6 non-centered softplus hierarchical discrimination model."""
    coords: dict[str, Any] = {
        "panelist": panelist_labels,
        "obs_id": np.arange(len(k)),
    }
    for eff_name, (_, labels) in extra_effects.items():
        coords[eff_name] = labels

    k_f = k.astype(np.float64)
    nk_f = (n - k).astype(np.float64)
    lchoose_const = float(
        np.sum(
            special.gammaln(n + 1.0)
            - special.gammaln(k + 1.0)
            - special.gammaln(n - k + 1.0)
        )
    )
    has_k = k > 0
    has_nk = (n - k) > 0

    with pm.Model(coords=coords) as model:
        if mu_prior.family == "half_normal":
            mu_dprime = pm.HalfNormal("mu_dprime", sigma=float(mu_prior.scale))
        elif mu_prior.family == "normal":
            mu_dprime = pm.Normal(
                "mu_dprime",
                mu=float(mu_prior.loc),
                sigma=float(mu_prior.scale),
            )
        else:
            raise ValueError(f"Unsupported mu_prior family: {mu_prior.family!r}")

        sigma_dprime = pm.HalfNormal("sigma_dprime", sigma=float(sigma_prior.scale))
        z_panelist = pm.Normal("z_panelist", mu=0.0, sigma=1.0, dims="panelist")

        pm.Deterministic("dprime_pop", pt.softplus(mu_dprime))
        pm.Deterministic(
            "dprime_panelist",
            pt.softplus(mu_dprime + sigma_dprime * z_panelist),
            dims="panelist",
        )

        eta = mu_dprime + sigma_dprime * z_panelist[panelist_idx]
        for eff_name, (eff_idx, _) in extra_effects.items():
            sig_g = pm.HalfNormal(f"sigma_{eff_name}", sigma=float(re_prior.scale))
            z_g = pm.Normal(f"z_{eff_name}", mu=0.0, sigma=1.0, dims=eff_name)
            eta = eta + sig_g * z_g[eff_idx]

        d_obs = pt.softplus(eta)
        p_obs, log1m_obs = pt_psi_and_log1m_psi(d_obs, protocol, dim)
        log_p_obs = pt.log(pt.maximum(p_obs, 1e-300))

        ll_terms = pt.where(has_k, k_f * log_p_obs, 0.0) + pt.where(
            has_nk, nk_f * log1m_obs, 0.0
        )
        pm.Potential("obs_loglik", lchoose_const + pt.sum(ll_terms))

    return model


def fit_hierarchical(
    *,
    k: NDArray[np.int64],
    n: NDArray[np.int64],
    protocol: str,
    dim: int = 1,
    panelist_idx: NDArray[np.int64],
    panelist_labels: list[str],
    extra_effects: dict[str, tuple[NDArray[np.int64], list[str]]],
    mu_prior: Prior,
    sigma_prior: Prior,
    re_prior: Prior,
    sampler: str | None = "nutpie",
    chains: int = 4,
    tune: int = 1000,
    draws: int = 2000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    cores: int | None = None,
) -> BayesDiscrimResult:
    """Fit hierarchical model in PyMC 6 using ``nutpie`` (default) or ``numpyro``."""
    dim = validate_dim(dim, protocol)
    eff_sampler = "nutpie" if sampler is None else sampler.strip().lower()
    if eff_sampler not in ("nutpie", "numpyro"):
        raise ValueError(
            f"Unsupported PyMC sampler {sampler!r}; expected 'nutpie' or 'numpyro'"
        )
    eff_cores = int(chains) if cores is None else int(cores)
    seed = (
        int(np.random.default_rng().integers(0, 2**31 - 1))
        if random_seed is None
        else int(random_seed)
    )

    model = build_pymc_model(
        k=k,
        n=n,
        protocol=protocol,
        dim=dim,
        panelist_idx=panelist_idx,
        panelist_labels=panelist_labels,
        extra_effects=extra_effects,
        mu_prior=mu_prior,
        sigma_prior=sigma_prior,
        re_prior=re_prior,
    )

    timing_includes_jit = False
    if eff_sampler == "nutpie":
        import nutpie
        from pymc.sampling.mcmc import patch_nutpie_idata

        t0 = time.perf_counter()
        compiled = nutpie.compile_pymc_model(model)
        compile_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        idata = nutpie.sample(
            compiled,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=eff_cores,
            seed=seed,
            target_accept=target_accept,
            save_warmup=False,
            progress_bar=False,
        )
        sample_sec = time.perf_counter() - t1
        patch_nutpie_idata(idata, model, sampling_time=sample_sec)
    else:
        import jax

        from sensbayes.backends.numpyro_backend import (
            _jax_x64,
            configure_jax_host_devices,
        )

        n_devices = configure_jax_host_devices(eff_cores) if eff_cores > 1 else 1
        use_aot = chains > 1 and eff_cores > 1
        use_parallel = use_aot and eff_cores >= chains and n_devices >= chains
        xla_timings = {"t_sample_start": 0.0, "t_sample_end": 0.0}

        def _timed_chain_method(fn: Any) -> Any:
            def _runner(map_args: Any) -> Any:
                if use_parallel:
                    compiled = jax.pmap(fn).lower(map_args).compile()
                else:
                    compiled = jax.jit(jax.vmap(fn)).lower(map_args).compile()
                xla_timings["t_sample_start"] = time.perf_counter()
                out = compiled(map_args)
                jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
                xla_timings["t_sample_end"] = time.perf_counter()
                return out

            return _runner

        chain_method: Any = _timed_chain_method if use_aot else "sequential"

        # Use PyMC's public pm.sample(nuts_sampler="numpyro", ...) contract while
        # separating lowering + XLA AOT compile from synchronized post-compile
        # sampling (zero postprocessing included in compile_sec or sample_sec).
        t0 = time.perf_counter()
        with _jax_x64(), model:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=eff_cores,
                nuts_sampler="numpyro",
                nuts={
                    "target_accept": target_accept,
                    "chain_method": chain_method,
                },
                random_seed=seed,
                progressbar=False,
                quiet=True,
                compute_convergence_checks=False,
            )
        total_sec = time.perf_counter() - t0

        if use_aot and xla_timings["t_sample_end"] > 0.0:
            compile_sec = max(0.0, xla_timings["t_sample_start"] - t0)
            sample_sec = max(
                0.0, xla_timings["t_sample_end"] - xla_timings["t_sample_start"]
            )
            timing_includes_jit = False
        else:
            post_attrs = getattr(idata["posterior"], "attrs", {})
            sample_sec = float(post_attrs.get("sampling_time", total_sec))
            compile_sec = 0.0
            timing_includes_jit = True

    return build_hierarchical_result(
        dim=dim,
        idata=idata,
        protocol=protocol,
        engine="pymc",
        sampler=eff_sampler,
        k=k,
        n=n,
        panelist_labels=panelist_labels,
        extra_effect_names=list(extra_effects.keys()),
        mu_prior=mu_prior,
        sigma_prior=sigma_prior,
        re_prior=re_prior,
        compile_sec=compile_sec,
        sample_sec=sample_sec,
        timing_includes_jit=timing_includes_jit,
    )


def pt_ranking_log_likelihood(mu: Any, increment: Any, data: _RankingData) -> Any:
    """Build the batched Held–Karp recurrence in the PyTensor graph."""
    total = pt.constant(0.0, dtype="float64")
    for group in data.groups:
        g, t = group.items.shape
        local = (
            mu[group.subjects[:, None], group.items]
            if data.hierarchical
            else mu[group.items]
        )
        delta = pt.full((t - 1,), 1.0 / (t - 1)) if increment is None else increment
        difference = local[:, None, :] - local[:, :, None]
        edge = _pt_log_ndtr(
            difference[:, None, :, :]
            / pt.sqrt(2.0 * delta[None, :, None, None] + _EPSILON_DELTA)
        )
        state = pt.zeros((g, t), dtype="float64")
        for step, layer in enumerate(_layers(t)):
            state = pt.logsumexp(
                state[:, layer.previous] + edge[:, step, layer.source, layer.target],
                axis=-1,
            )
        z = pt.logsumexp(state, axis=-1)
        seen = edge[
            group.observed_block,
            group.observed_step,
            group.observed_source,
            group.observed_target,
        ]
        total += pt.dot(seen, group.observed_mass) - pt.dot(z, group.weight)
    return total


def fit_ranking(
    *,
    data: _RankingData,
    scale: float,
    sigma_scale: float,
    concentration: float,
    delta: float | None,
    prob: float,
    sampler: str | None,
    sampling: _Sampling,
) -> BayesRankingResult:
    """Sample an aggregate or hierarchical ranking model in PyMC."""
    sampler = "nutpie" if sampler is None else sampler.strip().lower()
    if sampler not in ("nutpie", "numpyro"):
        raise ValueError("PyMC ranking expects sampler='nutpie' or 'numpyro'")
    with pm.Model() as model:
        p = data.q.shape[1]
        z = pm.Normal(
            "z_pop" if data.hierarchical else "z", 0.0, scale / math.sqrt(2), shape=p
        )
        mu = pt.dot(data.q, z)
        if data.hierarchical:
            tau = pm.HalfNormal("tau_mu", sigma_scale)
            offsets = pm.Normal("z_subject", 0.0, 1.0, shape=(len(data.subjects), p))
            mu = mu[None, :] + tau / math.sqrt(2) * pt.dot(offsets, data.q.T)
        steps = None
        if data.dependency == "free":
            steps = pm.Dirichlet(
                "delta", np.full(data.groups[0].items.shape[1] - 1, concentration)
            )
        pm.Potential("ranking_likelihood", pt_ranking_log_likelihood(mu, steps, data))

    cores = sampling.chains if sampling.cores is None else sampling.cores
    seed = sampling.random_seed
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))
    if sampler == "nutpie":
        import nutpie
        from pymc.sampling.mcmc import patch_nutpie_idata

        started = time.perf_counter()
        compiled = nutpie.compile_pymc_model(model)
        compile_sec = time.perf_counter() - started
        started = time.perf_counter()
        idata = nutpie.sample(
            compiled,
            chains=sampling.chains,
            tune=sampling.tune,
            draws=sampling.draws,
            cores=cores,
            seed=seed,
            target_accept=sampling.target_accept,
            save_warmup=False,
            progress_bar=False,
        )
        sample_sec = time.perf_counter() - started
        patch_nutpie_idata(idata, model, sampling_time=sample_sec)
    else:
        from sensbayes.backends.numpyro_backend import _jax_x64

        compile_sec = 0.0
        started = time.perf_counter()

        with _jax_x64(), model:
            idata = pm.sample(
                chains=sampling.chains,
                tune=sampling.tune,
                draws=sampling.draws,
                cores=cores,
                nuts_sampler="numpyro",
                nuts={
                    "target_accept": sampling.target_accept,
                    "chain_method": "sequential",
                },
                random_seed=seed,
                progressbar=False,
                quiet=True,
                compute_convergence_checks=False,
            )
        sample_sec = time.perf_counter() - started
    return build_ranking_result(
        idata,
        data,
        "pymc",
        sampler,
        delta,
        prob,
        compile_sec=compile_sec,
        sample_sec=sample_sec,
    )


fit_hierarchical_ranking = fit_ranking


_LOG_2 = math.log(2.0)


def _pt_log1mexp(x: Any) -> Any:
    x_small = pt.where(x <= _LOG_2, x, _LOG_2)
    x_large = pt.where(x > _LOG_2, x, _LOG_2)
    return pt.where(
        x <= _LOG_2, pt.log(-pt.expm1(-x_small)), pt.log1p(-pt.exp(-x_large))
    )


def _pt_log_phi_diff(lo: Any, hi: Any) -> Any:
    """Overflow/underflow-safe log(Phi(hi) - Phi(lo)) for lo < hi in PyTensor."""
    # Right tail: lo >= 0 -> flip to (-hi, -lo) <= 0
    lp_b_pos = _pt_log_ndtr(-lo)
    lp_a_pos = _pt_log_ndtr(-hi)
    diff_pos = pt.where(lo >= 0.0, pt.maximum(lp_b_pos - lp_a_pos, 1e-300), 1.0)
    res_pos = lp_b_pos + _pt_log1mexp(diff_pos)

    # Left tail: hi <= 0
    lp_b_neg = _pt_log_ndtr(hi)
    lp_a_neg = _pt_log_ndtr(lo)
    diff_neg = pt.where(hi <= 0.0, pt.maximum(lp_b_neg - lp_a_neg, 1e-300), 1.0)
    res_neg = lp_b_neg + _pt_log1mexp(diff_neg)

    # Straddling zero: lo < 0 < hi
    straddle = (lo < 0.0) & (hi > 0.0)
    tail_sum = _pt_ndtr(-hi) + _pt_ndtr(lo)
    small_tail = straddle & (tail_sum < 0.5)
    safe_tail = pt.where(small_tail, tail_sum, 0.25)
    res_wide = pt.log1p(-safe_tail)

    erf_sum = 0.5 * (pt.erf(hi * _INV_SQRT2) + pt.erf(-lo * _INV_SQRT2))
    safe_erf = pt.where(straddle & ~small_tail, pt.maximum(erf_sum, 1e-300), 0.5)
    res_narrow = pt.log(safe_erf)
    res_straddle = pt.where(small_tail, res_wide, res_narrow)

    return pt.where(lo >= 0.0, res_pos, pt.where(hi <= 0.0, res_neg, res_straddle))


def pt_ordered_probit_log_likelihood(
    eta: Any,
    boundaries: Any,
    sigma: float,
    nz_row: NDArray[np.int64],
    nz_cat: NDArray[np.int64],
    nz_mass: NDArray[np.float64],
    n_cat: int,
) -> Any:
    """Evaluate weighted ordered-probit log-likelihood in PyTensor."""
    scaled = (boundaries[None, :] - eta[:, None]) / sigma
    parts = [_pt_log_ndtr(scaled[:, 0:1])]
    if n_cat > 2:
        parts.append(_pt_log_phi_diff(scaled[:, :-1], scaled[:, 1:]))
    parts.append(_pt_log_ndtr(-scaled[:, -1:]))
    log_probs = pt.concatenate(parts, axis=1)
    return pt.dot(log_probs[nz_row, nz_cat], nz_mass)


def fit_ratings(
    *,
    data: _RatingsData,
    dprime_scale: float,
    tau_scale: float,
    sigma_scale: float,
    delta: float | None,
    prob: float,
    sampler: str | None,
    sampling: _Sampling,
) -> BayesRatingsResult:
    """Sample an aggregate or hierarchical Thurstonian ratings model in PyMC."""
    eff_sampler = "nutpie" if sampler is None else sampler.strip().lower()
    if eff_sampler not in ("nutpie", "numpyro"):
        raise ValueError("PyMC ratings expects sampler='nutpie' or 'numpyro'")

    n_prod = len(data.products)
    n_cat = len(data.categories)
    mass_table = data.hier_mass if data.hierarchical else data.cell_mass
    nz_row, nz_cat = np.nonzero(mass_table > 0.0)
    nz_row_i = nz_row.astype(np.int64)
    nz_cat_i = nz_cat.astype(np.int64)
    nz_mass = mass_table[nz_row_i, nz_cat_i].astype(np.float64)

    with pm.Model() as model:
        if not data.is_relative:
            z = pm.Normal(
                "z",
                mu=0.0,
                sigma=dprime_scale / math.sqrt(2.0),
                shape=n_prod - 1,
            )
            deltas = pt.dot(data.q, z)
            if n_cat == 2:
                boundaries = pm.Normal(
                    "tau",
                    mu=0.0,
                    sigma=tau_scale,
                    shape=1,
                    initval=np.array([0.0]),
                )
            else:
                boundaries = pm.Normal(
                    "tau",
                    mu=0.0,
                    sigma=tau_scale,
                    shape=n_cat - 1,
                    transform=pm.distributions.transforms.ordered,
                    initval=np.linspace(-1.0, 1.0, n_cat - 1),
                )
        else:
            m = (n_cat - 1) // 2
            deltas = pm.Normal("delta", mu=0.0, sigma=dprime_scale, shape=n_prod)
            if m == 1:
                tau_pos = pm.HalfNormal(
                    "tau_pos", sigma=tau_scale, shape=1, initval=np.array([0.7])
                )
            else:
                # Exact positive_ordered transform matching Stan's positive_ordered[m]
                # with HalfNormal(tau_scale) density on 0 < tau_1 < ... < tau_m.
                tau_pos_raw = pm.Normal(
                    "tau_pos_raw",
                    mu=0.0,
                    sigma=1.0,
                    shape=m,
                    initval=np.full(m, math.log(0.7)),
                )
                tau_pos = pm.Deterministic("tau_pos", pt.cumsum(pt.exp(tau_pos_raw)))
                pm.Potential(
                    "tau_pos_prior",
                    pt.sum(
                        -0.5 * (tau_pos / tau_scale) ** 2
                        + tau_pos_raw
                        + 0.5 * tau_pos_raw**2
                    ),
                )
            boundaries = pt.concatenate([-tau_pos[::-1], tau_pos])

        if data.hierarchical:
            tau_subject = pm.HalfNormal("tau_subject", sigma=sigma_scale)
            z_subject = pm.Normal(
                "z_subject", mu=0.0, sigma=1.0, shape=len(data.subjects)
            )
            u_subject = tau_subject * z_subject
            eta = deltas[data.hier_product] + u_subject[data.hier_subject]
        else:
            eta = deltas

        pm.Potential(
            "ratings_likelihood",
            pt_ordered_probit_log_likelihood(
                eta,
                boundaries,
                data.sigma,
                nz_row_i,
                nz_cat_i,
                nz_mass,
                n_cat,
            ),
        )

    cores = sampling.chains if sampling.cores is None else sampling.cores
    seed = sampling.random_seed
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))

    if eff_sampler == "nutpie":
        import nutpie
        from pymc.sampling.mcmc import patch_nutpie_idata

        started = time.perf_counter()
        compiled = nutpie.compile_pymc_model(model)
        compile_sec = time.perf_counter() - started
        started = time.perf_counter()
        idata = nutpie.sample(
            compiled,
            chains=sampling.chains,
            tune=sampling.tune,
            draws=sampling.draws,
            cores=cores,
            seed=seed,
            target_accept=sampling.target_accept,
            save_warmup=False,
            progress_bar=False,
        )
        sample_sec = time.perf_counter() - started
        patch_nutpie_idata(idata, model, sampling_time=sample_sec)
    else:
        from sensbayes.backends.numpyro_backend import _jax_x64

        compile_sec = 0.0
        started = time.perf_counter()
        with _jax_x64(), model:
            idata = pm.sample(
                chains=sampling.chains,
                tune=sampling.tune,
                draws=sampling.draws,
                cores=cores,
                nuts_sampler="numpyro",
                nuts={
                    "target_accept": sampling.target_accept,
                    "chain_method": "sequential",
                },
                random_seed=seed,
                progressbar=False,
                quiet=True,
                compute_convergence_checks=False,
            )
        sample_sec = time.perf_counter() - started

    return build_ratings_result(
        idata,
        data,
        "pymc",
        eff_sampler,
        delta,
        prob,
        compile_sec=compile_sec,
        sample_sec=sample_sec,
    )


fit_hierarchical_ratings = fit_ratings
