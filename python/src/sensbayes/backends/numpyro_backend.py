"""Native NumPyro (JAX float64) hierarchical backend."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import log_ndtr as jax_log_ndtr
from jax.scipy.special import ndtr as jax_ndtr
from numpy.typing import NDArray
from numpyro.infer import MCMC, NUTS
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
_JAX_HOST_DEVICES_SET = False


@contextmanager
def _jax_x64() -> Iterator[None]:
    """Enable JAX float64 only while tracing and running a Bayesian fit.

    Inside a caller's outer x64 override, JAX reports the effective precision
    of that context. Initialize optional dispatch modules before entering
    such an override if the process default must also be preserved.
    """
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = getattr(jax.experimental, "enable_x64")
    initial = jax.config.jax_enable_x64
    try:
        with enable():
            yield
    finally:
        # JAX dispatch imports can update the global flag during tracing.
        if jax.config.jax_enable_x64 != initial:
            jax.config.update("jax_enable_x64", initial)


def configure_jax_host_devices(n_devices: int = 4) -> int:
    """Configure virtual CPU devices for parallel NumPyro chains before JAX init."""
    global _JAX_HOST_DEVICES_SET
    if n_devices > 1 and not _JAX_HOST_DEVICES_SET:
        numpyro.set_host_device_count(int(n_devices))
        _JAX_HOST_DEVICES_SET = True
    return int(jax.local_device_count())


def jax_psi_and_log1m_psi(d_prime: Any, protocol: str, dim: int = 1) -> tuple[Any, Any]:
    """Evaluate (Psi(d'), log(1 - Psi(d'))) in JAX float64 with C1 tail at d'=8."""
    dim = validate_dim(dim, protocol)
    d_pos = jnp.maximum(jnp.asarray(d_prime, dtype=jnp.float64), 0.0)

    if protocol == "twoafc":
        z = d_pos * _INV_SQRT2
        p = jnp.clip(jax_ndtr(z), 0.5, 1.0)
        log1m = jax_log_ndtr(-z)
        return p, log1m

    if protocol == "duotrio" and dim == 1:
        z2 = d_pos * _INV_SQRT2
        z6 = d_pos * _INV_SQRT6
        p2 = jax_ndtr(z2)
        p6 = jax_ndtr(z6)
        p = jnp.clip(1.0 - p2 - p6 + 2.0 * p2 * p6, 0.5, 1.0)
        log_t1 = jax_log_ndtr(z2) + jax_log_ndtr(-z6)
        log_t2 = jax_log_ndtr(-z2) + jax_log_ndtr(z6)
        log1m = jnp.logaddexp(log_t1, log_t2)
        return p, log1m

    if protocol not in CHEBYSHEV_PROTOCOLS and dim == 1:
        raise ValueError(f"Unsupported hierarchical protocol: {protocol!r}")

    spec = get_surrogate_spec(protocol, dim)
    dom_lo = float(spec.domain_low)
    dom_hi = float(spec.domain_high)
    p_guess = float(spec.p_guess)
    p_max = float(spec.p_max)
    tail_rate = float(spec.tail_rate)
    coeffs = [float(c) for c in spec.coeffs]

    # Preserve exact left derivative at d' = dom_hi (avoid 0.5 subgradient of jnp.clip).
    d_clamped = jnp.where(
        d_pos <= dom_hi,
        jnp.where(d_pos >= dom_lo, d_pos, dom_lo),
        dom_hi,
    )
    t = (2.0 * d_clamped - (dom_lo + dom_hi)) / (dom_hi - dom_lo)
    b_next = jnp.zeros_like(t, dtype=jnp.float64)
    b_next2 = jnp.zeros_like(t, dtype=jnp.float64)
    for idx in range(len(coeffs) - 1, 0, -1):
        b_cur = coeffs[idx] + 2.0 * t * b_next - b_next2
        b_next2 = b_next
        b_next = b_cur
    p_cheb = coeffs[0] + t * b_next - b_next2

    d_excess = jnp.where(d_pos > dom_hi, d_pos - dom_hi, 0.0)
    if spec.log_q_max is not None:
        log_chance_failure = math.log1p(-p_guess)
        log1m = jnp.where(
            d_pos <= dom_hi,
            jnp.minimum(log_chance_failure, p_cheb),
            spec.log_q_max - tail_rate * d_excess,
        )
        log1m = jnp.where(d_pos > 0.0, log1m, log_chance_failure)
        return -jnp.expm1(log1m), log1m

    log1m_tail = math.log(1.0 - p_max) - tail_rate * d_excess
    p_tail = 1.0 - jnp.exp(log1m_tail)

    in_dom = d_pos <= dom_hi
    p_raw = jnp.where(in_dom, p_cheb, p_tail)
    p = jnp.where(p_raw > 1.0, 1.0, jnp.where(p_raw < p_guess, p_guess, p_raw))
    log1m_interior = jnp.log(jnp.maximum(1.0 - p_cheb, 1e-15))
    log1m = jnp.where(in_dom, log1m_interior, log1m_tail)
    return p, log1m


def _make_numpyro_model(
    *,
    k_jnp: Any,
    nk_jnp: Any,
    has_k: Any,
    has_nk: Any,
    lchoose_const: float,
    protocol: str,
    dim: int = 1,
    n_panelists: int,
    panelist_idx_jnp: Any,
    extra_idx_map: dict[str, tuple[Any, int]],
    mu_prior: Prior,
    sigma_prior: Prior,
    re_prior: Prior,
) -> Any:
    """Construct the native NumPyro non-centered softplus hierarchical model."""

    def model() -> None:
        if mu_prior.family == "half_normal":
            mu_dprime = numpyro.sample(
                "mu_dprime", dist.HalfNormal(float(mu_prior.scale))
            )
        elif mu_prior.family == "normal":
            mu_dprime = numpyro.sample(
                "mu_dprime",
                dist.Normal(float(mu_prior.loc), float(mu_prior.scale)),
            )
        else:
            raise ValueError(f"Unsupported mu_prior family: {mu_prior.family!r}")

        sigma_dprime = numpyro.sample(
            "sigma_dprime", dist.HalfNormal(float(sigma_prior.scale))
        )
        with numpyro.plate("panelist", n_panelists):
            z_panelist = numpyro.sample("z_panelist", dist.Normal(0.0, 1.0))

        numpyro.deterministic("dprime_pop", jax.nn.softplus(mu_dprime))
        numpyro.deterministic(
            "dprime_panelist",
            jax.nn.softplus(mu_dprime + sigma_dprime * z_panelist),
        )

        eta = mu_dprime + sigma_dprime * z_panelist[panelist_idx_jnp]
        for eff_name, (eff_idx_jnp, n_levels) in extra_idx_map.items():
            sig_g = numpyro.sample(
                f"sigma_{eff_name}", dist.HalfNormal(float(re_prior.scale))
            )
            with numpyro.plate(eff_name, n_levels):
                z_g = numpyro.sample(f"z_{eff_name}", dist.Normal(0.0, 1.0))
            eta = eta + sig_g * z_g[eff_idx_jnp]

        d_obs = jax.nn.softplus(eta)
        p_obs, log1m_obs = jax_psi_and_log1m_psi(d_obs, protocol, dim)
        log_p_obs = jnp.log(jnp.maximum(p_obs, 1e-300))

        ll_terms = jnp.where(has_k, k_jnp * log_p_obs, 0.0) + jnp.where(
            has_nk, nk_jnp * log1m_obs, 0.0
        )
        numpyro.factor("obs_loglik", lchoose_const + jnp.sum(ll_terms))

    return model


@_jax_x64()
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
    sampler: str | None = "nuts",
    chains: int = 4,
    tune: int = 1000,
    draws: int = 2000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    cores: int | None = None,
) -> BayesDiscrimResult:
    """Fit hierarchical model natively in NumPyro (JAX float64)."""
    dim = validate_dim(dim, protocol)
    import arviz as az

    eff_sampler = "nuts" if sampler is None else sampler.strip().lower()
    if eff_sampler != "nuts":
        raise ValueError(f"Unsupported NumPyro sampler {sampler!r}; expected 'nuts'")
    eff_cores = int(chains) if cores is None else int(cores)
    n_devices = configure_jax_host_devices(eff_cores) if eff_cores > 1 else 1
    use_aot = chains > 1 and eff_cores > 1
    use_parallel = use_aot and eff_cores >= chains and n_devices >= chains
    xla_timings = {"compile_sec": 0.0, "sample_sec": 0.0}

    def _timed_chain_method(fn: Any) -> Any:
        def _runner(map_args: Any) -> Any:
            tc0 = time.perf_counter()
            if use_parallel:
                compiled = jax.pmap(fn).lower(map_args).compile()
            else:
                # Vectorize cleanly over arbitrary chain counts when chains > devices.
                compiled = jax.jit(jax.vmap(fn)).lower(map_args).compile()
            xla_timings["compile_sec"] = time.perf_counter() - tc0
            ts0 = time.perf_counter()
            out = compiled(map_args)
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
            xla_timings["sample_sec"] = time.perf_counter() - ts0
            return out

        return _runner

    chain_method: Any = _timed_chain_method if use_aot else "sequential"
    seed = (
        int(np.random.default_rng().integers(0, 2**31 - 1))
        if random_seed is None
        else int(random_seed)
    )

    k_jnp = jnp.asarray(k, dtype=jnp.float64)
    nk_jnp = jnp.asarray(n - k, dtype=jnp.float64)
    has_k = jnp.asarray(k > 0)
    has_nk = jnp.asarray((n - k) > 0)
    lchoose_const = float(
        np.sum(
            special.gammaln(n + 1.0)
            - special.gammaln(k + 1.0)
            - special.gammaln(n - k + 1.0)
        )
    )
    pan_idx_jnp = jnp.asarray(panelist_idx, dtype=jnp.int32)
    extra_idx_map = {
        eff_name: (jnp.asarray(eff_idx, dtype=jnp.int32), len(labels))
        for eff_name, (eff_idx, labels) in extra_effects.items()
    }

    model_fn = _make_numpyro_model(
        k_jnp=k_jnp,
        nk_jnp=nk_jnp,
        has_k=has_k,
        has_nk=has_nk,
        lchoose_const=lchoose_const,
        protocol=protocol,
        dim=dim,
        n_panelists=len(panelist_labels),
        panelist_idx_jnp=pan_idx_jnp,
        extra_idx_map=extra_idx_map,
        mu_prior=mu_prior,
        sigma_prior=sigma_prior,
        re_prior=re_prior,
    )

    kernel = NUTS(model_fn, target_accept_prob=float(target_accept))
    mcmc = MCMC(
        kernel,
        num_warmup=int(tune),
        num_samples=int(draws),
        num_chains=int(chains),
        chain_method=chain_method,
        progress_bar=False,
    )

    # AOT XLA lower+compile + synchronized NUTS execution (exact compile/sample split).
    rng_key = jax.random.PRNGKey(seed)
    t_run0 = time.perf_counter()
    mcmc.run(rng_key)
    jax.tree_util.tree_map(lambda x: x.block_until_ready(), mcmc.get_samples())
    t_run = time.perf_counter() - t_run0

    if use_aot:
        compile_sec = xla_timings["compile_sec"]
        sample_sec = xla_timings["sample_sec"]
        timing_includes_jit = False
    else:
        compile_sec = 0.0
        sample_sec = t_run
        timing_includes_jit = True

    coords: dict[str, Any] = {"panelist": panelist_labels}
    dims: dict[str, list[str]] = {
        "z_panelist": ["panelist"],
        "dprime_panelist": ["panelist"],
    }
    for eff_name, (_, labels) in extra_effects.items():
        coords[eff_name] = labels
        dims[f"z_{eff_name}"] = [eff_name]

    idata = az.from_numpyro(mcmc, coords=coords, dims=dims)

    return build_hierarchical_result(
        dim=dim,
        idata=idata,
        protocol=protocol,
        engine="numpyro",
        sampler="nuts",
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


def jax_ranking_log_likelihood(mu: Any, increment: Any, data: _RankingData) -> Any:
    """Evaluate the batched Held–Karp recurrence in a traced JAX model."""
    from jax.scipy.special import logsumexp

    total = jnp.asarray(0.0, dtype=jnp.float64)
    for group in data.groups:
        g, t = group.items.shape
        local = (
            mu[group.subjects[:, None], group.items]
            if data.hierarchical
            else mu[group.items]
        )
        delta = jnp.full((t - 1,), 1.0 / (t - 1)) if increment is None else increment
        difference = local[:, None, :] - local[:, :, None]
        edge = jax_log_ndtr(
            difference[:, None, :, :]
            / jnp.sqrt(2.0 * delta[None, :, None, None] + _EPSILON_DELTA)
        )
        state = jnp.zeros((g, t))
        for step, layer in enumerate(_layers(t)):
            state = logsumexp(
                state[:, layer.previous] + edge[:, step, layer.source, layer.target],
                axis=-1,
            )
        z = logsumexp(state, axis=-1)
        seen = edge[
            group.observed_block,
            group.observed_step,
            group.observed_source,
            group.observed_target,
        ]
        total += seen @ group.observed_mass - z @ group.weight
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
    """Sample a ranking model. ``sample_sec`` includes JAX JIT compilation."""
    import arviz as az

    if sampler is not None and sampler.strip().lower() != "nuts":
        raise ValueError("NumPyro ranking expects sampler='nuts'")
    cores = sampling.chains if sampling.cores is None else sampling.cores
    devices = configure_jax_host_devices(cores) if cores > 1 else 1
    chains = sampling.chains
    chain_method = (
        "parallel"
        if devices >= chains
        else ("vectorized" if cores > 1 else "sequential")
    )
    seed = sampling.random_seed
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))

    def model() -> None:
        p = data.q.shape[1]
        z = numpyro.sample(
            "z_pop" if data.hierarchical else "z",
            dist.Normal(0.0, scale / math.sqrt(2)).expand((p,)).to_event(1),
        )
        mu = data.q @ z
        if data.hierarchical:
            tau = numpyro.sample("tau_mu", dist.HalfNormal(sigma_scale))
            offsets = numpyro.sample(
                "z_subject",
                dist.Normal(0.0, 1.0).expand((len(data.subjects), p)).to_event(2),
            )
            mu = mu[None, :] + tau / math.sqrt(2) * (offsets @ data.q.T)
        steps = None
        if data.dependency == "free":
            steps = numpyro.sample(
                "delta",
                dist.Dirichlet(
                    jnp.full(data.groups[0].items.shape[1] - 1, concentration)
                ),
            )
        numpyro.factor(
            "ranking_likelihood", jax_ranking_log_likelihood(mu, steps, data)
        )

    with _jax_x64():
        mcmc = MCMC(
            NUTS(model, target_accept_prob=sampling.target_accept),
            num_warmup=sampling.tune,
            num_samples=sampling.draws,
            num_chains=chains,
            chain_method=chain_method,
            progress_bar=False,
        )
        start = time.perf_counter()
        mcmc.run(jax.random.PRNGKey(seed))
        sample_sec = time.perf_counter() - start
        idata = az.from_numpyro(mcmc)
    return build_ranking_result(
        idata, data, "numpyro", "nuts", delta, prob, sample_sec=sample_sec
    )


fit_hierarchical_ranking = fit_ranking


_LOG_2 = math.log(2.0)


def _jax_log1mexp(x: Any) -> Any:
    x_small = jnp.where(x <= _LOG_2, x, _LOG_2)
    x_large = jnp.where(x > _LOG_2, x, _LOG_2)
    return jnp.where(
        x <= _LOG_2, jnp.log(-jnp.expm1(-x_small)), jnp.log1p(-jnp.exp(-x_large))
    )


def _jax_log_phi_diff(lo: Any, hi: Any) -> Any:
    """Overflow/underflow-safe log(Phi(hi) - Phi(lo)) for lo < hi in JAX float64."""
    lp_b_pos = jax_log_ndtr(-lo)
    lp_a_pos = jax_log_ndtr(-hi)
    diff_pos = jnp.where(lo >= 0.0, jnp.maximum(lp_b_pos - lp_a_pos, 1e-300), 1.0)
    res_pos = lp_b_pos + _jax_log1mexp(diff_pos)

    lp_b_neg = jax_log_ndtr(hi)
    lp_a_neg = jax_log_ndtr(lo)
    diff_neg = jnp.where(hi <= 0.0, jnp.maximum(lp_b_neg - lp_a_neg, 1e-300), 1.0)
    res_neg = lp_b_neg + _jax_log1mexp(diff_neg)

    straddle = (lo < 0.0) & (hi > 0.0)
    tail_sum = jax_ndtr(-hi) + jax_ndtr(lo)
    small_tail = straddle & (tail_sum < 0.5)
    safe_tail = jnp.where(small_tail, tail_sum, 0.25)
    res_wide = jnp.log1p(-safe_tail)

    erf_sum = 0.5 * (
        jax.scipy.special.erf(hi * _INV_SQRT2) + jax.scipy.special.erf(-lo * _INV_SQRT2)
    )
    safe_erf = jnp.where(straddle & ~small_tail, jnp.maximum(erf_sum, 1e-300), 0.5)
    res_narrow = jnp.log(safe_erf)
    res_straddle = jnp.where(small_tail, res_wide, res_narrow)

    return jnp.where(lo >= 0.0, res_pos, jnp.where(hi <= 0.0, res_neg, res_straddle))


def jax_ordered_probit_log_likelihood(
    eta: Any,
    boundaries: Any,
    sigma: float,
    nz_row: Any,
    nz_cat: Any,
    nz_mass: Any,
    n_cat: int,
) -> Any:
    """Evaluate weighted ordered-probit log-likelihood in traced JAX float64."""
    scaled = (boundaries[None, :] - eta[:, None]) / sigma
    parts = [jax_log_ndtr(scaled[:, 0:1])]
    if n_cat > 2:
        parts.append(_jax_log_phi_diff(scaled[:, :-1], scaled[:, 1:]))
    parts.append(jax_log_ndtr(-scaled[:, -1:]))
    log_probs = jnp.concatenate(parts, axis=1)
    return log_probs[nz_row, nz_cat] @ nz_mass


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
    """Sample an aggregate or hierarchical Thurstonian ratings model in NumPyro."""
    import arviz as az
    from numpyro.distributions import constraints

    if sampler is not None and sampler.strip().lower() != "nuts":
        raise ValueError("NumPyro ratings expects sampler='nuts'")

    cores = sampling.chains if sampling.cores is None else sampling.cores
    devices = configure_jax_host_devices(cores) if cores > 1 else 1
    chains = sampling.chains
    chain_method = (
        "parallel"
        if devices >= chains
        else ("vectorized" if cores > 1 else "sequential")
    )
    seed = sampling.random_seed
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))

    n_prod = len(data.products)
    n_cat = len(data.categories)
    mass_table = data.hier_mass if data.hierarchical else data.cell_mass
    nz_row, nz_cat = np.nonzero(mass_table > 0.0)
    nz_mass_np = mass_table[nz_row, nz_cat].astype(np.float64)

    with _jax_x64():
        nz_row_j = jnp.asarray(nz_row, dtype=jnp.int32)
        nz_cat_j = jnp.asarray(nz_cat, dtype=jnp.int32)
        nz_mass_j = jnp.asarray(nz_mass_np, dtype=jnp.float64)
        q_j = jnp.asarray(data.q, dtype=jnp.float64)
        hier_prod_j = jnp.asarray(data.hier_product, dtype=jnp.int32)
        hier_subj_j = jnp.asarray(data.hier_subject, dtype=jnp.int32)

        def model() -> None:
            if not data.is_relative:
                z = numpyro.sample(
                    "z",
                    dist.Normal(0.0, dprime_scale / math.sqrt(2.0))
                    .expand((n_prod - 1,))
                    .to_event(1),
                )
                deltas = q_j @ z
                if n_cat == 2:
                    boundaries = numpyro.sample(
                        "tau",
                        dist.Normal(0.0, tau_scale).expand((1,)).to_event(1),
                    )
                else:
                    boundaries = numpyro.sample(
                        "tau",
                        dist.ImproperUniform(
                            constraints.ordered_vector, (), event_shape=(n_cat - 1,)
                        ),
                    )
                    numpyro.factor(
                        "tau_prior",
                        dist.Normal(0.0, tau_scale).log_prob(boundaries).sum(),
                    )
            else:
                m = (n_cat - 1) // 2
                deltas = numpyro.sample(
                    "delta",
                    dist.Normal(0.0, dprime_scale).expand((n_prod,)).to_event(1),
                )
                if m == 1:
                    tau_pos = numpyro.sample(
                        "tau_pos",
                        dist.HalfNormal(tau_scale).expand((1,)).to_event(1),
                    )
                else:
                    # Exact positive_ordered cumsum(exp(y)) transform matching Stan
                    # and PyMC (avoids double-exponential positive_ordered_vector).
                    tau_pos_raw = numpyro.sample(
                        "tau_pos_raw",
                        dist.Normal(0.0, 1.0).expand((m,)).to_event(1),
                    )
                    tau_pos = numpyro.deterministic(
                        "tau_pos", jnp.cumsum(jnp.exp(tau_pos_raw))
                    )
                    numpyro.factor(
                        "tau_pos_prior",
                        dist.HalfNormal(tau_scale).log_prob(tau_pos).sum()
                        + jnp.sum(tau_pos_raw)
                        - dist.Normal(0.0, 1.0).log_prob(tau_pos_raw).sum(),
                    )
                boundaries = jnp.concatenate([-tau_pos[::-1], tau_pos])

            if data.hierarchical:
                tau_subject = numpyro.sample(
                    "tau_subject", dist.HalfNormal(sigma_scale)
                )
                z_subject = numpyro.sample(
                    "z_subject",
                    dist.Normal(0.0, 1.0).expand((len(data.subjects),)).to_event(1),
                )
                u_subject = tau_subject * z_subject
                eta = deltas[hier_prod_j] + u_subject[hier_subj_j]
            else:
                eta = deltas

            numpyro.factor(
                "ratings_likelihood",
                jax_ordered_probit_log_likelihood(
                    eta,
                    boundaries,
                    data.sigma,
                    nz_row_j,
                    nz_cat_j,
                    nz_mass_j,
                    n_cat,
                ),
            )

        started = time.perf_counter()
        mcmc = MCMC(
            NUTS(model, target_accept_prob=sampling.target_accept),
            num_warmup=sampling.tune,
            num_samples=sampling.draws,
            num_chains=chains,
            chain_method=chain_method,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(seed))
        sample_sec = time.perf_counter() - started
        idata = az.from_numpyro(mcmc)

    return build_ratings_result(
        idata,
        data,
        "numpyro",
        "nuts",
        delta,
        prob,
        sample_sec=sample_sec,
    )


fit_hierarchical_ratings = fit_ratings
