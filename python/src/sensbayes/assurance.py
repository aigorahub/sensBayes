"""Bayesian assurance and credible-interval sample size planning (zero MCMC deps)."""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from sensbayes.grid import _discrim_bayes
from sensbayes.priors import (
    Prior,
    _check_history_protocol,
    _composite_nodes,
    _merge_edges,
    _prior_panel_edges,
    default_dprime_prior,
)
from sensbayes.results import _result_repr
from sensbayes.surrogates import (
    PROTOCOLS_1D,
    _dimension_metadata,
    log1m_psi,
    normalize_protocol,
    psi,
    validate_dim,
)

_ASSURANCE_GL_X, _ASSURANCE_GL_W = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class AssuranceResult:
    """Result of Bayesian assurance or credible-interval-width sample size planning."""

    protocol: str
    criterion: str
    sample_size: int
    assurance: float
    target_assurance: float | None
    delta: float | None
    prob_threshold: float | None
    max_hdi_width: float | None
    hdi_prob: float
    reached_target: bool | None
    critical_k_range: tuple[int, int] | None
    n_min: int | None = None
    n_max: int | None = None
    dim: int = field(default=1, repr=False)
    require_stable: bool = False

    def summary(self) -> dict[str, object]:
        """Summarize the design and its decision rule."""
        result: dict[str, object] = asdict(self)
        result.pop("dim")
        result.update(_dimension_metadata(self.dim, (self.protocol,)))
        return result

    def __repr__(self) -> str:
        return _result_repr(self, _dimension_metadata(self.dim, (self.protocol,)))

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the plan in plain English using its fitted settings."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)


def _prior_base_edges(design_prior: Prior) -> tuple[float, float, list[float]]:
    """Return clipped [lo, hi] support and prior-centered base panel edges."""
    sup_lo, sup_hi = design_prior.support
    lo = max(0.0, sup_lo) if math.isfinite(sup_lo) else 0.0
    hi = min(8.0, sup_hi) if math.isfinite(sup_hi) else 8.0
    if lo >= hi:
        raise ValueError(
            f"design_prior support {design_prior.support} has empty intersection "
            "with [0, 8]"
        )

    return lo, hi, _prior_panel_edges(design_prior, lo, hi)


def _build_prior_quadrature(
    design_prior: Prior,
    lo: float,
    hi: float,
    raw_edges: list[float],
    extra_edges: list[float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build normalized composite GL nodes and weights for ``design_prior``."""
    edges = _merge_edges([*raw_edges, *(e for e in extra_edges or [] if lo < e < hi)])
    d_nodes, w_nodes = _composite_nodes(edges, _ASSURANCE_GL_X, _ASSURANCE_GL_W)

    log_p = design_prior._log_kernel_on_interval(d_nodes, lo, hi)
    if (
        d_nodes.size == 0
        or not np.any(np.isfinite(log_p))
        or np.any(np.isnan(log_p) | np.isposinf(log_p))
        or not np.all(np.isfinite(d_nodes))
        or not np.all(np.isfinite(w_nodes))
    ):
        raise ValueError("Design prior quadrature has empty or non-finite mass")
    weighted = w_nodes * np.exp(log_p - np.max(log_p))
    total = float(np.sum(weighted))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Design prior quadrature has zero or non-finite mass")
    return d_nodes, weighted / total


def _invert_psi(
    target_p: float, protocol: str, lo: float, hi: float, dim: int = 1
) -> float:
    """Invert monotonic Psi(d') = target_p on [lo, hi] via bisection."""
    p_lo = float(psi(lo, protocol, dim))
    if target_p <= p_lo:
        return lo
    p_hi = float(psi(hi, protocol, dim))
    if target_p >= p_hi:
        return hi
    a, b = lo, hi
    for _ in range(36):
        mid = 0.5 * (a + b)
        if float(psi(mid, protocol, dim)) < target_p:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _transition_edges_for_k(
    k_vals: list[int], n: int, protocol: str, lo: float, hi: float, dim: int = 1
) -> list[float]:
    """Return panel breakpoints resolving the sharp binomial transition around k/n."""
    extra: list[float] = []
    for k_c in k_vals:
        p_t = min(max((k_c - 0.5) / n, 1e-6), 1.0 - 1e-6)
        d_t = _invert_psi(p_t, protocol, lo, hi, dim)
        # Estimate transition width on d' scale via finite difference of Psi'(d_t).
        h = min(1e-3, 0.25 * (hi - lo))
        d_l = max(lo, d_t - h)
        d_r = min(hi, d_t + h)
        slope = (float(psi(d_r, protocol, dim)) - float(psi(d_l, protocol, dim))) / max(
            d_r - d_l, 1e-9
        )
        p_sd = math.sqrt(p_t * (1.0 - p_t) / max(n, 1))
        d_sd = max(p_sd / max(slope, 1e-3), 1e-4 * (hi - lo))
        for mult in (-8.0, -2.5, 0.0, 2.5, 8.0):
            pt = d_t + mult * d_sd
            if lo < pt < hi:
                extra.append(pt)
    return extra


def _critical_k_difference(
    n: int,
    protocol: str,
    analysis_prior: Prior,
    delta: float,
    prob_threshold: float,
    hint_k: int | None = None,
    dim: int = 1,
) -> int | None:
    """Find smallest k in [0, n] with P(d' > delta | k, n) >= prob_threshold."""
    if hint_k is not None and 0 <= hint_k <= n:
        r_prev = _discrim_bayes(
            hint_k, n, method=protocol, dprime_prior=analysis_prior, dim=dim
        )
        if r_prev.prob_different(delta) >= prob_threshold:
            if hint_k == 0:
                return 0
            r_below = _discrim_bayes(
                hint_k - 1, n, method=protocol, dprime_prior=analysis_prior, dim=dim
            )
            if r_below.prob_different(delta) < prob_threshold:
                return hint_k
        elif hint_k + 1 <= n:
            r_next = _discrim_bayes(
                hint_k + 1, n, method=protocol, dprime_prior=analysis_prior, dim=dim
            )
            if r_next.prob_different(delta) >= prob_threshold:
                return hint_k + 1

    lo, hi = 0, n
    first_ok = n + 1
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _discrim_bayes(
            mid, n, method=protocol, dprime_prior=analysis_prior, dim=dim
        )
        if res.prob_different(delta) >= prob_threshold:
            first_ok = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return first_ok if first_ok <= n else None


def _critical_k_similarity(
    n: int,
    protocol: str,
    analysis_prior: Prior,
    delta: float,
    prob_threshold: float,
    hint_k: int | None = None,
    dim: int = 1,
) -> int | None:
    """Find largest k in [0, n] with P(d' < delta | k, n) >= prob_threshold."""
    if hint_k is not None and 0 <= hint_k <= n:
        r_cur = _discrim_bayes(
            hint_k, n, method=protocol, dprime_prior=analysis_prior, dim=dim
        )
        if r_cur.prob_similar(delta) >= prob_threshold:
            if hint_k == n:
                return n
            r_up = _discrim_bayes(
                hint_k + 1, n, method=protocol, dprime_prior=analysis_prior, dim=dim
            )
            if r_up.prob_similar(delta) < prob_threshold:
                return hint_k
            if hint_k + 2 <= n:
                r_up2 = _discrim_bayes(
                    hint_k + 2, n, method=protocol, dprime_prior=analysis_prior, dim=dim
                )
                if r_up2.prob_similar(delta) < prob_threshold:
                    return hint_k + 1

    lo, hi = 0, n
    last_ok = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _discrim_bayes(
            mid, n, method=protocol, dprime_prior=analysis_prior, dim=dim
        )
        if res.prob_similar(delta) >= prob_threshold:
            last_ok = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return last_ok if last_ok >= 0 else None


def _eval_assurance_exact(
    n: int,
    protocol: str,
    criterion: str,
    design_prior: Prior | None,
    point_probability: NDArray[np.float64] | None,
    base_spec: tuple[float, float, list[float]] | None,
    analysis_prior: Prior,
    delta: float,
    prob_threshold: float,
    max_hdi_width: float,
    hdi_prob: float,
    hint_k: int | None = None,
    dim: int = 1,
) -> tuple[float, tuple[int, int] | None, int | None]:
    """Compute exact Bayesian assurance for fixed sample size n."""

    def _nodes_for_transitions(
        k_trans: list[int],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if point_probability is not None:
            return point_probability, np.array([1.0], dtype=np.float64)
        assert design_prior is not None and base_spec is not None
        lo, hi, raw_edges = base_spec
        extra = _transition_edges_for_k(k_trans, n, protocol, lo, hi, dim)
        d_nodes, weights = _build_prior_quadrature(
            design_prior, lo, hi, raw_edges, extra_edges=extra
        )
        if dim > 1:
            # Count failures directly when the probability of success rounds to one.
            return np.exp(log1m_psi(d_nodes, protocol, dim)), weights
        return psi(d_nodes, protocol), weights

    if criterion == "difference":
        k_min = _critical_k_difference(
            n, protocol, analysis_prior, delta, prob_threshold, hint_k=hint_k, dim=dim
        )
        if k_min is None:
            return 0.0, None, None
        p_nodes, weights = _nodes_for_transitions([k_min] if k_min > 0 else [])
        if dim > 1:
            cond_prob = stats.binom.cdf(n - k_min, n, p_nodes)
        else:
            cond_prob = (
                stats.binom.sf(k_min - 1, n, p_nodes)
                if k_min > 0
                else np.ones_like(p_nodes)
            )
        val = float(np.sum(weights * cond_prob))
        return min(max(val, 0.0), 1.0), (k_min, n), k_min

    if criterion == "similarity":
        k_max = _critical_k_similarity(
            n, protocol, analysis_prior, delta, prob_threshold, hint_k=hint_k, dim=dim
        )
        if k_max is None:
            return 0.0, None, None
        p_nodes, weights = _nodes_for_transitions([k_max + 1] if k_max < n else [])
        cond_prob = (
            stats.binom.sf(n - k_max - 1, n, p_nodes)
            if dim > 1
            else stats.binom.cdf(k_max, n, p_nodes)
        )
        val = float(np.sum(weights * cond_prob))
        return min(max(val, 0.0), 1.0), (0, k_max), k_max

    if criterion == "hdi_width":
        mask = np.zeros(n + 1, dtype=bool)
        for k in range(n + 1):
            res = _discrim_bayes(
                k,
                n,
                method=protocol,
                dprime_prior=analysis_prior,
                dim=dim,
                hdi_prob=hdi_prob,
            )
            lo_h, hi_h = res.hdi(prob=hdi_prob)
            if (hi_h - lo_h) <= max_hdi_width:
                mask[k] = True
        k_ok = np.flatnonzero(mask)
        if len(k_ok) == 0:
            return 0.0, None, None
        k_range: tuple[int, int] | None = (int(k_ok[0]), int(k_ok[-1]))
        if np.any(np.diff(k_ok) > 1):
            warnings.warn(
                "HDI-width acceptance counts are disconnected; "
                "critical_k_range is undefined.",
                UserWarning,
                stacklevel=3,
            )
            k_range = None
        # Detect transition boundaries where mask flips between 0 and 1.
        transitions = [int(idx) for idx in np.flatnonzero(np.diff(mask)) + 1]
        p_nodes, weights = _nodes_for_transitions(transitions)
        outcome_counts = n - k_ok if dim > 1 else k_ok
        pmf_mat = stats.binom.pmf(outcome_counts[:, None], n, p_nodes[None, :])
        cond_prob = np.sum(pmf_mat, axis=0)
        val = float(np.sum(weights * cond_prob))
        return min(max(val, 0.0), 1.0), k_range, None

    raise ValueError(
        f"Unknown criterion {criterion!r}; "
        "expected 'difference', 'similarity', or 'hdi_width'"
    )


def assurance(
    *,
    method: str = "triangle",
    design_prior: Prior | float = 1.5,
    analysis_prior: Prior | None = None,
    sample_size: int | None = None,
    target_assurance: float | None = None,
    criterion: str = "difference",
    delta: float = 0.5,
    prob_threshold: float = 0.95,
    max_hdi_width: float = 0.5,
    hdi_prob: float = 0.95,
    n_min: int = 10,
    n_max: int = 500,
    dim: int = 1,
    require_stable: bool = False,
) -> AssuranceResult:
    """Compute Bayesian assurance or find exact minimum n achieving target assurance.

    Exactly one of ``sample_size`` (evaluate assurance at fixed ``n``) or
    ``target_assurance`` (find exact minimum ``n`` in ``[n_min, n_max]``) must
    be supplied. Quadrature adapts simultaneously to both the ``design_prior``
    concentration and the binomial transition around ``k_crit / n``, and
    sample-size search scans ``[n_min, n_max]`` sequentially with warm-started
    critical counts so discrete binomial sawtooth non-monotonicity never misses
    the true minimum qualifying ``n``. Set ``require_stable=True`` to choose
    the first size that meets the target at every subsequent size through
    ``n_max``. If no such size exists, return the best assurance seen.
    A fixed-size evaluation has
    ``reached_target=None``. If HDI-width acceptance counts are disconnected,
    the result warns and leaves ``critical_k_range`` unset. Use the same
    sensory ``dim`` for planning and analysis.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    canon = normalize_protocol(method)
    dim = validate_dim(dim, canon)
    if canon not in PROTOCOLS_1D:
        raise ValueError(
            f"assurance() supports 1D protocols {PROTOCOLS_1D}, got {method!r}"
        )
    if (sample_size is None) == (target_assurance is None):
        raise ValueError("Provide exactly one of sample_size or target_assurance")
    if not isinstance(require_stable, bool):
        raise ValueError("require_stable must be a boolean")
    if criterion not in ("difference", "similarity", "hdi_width"):
        raise ValueError("criterion must be 'difference', 'similarity', or 'hdi_width'")

    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive and finite")
    if not 0 < prob_threshold < 1:
        raise ValueError("prob_threshold must be strictly between 0 and 1")
    if not math.isfinite(max_hdi_width) or max_hdi_width <= 0:
        raise ValueError("max_hdi_width must be positive and finite")
    if not 0 < hdi_prob < 1:
        raise ValueError("hdi_prob must be strictly between 0 and 1")

    a_prior = default_dprime_prior() if analysis_prior is None else analysis_prior
    a_prior._check_history_dim(dim)

    dp_obj: Prior | None = None
    point_probability: NDArray[np.float64] | None = None
    base_spec: tuple[float, float, list[float]] | None = None
    if isinstance(design_prior, Real) and not isinstance(design_prior, bool):
        d_val = float(design_prior)
        if d_val < 0.0 or not math.isfinite(d_val):
            raise ValueError("Point design_prior d_prime must be finite and >= 0")
        probability = (
            math.exp(float(log1m_psi(d_val, canon, dim)))
            if dim > 1
            else float(psi(d_val, canon))
        )
        point_probability = np.array([probability], dtype=np.float64)
    elif isinstance(design_prior, Prior):
        design_prior._check_history_dim(dim)
        dp_obj = design_prior
        base_spec = _prior_base_edges(design_prior)
    else:
        raise ValueError("design_prior must be a Prior or a finite scalar d-prime")

    _check_history_protocol(canon, a_prior, *(() if dp_obj is None else (dp_obj,)))

    if sample_size is not None:
        if (
            not isinstance(sample_size, Integral)
            or isinstance(sample_size, bool)
            or sample_size <= 0
        ):
            raise ValueError("sample_size must be a positive integer")
        val, k_range, _ = _eval_assurance_exact(
            int(sample_size),
            canon,
            criterion,
            dp_obj,
            point_probability,
            base_spec,
            a_prior,
            delta,
            prob_threshold,
            max_hdi_width,
            hdi_prob,
            dim=dim,
        )
        return AssuranceResult(
            protocol=canon,
            dim=dim,
            criterion=criterion,
            sample_size=int(sample_size),
            assurance=val,
            target_assurance=None,
            delta=delta if criterion != "hdi_width" else None,
            prob_threshold=prob_threshold if criterion != "hdi_width" else None,
            max_hdi_width=max_hdi_width if criterion == "hdi_width" else None,
            hdi_prob=hdi_prob,
            reached_target=None,
            critical_k_range=k_range,
            require_stable=require_stable,
        )

    assert target_assurance is not None
    if not (0.0 < target_assurance < 1.0):
        raise ValueError("target_assurance must be strictly between 0 and 1")
    if n_min <= 0 or n_min > n_max:
        raise ValueError("Require 0 < n_min <= n_max")

    hint_k: int | None = None
    best_seen_n = n_max
    best_seen_val = -1.0
    best_seen_range: tuple[int, int] | None = None
    qualifying: tuple[int, float, tuple[int, int] | None] | None = None

    for cand in range(n_min, n_max + 1):
        val_c, range_c, hint_k = _eval_assurance_exact(
            cand,
            canon,
            criterion,
            dp_obj,
            point_probability,
            base_spec,
            a_prior,
            delta,
            prob_threshold,
            max_hdi_width,
            hdi_prob,
            dim=dim,
            hint_k=hint_k,
        )
        if val_c >= target_assurance:
            if qualifying is None:
                qualifying = cand, val_c, range_c
            if not require_stable:
                break
        else:
            qualifying = None
        if val_c > best_seen_val:
            best_seen_n, best_seen_val, best_seen_range = cand, val_c, range_c

    chosen = qualifying or (best_seen_n, best_seen_val, best_seen_range)
    return AssuranceResult(
        protocol=canon,
        dim=dim,
        criterion=criterion,
        sample_size=chosen[0],
        assurance=chosen[1],
        target_assurance=target_assurance,
        delta=delta if criterion != "hdi_width" else None,
        prob_threshold=prob_threshold if criterion != "hdi_width" else None,
        max_hdi_width=max_hdi_width if criterion == "hdi_width" else None,
        hdi_prob=hdi_prob,
        reached_target=qualifying is not None,
        critical_k_range=chosen[2],
        n_min=n_min,
        n_max=n_max,
        require_stable=require_stable,
    )
