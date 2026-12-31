"""Bounded historical borrowing and design diagnostics on the sensory scale."""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from numbers import Integral, Real
from typing import Literal, NamedTuple, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import optimize, special, stats

from sensbayes.grid import (
    _GL32_W,
    _GL32_X,
    _Q32,
    _discrim_bayes,
    _legendre_integration_matrix,
    _log_choose,
)
from sensbayes.priors import (
    Prior,
    _check_history_protocol,
    _composite_nodes,
    _merge_edges,
    _prior_panel_edges,
    _quadratic_difference,
)
from sensbayes.results import (
    BayesDiscrimResult,
    _hdi_from_grid,
    _interp_cdf_hermite,
    _invert_cdf_hermite,
    _result_repr,
)
from sensbayes.surrogates import (
    PROTOCOLS_1D,
    _dimension_metadata,
    log1m_psi,
    normalize_protocol,
    p_guess,
    psi,
    validate_dim,
)

FloatArray = NDArray[np.float64]
Study = tuple[int, int, str]
_D_EDGES = np.r_[0.0, 0.0005, 0.002, 0.01, 0.05, 0.15, 0.35, np.linspace(0.5, 8, 19)]
_MU_EDGES = [-4.0, -1.0, 1.0, 3.0, 5.5, 8.0]
_SIG_EDGES = [0.02, 0.08, 0.25, 0.75, 1.8, 4.0]
_SIGMA_MIN = 0.02
_ALPHA_MAX = 20.0
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
_SPECIFIED_DIRECTION = frozenset({"twoafc", "threeafc"})
_CROSS_FAMILY_MESSAGE = (
    "This comparison mixes unspecified and specified-direction protocols. "
    "Their decision rules and low-d-prime sensitivity differ."
)
_BASE_MU = Prior.truncated_normal(0, 2, -4, 8)
_BASE_SIG = Prior.truncated_normal(0, 1, 0.02, 4)


@dataclass(frozen=True)
class PriorESSResult:
    """Trial-equivalent prior size and whether the search ceiling was reached."""

    ess: float
    capped: bool
    n_max: int
    method: str
    non_monotone: bool = False


@dataclass(frozen=True)
class PriorConflictResult:
    """Window-conditional conflict and the analysis prior's updated safeguard."""

    bf_conflict: float
    log_bf_conflict: float
    p_predictive: float
    prior_robust_weight: float
    posterior_robust_weight: float
    weight_shift: float
    level: str
    method: str = field(default="", repr=False)
    dim: int = field(default=1, repr=False)

    def summary(self) -> dict[str, object]:
        """Summarize the conflict check and its decision rule."""
        result: dict[str, object] = asdict(self)
        result.pop("dim")
        result.update(_dimension_metadata(self.dim, (self.method,)))
        return result

    def __repr__(self) -> str:
        metadata = _dimension_metadata(self.dim, (self.method,))
        if metadata:
            metadata["method"] = self.method
        return _result_repr(self, metadata)

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe how the new result changes the historical weight."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)


@dataclass(frozen=True)
class HistoricalPriorResult:
    """The estimated historical prior and its optional safeguard."""

    prior: Prior
    map_prior: Prior
    robust_component: Prior
    robust_weight: float
    l1_error: float
    hyper_summary: dict[str, dict[str, float | tuple[float, float]]]
    map_summary: dict[str, float | tuple[float, float]]
    d_grid: FloatArray
    map_pdf_exact: FloatArray
    studies: tuple[Study, ...]
    d_weights: FloatArray
    max_mass_error: float
    dim: int = field(default=1, repr=False)
    target_method: str | None = None
    source_protocols: dict[str, int] = field(default_factory=dict)
    protocol_noise: dict[str, float] = field(default_factory=dict)
    noise_calibrated: bool = False
    noise_uncertainty: bool = False

    def summary(self) -> dict[str, object]:
        """Summarize the fitted historical prior and its decision rule."""
        return {
            "map_summary": self.map_summary,
            "hyper_summary": self.hyper_summary,
            "robust_weight": self.robust_weight,
            "l1_error": self.l1_error,
            "max_mass_error": self.max_mass_error,
            "target_method": self.target_method,
            "source_protocols": self.source_protocols,
            "protocol_noise": self.protocol_noise,
            "noise_calibrated": self.noise_calibrated,
            "noise_uncertainty": self.noise_uncertainty,
            **_dimension_metadata(self.dim, {row[2] for row in self.studies}),
        }

    def __repr__(self) -> str:
        return _result_repr(
            self, _dimension_metadata(self.dim, {row[2] for row in self.studies})
        )

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the historical prior and its contribution to a new fit."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def evaluate_conflict(
        self,
        correct: int,
        total: int,
        method: str | None = None,
        *,
        dim: int | None = None,
    ) -> PriorConflictResult:
        """Compare new counts with the historical and safeguard components."""
        return evaluate_conflict(self, correct, total, method, dim=dim)


def _protocol(name: str) -> str:
    kind = normalize_protocol(name)
    if kind not in PROTOCOLS_1D:
        raise ValueError("Choose a one-dimensional protocol for historical inference")
    return kind


def _mixes_protocol_families(methods: Iterable[str]) -> bool:
    return len({method in _SPECIFIED_DIRECTION for method in methods}) > 1


def _counts(k: object, n: object) -> tuple[int, int]:
    if not (
        isinstance(k, Integral)
        and not isinstance(k, bool)
        and isinstance(n, Integral)
        and not isinstance(n, bool)
        and 0 <= int(k) <= int(n) <= 2147483647
        and int(n) >= 1
    ):
        raise ValueError("Use integer counts with 0 <= correct <= total <= 2147483647")
    return int(k), int(n)


def _studies(
    studies: pd.DataFrame | Sequence[Sequence[object] | Mapping[str, object]],
    method: str | None,
) -> tuple[Study, ...]:
    kind = _protocol(method) if method is not None else None
    rows = (
        studies.to_dict(orient="records")
        if isinstance(studies, pd.DataFrame)
        else studies
    )
    parsed = []
    for row in rows:
        if isinstance(row, Mapping):
            if "correct" not in row or "total" not in row:
                raise ValueError("Each study needs correct and total counts")
            k, n, raw = row["correct"], row["total"], row.get("protocol")
        elif len(row) in (2, 3):
            k, n = row[:2]
            raw = row[2] if len(row) == 3 else None
        else:
            raise ValueError("Each study needs correct, total, and optionally protocol")
        k, n = _counts(k, n)
        if raw is None and kind is not None:
            protocol = kind
        elif isinstance(raw, str):
            protocol = _protocol(raw)
        else:
            raise ValueError("Supply a protocol for each study or set method")
        if kind is not None and kind != protocol:
            raise ValueError("The scalar method must agree with every study protocol")
        parsed.append((k, n, protocol))
    if not parsed:
        raise ValueError("Provide at least one historical study")
    return tuple(parsed)


def _tn_log(
    d: FloatArray, mu: FloatArray, sigma: FloatArray, upper: float = 8.0
) -> FloatArray:
    """Analytically normalized truncated-normal log density, by hypernode."""
    low_z = -mu / sigma
    if math.isinf(upper):
        log_mass = special.log_ndtr(-low_z)
    else:
        high_z = (upper - mu) / sigma
        # In the right tail subtract survival probabilities instead of CDFs.
        left = np.where(low_z >= 0, special.log_ndtr(-low_z), special.log_ndtr(high_z))
        right = np.where(low_z >= 0, special.log_ndtr(-high_z), special.log_ndtr(low_z))
        log_mass = left + np.log(-np.expm1(right - left))
    mode = np.clip(mu, 0.0, upper)
    shift = (d[None, :] - mode[:, None]) / sigma[:, None]
    residual = ((mu - mode) / sigma)[:, None]
    return np.asarray(
        shift * (residual - 0.5 * shift)
        - (0.5 * residual**2 + (np.log(sigma) + _LOG_SQRT_2PI + log_mass)[:, None])
    )


def _study_log_kernel(
    d: FloatArray, k: int, n: int, method: str, dim: int = 1
) -> FloatArray:
    return _count_kernel(k, n, np.log(psi(d, method, dim)), log1m_psi(d, method, dim))


def _count_kernel(k: int, n: int, yes: FloatArray, no: FloatArray) -> FloatArray:
    if k == n:
        return k * yes
    if k == 0:
        return n * no
    return k * yes + (n - k) * no


def _study_edges(
    studies: tuple[Study, ...], dim: int = 1, scales: Mapping[str, float] | None = None
) -> tuple[FloatArray, list[float]]:
    edges = list(_D_EDGES)
    modes = []
    distinct = dict.fromkeys(studies)
    stencils: list[tuple[float, float]] = []
    for k, n, method in distinct:
        scale = 1.0 if scales is None else scales[method]
        p0, p8 = psi([0.0, 8.0 * scale], method, dim)
        rate = k / n
        if rate <= p0:
            mode = 0.0
        elif rate >= p8:
            mode = 8.0
        else:
            mode = optimize.brentq(
                lambda d: float(psi(d * scale, method, dim)) - rate,
                0.0,
                8.0,
                xtol=1e-13,
            )
        modes.append(mode)
        derivative = np.diff(
            psi(
                scale * np.array([max(0.0, mode - 1e-4), min(8.0, mode + 1e-4)]),
                method,
                dim,
            )
        )[0]
        se = math.sqrt(rate * (1 - rate) / n) * 2e-4 / max(float(derivative), 1e-20)
        if 0.0 < mode < 8.0 and se >= 0.08:
            continue
        center = float(
            _study_log_kernel(np.array([mode * scale]), k, n, method, dim)[0]
        )
        local = [mode]
        for endpoint in (0.0, 8.0):
            if endpoint == mode:
                continue
            for drop in (1.0, 4.0, 12.0, 36.0):

                def objective(d: float) -> float:
                    val = float(
                        _study_log_kernel(np.array([d * scale]), k, n, method, dim)[0]
                        - center
                        + drop
                    )
                    return val if math.isfinite(val) else -1e300

                if objective(endpoint) < 0.0:
                    points = sorted((mode, endpoint))
                    root = optimize.brentq(objective, *points, xtol=1e-15)
                    local.append(root)
        if len(distinct) <= 32 or len(local) == 1:
            edges.extend(local)
        else:
            resolved = np.diff(np.unique(local))
            if resolved.size:
                width = float(np.min(resolved))
                stencils.extend((point, width) for point in local)
    last, last_width = -math.inf, 0.0
    for point, width in sorted(stencils):
        if point - last > 0.5 * min(width, last_width):
            edges.append(point)
            last, last_width = point, width
    return _merge_edges(edges), modes


@dataclass(frozen=True)
class _HyperAxis:
    x: FloatArray
    w: FloatArray
    log_mass: FloatArray
    order: int
    lo: float
    hi: float
    edges: FloatArray


def _hyper_axis(
    prior: Prior, base: list[float], extra: list[float], order: int
) -> _HyperAxis:
    lo, hi = prior._clip(base[0], base[-1])
    if prior.family == "mixture" or lo >= hi:
        raise ValueError(
            "Hyperpriors must be atomic with positive mass on the model support"
        )
    edges = [lo, hi, *(v for v in (*base, *extra) if lo < v < hi)]
    if prior not in (_BASE_MU, _BASE_SIG):
        edges.extend(_prior_panel_edges(prior, lo, hi))
    panels = _merge_edges(edges)
    x, w = _composite_nodes(panels, *_historical_rule(order)[:2])
    log_w = np.log(w) + prior._log_kernel_on_interval(x, lo, hi)
    return _HyperAxis(x, w, log_w - special.logsumexp(log_w), order, lo, hi, panels)


@lru_cache(maxsize=8)
def _historical_rule(order: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    return (
        (_GL32_X, _GL32_W, _Q32) if order == 32 else _legendre_integration_matrix(order)
    )


def _pooled_hyper_edges(
    counts: Counter[Study], dim: int = 1, scales: Mapping[str, float] | None = None
) -> tuple[list[float], list[float]]:
    number = sum(counts.values())
    totals: dict[str, tuple[int, int]] = {}
    for (k, n, method), count in counts.items():
        old_k, old_n = totals.get(method, (0, 0))
        totals[method] = old_k + count * k, old_n + count * n

    def pooled(d: float) -> float:
        x = np.array([d])
        return sum(
            float(
                _study_log_kernel(x if scales is None else x * scales[m], k, n, m, dim)[
                    0
                ]
            )
            for m, (k, n) in totals.items()
        )

    def neg_pooled(d: float) -> float:
        val = pooled(d)
        return -val if math.isfinite(val) else 1e300

    optimum = optimize.minimize_scalar(
        neg_pooled, bounds=(0, 8), method="bounded", options={"xatol": 1e-12}
    )
    center = max(
        (0.0, float(optimum.x), 8.0),
        key=lambda d: v if math.isfinite(v := pooled(d)) else -math.inf,
    )
    peak = pooled(center)
    if not math.isfinite(peak):
        raise ValueError("protocol_noise produces an unresolved likelihood on [0, 8]")

    def drop(d: float) -> float:
        val = pooled(d)
        return val - peak + 2.0 if math.isfinite(val) else -1e300

    wings = [
        abs(optimize.brentq(drop, *sorted((center, end)), xtol=1e-14) - center) / 2
        for end in (0.0, 8.0)
        if end != center and drop(end) < 0
    ]
    width = max(0.02 / math.sqrt(number), min(wings, default=1.0))
    if width >= 0.28:
        return [], []
    # Refine the pooled likelihood's neighborhood and the low-sigma ridge.
    # The base panels cover the rest of the hyperprior support.
    mu_edges = [center + u * width for u in (-8, -3, -1, 1, 3, 8)]
    sig_edges = [0.035, 0.055, 0.13, 0.38]
    if number >= 50:
        sig_edges.extend(0.02 * (1 + u / number) for u in (4, 18, 80))
    return mu_edges, sig_edges


class _HyperFit(NamedTuple):
    d: FloatArray
    w: FloatArray
    density: FloatArray
    mu: FloatArray
    sigma: FloatArray
    posterior: FloatArray
    mu_axis: _HyperAxis
    sigma_axis: _HyperAxis
    error: float
    edges: FloatArray
    correction: FloatArray


def _blocks(length: int, width: int) -> Iterator[slice]:
    size = min(512, max(1, 1_000_000 // width))
    for start in range(0, length, size):
        yield slice(start, min(length, start + size))


def _predictive_density(
    x: FloatArray,
    mu: FloatArray,
    sigma: FloatArray,
    posterior: FloatArray,
    correction: FloatArray,
) -> FloatArray:
    live = posterior >= 1e-15
    mu, sigma = mu[live], sigma[live]
    posterior, correction = posterior[live], correction[live]
    posterior = posterior / posterior.sum()
    density = np.zeros_like(x)
    for block in _blocks(len(mu), len(x)):
        for nodes in _blocks(len(x), len(mu[block])):
            log_pdf = _tn_log(x[nodes], mu[block], sigma[block])
            density[nodes] += posterior[block] @ np.exp(
                log_pdf - correction[block, None]
            )
    return density


def _fit_hyperposterior(
    studies: tuple[Study, ...],
    mu_prior: Prior,
    sig_prior: Prior,
    *,
    order: int = 10,
    d_order: int = 32,
    dim: int = 1,
    scales: Mapping[str, float] | None = None,
) -> _HyperFit:
    counts = Counter(studies)
    unique = list(counts)
    edges, modes = _study_edges(tuple(unique), dim, scales)
    peaks = np.array(
        [
            float(
                _study_log_kernel(
                    np.array([mode * (1.0 if scales is None else scales[m])]),
                    k,
                    n,
                    m,
                    dim,
                )[0]
            )
            for (k, n, m), mode in zip(unique, modes, strict=True)
        ]
    )
    mu_extra, sig_extra = _pooled_hyper_edges(counts, dim, scales)
    mu = _hyper_axis(mu_prior, _MU_EDGES, mu_extra, order)
    sig = _hyper_axis(sig_prior, _SIG_EDGES, sig_extra, order)
    joint_mu = np.repeat(mu.x, len(sig.x))
    joint_sig = np.tile(sig.x, len(mu.x))
    d, dw = _composite_nodes(edges, *_historical_rule(d_order)[:2])
    log_dw = np.log(dw)
    basis = {
        method: (np.log(psi(x, method, dim)), log1m_psi(x, method, dim))
        for method in {row[2] for row in unique}
        for x in (d if scales is None else d * scales[method],)
    }

    def likelihood(block: slice) -> tuple[FloatArray, FloatArray, FloatArray]:
        values = np.stack([_count_kernel(k, n, *basis[m]) for k, n, m in unique[block]])
        row_max = np.max(values, axis=1)
        if not np.all(np.isfinite(row_max)) or np.any(peaks[block] - row_max > 700.0):
            raise ValueError(
                "protocol_noise produces an unresolved likelihood on [0, 8]"
            )
        values -= row_max[:, None]
        envelope = np.max(values, axis=0)
        centered = values - envelope
        return envelope, centered, np.exp(centered)

    # Reuse study blocks when their total footprint is small. The Cartesian
    # hypernode-by-d′ matrix is always streamed in bounded blocks.
    study_blocks = list(_blocks(len(unique), len(d)))
    small = len(unique) * len(d) <= 1_000_000
    cached = [likelihood(block) for block in study_blocks] if small else []
    multiplicity = np.asarray(list(counts.values()), dtype=float)
    mass = np.empty_like(joint_mu)
    posterior = np.repeat(mu.log_mass, len(sig.x)) + np.tile(sig.log_mass, len(mu.x))
    for block in _blocks(len(joint_mu), len(d)):
        pw = _tn_log(d, joint_mu[block], joint_sig[block]) + log_dw
        mass[block] = special.logsumexp(pw, axis=1)
        pw -= mass[block, None]
        for i, study_block in enumerate(study_blocks):
            envelope, ll, scaled = cached[i] if small else likelihood(study_block)
            # Move the pointwise likelihood envelope into the quadrature
            # weights before exponentiating. Sharp, clustered studies then
            # share a scale even in the tails of a hypernode's prior.
            joint = pw + envelope
            peak = np.max(joint, axis=1)
            marginal = np.exp(joint - peak[:, None]) @ scaled.T
            logs = np.log(np.maximum(marginal, 1e-300)) + peak[:, None]
            for j in np.flatnonzero(np.any(marginal <= 1e-300, axis=0)):
                bad = marginal[:, j] <= 1e-300
                logs[bad, j] = special.logsumexp(joint[bad] + ll[j], axis=1)
            posterior[block] += logs @ multiplicity[study_block]
    posterior = np.exp(posterior - special.logsumexp(posterior))
    density = _predictive_density(d, joint_mu, joint_sig, posterior, mass)
    error = float(np.max(abs(np.expm1(mass))))
    return _HyperFit(
        d, dw, density, joint_mu, joint_sig, posterior, mu, sig, error, edges, mass
    )


def _tail_moments(alpha: float) -> tuple[float, float]:
    if alpha > 16.0:
        # Mills ratio series: factor out 1/alpha before taking the difference.
        increment = term = -1.0 / (alpha * alpha)
        for i in range(2, 14):
            term *= -(2 * i - 1) / (alpha * alpha)
            increment += term
        mean = -alpha * increment / (1.0 + increment)
        mills = alpha / (1.0 + increment)
    else:
        mills = math.exp(
            -0.5 * alpha**2 - _LOG_SQRT_2PI - float(special.log_ndtr(-alpha))
        )
        mean = mills - alpha
    return mean, max(0.0, 1.0 - mills * mean)


def _em_component(mean: float, second: float) -> tuple[float, float]:
    var = max(0.0, second - mean * mean)
    cv = math.sqrt(var) / mean
    max_cv = math.sqrt(_tail_moments(_ALPHA_MAX)[1]) / _tail_moments(_ALPHA_MAX)[0]
    candidates = [(-_ALPHA_MAX, _SIGMA_MIN)]
    lower = min(-40.0, -2.0 / max(cv, 1e-10))
    if 0.0 < cv < max_cv:

        def cv_error(alpha: float) -> float:
            m, v = _tail_moments(alpha)
            return math.sqrt(v) / m - cv

        alpha = optimize.brentq(cv_error, lower, _ALPHA_MAX, xtol=1e-11)
        sigma = mean / _tail_moments(alpha)[0]
        if sigma >= _SIGMA_MIN:
            candidates.append((-alpha, sigma))
    if _SIGMA_MIN * _tail_moments(_ALPHA_MAX)[0] < mean:
        alpha = optimize.brentq(
            lambda a: _SIGMA_MIN * _tail_moments(a)[0] - mean,
            min(-40.0, -2.0 * mean / _SIGMA_MIN),
            _ALPHA_MAX,
            xtol=1e-11,
        )
        candidates.append((-alpha, _SIGMA_MIN))
    tmp = _ALPHA_MAX * mean
    sig_alpha = max(_SIGMA_MIN, (tmp + math.sqrt(tmp**2 + 4.0 * second)) / 2)
    candidates.append((-_ALPHA_MAX, sig_alpha))

    def score(candidate: tuple[float, float]) -> float:
        a, sigma = candidate
        scaled = (var + (mean - a * sigma) ** 2) / sigma**2
        return -0.5 * scaled - math.log(sigma) - float(special.log_ndtr(a))

    a, sigma = max(candidates, key=score)
    return a * sigma, sigma


def _em_fit(
    x: FloatArray,
    mass: FloatArray,
    loc: FloatArray,
    scale: FloatArray,
) -> tuple[Prior, list[float]]:
    scale = np.maximum(scale, _SIGMA_MIN)
    loc = np.maximum(loc, -_ALPHA_MAX * scale)
    weights = np.full(len(loc), 1.0 / len(loc))
    progress: list[float] = []
    x2 = x**2
    for _ in range(251):
        log_joint = _tn_log(x, loc, scale, upper=math.inf) + np.log(weights[:, None])
        norm = special.logsumexp(log_joint, axis=0)
        loglik = float(mass @ norm)
        if progress and loglik < progress[-1] - 1e-13:
            raise RuntimeError(
                "Constrained mixture update decreased weighted likelihood"
            )
        progress.append(loglik)
        if len(progress) == 251:
            break
        responsibilities = np.exp(log_joint - norm) * mass
        new_weights = responsibilities.sum(axis=1)
        new_loc, new_scale = loc.copy(), scale.copy()
        for j, fraction in enumerate(new_weights):
            if fraction >= 1e-12:
                new_loc[j], new_scale[j] = _em_component(
                    float(responsibilities[j] @ x / fraction),
                    float(responsibilities[j] @ x2 / fraction),
                )
        new_weights = np.maximum(new_weights, np.finfo(float).tiny)
        new_weights /= new_weights.sum()
        change = max(
            np.max(abs(new_loc - loc)),
            np.max(abs(new_scale - scale)),
            np.max(abs(new_weights - weights)),
        )
        if change < 1e-9:
            break
        loc, scale, weights = new_loc, new_scale, new_weights
    atoms = [
        Prior.truncated_normal(float(m), float(s))
        for m, s in zip(loc, scale, strict=True)
    ]
    return (
        atoms[0] if len(atoms) == 1 else Prior.mixture(atoms, weights.tolist())
    ), progress


def _fit_predictive_mixture(
    d: FloatArray,
    dm: FloatArray,
    density_at: Callable[[FloatArray], FloatArray],
    max_components: int,
    tol: float,
) -> tuple[Prior, float]:
    mean = float(dm @ d)
    sd = math.sqrt(float(dm @ (d - mean) ** 2))
    factors = ([1.0], [0.5, 1.8], [0.35, 1.0, 2.5], [0.3, 0.75, 1.5, 2.8])
    best: tuple[Prior, float] | None = None
    refined_base = _merge_edges([*_D_EDGES, *(0.5 * (_D_EDGES[1:] + _D_EDGES[:-1]))])
    for n in range(1, max_components + 1):
        quantiles = np.interp((np.arange(n) + 0.5) / n, np.cumsum(dm), d)
        starts = [(np.full(n, mean), sd * np.array(factors[n - 1]))]
        if n > 1:
            starts.append((quantiles, np.full(n, sd / math.sqrt(n))))
        for loc, scale in starts:
            prior, _ = _em_fit(d, dm, loc, scale)
            nodes, weights = _composite_nodes(
                _merge_edges([*refined_base, *_prior_panel_edges(prior, 0.0, 8.0)]),
                _GL32_X,
                _GL32_W,
            )
            density = density_at(nodes)
            err = float(weights @ abs(density - np.exp(prior.logpdf(nodes))))
            err += prior._mass_outside(0.0, 8.0)
            if best is None or err < best[1] - 1e-12:
                best = prior, err
        if best is not None and best[1] <= tol:
            return best
    assert best is not None
    return best


def _spectral_cdf(
    x: FloatArray, w: FloatArray, pdf: FloatArray, order: int, lo: float, hi: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    mass = (w * pdf).reshape(-1, order).sum(axis=1)
    panel_pdf = pdf.reshape(-1, order)
    cdf = np.r_[0.0, np.cumsum(mass[:-1])][:, None] + (
        (panel_pdf @ _historical_rule(order)[2].T)
        * w.reshape(-1, order).sum(axis=1)[:, None]
        / 2
    )
    grid = np.r_[lo, x, hi]
    density = np.r_[pdf[0], pdf, pdf[-1]]
    probability = np.maximum.accumulate(np.clip(np.r_[0.0, cdf.ravel(), 1.0], 0, 1))
    return grid, density, probability


def _map_summary(
    d: FloatArray, w: FloatArray, pdf: FloatArray, d_order: int = 32
) -> dict[str, float | tuple[float, float]]:
    mass = w * pdf
    mean = float(mass @ d)
    sd = math.sqrt(float(mass @ (d - mean) ** 2))
    x, p, f = _spectral_cdf(d, w, pdf, d_order, 0.0, 8.0)
    return {
        "mean": mean,
        "sd": sd,
        "median": float(_invert_cdf_hermite(0.5, x, p, f)),
        "hdi_95": _hdi_from_grid(x, p, f),
    }


def _hyper_summary(
    axis: _HyperAxis, mass: FloatArray
) -> dict[str, float | tuple[float, float]]:
    mean = float(mass @ axis.x)
    x, pdf, cdf = _spectral_cdf(
        axis.x, axis.w, mass / axis.w, axis.order, axis.lo, axis.hi
    )
    return {
        "mean": mean,
        "sd": math.sqrt(float(mass @ (axis.x - mean) ** 2)),
        "ci_95": (
            float(_invert_cdf_hermite(0.025, x, pdf, cdf)),
            float(_invert_cdf_hermite(0.975, x, pdf, cdf)),
        ),
    }


def prior_from_history(
    studies: pd.DataFrame | Sequence[Sequence[object] | Mapping[str, object]],
    method: str | None = None,
    *,
    mu_prior: Prior | None = None,
    sigma_prior: Prior | None = None,
    robust_weight: float = 0.2,
    robust_prior: Prior | None = None,
    max_components: int = 3,
    l1_tol: float = 0.01,
    dim: int = 1,
    target_method: str | None = None,
    protocol_noise: Literal["equal"]
    | Mapping[str, float]
    | ProtocolNoiseResult
    | None = None,
) -> HistoricalPriorResult:
    """Fit a sensory MAP prior from historical counts and optional study protocols.

    All studies and subsequent analyses with this prior must use the same ``dim``.
    Pooling or transferring between unspecified and specified-direction
    protocols emits a warning.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    result = _fit_historical_prior(
        studies,
        method,
        mu_prior=mu_prior,
        sigma_prior=sigma_prior,
        robust_weight=robust_weight,
        robust_prior=robust_prior,
        max_components=max_components,
        l1_tol=l1_tol,
        dim=dim,
        target_method=target_method,
        protocol_noise=protocol_noise,
    )
    for message in _historical_fit_messages(result, l1_tol):
        warnings.warn(message, UserWarning, stacklevel=2)
    return result


def _historical_fit_messages(
    result: HistoricalPriorResult, l1_tol: float = 0.01
) -> tuple[str, ...]:
    messages = []
    methods = set(result.source_protocols)
    if result.target_method is not None:
        methods.add(result.target_method)
    if _mixes_protocol_families(methods):
        messages.append(_CROSS_FAMILY_MESSAGE)
    if len(result.studies) < 3:
        messages.append(
            "With fewer than three past tests, heterogeneity "
            "depends mostly on the hyperprior."
        )
    if result.l1_error > l1_tol:
        messages.append(
            f"Historical mixture l1_error {result.l1_error:.6g} "
            f"exceeds l1_tol {l1_tol:g}."
        )
    return tuple(messages)


def _fit_historical_prior(
    studies: pd.DataFrame | Sequence[Sequence[object] | Mapping[str, object]],
    method: str | None = None,
    *,
    mu_prior: Prior | None = None,
    sigma_prior: Prior | None = None,
    robust_weight: float = 0.2,
    robust_prior: Prior | None = None,
    max_components: int = 3,
    l1_tol: float = 0.01,
    dim: int = 1,
    target_method: str | None = None,
    protocol_noise: Literal["equal"]
    | Mapping[str, float]
    | ProtocolNoiseResult
    | None = None,
) -> HistoricalPriorResult:
    rows = _studies(studies, method)
    dim = validate_dim(dim)
    for kind in {row[2] for row in rows}:
        validate_dim(dim, kind)
    if not math.isfinite(robust_weight) or not 0 <= robust_weight < 1:
        raise ValueError("robust_weight must be at least zero and less than one")
    if (
        not isinstance(max_components, Integral)
        or isinstance(max_components, bool)
        or not 1 <= max_components <= 4
    ):
        raise ValueError("max_components must be an integer between 1 and 4")
    if not math.isfinite(l1_tol) or l1_tol <= 0:
        raise ValueError("l1_tol must be positive and finite")
    vague = Prior.half_normal() if robust_prior is None else robust_prior
    vague._check_history_dim(dim)
    if (
        vague.family == "mixture"
        or not vague.is_nonnegative
        or not math.isfinite(vague._log_mass_inside(0.0, 8.0))
    ):
        raise ValueError(
            "robust_prior must be atomic and nonnegative with mass in [0, 8]"
        )
    if mu_prior is not None:
        mu_prior._check_prior_role("mu_prior")
    if sigma_prior is not None:
        sigma_prior._check_prior_role("sigma_prior")
    sources = dict(sorted(Counter(row[2] for row in rows).items()))
    target, relative, scales = _noise_settings(
        sources, target_method, protocol_noise, dim
    )
    if target is not None:
        _check_history_protocol(target, vague, stacklevel=4)
    else:
        if vague.history_target_method is not None:
            raise ValueError(
                "Set target_method explicitly when robust_prior targets a protocol"
            )
        if len(sources) == 1:
            _check_history_protocol(next(iter(sources)), vague, stacklevel=4)
    mu = _BASE_MU if mu_prior is None else mu_prior
    sigma = _BASE_SIG if sigma_prior is None else sigma_prior
    has_cross = set(sources) != {target}
    is_uncertain = isinstance(protocol_noise, ProtocolNoiseResult) and has_cross
    if is_uncertain:
        assert isinstance(protocol_noise, ProtocolNoiseResult)
        d, w, pdf, mixture, hyper_summary, error = _uncertain_transfer(
            rows, mu, sigma, dim, protocol_noise, target, max_components, l1_tol
        )
        fitted, fit_error = mixture
    else:
        fit = _fit_hyperposterior(rows, mu, sigma, dim=dim, scales=scales)
        d, w, pdf = fit.d, fit.w, fit.density
        joint_mass = fit.posterior.reshape(len(fit.mu_axis.x), len(fit.sigma_axis.x))
        hyper_summary = {
            "mu": _hyper_summary(fit.mu_axis, joint_mass.sum(axis=1)),
            "sigma": _hyper_summary(fit.sigma_axis, joint_mass.sum(axis=0)),
        }
        fitted, fit_error = _fit_predictive_mixture(
            d,
            w * pdf,
            lambda x: _predictive_density(
                x, fit.mu, fit.sigma, fit.posterior, np.zeros_like(fit.posterior)
            ),
            max_components,
            l1_tol,
        )
        error = fit.error
    fitted = fitted._mark_historical(
        dim, tuple(sources), target, protocol_noise is not None
    )
    prior = fitted
    if robust_weight:
        prior = Prior.mixture([fitted, vague], [1.0 - robust_weight, robust_weight])
    return HistoricalPriorResult(
        prior,
        fitted,
        vague,
        robust_weight,
        fit_error,
        hyper_summary,
        _map_summary(d, w, pdf),
        d,
        pdf,
        rows,
        w,
        error,
        dim,
        target,
        sources,
        relative,
        protocol_noise is not None,
        is_uncertain,
    )


def _window_grid(*priors: Prior) -> tuple[FloatArray, list[FloatArray]]:
    edges = _merge_edges(
        [*_D_EDGES, *(e for p in priors for e in _prior_panel_edges(p, 0.0, 8.0))]
    )
    x, w = _composite_nodes(edges, _GL32_X, _GL32_W)
    log_mass = []
    for p in priors:
        log_w = p._density_parts(x, 0.0, 8.0)[1] + np.log(w)
        norm = special.logsumexp(log_w)
        if not np.isfinite(norm):
            raise ValueError("Both priors must have positive mass on [0, 8]")
        log_mass.append(np.asarray(log_w - norm))
    return x, log_mass


@overload
def prior_ess(
    prior: Prior,
    method: str = ...,
    reference_prior: Prior | None = ...,
    n_max: int = ...,
    *,
    dim: int = ...,
    return_details: Literal[True],
) -> PriorESSResult: ...
@overload
def prior_ess(
    prior: Prior,
    method: str = ...,
    reference_prior: Prior | None = ...,
    n_max: int = ...,
    *,
    dim: int = ...,
    return_details: bool,
) -> float | PriorESSResult: ...
@overload
def prior_ess(
    prior: Prior,
    method: str = ...,
    reference_prior: Prior | None = ...,
    n_max: int = ...,
    *,
    dim: int = ...,
) -> float: ...


def prior_ess(
    prior: Prior,
    method: str = "tetrad",
    reference_prior: Prior | None = None,
    n_max: int = 500,
    *,
    dim: int = 1,
    return_details: bool = False,
) -> float | PriorESSResult:
    """Match the prior variance to the first crossing in the reference design.

    Warn when the expected reference posterior variance rises during the scan.
    ``return_details=True`` records this as ``non_monotone``.
    """
    kind = _protocol(method)
    reference = Prior.half_normal() if reference_prior is None else reference_prior
    _check_history_protocol(kind, prior, reference)
    return _prior_ess(prior, kind, reference, n_max, dim, return_details)


def _prior_ess(
    prior: Prior,
    kind: str,
    reference: Prior,
    n_max: int,
    dim: int,
    return_details: bool,
) -> float | PriorESSResult:
    dim = validate_dim(dim, kind)
    prior._check_history_dim(dim)
    if (
        not isinstance(n_max, Integral)
        or isinstance(n_max, bool)
        or not 1 <= n_max <= 2000
    ):
        raise ValueError("n_max must be an integer between 1 and 2000")
    n_max = int(n_max)
    reference._check_history_dim(dim)
    x, (lp, lr) = _window_grid(prior, reference)
    p, r = np.exp(lp), np.exp(lr)
    mean = float(r @ x)
    centered = x - mean
    center2 = centered**2
    target = float(p @ (x - (p @ x)) ** 2)
    previous = float(r @ center2)
    value, capped, non_monotone = 0.0, False, False
    if target < previous:
        value, capped = float(n_max), True
        yes, no = np.log(psi(x, kind, dim)), log1m_psi(x, kind, dim)
        for n in range(1, n_max + 1):
            k = np.arange(n + 1)
            ll = k[:, None] * yes + (n - k)[:, None] * no
            ref_log = ll + lr
            q = np.exp(ref_log - special.logsumexp(ref_log, axis=1, keepdims=True))
            var = np.maximum(0.0, q @ center2 - (q @ centered) ** 2)
            predict = (
                special.logsumexp(ll + lp, axis=1)
                + special.gammaln(n + 1)
                - special.gammaln(k + 1)
                - special.gammaln(n - k + 1)
            )
            average = float(np.exp(predict - special.logsumexp(predict)) @ var)
            non_monotone |= average > previous + 1e-12
            if average <= target:
                fraction = (
                    (previous - target) / (previous - average)
                    if previous > average
                    else 1.0
                )
                value = n - 1 + min(1.0, max(0.0, fraction))
                capped = False
                break
            previous = average
    if non_monotone:
        warnings.warn(
            "Expected reference posterior variance rose during the prior ESS scan. "
            "The estimate uses the first crossing when one is found.",
            UserWarning,
            stacklevel=3,
        )
    return (
        PriorESSResult(value, capped, n_max, kind, non_monotone)
        if return_details
        else value
    )


def _conflict_quadrature(
    fit: BayesDiscrimResult, prior: Prior, k: int, n: int, method: str, dim: int = 1
) -> tuple[FloatArray, FloatArray]:
    assert fit.d_grid is not None
    likelihood_edges, _ = _study_edges(((k, n, method),), dim)
    edges = _merge_edges(
        [
            *likelihood_edges,
            *_prior_panel_edges(prior, 0.0, 8.0),
            *fit.d_grid,
        ]
    )
    d, w = _composite_nodes(edges, _GL32_X, _GL32_W)
    z, density = prior._density_parts(d, 0.0, 8.0)
    mass_z, mass = prior._interval_mass_parts(0.0, 8.0)
    return d, density + np.log(w) + _quadratic_difference(z, mass_z) - mass


def _conditional_evidence(
    fit: BayesDiscrimResult,
    prior: Prior,
    k: int,
    n: int,
    method: str,
    dim: int = 1,
) -> tuple[float, float]:
    d, q = _conflict_quadrature(fit, prior, k, n, method, dim)
    log_z = float(
        special.logsumexp(q + _study_log_kernel(d, k, n, method, dim))
    ) + _log_choose(n, k)
    mass = np.exp(q)
    probability = psi(d, method, dim)
    tail = min(
        float(mass @ stats.binom.cdf(k, n, probability)),
        float(mass @ stats.binom.sf(k - 1, n, probability)),
    )
    return log_z, min(1.0, 2 * tail)


@lru_cache(maxsize=128)
def _conflict_diagnostics(
    map_prior: Prior, robust_prior: Prior, k: int, n: int, kind: str, dim: int = 1
) -> tuple[float, float, float]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*prior has .* mass outside integration bounds"
        )
        historical = _discrim_bayes(k, n, method=kind, dprime_prior=map_prior, dim=dim)
        vague = _discrim_bayes(k, n, method=kind, dprime_prior=robust_prior, dim=dim)
    hm, pred = _conditional_evidence(historical, map_prior, k, n, kind, dim)
    vm, _ = _conditional_evidence(vague, robust_prior, k, n, kind, dim)
    log_bf = vm - hm
    assert vague._evidence_parts is not None and historical._evidence_parts is not None
    zdv, _, rv = vague._evidence_parts
    zdh, _, rh = historical._evidence_parts
    ratio = _quadratic_difference(zdv, zdh) + rv - rh
    return log_bf, pred, ratio


def evaluate_conflict(
    history: HistoricalPriorResult,
    correct: int,
    total: int,
    method: str | None = None,
    *,
    dim: int | None = None,
) -> PriorConflictResult:
    """Compare the new test with the prior predictive distribution on [0, 8].

    Omit ``dim`` to inherit the fitted historical dimension. Conflict is
    strong for a predictive p-value below 0.01 or a Bayes factor of at least
    10 in favor of the safeguard. Otherwise it is mild below 0.05 or at a
    Bayes factor of at least 3.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    k, n = _counts(correct, total)
    if method is None:
        method = history.target_method
    if method is None:
        kinds = {row[2] for row in history.studies}
        if len(kinds) != 1:
            raise ValueError("Set method explicitly for a mixed-protocol history")
        method = next(iter(kinds))
    kind = _protocol(method)
    dim = validate_dim(history.dim if dim is None else dim, kind)
    if dim != history.dim:
        raise ValueError(f"dim={dim} does not match history.dim={history.dim}")
    for prior in (history.prior, history.map_prior, history.robust_component):
        prior._check_history_dim(dim)
    _check_history_protocol(
        kind, history.prior, history.map_prior, history.robust_component
    )
    log_bf, pred, ratio = _conflict_diagnostics(
        history.map_prior, history.robust_component, k, n, kind, dim
    )
    bf = math.exp(log_bf) if log_bf <= math.log(np.finfo(float).max) else math.inf
    w = history.robust_weight
    posterior = float(special.expit(math.log(w) - math.log1p(-w) + ratio)) if w else 0.0
    level = (
        "strong"
        if pred < 0.01 or bf >= 10.0
        else "mild"
        if pred < 0.05 or bf >= 3.0
        else "none"
    )
    return PriorConflictResult(
        bf, log_bf, pred, w, posterior, posterior - w, level, kind, dim
    )


def _efficacy(method: str, dim: int) -> tuple[int, float]:
    guess = p_guess(method)
    if method in ("twoafc", "threeafc"):
        order, lead = 1, 1 / (2 * math.sqrt(math.pi))
    elif method == "hexad":
        order, lead = 2, 0.173490540775154
    else:
        lead = (
            1 / (2 * math.pi * math.sqrt(3)),
            1 / (8 * math.sqrt(3)),
            1 / (3 * math.pi * math.sqrt(3)),
        )[dim - 1]
        if method == "tetrad":
            lead *= (2.0, 5 / (36 * lead), 17 / 9)[dim - 1]
        order = 2
    return order, lead / math.sqrt(guess * (1 - guess))


def asymptotic_isopower_limit(
    reference: str, target: str, dim: int = 1
) -> float | None:
    """Return the limiting target-to-reference noise ratio at equal local power."""
    ref, tgt = _protocol(reference), _protocol(target)
    validate_dim(dim, ref)
    validate_dim(dim, tgt)
    ref_order, ref_eff = _efficacy(ref, dim)
    tgt_order, tgt_eff = _efficacy(tgt, dim)
    return (tgt_eff / ref_eff) ** (1 / ref_order) if ref_order == tgt_order else None


def _small_gain_coeffs(method: str, dim: int) -> tuple[int, float, float, float]:
    pg = p_guess(method)
    order, eff = _efficacy(method, dim)
    lead = eff * math.sqrt(pg * (1.0 - pg))
    if method == "threeafc":
        return 1, lead, 1.0 / (4.0 * math.pi * math.sqrt(3.0)), -lead / 12.0
    if method == "twoafc":
        return 1, lead, -lead / 12.0, lead / 160.0
    if method == "triangle":
        c4 = (
            -lead / 12.0,
            -(1.0 - 1.0 / math.pi) / (96.0 * math.sqrt(3)),
            -1.0 / (72.0 * math.pi * math.sqrt(3)),
        )[dim - 1]
    elif method == "tetrad":
        c4 = (
            -(5.0 / 36.0) * lead,
            -11.0 / 864.0,
            -67.0 / (1620.0 * math.pi * math.sqrt(3)),
        )[dim - 1]
    elif method == "duotrio":
        c4 = (
            -lead / 9.0,
            -1.0 / (96.0 * math.sqrt(3)),
            -1.0 / (45.0 * math.pi * math.sqrt(3)),
        )[dim - 1]
    else:
        c4 = 0.0
    return 2, lead, c4, 0.0


def _small_gain(dprime: float, method: str, dim: int) -> float:
    order, c1, c2, c3 = _small_gain_coeffs(method, dim)
    if method == "threeafc":
        return dprime * (c1 + dprime * (c2 + dprime * c3))
    if method == "twoafc":
        d2 = dprime * dprime
        return dprime * (c1 + d2 * (c2 + d2 * c3))
    d2 = dprime * dprime
    return d2 * (c1 + d2 * c2)


def _chance_gain(dprime: float, method: str, dim: int) -> float:
    if dprime <= 2e-3:
        return _small_gain(dprime, method, dim)
    sur = float(psi(dprime, method, dim)) - p_guess(method)
    if dprime >= 5e-3:
        return sur
    t = (dprime - 2e-3) / 3e-3
    s = t * t * (3.0 - 2.0 * t)
    return (1.0 - s) * _small_gain(dprime, method, dim) + s * sur


def _invert_small_gain(goal: float, method: str, dim: int) -> float:
    order, c1, c2, c3 = _small_gain_coeffs(method, dim)
    if method == "threeafc":
        d = 2.0 * goal / (c1 + math.sqrt(c1 * c1 + 4.0 * c2 * goal))
        for _ in range(4):
            f = d * (c1 + d * (c2 + d * c3)) - goal
            df = c1 + d * (2.0 * c2 + 3.0 * d * c3)
            d -= f / df
        return float(d)
    if method == "twoafc":
        d = goal / c1
        for _ in range(4):
            d2 = d * d
            f = d * (c1 + d2 * (c2 + d2 * c3)) - goal
            df = c1 + d2 * (3.0 * c2 + 5.0 * d2 * c3)
            d -= f / df
        return float(d)
    d = math.sqrt(goal / c1)
    for _ in range(4):
        d2 = d * d
        f = d2 * (c1 + d2 * c2) - goal
        df = d * (2.0 * c1 + 4.0 * d2 * c2)
        d -= f / df
    return float(d)


def isopower_threshold(
    reference: str, target: str, dprime: float = 1.0, dim: int = 1
) -> float | None:
    """Return the noise ratio giving equal power at a fixed reference d-prime.

    The comparison uses a common trial count, significance level and nonempty
    one-sided rejection region. Protocols with different guessing rates have
    no common threshold under this definition. Comparisons across protocol
    families warn because, at a shared guessing rate, the equal-power ratio
    tends to zero or diverges near zero d-prime, depending on direction.
    """
    return _isopower_threshold(reference, target, dprime, dim, warn_cross_family=True)


def _isopower_threshold(
    reference: str, target: str, dprime: float, dim: int, *, warn_cross_family: bool
) -> float | None:
    ref, tgt = _protocol(reference), _protocol(target)
    validate_dim(dim, ref)
    validate_dim(dim, tgt)
    if not isinstance(dprime, Real) or isinstance(dprime, bool) or not 0 < dprime <= 8:
        raise ValueError("dprime must be finite and in (0, 8]")
    if warn_cross_family and _mixes_protocol_families((ref, tgt)):
        warnings.warn(
            _CROSS_FAMILY_MESSAGE
            + " At the same guessing rate, the equal-power noise ratio diverges "
            "as d-prime approaches zero for an unspecified reference and tends "
            "to zero in the reverse comparison.",
            UserWarning,
            stacklevel=3,
        )
    pg = p_guess(ref)
    if pg != p_guess(tgt):
        return None
    if ref == tgt:
        return 1.0
    if dprime <= 1e-10:
        ref_order, ref_eff = _efficacy(ref, dim)
        tgt_order, tgt_eff = _efficacy(tgt, dim)
        if ref_order == tgt_order:
            return float((tgt_eff / ref_eff) ** (1.0 / tgt_order))
        if ref_order == 2 and tgt_order == 1:
            return float((tgt_eff / ref_eff) / dprime)
        return float(math.sqrt(tgt_eff / ref_eff) * math.sqrt(dprime))
    gain_ref = _chance_gain(dprime, ref, dim)
    if gain_ref <= 0.5 * (1.0 - pg):
        small_cap = _chance_gain(2e-3, tgt, dim)
        if gain_ref <= small_cap:
            return dprime / _invert_small_gain(gain_ref, tgt, dim)
        if _chance_gain(8.0, tgt, dim) < gain_ref:
            raise ValueError(
                "Matched target d-prime exceeds the calibrated [0, 8] domain"
            )
        log_d = optimize.brentq(
            lambda u: _chance_gain(math.exp(u), tgt, dim) - gain_ref,
            math.log(2e-3),
            math.log(8.0),
            xtol=1e-14,
        )
        return dprime / math.exp(log_d)
    goal = float(log1m_psi(dprime, ref, dim))

    def difference(d: float) -> float:
        return float(log1m_psi(d, tgt, dim)) - goal

    if difference(8.0) > 0.0:
        raise ValueError("Matched target d-prime exceeds the calibrated [0, 8] domain")
    return dprime / optimize.brentq(difference, 0.0, 8.0, xtol=1e-14)


@dataclass(frozen=True)
class ProtocolNoiseResult:
    """Posterior noise of the target protocol relative to the reference."""

    reference: str
    target: str
    dim: int
    studies: tuple[tuple[int, int, int, int], ...]
    ratio_bounds: tuple[float, float]
    hdi_prob: float
    mean: float
    sd: float
    median: float
    effect_ratio_mean: float
    effect_ratio_sd: float
    effect_ratio_median: float
    log_marginal_likelihood: float
    u_grid: FloatArray = field(repr=False)
    u_weights: FloatArray = field(repr=False)
    u_log_pdf: FloatArray = field(repr=False)
    r_grid: FloatArray = field(repr=False)
    r_pdf: FloatArray = field(repr=False)
    dprime_prior: Prior
    log_ratio_prior: Prior
    _cdf_grid: FloatArray = field(repr=False)
    _cdf_pdf: FloatArray = field(repr=False)
    _cdf: FloatArray = field(repr=False)
    _log_posterior: Callable[[float], float] = field(repr=False, compare=False)
    _mode: float = field(repr=False)

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state.pop("_log_posterior", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        lo, hi = map(math.log, self.ratio_bounds)
        log_post, _ = _paired_log_posterior(
            self.studies,
            self.reference,
            self.target,
            self.dim,
            self.dprime_prior,
            self.log_ratio_prior,
            lo,
            hi,
        )
        object.__setattr__(self, "_log_posterior", log_post)

    def _quantile(self, probability: float) -> float:
        return float(
            _invert_cdf_hermite(probability, self._cdf_grid, self._cdf_pdf, self._cdf)
        )

    def hdi(self, prob: float | None = None) -> tuple[float, float]:
        """Shortest contiguous credible interval for the noise ratio."""
        r = np.exp(self._cdf_grid)
        return _hdi_from_grid(
            r, self._cdf_pdf / r, self._cdf, self.hdi_prob if prob is None else prob
        )

    def effect_ratio_hdi(self, prob: float | None = None) -> tuple[float, float]:
        """Shortest contiguous credible interval for the reciprocal noise ratio."""
        c = np.exp(-self._cdf_grid[::-1])
        return _hdi_from_grid(
            c,
            self._cdf_pdf[::-1] / c,
            1 - self._cdf[::-1],
            self.hdi_prob if prob is None else prob,
        )

    def prob_noise_below(self, threshold: float) -> float:
        """Posterior probability that the noise ratio is below a cutoff."""
        if (
            not isinstance(threshold, Real)
            or isinstance(threshold, bool)
            or not (0 < threshold < math.inf)
        ):
            raise ValueError("threshold must be positive and finite")
        return float(
            _interp_cdf_hermite(
                math.log(threshold), self._cdf_grid, self._cdf_pdf, self._cdf
            )
        )

    def prob_noise_above(self, threshold: float) -> float:
        """Posterior probability that the noise ratio is above a cutoff."""
        self.prob_noise_below(threshold)
        return float(
            _interp_cdf_hermite(
                -math.log(threshold),
                -self._cdf_grid[::-1],
                self._cdf_pdf[::-1],
                1 - self._cdf[::-1],
            )
        )

    def isopower_threshold(self, dprime: float = 1.0) -> float | None:
        return _isopower_threshold(
            self.reference, self.target, dprime, self.dim, warn_cross_family=False
        )

    def prob_target_more_powerful(self, dprime: float = 1.0) -> float | None:
        threshold = self.isopower_threshold(dprime)
        return None if threshold is None else self.prob_noise_below(threshold)

    def asymptotic_isopower_limit(self) -> float | None:
        return asymptotic_isopower_limit(self.reference, self.target, self.dim)

    def summary(self) -> dict[str, object]:
        """Report posterior moments and intervals on both ratio scales."""
        return {
            "reference": self.reference,
            "target": self.target,
            "dim": self.dim,
            "mean": self.mean,
            "sd": self.sd,
            "median": self.median,
            "hdi": self.hdi(),
            "effect_ratio_mean": self.effect_ratio_mean,
            "effect_ratio_sd": self.effect_ratio_sd,
            "effect_ratio_median": self.effect_ratio_median,
            "effect_ratio_hdi": self.effect_ratio_hdi(),
            "log_marginal_likelihood": self.log_marginal_likelihood,
        }

    def interpret(self, dprime: float = 1.0) -> str:
        """Describe the noise estimate and its implications at a reference effect."""
        from sensbayes.interpret import _protocol_noise

        return _protocol_noise(self, dprime)


def _paired_counts(
    studies: pd.DataFrame | Sequence[Sequence[int] | Mapping[str, int]],
) -> tuple[tuple[int, int, int, int], ...]:
    rows = (
        studies.to_dict(orient="records")
        if isinstance(studies, pd.DataFrame)
        else studies
    )
    parsed = []
    names = ("ref_correct", "ref_total", "target_correct", "target_total")
    for row in rows:
        if isinstance(row, Mapping):
            if any(name not in row for name in names):
                raise ValueError(
                    "Paired studies need ref_correct, ref_total, "
                    "target_correct and target_total"
                )
            k, n, j, m = (row[name] for name in names)
        elif len(row) == 4:
            k, n, j, m = row
        else:
            raise ValueError("Each paired study needs four counts")
        parsed.append((*_counts(k, n), *_counts(j, m)))
    if not parsed:
        raise ValueError("Provide at least one paired study")
    return tuple(parsed)


def _validate_resolved_atoms(
    prior: Prior,
    lo: float,
    hi: float,
    label: str,
    base_edges: Sequence[float] | FloatArray = (),
) -> None:
    eps = float(np.finfo(float).eps)
    merged = _merge_edges([lo, hi, *base_edges, *_prior_panel_edges(prior, lo, hi)])
    if len(merged) < 2 or not bool(np.all(np.diff(merged) > 0)):
        raise ValueError(
            f"{label} contains an unresolved component at float64 resolution"
        )
    gx, gw = _composite_nodes(merged, _GL32_X, _GL32_W)
    log_gw = np.log(gw)
    for atom, _ in prior._atoms():
        a, b = atom._clip(lo, hi)
        if b <= a:
            continue
        if b - a <= 16.0 * eps * max(1.0, abs(a), abs(b)):
            raise ValueError(
                f"{label} contains an unresolved component at float64 resolution"
            )
        nodes = 0.5 * (a + b) + 0.5 * (b - a) * _GL32_X
        if not (a < nodes[0] and nodes[-1] < b and bool(np.all(np.diff(nodes) > 0))):
            raise ValueError(
                f"{label} contains an unresolved component at float64 resolution"
            )
        if atom.family != "uniform":
            loc = 0.0 if atom.family == "half_normal" else atom.loc
            center = min(max(loc, a), b)
            dist = abs(loc - center)
            eff_scale = (
                0.0
                if not math.isfinite(dist)
                else (
                    atom.scale
                    if dist <= atom.scale
                    else atom.scale * (atom.scale / dist)
                )
            )
            if not math.isfinite(eff_scale) or eff_scale <= 16.0 * eps * max(
                1.0, abs(center)
            ):
                raise ValueError(
                    f"{label} contains an unresolved component at float64 resolution"
                )
        z_m, rem_m = atom._interval_mass_parts(a, b)
        log_pdf = _cond_logpdf(atom, gx, a, b, z_m, rem_m)
        active = np.isfinite(log_pdf)
        if not bool(np.any(active)):
            raise ValueError(
                f"{label} contains an unresolved component at float64 resolution"
            )
        mass = float(np.exp(special.logsumexp(log_gw[active] + log_pdf[active])))
        if not math.isfinite(mass) or abs(mass - 1.0) > 1e-4:
            raise ValueError(
                f"{label} contains an unresolved component at float64 resolution"
            )


def _support_segments(prior: Prior, lo: float, hi: float) -> list[tuple[float, float]]:
    clipped = [
        (a, b) for atom, _ in prior._atoms() for a, b in [atom._clip(lo, hi)] if b > a
    ]
    if not clipped:
        return []
    eps = float(np.finfo(float).eps)
    pts = sorted({x for a, b in clipped for x in (a, b)})
    segments: list[tuple[float, float]] = []
    for left, right in zip(pts[:-1], pts[1:], strict=True):
        if right - left <= 16.0 * eps * max(1.0, abs(left), abs(right)):
            continue
        mid = 0.5 * (left + right)
        if any(a <= mid <= b for a, b in clipped):
            segments.append((left, right))
    return segments


def _cond_logpdf(
    prior: Prior, x: FloatArray, lo: float, hi: float, z_m: float, rem_m: float
) -> FloatArray:
    z_d, val = prior._density_parts(x, lo, hi)
    return np.asarray(val + _quadratic_difference(z_d, z_m) - rem_m)


def _peak_and_cuts(
    kernel: Callable[[float], float],
    lo: float,
    hi: float,
    seeds: Sequence[float],
    *,
    knots: Sequence[float] = (),
) -> tuple[float, list[float]]:
    eps = float(np.finfo(float).eps)
    candidates = sorted({lo, hi, 0.5 * (lo + hi), *(x for x in seeds if lo < x < hi)})
    values = [kernel(x) for x in candidates]
    finite = [i for i, v in enumerate(values) if math.isfinite(v)]
    if not finite:
        return 0.5 * (lo + hi), [lo, hi, *knots]
    j = max(finite, key=values.__getitem__)
    a, b = candidates[max(0, j - 1)], candidates[min(j + 1, len(candidates) - 1)]
    peak = candidates[j]
    value = values[j]
    if b - a > 16.0 * eps * max(1.0, abs(a), abs(b)):

        def neg_kernel(x: float) -> float:
            v = kernel(float(x))
            return -v if math.isfinite(v) else 1e300

        optimum = optimize.minimize_scalar(
            neg_kernel,
            bounds=(a, b),
            method="bounded",
            options={"xatol": 1e-13},
        )
        opt_x = float(optimum.x)
        opt_v = kernel(opt_x)
        if math.isfinite(opt_v) and opt_v > value:
            peak, value = opt_x, opt_v
    cuts = [peak]
    for endpoint in (lo, hi):
        for drop in (1.0, 4.0, 12.0, 36.0):

            def root(x: float) -> float:
                v = kernel(x)
                return v - value + drop if math.isfinite(v) else -1e300

            if endpoint != peak and root(endpoint) < 0:
                cuts.append(
                    optimize.brentq(root, *sorted((peak, endpoint)), xtol=1e-15)
                )
    return peak, [*cuts, *knots]


def _posterior_cdf(
    edges: FloatArray,
    x: FloatArray,
    w: FloatArray,
    pdf: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Include both one-sided density limits at every panel boundary."""
    panel_pdf = pdf.reshape(-1, 32)
    widths = np.diff(edges)
    mass = (w * pdf).reshape(-1, 32).sum(axis=1)
    cumulative = np.r_[0.0, np.cumsum(mass)]
    interior = cumulative[:-1, None] + (panel_pdf @ _Q32.T) * widths[:, None] / 2
    # Legendre interpolation at -1 and +1, reusing the GL nodes and weights.
    vander = np.polynomial.legendre.legvander(_GL32_X, 31)
    endpoint_rule = (_GL32_W[:, None] * vander) @ (
        (np.arange(32) + 0.5)[:, None]
        * np.column_stack(((-1) ** np.arange(32), np.ones(32)))
    )
    sides = np.maximum(0.0, panel_pdf @ endpoint_rule)
    grid = np.column_stack((edges[:-1], x.reshape(-1, 32), edges[1:])).ravel()
    density = np.column_stack((sides[:, 0], panel_pdf, sides[:, 1])).ravel()
    cdf = np.column_stack((cumulative[:-1], interior, cumulative[1:])).ravel()
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
    cdf[-1] = 1.0
    return grid, density, cdf


def _link_scalar(method: str, dim: int) -> Callable[[float], tuple[float, float]]:
    from sensbayes.grid import _DUMMY_COEFFS, _psi_1d_scalar
    from sensbayes.surrogates import (
        CHEBYSHEV_PROTOCOLS,
        PROTO_LOG_SURVIVAL,
        PROTOCOL_1D_CODES,
        get_surrogate_spec,
    )

    code = PROTOCOL_1D_CODES[method]
    args = (code, _DUMMY_COEFFS, 0.0, 8.0, p_guess(method), 1.0, 1.0)
    if dim > 1 or method in CHEBYSHEV_PROTOCOLS:
        spec = get_surrogate_spec(method, dim)
        args = (
            code if spec.log_q_max is None else PROTO_LOG_SURVIVAL,
            spec.coeffs,
            spec.domain_low,
            spec.domain_high,
            spec.p_guess,
            spec.p_max if spec.log_q_max is None else spec.log_q_max,
            spec.tail_rate,
        )
    return lambda d: _psi_1d_scalar(d, *args)


def _paired_log_posterior(
    rows: tuple[tuple[int, int, int, int], ...],
    ref: str,
    tgt: str,
    dim: int,
    dp: Prior,
    lp: Prior,
    lo: float,
    hi: float,
) -> tuple[Callable[[float], float], list[float]]:
    ref_link, tgt_link = _link_scalar(ref, dim), _link_scalar(tgt, dim)
    dp_edges = _prior_panel_edges(dp, 0.0, 8.0)
    inner = _merge_edges([*_D_EDGES, *dp_edges])
    dp_segments = _support_segments(dp, 0.0, 8.0)
    dp_z, dp_rem = dp._interval_mass_parts(0.0, 8.0)
    lp_z, lp_rem = lp._interval_mass_parts(lo, hi)
    unique = Counter(rows)

    def estimate(k: int, n: int, link: Callable[[float], tuple[float, float]]) -> float:
        if k / n <= link(0.0)[0]:
            return 0.0
        if k / n >= link(8.0)[0]:
            return 8.0
        goal = math.log1p(-k / n)
        return float(optimize.brentq(lambda d: link(d)[1] - goal, 0.0, 8.0, xtol=1e-14))

    modes = {
        (k, n, j, m): (estimate(k, n, ref_link), estimate(j, m, tgt_link))
        for k, n, j, m in unique
    }
    seeds = [math.log(a / b) for a, b in modes.values() if a > 0 and b > 0]

    @lru_cache(maxsize=4096)
    def log_post(u: float) -> float:
        log_prior = float(_cond_logpdf(lp, np.array([u]), lo, hi, lp_z, lp_rem)[0])
        if not math.isfinite(log_prior):
            return log_prior
        scale_ref, scale_tgt = math.exp(u / 2), math.exp(-u / 2)
        values = []
        for (k, n, j, m), multiplicity in unique.items():
            a, b = modes[k, n, j, m]

            def integrand(g: float) -> float:
                dp_val = float(
                    _cond_logpdf(dp, np.array([g]), 0.0, 8.0, dp_z, dp_rem)[0]
                )
                if not math.isfinite(dp_val):
                    return dp_val
                pr, qr = ref_link(g * scale_ref)
                pt, qt = tgt_link(g * scale_tgt)
                return dp_val + math.fsum(
                    (
                        k * math.log(pr) if k else 0.0,
                        (n - k) * qr if k < n else 0.0,
                        j * math.log(pt) if j else 0.0,
                        (m - j) * qt if j < m else 0.0,
                    )
                )

            all_cuts: list[float] = []
            for seg_lo, seg_hi in dp_segments:
                seg_seeds = [
                    x
                    for x in (a / scale_ref, b / scale_tgt, *dp_edges)
                    if seg_lo < x < seg_hi
                ]
                _, cuts = _peak_and_cuts(integrand, seg_lo, seg_hi, seg_seeds)
                all_cuts.extend(cuts)
            edges = _merge_edges([*inner, *all_cuts])
            g, w = _composite_nodes(edges, _GL32_X, _GL32_W)
            ll_grid = _study_log_kernel(g * scale_ref, k, n, ref, dim)
            ll_grid += _study_log_kernel(g * scale_tgt, j, m, tgt, dim)
            dp_log = _cond_logpdf(dp, g, 0.0, 8.0, dp_z, dp_rem)
            integral = special.logsumexp(ll_grid + dp_log + np.log(w))
            values.append(multiplicity * float(integral))
        return log_prior + math.fsum(values)

    return log_post, seeds


def compare_protocols(
    studies: pd.DataFrame | Sequence[Sequence[int] | Mapping[str, int]],
    reference: str = "triangle",
    target: str = "tetrad",
    *,
    dprime_prior: Prior | None = None,
    log_ratio_prior: Prior | None = None,
    ratio_bounds: tuple[float, float] = (0.25, 4.0),
    dim: int = 1,
    hdi_prob: float = 0.95,
) -> ProtocolNoiseResult:
    """Calibrate a shared noise ratio from paired tests of the same products.

    Each row contains reference correct and total counts followed by target
    correct and total counts. Responses are conditionally independent given a
    pair-specific geometric-mean d-prime and a common noise ratio. Mixing
    unspecified and specified-direction protocols emits a warning.
    """
    ref, tgt = _protocol(reference), _protocol(target)
    dim = validate_dim(dim, ref)
    validate_dim(dim, tgt)
    if ref == tgt:
        raise ValueError("reference and target must be distinct protocols")
    rows = _paired_counts(studies)
    if _mixes_protocol_families((ref, tgt)):
        warnings.warn(_CROSS_FAMILY_MESSAGE, UserWarning, stacklevel=2)
    if not 0 < hdi_prob < 1:
        raise ValueError("hdi_prob must lie strictly between zero and one")
    if len(ratio_bounds) != 2 or not all(
        isinstance(r, Real) and not isinstance(r, bool) and 0 < r < math.inf
        for r in ratio_bounds
    ):
        raise ValueError("ratio_bounds must contain two positive finite ratios")
    low, high = map(float, ratio_bounds)
    lo, hi = math.log(low), math.log(high)
    if lo >= hi or any(
        v <= 0 or not math.isfinite(8 * v) for v in (low, high, 1 / low, 1 / high)
    ):
        raise ValueError(
            "ratio_bounds must be ordered with representable transfer scales"
        )
    dp = Prior.half_normal() if dprime_prior is None else dprime_prior
    lp = Prior.normal(0.0, 0.5) if log_ratio_prior is None else log_ratio_prior
    dp._check_prior_role("dprime_prior")
    lp._check_prior_role("log_ratio_prior")
    if not dp.is_nonnegative or not math.isfinite(dp._log_mass_inside(0.0, 8.0)):
        raise ValueError(
            "dprime_prior must be nonnegative with positive mass on [0, 8]"
        )
    if not math.isfinite(lp._log_mass_inside(lo, hi)):
        raise ValueError("log_ratio_prior must have positive mass within ratio_bounds")
    _validate_resolved_atoms(dp, 0.0, 8.0, "dprime_prior", _D_EDGES)
    _validate_resolved_atoms(lp, lo, hi, "log_ratio_prior", np.linspace(lo, hi, 17))
    if not _support_segments(dp, 0.0, 8.0):
        raise ValueError("dprime_prior support on [0, 8] is unresolved at float64")
    lp_segments = _support_segments(lp, lo, hi)
    if not lp_segments:
        raise ValueError("ratio_bounds are unresolved at float64 resolution")

    log_post, seeds = _paired_log_posterior(rows, ref, tgt, dim, dp, lp, lo, hi)
    lp_edges = _prior_panel_edges(lp, lo, hi)
    base = [*np.linspace(lo, hi, 17), *lp_edges]
    all_cuts: list[float] = []
    mode = lp_segments[0][0]
    best_peak = -math.inf
    for seg_lo, seg_hi in lp_segments:
        seg_grid = _merge_edges(
            [
                seg_lo,
                seg_hi,
                *np.linspace(seg_lo, seg_hi, 9),
                *(x for x in (*lp_edges, *seeds) if seg_lo < x < seg_hi),
            ]
        )
        seg_centers = (seg_grid[1:] + seg_grid[:-1]) / 2
        seg_mode, seg_cuts = _peak_and_cuts(
            log_post, seg_lo, seg_hi, [*seg_grid, *seg_centers]
        )
        all_cuts.extend(seg_cuts)
        seg_val = log_post(seg_mode)
        if math.isfinite(seg_val) and seg_val > best_peak:
            mode, best_peak = seg_mode, seg_val
    edges = _merge_edges([*base, *all_cuts])
    if len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("ratio_bounds are unresolved at float64 resolution")
    u, w = _composite_nodes(edges, _GL32_X, _GL32_W)
    log_density = np.array([log_post(float(v)) for v in u])
    peak = log_post(mode)
    log_norm = special.logsumexp(log_density - peak + np.log(w))
    log_pdf = log_density - peak - log_norm
    pdf = np.exp(log_pdf)
    mass = w * pdf
    mass /= mass.sum()
    grid, density, cdf = _posterior_cdf(edges, u, w, pdf)
    median_u = float(_invert_cdf_hermite(0.5, grid, density, cdf))
    r, c = np.exp(u), np.exp(-u)
    r_mean, c_mean = float(mass @ r), float(mass @ c)
    return ProtocolNoiseResult(
        ref,
        tgt,
        dim,
        rows,
        (low, high),
        hdi_prob,
        r_mean,
        float(np.linalg.norm(np.sqrt(mass) * (r - r_mean))),
        math.exp(median_u),
        c_mean,
        float(np.linalg.norm(np.sqrt(mass) * (c - c_mean))),
        math.exp(-median_u),
        math.fsum(
            [
                float(log_norm),
                peak,
                *(
                    value
                    for k, n, j, m in rows
                    for value in (_log_choose(n, k), _log_choose(m, j))
                ),
            ]
        ),
        u,
        w,
        log_pdf,
        r,
        pdf / r,
        dp,
        lp,
        grid,
        density,
        cdf,
        log_post,
        mode,
    )


def _noise_settings(
    sources: Mapping[str, int],
    target_method: str | None,
    noise: Literal["equal"] | Mapping[str, float] | ProtocolNoiseResult | None,
    dim: int,
) -> tuple[str | None, dict[str, float], dict[str, float]]:
    target = None if target_method is None else _protocol(target_method)
    if target is not None:
        validate_dim(dim, target)
    methods = set(sources)
    if isinstance(noise, ProtocolNoiseResult):
        if noise.dim != dim:
            raise ValueError("protocol_noise dim must match the historical dim")
        pair = {noise.reference, noise.target}
        target = noise.target if target is None else target
        if target not in pair or not methods <= pair:
            raise ValueError(
                "Historical and target protocols must be covered by protocol_noise"
            )
        weights = {noise.reference: 1.0, noise.target: noise.median}
    elif isinstance(noise, Mapping):
        weights = {}
        for key, value in noise.items():
            method = _protocol(key)
            validate_dim(dim, method)
            if method in weights:
                raise ValueError(f"Duplicate protocol_noise key {method!r}")
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not 0 < value < math.inf
            ):
                raise ValueError(
                    "protocol_noise values must be positive finite numbers"
                )
            weights[method] = float(value)
        if target is None:
            if len(methods) == 1 and set(weights) == methods:
                target = next(iter(methods))
            else:
                raise ValueError("Specify target_method for protocol_noise mappings")
    elif noise is None or noise == "equal":
        methods.update(() if target is None else (target,))
        return (
            target,
            dict.fromkeys(sorted(methods), 1.0),
            dict.fromkeys(sorted(methods), 1.0),
        )
    else:
        raise ValueError(
            'protocol_noise must be "equal", a mapping or a ProtocolNoiseResult'
        )
    assert target is not None
    methods.add(target)
    if not methods.issubset(weights):
        raise ValueError("protocol_noise must cover every source and target protocol")
    relative = {key: weights[key] / weights[target] for key in sorted(weights)}
    scales = {key: weights[target] / weights[key] for key in sorted(weights)}
    if any(
        value <= 0 or not math.isfinite(value)
        for value in (*relative.values(), *(8 * value for value in scales.values()))
    ):
        raise ValueError("protocol_noise implies unrepresentable transfer scales")
    if any(
        not math.isfinite(float(log1m_psi(8.0 * scales[key], key, dim)))
        for key in methods
    ):
        raise ValueError("protocol_noise produces an unresolved likelihood on [0, 8]")
    return target, {key: relative[key] for key in sorted(methods)}, scales


def _calibration_rule(
    fit: ProtocolNoiseResult,
    order: int = 15,
    tail_order: int = 8,
) -> tuple[FloatArray, FloatArray]:
    lo, hi = map(math.log, fit.ratio_bounds)
    a, b = fit._quantile(0.0001), fit._quantile(0.9999)
    if b - a < 1e-9:
        return np.array([fit._mode]), np.array([1.0])
    edges = _merge_edges(
        [lo, a, b, hi, *_prior_panel_edges(fit.log_ratio_prior, lo, hi)]
    )
    rules = {n: _historical_rule(n)[:2] for n in {order, tail_order}}
    nodes: list[float] = []
    weights: list[float] = []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if right <= left:
            continue
        rule = rules[order if left >= a and right <= b else tail_order]
        x, w = _composite_nodes(np.array([left, right]), *rule)
        nodes.extend(x)
        weights.extend(w)
    u = np.array(nodes)
    logs = np.array([fit._log_posterior(float(v)) for v in u])
    logs = logs - np.max(logs) + np.log(weights)
    mass = np.exp(logs - special.logsumexp(logs))
    live = mass >= 1e-10
    return u[live], mass[live] / mass[live].sum()


def _marginal_hyper_summary(
    fits: Sequence[_HyperFit],
    mixture: FloatArray,
    name: Literal["mu", "sigma"],
) -> dict[str, float | tuple[float, float]]:
    axes = [fit.mu_axis if name == "mu" else fit.sigma_axis for fit in fits]
    masses = [
        fit.posterior.reshape(len(fit.mu_axis.x), len(fit.sigma_axis.x)).sum(
            axis=1 if name == "mu" else 0
        )
        for fit in fits
    ]
    mean = math.fsum(
        weight * float(mass @ axis.x)
        for axis, mass, weight in zip(axes, masses, mixture, strict=True)
    )
    variance = math.fsum(
        weight * float(mass @ (axis.x - mean) ** 2)
        for axis, mass, weight in zip(axes, masses, mixture, strict=True)
    )
    cdfs = [
        _spectral_cdf(axis.x, axis.w, mass / axis.w, axis.order, axis.lo, axis.hi)
        for axis, mass in zip(axes, masses, strict=True)
    ]
    merged = np.unique(np.concatenate([axis.edges for axis in axes]))

    def probability(x: float) -> float:
        return math.fsum(
            w * _interp_cdf_hermite(x, *cdf)
            for cdf, w in zip(cdfs, mixture, strict=True)
        )

    cumulative = [probability(float(edge)) for edge in merged]

    def quantile(prob: float) -> float:
        index = int(np.searchsorted(cumulative, prob))
        return float(
            optimize.brentq(
                lambda x: probability(x) - prob,
                float(merged[index - 1]),
                float(merged[index]),
                xtol=1e-13,
            )
        )

    return {
        "mean": mean,
        "sd": math.sqrt(variance),
        "ci_95": (quantile(0.025), quantile(0.975)),
    }


def _uncertain_transfer(
    rows: tuple[Study, ...],
    mu: Prior,
    sigma: Prior,
    dim: int,
    calibration: ProtocolNoiseResult,
    target: str | None,
    max_components: int,
    tol: float,
    *,
    order: int = 15,
    tail_order: int = 8,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    tuple[Prior, float],
    dict[str, dict[str, float | tuple[float, float]]],
    float,
]:
    u, mass = _calibration_rule(calibration, order, tail_order)
    fits = []
    for value in u:
        mapping = (
            {calibration.reference: math.exp(value), calibration.target: 1.0}
            if target == calibration.target
            else {calibration.reference: 1.0, calibration.target: math.exp(-value)}
        )
        fits.append(_fit_hyperposterior(rows, mu, sigma, dim=dim, scales=mapping))
    all_edges = _merge_edges([float(x) for fit in fits for x in fit.edges])
    thinned = [float(all_edges[0])]
    for edge in all_edges[1:-1]:
        if edge - thinned[-1] >= 0.02:
            thinned.append(float(edge))
    thinned.append(float(all_edges[-1]))
    edges = _merge_edges([*_D_EDGES, *thinned])
    d, w = _composite_nodes(edges, _GL32_X, _GL32_W)

    def pdf_on(x: FloatArray, fit: _HyperFit) -> FloatArray:
        return _predictive_density(x, fit.mu, fit.sigma, fit.posterior, fit.correction)

    # Each node is normalized before mixing, so archive outcomes cannot move
    # the calibration weights.
    pdf = np.zeros_like(d)
    normalizers = []
    for weight, fit in zip(mass, fits, strict=True):
        conditional = pdf_on(d, fit)
        norm = float(w @ conditional)
        normalizers.append(norm)
        pdf += (weight / norm) * conditional

    def joint_density(x: FloatArray) -> FloatArray:
        out = np.zeros_like(x)
        for weight, fit, norm in zip(mass, fits, normalizers, strict=True):
            out += (weight / norm) * pdf_on(x, fit)
        return out

    mixture = _fit_predictive_mixture(d, w * pdf, joint_density, max_components, tol)
    hyper = {
        "mu": _marginal_hyper_summary(fits, mass, "mu"),
        "sigma": _marginal_hyper_summary(fits, mass, "sigma"),
    }
    return d, w, pdf, mixture, hyper, max(fit.error for fit in fits)
