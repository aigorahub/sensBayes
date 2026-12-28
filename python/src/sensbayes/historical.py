"""Bounded historical borrowing and design diagnostics on the sensory scale."""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from numbers import Integral
from typing import Literal, NamedTuple, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import optimize, special, stats

from sensbayes.grid import (
    _GL32_W,
    _GL32_X,
    _Q32,
    _legendre_integration_matrix,
    _log_choose,
    discrim_bayes,
)
from sensbayes.priors import (
    Prior,
    _composite_nodes,
    _merge_edges,
    _prior_panel_edges,
    _quadratic_difference,
)
from sensbayes.results import (
    BayesDiscrimResult,
    _hdi_from_grid,
    _invert_cdf_hermite,
    _result_repr,
)
from sensbayes.surrogates import (
    PROTOCOLS_1D,
    _dimension_metadata,
    log1m_psi,
    normalize_protocol,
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
_BASE_MU = Prior.truncated_normal(0, 2, -4, 8)
_BASE_SIG = Prior.truncated_normal(0, 1, 0.02, 4)


@dataclass(frozen=True)
class PriorESSResult:
    """Trial-equivalent prior size and whether the search ceiling was reached."""

    ess: float
    capped: bool
    n_max: int
    method: str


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

    def summary(self) -> dict[str, object]:
        """Summarize the fitted historical prior and its decision rule."""
        return {
            "map_summary": self.map_summary,
            "hyper_summary": self.hyper_summary,
            "robust_weight": self.robust_weight,
            "l1_error": self.l1_error,
            "max_mass_error": self.max_mass_error,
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
    return np.asarray(
        k * np.log(psi(d, method, dim)) + (n - k) * log1m_psi(d, method, dim)
    )


def _study_edges(
    studies: tuple[Study, ...], dim: int = 1
) -> tuple[FloatArray, list[float]]:
    edges = list(_D_EDGES)
    modes = []
    distinct = dict.fromkeys(studies)
    stencils: list[tuple[float, float]] = []
    for k, n, method in distinct:
        p0, p8 = psi([0.0, 8.0], method, dim)
        rate = k / n
        if rate <= p0:
            mode = 0.0
        elif rate >= p8:
            mode = 8.0
        else:
            mode = optimize.brentq(
                lambda d: float(psi(d, method, dim)) - rate, 0.0, 8.0, xtol=1e-13
            )
        modes.append(mode)
        derivative = np.diff(
            psi([max(0.0, mode - 1e-4), min(8.0, mode + 1e-4)], method, dim)
        )[0]
        se = math.sqrt(rate * (1 - rate) / n) * 2e-4 / max(float(derivative), 1e-20)
        if 0.0 < mode < 8.0 and se >= 0.08:
            continue
        center = float(_study_log_kernel(np.array([mode]), k, n, method, dim)[0])
        local = [mode]
        for endpoint in (0.0, 8.0):
            if endpoint == mode:
                continue
            for drop in (1.0, 4.0, 12.0, 36.0):

                def objective(d: float) -> float:
                    return float(
                        _study_log_kernel(np.array([d]), k, n, method, dim)[0]
                        - center
                        + drop
                    )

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
    x, w = _composite_nodes(_merge_edges(edges), *_historical_rule(order)[:2])
    log_w = np.log(w) + prior._log_kernel_on_interval(x, lo, hi)
    return _HyperAxis(x, w, log_w - special.logsumexp(log_w), order, lo, hi)


@lru_cache(maxsize=8)
def _historical_rule(order: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    return (
        (_GL32_X, _GL32_W, _Q32) if order == 32 else _legendre_integration_matrix(order)
    )


def _pooled_hyper_edges(
    counts: Counter[Study], dim: int = 1
) -> tuple[list[float], list[float]]:
    number = sum(counts.values())
    totals: dict[str, tuple[int, int]] = {}
    for (k, n, method), count in counts.items():
        old_k, old_n = totals.get(method, (0, 0))
        totals[method] = old_k + count * k, old_n + count * n

    def pooled(d: float) -> float:
        x = np.array([d])
        return sum(
            float(_study_log_kernel(x, k, n, m, dim)[0]) for m, (k, n) in totals.items()
        )

    optimum = optimize.minimize_scalar(
        lambda d: -pooled(d), bounds=(0, 8), method="bounded", options={"xatol": 1e-12}
    )
    center = max((0.0, float(optimum.x), 8.0), key=pooled)
    peak = pooled(center)

    def drop(d: float) -> float:
        return pooled(d) - peak + 2.0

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
) -> _HyperFit:
    counts = Counter(studies)
    unique = list(counts)
    edges, _ = _study_edges(tuple(unique), dim)
    mu_extra, sig_extra = _pooled_hyper_edges(counts, dim)
    mu = _hyper_axis(mu_prior, _MU_EDGES, mu_extra, order)
    sig = _hyper_axis(sig_prior, _SIG_EDGES, sig_extra, order)
    joint_mu = np.repeat(mu.x, len(sig.x))
    joint_sig = np.tile(sig.x, len(mu.x))
    d, dw = _composite_nodes(edges, *_historical_rule(d_order)[:2])
    log_dw = np.log(dw)
    basis = {
        method: (np.log(psi(d, method, dim)), log1m_psi(d, method, dim))
        for method in {row[2] for row in unique}
    }

    def likelihood(block: slice) -> tuple[FloatArray, FloatArray, FloatArray]:
        values = np.stack(
            [k * basis[m][0] + (n - k) * basis[m][1] for k, n, m in unique[block]]
        )
        values -= np.max(values, axis=1, keepdims=True)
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
    return _HyperFit(d, dw, density, joint_mu, joint_sig, posterior, mu, sig, error)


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
    mu: FloatArray,
    sig: FloatArray,
    hyper: FloatArray,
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
            density = _predictive_density(nodes, mu, sig, hyper, np.zeros_like(hyper))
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
) -> HistoricalPriorResult:
    """Fit a sensory MAP prior from historical counts and optional study protocols.

    All studies and subsequent analyses with this prior must use the same ``dim``.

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
    )
    for message in _historical_fit_messages(result, l1_tol):
        warnings.warn(message, UserWarning, stacklevel=2)
    return result


def _historical_fit_messages(
    result: HistoricalPriorResult, l1_tol: float = 0.01
) -> tuple[str, ...]:
    messages = []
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
    fit = _fit_hyperposterior(
        rows,
        _BASE_MU if mu_prior is None else mu_prior,
        _BASE_SIG if sigma_prior is None else sigma_prior,
        dim=dim,
    )
    d, w, pdf, mu, sig, hyper, mu_axis, sigma_axis, error = fit
    fitted, fit_error = _fit_predictive_mixture(
        d, w * pdf, mu, sig, hyper, max_components, l1_tol
    )
    joint_mass = hyper.reshape(len(mu_axis.x), len(sigma_axis.x))
    fitted = fitted._mark_historical(dim)
    prior = fitted
    if robust_weight:
        prior = Prior.mixture([fitted, vague], [1.0 - robust_weight, robust_weight])
    return HistoricalPriorResult(
        prior,
        fitted,
        vague,
        robust_weight,
        fit_error,
        {
            "mu": _hyper_summary(mu_axis, joint_mass.sum(axis=1)),
            "sigma": _hyper_summary(sigma_axis, joint_mass.sum(axis=0)),
        },
        _map_summary(d, w, pdf),
        d,
        pdf,
        rows,
        w,
        error,
        dim,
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
    """Match the prior variance to the first crossing in the reference design."""
    kind = _protocol(method)
    dim = validate_dim(dim, kind)
    prior._check_history_dim(dim)
    if (
        not isinstance(n_max, Integral)
        or isinstance(n_max, bool)
        or not 1 <= n_max <= 2000
    ):
        raise ValueError("n_max must be an integer between 1 and 2000")
    n_max = int(n_max)
    reference = Prior.half_normal() if reference_prior is None else reference_prior
    reference._check_history_dim(dim)
    x, (lp, lr) = _window_grid(prior, reference)
    p, r = np.exp(lp), np.exp(lr)
    mean = float(r @ x)
    centered = x - mean
    center2 = centered**2
    target = float(p @ (x - (p @ x)) ** 2)
    previous = float(r @ center2)
    value, capped = 0.0, False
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
            if average <= target:
                value = n - 1 + (previous - target) / (previous - average)
                capped = False
                break
            previous = average
    return PriorESSResult(value, capped, n_max, kind) if return_details else value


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
        historical = discrim_bayes(k, n, method=kind, dprime_prior=map_prior, dim=dim)
        vague = discrim_bayes(k, n, method=kind, dprime_prior=robust_prior, dim=dim)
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

    Omit ``dim`` to inherit the fitted historical dimension.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    k, n = _counts(correct, total)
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
    log_bf, pred, ratio = _conflict_diagnostics(
        history.map_prior, history.robust_component, k, n, kind, dim
    )
    bf = math.exp(log_bf) if log_bf <= math.log(np.finfo(float).max) else math.inf
    w = history.robust_weight
    posterior = float(special.expit(math.log(w) - math.log1p(-w) + ratio)) if w else 0.0
    level = (
        "strong"
        if pred < 0.05 or bf >= 3.0
        else "mild"
        if pred < 0.15 or bf >= 1.5
        else "none"
    )
    return PriorConflictResult(
        bf, log_bf, pred, w, posterior, posterior - w, level, kind, dim
    )
