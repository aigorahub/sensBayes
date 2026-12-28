"""Unified result container for Tier 1 exact quadrature and Tier 2 MCMC fits."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import NDArray

from sensbayes.surrogates import _dimension_metadata


def _hdi_from_samples(
    samples: NDArray[np.float64], prob: float = 0.95
) -> tuple[float, float]:
    """Return the shortest Chen–Shao empirical interval, as in ArviZ.

    Compare order statistics separated by floor(prob * n) indices, bounded
    by 1 and n - 1 for n >= 2. For small samples where that index gap spans
    the draws, the interval is [min, max].
    """
    if not (0.0 < prob < 1.0):
        raise ValueError("prob must be strictly between 0 and 1")
    x = np.sort(np.asarray(samples, dtype=np.float64).ravel())
    n = len(x)
    if n < 2:
        val = float(x[0]) if n == 1 else math.nan
        return (val, val)
    interval_idx_inc = int(math.floor(prob * n))
    interval_idx_inc = min(max(interval_idx_inc, 1), n - 1)
    n_intervals = n - interval_idx_inc
    widths = x[interval_idx_inc:] - x[:n_intervals]
    best = int(np.argmin(widths))
    return (float(x[best]), float(x[best + interval_idx_inc]))


@njit(cache=True)
def _bisect_right(arr: NDArray[np.float64], val: float) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _interp_cdf_hermite(
    x_val: float,
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
) -> float:
    """Evaluate smooth CDF via cubic Hermite interpolation with exact pdf=F'."""
    n = len(grid)
    if x_val <= grid[0]:
        return 0.0
    if x_val >= grid[n - 1]:
        return 1.0
    idx = _bisect_right(grid, x_val) - 1
    if idx < 0:
        idx = 0
    elif idx > n - 2:
        idx = n - 2
    x0 = grid[idx]
    x1 = grid[idx + 1]
    h = x1 - x0
    if h <= 0.0:
        return float(cdf[idx])
    t = (x_val - x0) / h
    t2 = t * t
    t3 = t2 * t
    val = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * cdf[idx]
        + (t3 - 2.0 * t2 + t) * h * pdf[idx]
        + (-2.0 * t3 + 3.0 * t2) * cdf[idx + 1]
        + (t3 - t2) * h * pdf[idx + 1]
    )
    lo_c = cdf[idx]
    hi_c = cdf[idx + 1]
    if val < lo_c:
        return float(lo_c)
    if val > hi_c:
        return float(hi_c)
    return float(val)


@njit(cache=True)
def _invert_cdf_and_pdf_hermite(
    target_p: float,
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
) -> tuple[float, float]:
    """Invert smooth CDF via cubic Hermite Newton steps, returning (x, f(x))."""
    n = len(grid)
    if target_p <= 0.0:
        return grid[0], pdf[0]
    if target_p >= 1.0:
        return grid[n - 1], pdf[n - 1]
    idx = _bisect_right(cdf, target_p) - 1
    if idx < 0:
        idx = 0
    elif idx > n - 2:
        idx = n - 2
    x0 = grid[idx]
    x1 = grid[idx + 1]
    f0 = cdf[idx]
    f1 = cdf[idx + 1]
    d0 = pdf[idx]
    d1 = pdf[idx + 1]
    h = x1 - x0
    if h <= 0.0 or f1 <= f0:
        return x0, d0

    t_lo = 0.0
    t_hi = 1.0
    t = (target_p - f0) / (f1 - f0)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    deriv = h * 0.5 * (d0 + d1)
    for _ in range(14):
        t2 = t * t
        t3 = t2 * t
        val = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * f0
            + (t3 - 2.0 * t2 + t) * h * d0
            + (-2.0 * t3 + 3.0 * t2) * f1
            + (t3 - t2) * h * d1
        )
        deriv = (
            (6.0 * t2 - 6.0 * t) * f0
            + (3.0 * t2 - 4.0 * t + 1.0) * h * d0
            + (-6.0 * t2 + 6.0 * t) * f1
            + (3.0 * t2 - 2.0 * t) * h * d1
        )
        err = val - target_p
        if abs(err) < 1e-13:
            break
        if err < 0.0:
            t_lo = t
        else:
            t_hi = t
        if deriv > 1e-15:
            t_new = t - err / deriv
            if t_lo < t_new < t_hi:
                t = t_new
            else:
                t = 0.5 * (t_lo + t_hi)
        else:
            t = 0.5 * (t_lo + t_hi)
    return x0 + t * h, deriv / h


@njit(cache=True)
def _invert_cdf_hermite(
    target_p: float,
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
) -> float:
    """Invert smooth CDF via safeguarded cubic Hermite Newton steps (4th-order)."""
    x_val, _ = _invert_cdf_and_pdf_hermite(target_p, grid, pdf, cdf)
    return x_val


@njit(cache=True)
def _one_sided_inverse(
    probability: float,
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
    right: bool,
) -> tuple[float, float]:
    index = (
        np.searchsorted(cdf, probability, side="right") - 1
        if right
        else np.searchsorted(cdf, probability, side="left")
    )
    if 0 <= index < len(cdf) and cdf[index] == probability:
        return grid[index], pdf[index]
    return _invert_cdf_and_pdf_hermite(probability, grid, pdf, cdf)


@njit(cache=True)
def _hdi_candidate(
    p: float,
    prob: float,
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
) -> tuple[float, float, float]:
    upper_p = p + prob
    if upper_p <= p:
        raise ValueError("HDI probability is below float64 CDF resolution")
    lo, f_lo = _one_sided_inverse(p, grid, pdf, cdf, True)
    hi, f_hi = _one_sided_inverse(upper_p, grid, pdf, cdf, False)
    if hi <= lo or not math.isfinite(hi - lo):
        raise ValueError("HDI endpoints are unresolved at float64 resolution")
    return lo, hi, f_hi - f_lo


@njit(cache=True)
def _hdi_from_grid_njit(
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
    prob: float,
) -> tuple[float, float]:
    """Minimize contiguous width across all support knots and stationary candidates."""
    last = 1.0 - prob
    if last == 1.0:
        raise ValueError("HDI probability is below float64 CDF resolution")
    # The atomic solver encodes sub-ULP mass at its lower support endpoint.
    if (
        len(grid) == 3
        and cdf[0] == 0.0
        and cdf[1] == cdf[2] == 1.0
        and pdf[0] > 0.0
        and pdf[1] == pdf[2] == 0.0
        and grid[1] > grid[0]
    ):
        midpoint = grid[0] + 0.5 * (grid[1] - grid[0])
        if midpoint == grid[0] or midpoint == grid[1]:
            return grid[0], grid[0]
    # A single rise and fall permits one density balance. A second rise
    # (including an interior support gap) needs the global search below.
    tolerance = 1e-10 * np.max(pdf)
    falling = False
    single_peak = True
    for i in range(1, len(pdf)):
        change = pdf[i] - pdf[i - 1]
        if cdf[i] == cdf[i - 1] and 0.0 < cdf[i] < 1.0:
            if grid[i] == grid[i - 1]:
                gap_or_jump = change != 0.0
            else:
                gap_or_jump = 1e-12 < cdf[i] < 1 - 1e-12 or pdf[i] == pdf[i - 1] == 0
            if gap_or_jump:
                single_peak = False
                break
        if change < -tolerance:
            falling = True
        elif change > tolerance and falling:
            single_peak = False
            break
    if single_peak:
        lower, upper, left_sign = _hdi_candidate(0.0, prob, grid, pdf, cdf)
        if left_sign < -tolerance:
            return lower, upper
        # An equal-density shoulder can hide a shorter interval elsewhere.
        if left_sign > tolerance:
            lower, upper, right_sign = _hdi_candidate(last, prob, grid, pdf, cdf)
            if right_sign > tolerance:
                return lower, upper
            if right_sign < -tolerance:
                a, b = 0.0, last
                for _ in range(48):
                    mid = (a + b) * 0.5
                    lower, upper, sign = _hdi_candidate(mid, prob, grid, pdf, cdf)
                    if sign > 0.0:
                        a = mid
                    else:
                        b = mid
                return lower, upper
    knots = np.sort(
        np.concatenate(
            (
                np.linspace(0.0, last, 257),
                np.minimum(cdf, last),
                np.maximum(cdf - prob, 0.0),
            )
        )
    )
    count = 1
    for i in range(1, len(knots)):
        if knots[i] > knots[count - 1]:
            knots[count] = knots[i]
            count += 1
    knots = knots[:count]
    previous = knots[0]
    best_lo, best_hi, sign = _hdi_candidate(previous, prob, grid, pdf, cdf)
    widths = np.full(len(knots), np.inf)
    widths[0] = best_hi - best_lo
    eps = np.finfo(np.float64).eps
    for i in range(1, len(knots)):
        point = knots[i]
        lo, hi, value = _hdi_candidate(point, prob, grid, pdf, cdf)
        widths[i] = hi - lo
        # Keep the first position when intervals are equally short to float precision.
        rounding = 4 * eps * max(abs(lo), abs(hi), abs(best_lo), abs(best_hi))
        if widths[i] + rounding < best_hi - best_lo:
            best_lo, best_hi = lo, hi
        if sign * value < 0:
            a, b = previous, point
            for _ in range(48):
                mid = (a + b) * 0.5
                lo, hi, g = _hdi_candidate(mid, prob, grid, pdf, cdf)
                if g * sign > 0:
                    a = mid
                else:
                    b = mid
            if hi - lo + 1e-13 < best_hi - best_lo:
                best_lo, best_hi = lo, hi
        previous, sign = point, value

    # Refine the best knot neighborhoods even when a pair of roots does not
    # change the sign across its enclosing bracket.
    for _ in range(min(4, count)):
        i = int(np.argmin(widths))
        widths[i] = np.inf
        a, b = knots[max(i - 1, 0)], knots[min(i + 1, len(knots) - 1)]
        for _ in range(32):
            left = a + (b - a) * 0.3819660112501051
            right = b - (b - a) * 0.3819660112501051
            x1, y1, _ = _hdi_candidate(left, prob, grid, pdf, cdf)
            x2, y2, _ = _hdi_candidate(right, prob, grid, pdf, cdf)
            if y1 - x1 < y2 - x2:
                b, lo, hi = right, x1, y1
            else:
                a, lo, hi = left, x2, y2
            if hi - lo + 1e-13 < best_hi - best_lo:
                best_lo, best_hi = lo, hi
    return best_lo, best_hi


def _hdi_from_grid(
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
    prob: float = 0.95,
) -> tuple[float, float]:
    """Compute exact continuous HDI by solving f(F^{-1}(p + prob)) = f(F^{-1}(p))."""
    if not (0.0 < prob < 1.0):
        raise ValueError("prob must be strictly between 0 and 1")
    lo, hi = _hdi_from_grid_njit(grid, pdf, cdf, float(prob))
    return (float(lo), float(hi))


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/pandas objects to JSON-serializable primitives."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _result_repr(result: Any, metadata: dict[str, int | str]) -> str:
    parts = [f"{f.name}={getattr(result, f.name)!r}" for f in fields(result) if f.repr]
    parts.extend(f"{key}={value!r}" for key, value in metadata.items())
    return f"{type(result).__name__}({', '.join(parts)})"


@dataclass
class BayesDiscrimResult:
    """Unified Bayesian sensory discrimination result (Tier 1 or Tier 2 MCMC).

    For Tier 1 unreplicated fits, ``summary()``, ``hdi()``, ``prob_similar()``,
    and ``prob_different()`` operate on ``d_prime`` (plus ``tau`` in 2D summaries).

    For Tier 2 hierarchical fits:
    - ``mu_dprime`` is the latent pre-softplus location (NOT on the d' scale).
    - ``dprime_pop = softplus(mu_dprime)`` is population-median sensitivity on d'.
    - The default ``Normal(0, 1.5)`` prior allows ``dprime_pop`` below
      ``log(2)``. A nonnegative ``mu_prior`` imposes that lower bound.
    - ``prob_similar()``, ``prob_different()``, and ``hdi()`` default to
      ``param="dprime_pop"`` (selectable via ``param="mu_dprime"``, etc.).
    """

    protocol: str
    engine: str  # "grid", "pymc", "numpyro"
    mean: float
    median: float
    sd: float
    hdi_95: tuple[float, float]
    data: dict[str, Any]
    priors: dict[str, Any]
    # Tier 1 grid fields
    d_grid: NDArray[np.float64] | None = None
    d_weights: NDArray[np.float64] | None = None
    d_pdf: NDArray[np.float64] | None = None
    d_cdf: NDArray[np.float64] | None = None
    tau_summary: dict[str, float] | None = None
    # Tier 2 MCMC fields
    posterior_draws: dict[str, NDArray[np.float64]] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    inference_data: Any = None
    sampler: str | None = None
    mu_prior_is_nonnegative: bool = True
    default_hdi_prob: float = 0.95
    integration_bounds: dict[str, tuple[float, float]] | None = None
    panelist_labels: list[str] = field(default_factory=list)
    log_marginal_likelihood: float | None = None
    prior_component_weights: tuple[float, ...] | None = None
    posterior_component_weights: tuple[float, ...] | None = None
    tau_prior_component_weights: tuple[float, ...] | None = None
    tau_posterior_component_weights: tuple[float, ...] | None = None
    joint_prior_component_weights: NDArray[np.float64] | None = None
    joint_posterior_component_weights: NDArray[np.float64] | None = None
    _evidence_parts: tuple[float, float, float] | None = field(default=None, repr=False)
    _likelihood_anchor: float = field(default=0.0, repr=False)
    _marginal_components: tuple[tuple[float, BayesDiscrimResult], ...] = field(
        default=(), repr=False, compare=False
    )

    dim: int = field(default=1, repr=False)

    @property
    def is_hierarchical(self) -> bool:
        """Return True if this result came from a Tier 2 hierarchical MCMC fit."""
        return self.posterior_draws is not None

    def _resolve_param(self, param: str | None) -> str:
        if param is not None:
            return param
        return "dprime_pop" if self.is_hierarchical else "d_prime"

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the fit in plain English at the supplied action standard."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def _panelist_labels_for_count(self, count: int) -> list[str]:
        return self.panelist_labels or [str(i) for i in range(count)]

    def _get_draws_1d(self, param: str) -> NDArray[np.float64]:
        posterior = self.posterior_draws
        draws = posterior.get(param) if posterior is not None else None
        if draws is None and posterior is not None:
            prefix = "dprime_panelist["
            if param.startswith(prefix) and param.endswith("]"):
                panelists = posterior.get("dprime_panelist")
                if panelists is not None:
                    labels = self._panelist_labels_for_count(panelists.shape[-1])
                    label = param[len(prefix) : -1]
                    if label in labels:
                        draws = panelists[..., labels.index(label)]
        if draws is None:
            avail = list(posterior) if posterior else ["d_prime"]
            raise KeyError(f"Unknown parameter {param!r}. Available: {avail}")
        arr = np.asarray(draws, dtype=np.float64)
        if arr.ndim > 2:
            raise ValueError(
                f"Parameter {param!r} is vector-valued with shape {arr.shape}; "
                "extract scalar elements or use summary(include_panelists=True)."
            )
        return arr.ravel()

    def hdi(
        self, prob: float | None = None, param: str | None = None
    ) -> tuple[float, float]:
        """Compute the ``prob`` Highest Density Interval."""
        eff_prob = self.default_hdi_prob if prob is None else float(prob)
        target = self._resolve_param(param)
        if not self.is_hierarchical:
            if target != "d_prime":
                raise KeyError(
                    f"Tier 1 grid hdi() supports param='d_prime', got {target!r}"
                )
            if abs(eff_prob - 0.95) < 1e-12:
                return self.hdi_95
            assert (
                self.d_grid is not None
                and self.d_pdf is not None
                and self.d_cdf is not None
            )
            return _hdi_from_grid(self.d_grid, self.d_pdf, self.d_cdf, prob=eff_prob)
        return _hdi_from_samples(self._get_draws_1d(target), prob=eff_prob)

    def _probability_lower_bound(self, target: str) -> tuple[float, str]:
        bound = -math.inf
        bound_label = ""
        if not self.is_hierarchical and target == "d_prime" and self.d_grid is not None:
            bound = float(self.d_grid[0])
        elif target == "dprime_pop":
            bound = math.log(2.0) if self.mu_prior_is_nonnegative else 0.0
            if self.mu_prior_is_nonnegative:
                bound_label = "log(2)"
        elif (
            target.startswith("sigma_")
            or (target == "mu_dprime" and self.mu_prior_is_nonnegative)
            or (self.is_hierarchical and target.startswith("dprime_panelist["))
        ):
            bound = 0.0
        return bound, bound_label

    def _warn_probability_boundary(
        self, target: str, delta: float, relation: str
    ) -> None:
        bound, bound_label = self._probability_lower_bound(target)
        if delta <= bound:
            warnings.warn(
                f"delta={delta:g} is at or below the lower bound "
                f"{bound_label or f'{bound:g}'} for {target}. "
                f"P({target} {relation} delta | y) is structurally "
                f"{int(relation == '>')}.",
                UserWarning,
                stacklevel=3,
            )

    def _grid_probability_below(self, target: str, delta: float) -> float:
        if target != "d_prime":
            raise KeyError(f"Tier 1 grid probabilities support d_prime, got {target!r}")
        assert (
            self.d_grid is not None
            and self.d_pdf is not None
            and self.d_cdf is not None
        )
        if self._marginal_components:
            return math.fsum(
                weight * fit._grid_probability_below(target, delta)
                for weight, fit in self._marginal_components
            )
        return _interp_cdf_hermite(delta, self.d_grid, self.d_pdf, self.d_cdf)

    def prob_similar(self, delta: float, param: str | None = None) -> float:
        """Compute ``P(param < delta | y)``, warning at the lower support bound."""
        delta_f = float(delta)
        if not math.isfinite(delta_f):
            raise ValueError("delta must be finite")
        target = self._resolve_param(param)
        self._warn_probability_boundary(target, delta_f, "<")
        if not self.is_hierarchical:
            return self._grid_probability_below(target, delta_f)
        draws = self._get_draws_1d(target)
        return float(np.mean(draws < delta_f))

    def prob_different(self, delta: float = 0.0, param: str | None = None) -> float:
        """Compute ``P(param > delta | y)``, warning at the lower support bound."""
        delta_f = float(delta)
        if not math.isfinite(delta_f):
            raise ValueError("delta must be finite")
        target = self._resolve_param(param)
        self._warn_probability_boundary(target, delta_f, ">")
        if not self.is_hierarchical:
            return 1.0 - self._grid_probability_below(target, delta_f)
        draws = self._get_draws_1d(target)
        return float(np.mean(draws > delta_f))

    def summary(
        self, prob: float | None = None, include_panelists: bool = False
    ) -> pd.DataFrame:
        """Return a tidy summary DataFrame for posterior parameters."""
        eff_prob = self.default_hdi_prob if prob is None else float(prob)
        if not self.is_hierarchical:
            lo, hi = self.hdi(prob=eff_prob)
            rows: dict[str, dict[str, float]] = {
                "d_prime": {
                    "mean": self.mean,
                    "sd": self.sd,
                    "median": self.median,
                    "hdi_low": lo,
                    "hdi_high": hi,
                }
            }
            if self.tau_summary is not None:
                rows["tau"] = {
                    "mean": self.tau_summary["mean"],
                    "sd": self.tau_summary["sd"],
                    "median": self.tau_summary.get("median", math.nan),
                    "hdi_low": self.tau_summary.get("hdi_low", math.nan),
                    "hdi_high": self.tau_summary.get("hdi_high", math.nan),
                }
            frame = pd.DataFrame.from_dict(rows, orient="index")
            return (
                frame.assign(**_dimension_metadata(self.dim, (self.protocol,)))
                if self.dim > 1
                else frame
            )

        assert self.posterior_draws is not None
        rows = {}
        rhat_map = self.diagnostics.get("rhat", {})
        ess_b_map = self.diagnostics.get("ess_bulk", {})
        ess_t_map = self.diagnostics.get("ess_tail", {})
        mcse_m_map = self.diagnostics.get("mcse_mean", {})
        mcse_s_map = self.diagnostics.get("mcse_sd", {})

        scalar_keys = [
            k for k, v in self.posterior_draws.items() if np.asarray(v).ndim <= 2
        ]
        for key in scalar_keys:
            flat = np.asarray(self.posterior_draws[key], dtype=np.float64).ravel()
            lo, hi = _hdi_from_samples(flat, prob=eff_prob)
            rows[key] = {
                "mean": float(np.mean(flat)),
                "sd": float(np.std(flat, ddof=1)),
                "median": float(np.median(flat)),
                "hdi_low": lo,
                "hdi_high": hi,
                "rhat": float(rhat_map.get(key, math.nan)),
                "ess_bulk": float(ess_b_map.get(key, math.nan)),
                "ess_tail": float(ess_t_map.get(key, math.nan)),
                "mcse_mean": float(mcse_m_map.get(key, math.nan)),
                "mcse_sd": float(mcse_s_map.get(key, math.nan)),
            }

        if include_panelists and "dprime_panelist" in self.posterior_draws:
            dp = np.asarray(self.posterior_draws["dprime_panelist"], dtype=np.float64)
            n_p = dp.shape[-1]
            rhat_vec = rhat_map.get("dprime_panelist", None)
            ess_b_vec = ess_b_map.get("dprime_panelist", None)
            ess_t_vec = ess_t_map.get("dprime_panelist", None)
            mcse_mean_vec = mcse_m_map.get("dprime_panelist", None)
            mcse_sd_vec = mcse_s_map.get("dprime_panelist", None)
            labels = self._panelist_labels_for_count(n_p)
            for idx in range(n_p):
                flat = dp[..., idx].ravel()
                lo, hi = _hdi_from_samples(flat, prob=eff_prob)
                rows[f"dprime_panelist[{labels[idx]}]"] = {
                    "mean": float(np.mean(flat)),
                    "sd": float(np.std(flat, ddof=1)),
                    "median": float(np.median(flat)),
                    "hdi_low": lo,
                    "hdi_high": hi,
                    "rhat": float(rhat_vec[idx]) if rhat_vec is not None else math.nan,
                    "ess_bulk": float(ess_b_vec[idx])
                    if ess_b_vec is not None
                    else math.nan,
                    "ess_tail": float(ess_t_vec[idx])
                    if ess_t_vec is not None
                    else math.nan,
                    "mcse_mean": float(mcse_mean_vec[idx])
                    if mcse_mean_vec is not None
                    else math.nan,
                    "mcse_sd": float(mcse_sd_vec[idx])
                    if mcse_sd_vec is not None
                    else math.nan,
                }

        frame = pd.DataFrame.from_dict(rows, orient="index")
        if include_panelists and "dprime_panelist" in self.posterior_draws:
            frame["panelist_label"] = pd.Series(
                {f"dprime_panelist[{label}]": label for label in labels},
                dtype="string",
            )
        return (
            frame.assign(**_dimension_metadata(self.dim, (self.protocol,)))
            if self.dim > 1
            else frame
        )

    def to_arviz(self, n_draws: int = 4000, random_seed: int = 42) -> Any:
        """Return an ArviZ 1.x DataTree (lazy-imports ArviZ only on demand)."""
        if self.inference_data is not None:
            return self.inference_data
        try:
            import arviz as az
        except ImportError as exc:
            raise ImportError(
                "ArviZ is required for to_arviz(). Install a Bayesian extra with:\n"
                '  pip install "sensbayes[bayes-pymc]"\n'
                "or:\n"
                '  pip install "sensbayes[bayes-numpyro]"\n'
                "or from GitHub:\n"
                '  pip install "sensbayes[bayes] @ '
                'git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"'
            ) from exc

        if self.is_hierarchical:
            assert self.posterior_draws is not None
            return az.from_dict({"posterior": self.posterior_draws})

        assert self.d_grid is not None and self.d_cdf is not None
        rng = np.random.default_rng(random_seed)
        u = rng.uniform(0.0, 1.0, size=(1, n_draws))
        samples = np.interp(u, self.d_cdf, self.d_grid)
        return az.from_dict({"posterior": {"d_prime": samples}})

    def to_dict(self, prob: float | None = None) -> dict[str, Any]:
        """Serialize summary, diagnostics, priors, and metadata to a plain dict."""
        summary_df = self.summary(prob=prob)
        payload: dict[str, Any] = {
            "protocol": self.protocol,
            "engine": self.engine,
            "sampler": self.sampler,
            "is_hierarchical": self.is_hierarchical,
            "data": self.data,
            "priors": self.priors,
            "summary": summary_df.to_dict(orient="index"),
            "diagnostics": self.diagnostics,
        }
        if self.is_hierarchical:
            payload["panelist_labels"] = self.panelist_labels
        else:
            payload["integration_bounds"] = self.integration_bounds
            for name in (
                "log_marginal_likelihood",
                "prior_component_weights",
                "posterior_component_weights",
                "tau_prior_component_weights",
                "tau_posterior_component_weights",
                "joint_prior_component_weights",
                "joint_posterior_component_weights",
            ):
                payload[name] = getattr(self, name)
            payload["d_prime"] = {
                "mean": self.mean,
                "median": self.median,
                "sd": self.sd,
                "hdi_95": list(self.hdi_95),
            }
        if self.dim > 1:
            payload["dim"] = self.dim
        clean: dict[str, Any] = _to_jsonable(payload)
        return clean

    def to_json(self, indent: int = 2, prob: float | None = None) -> str:
        """Serialize this result to a clean JSON string."""
        return json.dumps(self.to_dict(prob=prob), indent=indent)

    def plot(
        self,
        rope: float | None = None,
        hdi_prob: float | None = None,
        param: str | None = None,
        title: str | None = None,
    ) -> Any:
        """Return a Plotly posterior density + HDI + ROPE figure."""
        from sensbayes.plots import plot_posterior

        eff_prob = self.default_hdi_prob if hdi_prob is None else float(hdi_prob)
        return plot_posterior(
            self, rope=rope, hdi_prob=eff_prob, param=param, title=title
        )

    def __repr__(self) -> str:
        return _result_repr(self, _dimension_metadata(self.dim, (self.protocol,)))

    def __str__(self) -> str:
        header = (
            f"BayesDiscrimResult(protocol={self.protocol!r}, engine={self.engine!r})"
        )
        if self.dim > 1:
            header += f" [dim={self.dim}]"
        if self.is_hierarchical:
            divergences = self.diagnostics.get("divergences")
            max_rhat = self.diagnostics.get("max_rhat", math.nan)
            header += f"\ndivergences={divergences}, max_rhat={max_rhat:.4f}"
        return (
            f"{header}\n{self.summary().to_string(float_format=lambda x: f'{x:.4f}')}"
        )
