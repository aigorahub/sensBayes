"""Dashboard calculations, plots and portable inputs without UI dependencies."""

from __future__ import annotations

import csv
import html
import importlib.util
import io
import math
import re
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from numbers import Integral, Real
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray
from scipy import optimize, special, stats

from sensbayes import (
    BayesDiscrimResult,
    BayesRankingResult,
    BayesRatingsResult,
    FrequentistRankingResult,
    FrequentistRatingsResult,
    Prior,
    assurance,
    discrim_bayes,
    ennis2013_table3,
    hierarchical_ranking_bayes,
    hierarchical_ratings_bayes,
    interpret,
    mckeon_gifts,
    ranking_bayes,
    ranking_mle,
    ratings_bayes,
    ratings_mle,
)
from sensbayes.assurance import (
    _build_prior_quadrature,
    _design_bounds,
    _eval_assurance_exact,
    _warn_disconnected,
)
from sensbayes.grid import _GL32_W, _GL32_X
from sensbayes.historical import (
    HistoricalPriorResult,
    PriorConflictResult,
    PriorESSResult,
    Study,
    _fit_historical_prior,
    _historical_fit_messages,
    prior_ess,
)
from sensbayes.priors import _composite_nodes, _merge_edges, _prior_panel_edges
from sensbayes.surrogates import log1m_psi, normalize_protocol, psi

_warning_lock = RLock()

PROTOCOLS_1D_LABELS = {
    "triangle": "Triangle",
    "tetrad": "Tetrad",
    "twoafc": "2-AFC",
    "threeafc": "3-AFC",
    "duotrio": "Duo-trio",
    "hexad": "Hexad",
}
PROTOCOLS_2D_LABELS = {
    "anota": "A-not-A",
    "samediff": "Same-different",
    "twoac": "2-AC",
}
TAB_TITLES = (
    "Compare",
    "A-not-A and similar",
    "Priors and protocols",
    "Sample size",
    "Panel",
    "Ratings",
    "Ranking",
)
COMPARE_PRESETS = {
    "Small panel": (12, 30),
    "Clear difference": (24, 30),
    "Large panel": (375, 1000),
    "All correct": (10, 10),
    "Below chance": (2, 20),
}
ACCENT = "#A34A38"
ACCENT_PALE = "#F1DDD7"
GREY = "#6B7B72"
MUTED = "#566660"
THRESHOLD = "#344840"
INK = "#1A2721"
PAGE = "#F7F6F2"
RULE = "#D9D4C7"
PRIOR_FAMILIES = ("HalfNormal", "Normal", "TruncatedNormal", "Uniform")
PRIOR_SENSITIVITY_PRESETS = {
    "HalfNormal(0.75)": Prior.half_normal(0.75),
    "HalfNormal(1.5)": Prior.half_normal(1.5),
    "HalfNormal(2.4)": Prior.half_normal(2.4),
    "Uniform(0, 8)": Prior.uniform(0, 8),
    "TruncatedNormal(1.5, 0.75)": Prior.truncated_normal(1.5, 0.75, 0),
}
GROUP_COLUMNS = ("session_id", "batch_id", "product_pair")
_REQUIRED_COLUMNS = {"correct", "total"}
_CSV_MAX_BYTES = 1_000_000
_INT32_MAX = 2_147_483_647
FloatArray = NDArray[np.float64]


def format_panel_preview(frame: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "panelist_id": "Panelist",
        "correct": "Correct",
        "total": "Total",
        "session_id": "Session",
        "batch_id": "Batch",
        "product_pair": "Product pair",
    }
    ordered = [
        col for col in ("panelist_id", "correct", "total") if col in frame.columns
    ]
    ordered.extend(col for col in frame.columns if col not in ordered)
    return frame[ordered].rename(columns=labels)


def bundled_datasets() -> dict[str, tuple[str, pd.DataFrame]]:
    """Return fresh, deterministic demonstration data shared with Shiny."""
    moderate = [7, 8, 6, 8, 7, 9, 6, 8, 9, 5, 7, 8, 7, 6, 9]
    chance = [5, 4, 6, 5, 3, 7, 4, 6, 5, 5, 6, 4]
    heterogeneity = [3, 8, 4, 9, 4, 7, 5, 8, 4, 9, 3, 7, 4, 8, 4, 9]

    def frame(counts: list[int], total: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "correct": counts,
                "total": total,
                "panelist_id": [f"P{i + 1:02d}" for i in range(len(counts))],
            }
        )

    high = frame(heterogeneity, 10)
    second = frame([k + (i % 3) - 1 for i, k in enumerate(heterogeneity)], 10)
    high["session_id"], second["session_id"] = "S1", "S2"
    return {
        "moderate_difference": ("triangle", frame(moderate, 12)),
        "chance_level": ("twoafc", frame(chance, 10)),
        "high_heterogeneity": ("tetrad", pd.concat([high, second], ignore_index=True)),
    }


def available_mcmc_backends() -> dict[str, tuple[str, str | None]]:
    requirements = {
        "PyMC (nutpie)": (("pymc", "nutpie", "arviz"), ("pymc", "nutpie")),
        "PyMC (NumPyro)": (("pymc", "numpyro", "jax", "arviz"), ("pymc", "numpyro")),
        "NumPyro": (("numpyro", "jax", "arviz"), ("numpyro", None)),
    }
    return {
        name: backend
        for name, (modules, backend) in requirements.items()
        if all(importlib.util.find_spec(module) is not None for module in modules)
    }


def build_prior(
    family: str,
    *,
    loc: float = 0,
    scale: float = 1.5,
    lower: float = 0,
    upper: float = math.inf,
) -> Prior:
    if family == "HalfNormal":
        return Prior.half_normal(scale)
    if family == "Normal":
        return Prior.normal(loc, scale)
    if family == "TruncatedNormal":
        return Prior.truncated_normal(loc, scale, lower, upper)
    if family == "Uniform":
        return Prior.uniform(lower, upper)
    raise ValueError(f"Unknown prior family {family!r}")


def _code(value: Any) -> str:
    if isinstance(value, Prior):
        return prior_code(value)
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)


def prior_code(prior: Prior) -> str:
    if prior.family == "mixture":
        components = ", ".join(prior_code(part) for part in prior.components)
        return f"Prior.mixture([{components}], {list(prior.weights)!r})"
    values = {
        "half_normal": (prior.scale,),
        "normal": (prior.loc, prior.scale),
        "truncated_normal": (prior.loc, prior.scale, prior.lower, prior.upper),
        "uniform": (prior.lower, prior.upper),
    }[prior.family]
    return f"Prior.{prior.family}({', '.join(map(_code, values))})"


def prior_density_on_bounds(
    points: FloatArray,
    prior: Prior,
    bounds: tuple[float, float],
) -> FloatArray:
    """Normalize the prior on the effective fit support."""
    lo, hi = max(bounds[0], prior.lower), min(bounds[1], prior.upper)
    if not lo < hi:
        raise ValueError("The prior has empty support on these bounds.")
    centered = prior._log_kernel_on_interval(points, lo, hi)
    if prior.family == "mixture":
        edges = _merge_edges(_prior_panel_edges(prior, lo, hi))
        grid, weights = _composite_nodes(edges, _GL32_X, _GL32_W)
        norm = float(
            special.logsumexp(
                prior._log_kernel_on_interval(grid, lo, hi) + np.log(weights)
            )
        )
    elif prior.family == "uniform":
        norm = math.log(hi - lo)
    else:
        from sensbayes.priors import _normal_interval_log_kernel

        norm = _normal_interval_log_kernel(lo, hi, prior.loc, prior.scale)
    return np.where((points >= lo) & (points <= hi), np.exp(centered - norm), 0.0)


def _log_cdf_difference(z1: FloatArray, z2: FloatArray) -> FloatArray:
    right = z1 > 0
    big = special.log_ndtr(np.where(right, -z1, z2))
    small = special.log_ndtr(np.where(right, -z2, z1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(big + np.log(-np.expm1(np.minimum(0, small - big))))


def contour_bounds(
    bounds: tuple[float, float],
    mean: float,
    sd: float,
) -> tuple[float, float]:
    half_span = 4 * max(sd, math.ulp(mean))
    lo, hi = max(bounds[0], mean - half_span), min(bounds[1], mean + half_span)
    return (lo, hi) if lo < hi else bounds


def _prior_axis(
    bounds: tuple[float, float], prior: Prior, base_points: int = 401
) -> FloatArray:
    if prior.family == "uniform":
        return np.empty(0)
    lo, hi = bounds
    anchor = min(max(prior.loc, lo), hi)
    width = prior.scale / max(1.0, abs(prior.loc - anchor) / prior.scale)
    if width == 0:
        return np.array([anchor])
    radius = (40 if anchor != prior.loc else 8) * width
    base_step = (hi - lo) / (base_points - 1)
    nodes = [np.linspace(max(lo, anchor - radius), min(hi, anchor + radius), 257)]
    # Bridge to the uniform grid without a wide trapezoid at the last tail node.
    for sign, end in ((-1, lo), (1, hi)):
        outer = min(base_step, abs(end - anchor))
        if outer > radius:
            segments = math.ceil(math.log2(outer) - math.log2(radius))
            offsets = np.geomspace(radius, outer, segments + 1)
            nodes.append(np.clip(anchor + sign * offsets, lo, hi))
    return np.concatenate(nodes)


def _axis(
    bounds: tuple[float, float],
    mean: float,
    sd: float,
    points: int,
    prior: Prior,
    *,
    zoom: bool,
) -> FloatArray:
    focus = contour_bounds(bounds, mean, sd)
    display = focus if zoom else bounds
    return np.unique(
        np.concatenate(
            (
                np.linspace(*display, points),
                np.linspace(*focus, points // 2 + 1),
                _prior_axis(display, prior, points),
            )
        )
    )


def _joint_log_likelihood(
    protocol: str,
    d: FloatArray,
    tau: FloatArray,
    data: Mapping[str, Any],
) -> FloatArray:
    terms: tuple[tuple[int, FloatArray], ...]
    if protocol == "anota":
        h, fa = data["hits"], data["false_alarms"]
        terms = (
            (h, special.log_ndtr(d - tau)),
            (data["n_a"] - h, special.log_ndtr(tau - d)),
            (fa, special.log_ndtr(-tau)),
            (data["n_not_a"] - fa, special.log_ndtr(tau)),
        )
    else:
        z1, z2 = (-tau - d) / math.sqrt(2), (tau - d) / math.sqrt(2)
        middle = _log_cdf_difference(z1, z2)
        if protocol == "twoac":
            terms = (
                (data["n_a"], special.log_ndtr(z1)),
                (data["n_no_pref"], middle),
                (data["n_b"], special.log_ndtr(-z2)),
            )
        elif protocol == "samediff":
            terms = (
                (data["ss"], stats.chi2.logcdf(0.5 * tau**2, 1)),
                (data["ds"], math.log(2) + special.log_ndtr(-tau / math.sqrt(2))),
                (data["sd"], middle),
                (data["dd"], np.logaddexp(special.log_ndtr(z1), special.log_ndtr(-z2))),
            )
        else:
            raise ValueError(f"{protocol!r} has no joint surface")
    ll = np.zeros((tau.shape[0], d.shape[1]))
    for count, log_p in terms:
        if count:
            ll += count * log_p
    return ll


def compute_2d_joint_surface(
    fit: BayesDiscrimResult,
    dprime_prior: Prior,
    tau_prior: Prior,
    *,
    zoom: bool = True,
    points: int = 180,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return d-prime, tau, and density (rows are tau)."""
    if fit.integration_bounds is None or fit.tau_summary is None:
        raise ValueError("A Tier 1 two-dimensional fit is required.")
    db, tb = fit.integration_bounds["d_prime"], fit.integration_bounds["tau"]
    tm, ts = fit.tau_summary["mean"], fit.tau_summary["sd"]
    d = _axis(db, fit.mean, fit.sd, points, dprime_prior, zoom=zoom)
    tau = _axis(tb, tm, ts, points, tau_prior, zoom=zoom)
    if fit.d_grid is not None:
        d = np.union1d(d, fit.d_grid[(fit.d_grid >= d[0]) & (fit.d_grid <= d[-1])])
    log_d = dprime_prior._log_kernel_on_interval(d, *db)
    log_t = tau_prior._log_kernel_on_interval(tau, *tb)
    log_joint = (
        _joint_log_likelihood(fit.protocol, d[None, :], tau[:, None], fit.data)
        + log_d[None, :]
        + log_t[:, None]
    )
    peak = np.max(log_joint)
    if not np.isfinite(peak):
        raise ValueError("The joint posterior has no finite mass in the plot bounds.")
    density = np.exp(log_joint - peak)
    area = np.trapezoid(np.trapezoid(density, x=d, axis=1), x=tau)
    if not math.isfinite(area) or area <= 0:
        raise ValueError("The joint posterior cannot be normalized on the plot bounds.")
    return d, tau, density / area


def _figure(height: int = 315) -> go.Figure:
    return go.Figure().update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=44, r=18, t=25, b=39),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#E6E1D6", zerolinecolor=RULE, linecolor=RULE),
        yaxis=dict(gridcolor="#E6E1D6", zerolinecolor=RULE, linecolor=RULE),
        font=dict(size=13, color=INK),
        legend=dict(orientation="h", y=-0.24, font=dict(size=12)),
        hoverlabel=dict(font=dict(size=13)),
    )


def _density_line(
    figure: go.Figure, x: FloatArray, y: FloatArray, *, delta: float | None = None
) -> None:
    if delta is not None and delta < x[-1]:
        start = max(delta, float(x[0]))
        tail = np.append(start, x[x > start])
        figure.add_scatter(
            x=tail,
            y=np.interp(tail, x, y),
            mode="lines",
            fill="tozeroy",
            fillcolor=ACCENT_PALE,
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    figure.add_scatter(
        x=x,
        y=y,
        mode="lines",
        name="Bayesian density",
        line=dict(color=ACCENT, width=3),
        showlegend=False,
        hovertemplate="d′ %{x:.2f}<br>Density %{y:.3g}<extra></extra>",
    )


def _threshold(figure: go.Figure, delta: float, xmin: float, xmax: float) -> None:
    from_left = delta <= xmin + (xmax - xmin) / 2
    figure.add_vline(x=delta, line_dash="dot", line_color=THRESHOLD)
    figure.add_annotation(
        x=delta,
        y=1,
        xref="x",
        yref="paper",
        text="matters",
        showarrow=False,
        xanchor="left" if from_left else "right",
        yanchor="bottom",
        bgcolor=PAGE,
        font=dict(color=THRESHOLD, size=12),
    )


def make_posterior_figure(
    fit: BayesDiscrimResult, *, rope: float, hdi_prob: float, prior: Prior | None = None
) -> go.Figure:
    assert fit.d_grid is not None and fit.d_pdf is not None
    assert fit.integration_bounds is not None
    bounds = fit.integration_bounds["d_prime"]
    lo, hi = fit.hdi(prob=hdi_prob)
    xmin = bounds[0]
    xmax = max(hi * 1.25, fit.mean + 4 * fit.sd, min(rope, bounds[1]))
    xmax = min(bounds[1], max(xmax, hi))
    figure = _figure()
    _density_line(figure, fit.d_grid, fit.d_pdf)
    if prior is not None:
        x = np.union1d(np.linspace(*bounds, 401), _prior_axis(bounds, prior))
        figure.add_scatter(
            x=x,
            y=prior_density_on_bounds(x, prior, bounds),
            name="Prior density",
            line=dict(color=GREY, dash="dot"),
            mode="lines",
        )
        xmax = bounds[1]
    if xmin <= rope <= xmax:
        _threshold(figure, rope, xmin, xmax)
    return figure.update_layout(
        xaxis=dict(title="d′", range=[xmin, xmax]), yaxis_title="Density"
    )


def make_panel_posterior_figure(fit: BayesDiscrimResult) -> go.Figure:
    draws = fit._get_draws_1d("dprime_pop")
    lower, upper = float(np.min(draws)), float(np.max(draws))
    padding = 0.05 * max(upper - lower, 0.2)
    x = np.linspace(max(0, lower - padding), upper + padding, 400)
    figure = _figure()
    _density_line(figure, x, stats.gaussian_kde(draws)(x))
    return figure.update_layout(
        xaxis=dict(title="Population d′", range=[0, float(x[-1])]),
        yaxis_title="Density",
    )


def has_density(draws: FloatArray) -> bool:
    """Check whether scalar draws can support a kernel density estimate."""
    if draws.size < 2 or not np.all(np.isfinite(draws)):
        return False
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sd = float(np.std(draws, ddof=1))
    return 0 < sd < math.inf


def hierarchical_summary(fit: BayesDiscrimResult) -> pd.DataFrame:
    """Keep summary rows when sample variance or intervals are unavailable."""
    with (
        _warning_lock,
        warnings.catch_warnings(),
        np.errstate(invalid="ignore", divide="ignore"),
    ):
        warnings.filterwarnings(
            "ignore",
            message="Degrees of freedom <= 0 for slice",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore", message="Mean of empty slice", category=RuntimeWarning
        )
        return fit.summary(include_panelists=True).replace(
            [math.inf, -math.inf], math.nan
        )


def make_psychometric_figure(method: str) -> go.Figure:
    d = np.linspace(0, 8, 401)
    figure = _figure()
    figure.add_scatter(x=d, y=psi(d, method), mode="lines", line=dict(color=ACCENT))
    return figure.update_layout(
        xaxis=dict(title="d′", range=[0, 8]), yaxis_title="Probability correct"
    )


def make_joint_contour_figure(
    surface: tuple[FloatArray, FloatArray, FloatArray],
) -> go.Figure:
    d, tau, density = surface
    figure = _figure()
    figure.add_contour(
        x=d,
        y=tau,
        z=density,
        contours=dict(coloring="lines"),
        line=dict(width=2),
        colorscale=[[0, GREY], [1, ACCENT]],
        colorbar=dict(title="Density"),
    )
    return figure.update_layout(
        xaxis=dict(title="d′", range=[float(d[0]), float(d[-1])]), yaxis_title="τ"
    )


def compute_protocol_comparison(
    methods: Sequence[str],
    true_d: float,
    n: int,
    prior: Prior,
    hdi_prob: float,
) -> dict[str, BayesDiscrimResult]:
    return {
        PROTOCOLS_1D_LABELS[m]: discrim_bayes(
            round(n * float(psi(true_d, m))),
            n,
            method=m,
            dprime_prior=prior,
            hdi_prob=hdi_prob,
        )
        for m in methods
    }


def comparison_table(
    fits: Mapping[str, BayesDiscrimResult],
    delta: float,
    hdi_prob: float,
) -> pd.DataFrame:
    rows = []
    for label, fit in fits.items():
        lo, hi = fit.hdi(prob=hdi_prob)
        rows.append(
            {
                "Model": label,
                "Mean": fit.mean,
                "Median": fit.median,
                "SD": fit.sd,
                "HDI lower": lo,
                "HDI upper": hi,
                "HDI Width": hi - lo,
                "P(d′ > δ)": fit.prob_different(delta),
                "P(d′ < δ)": fit.prob_similar(delta),
            }
        )
    return pd.DataFrame(rows)


def make_comparison_figure(fits: Mapping[str, BayesDiscrimResult]) -> go.Figure:
    figure = _figure()
    colors = (ACCENT, GREY, INK, "#A8822E", "#4F7A68", "#6E4A5E")
    dashes = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
    upper = max(f.mean + 4 * f.sd for f in fits.values())
    for index, (label, fit) in enumerate(fits.items()):
        figure.add_scatter(
            x=fit.d_grid,
            y=fit.d_pdf,
            mode="lines",
            name=label,
            line=dict(
                color=colors[index % len(colors)], dash=dashes[index % len(dashes)]
            ),
        )
    return figure.update_layout(
        xaxis=dict(title="d′", range=[0, min(8, upper)]),
        yaxis_title="Density",
        margin=dict(l=44, r=18, t=20, b=70),
        legend=dict(orientation="h", y=-0.26, font=dict(size=12)),
    )


@dataclass(frozen=True)
class AssuranceCurve:
    table: pd.DataFrame
    sample_size: int
    reached_target: bool
    critical_k_range: tuple[int, int] | None
    _critical_ranges: tuple[tuple[int, int] | None, ...] = ()

    @property
    def assurance(self) -> float:
        return float(self.table.loc[self.sample_size, "Assurance"])

    @property
    def qualifying_counts(self) -> str:
        if self.critical_k_range is None:
            return "Not contiguous" if self.assurance > 0 else "None"
        lo, hi = self.critical_k_range
        return f"{lo}-{hi}"


def compute_assurance_curve(
    *,
    method: str,
    criterion: str,
    design_prior: Prior | float,
    analysis_prior: Prior,
    n_min: int,
    n_max: int,
    target_assurance: float,
    delta: float,
    prob_threshold: float,
    max_hdi_width: float,
    hdi_prob: float,
    progress: Callable[[float], None] | None = None,
) -> AssuranceCurve:
    if (
        not isinstance(n_min, Integral)
        or isinstance(n_min, bool)
        or not isinstance(n_max, Integral)
        or isinstance(n_max, bool)
        or n_min < 1
        or n_max < 1
    ):
        raise ValueError("Choose a valid sample-size range and assurance target.")
    if n_max < n_min:
        raise ValueError(
            f"Maximum n must be at least the minimum n ({n_min}), "
            "which is set in Details."
        )
    if not 0 < target_assurance < 1:
        raise ValueError("Choose a valid sample-size range and assurance target.")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive and finite")
    if not 0 < prob_threshold < 1:
        raise ValueError("prob_threshold must be strictly between 0 and 1")
    if not math.isfinite(max_hdi_width) or max_hdi_width <= 0:
        raise ValueError("max_hdi_width must be positive and finite")
    if not 0 < hdi_prob < 1:
        raise ValueError("hdi_prob must be strictly between 0 and 1")
    method = normalize_protocol(method)
    if method not in PROTOCOLS_1D_LABELS:
        raise ValueError("Assurance requires a one-dimensional protocol.")
    if criterion not in ("difference", "similarity", "hdi_width"):
        raise ValueError("Choose a valid assurance criterion.")
    prior = design_prior if isinstance(design_prior, Prior) else None
    if prior is not None:
        base = _design_bounds(prior)
        point_p = None
    elif (
        isinstance(design_prior, Real)
        and not isinstance(design_prior, bool)
        and math.isfinite(design_prior)
        and design_prior >= 0
    ):
        base = None
        point_p = np.array([float(psi(design_prior, method))])
    else:
        raise ValueError(
            "Design prior must be a Prior or a finite nonnegative d-prime."
        )
    if n_min == n_max:
        result = assurance(
            method=method,
            criterion=criterion,
            design_prior=design_prior,
            analysis_prior=analysis_prior,
            sample_size=n_min,
            delta=delta,
            prob_threshold=prob_threshold,
            max_hdi_width=max_hdi_width,
            hdi_prob=hdi_prob,
        )
        table = pd.DataFrame({"n": [n_min], "Assurance": [result.assurance]})
        if progress is not None:
            progress(1.0)
        return AssuranceCurve(
            table.set_index("n"),
            n_min,
            result.assurance >= target_assurance,
            result.critical_k_range,
            (result.critical_k_range,),
        )
    # Reuse the core fixed-n evaluator to keep the scan and its curve in one pass.
    rows = []
    first = None
    hint = None
    for n in range(n_min, n_max + 1):
        row = _eval_assurance_exact(
            n,
            method,
            criterion,
            prior,
            point_p,
            base,
            analysis_prior,
            delta,
            prob_threshold,
            max_hdi_width,
            hdi_prob,
            hint_k=hint,
        )
        rows.append(row)
        hint = row.hint
        if first is None and row.assurance >= target_assurance:
            first = n
        if progress is not None:
            progress((n - n_min + 1) / (n_max - n_min + 1))
    values = [row.assurance for row in rows]
    best = first if first is not None else n_min + int(np.argmax(values))
    selected = rows[best - n_min]
    _warn_disconnected(selected)
    table = pd.DataFrame({"n": range(n_min, n_max + 1), "Assurance": values})
    return AssuranceCurve(
        table.set_index("n"),
        best,
        first is not None,
        selected.critical_k_range,
        tuple(row.critical_k_range for row in rows),
    )


def make_assurance_figure(curve: AssuranceCurve, target: float) -> go.Figure:
    figure = _figure()
    figure.add_scatter(
        x=curve.table.index,
        y=curve.table["Assurance"],
        mode="lines+markers",
        name="Chance of success",
        line=dict(color=ACCENT),
        showlegend=False,
    )
    figure.add_hline(
        y=target,
        line_dash="dot",
        line_color=THRESHOLD,
        annotation_text="target",
        annotation_font=dict(color=THRESHOLD, size=12),
    )
    return figure.update_layout(
        xaxis_title="Trials",
        yaxis_title="Chance of success",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
    )


def make_forest_figure(summary: pd.DataFrame) -> go.Figure:
    panelists = summary.loc[summary.index.str.startswith("dprime_panelist[")]
    panelists = panelists.sort_values("mean")
    labels = panelists.get(
        "panelist_label", pd.Series(panelists.index, index=panelists.index)
    )
    figure = _figure(height=max(315, 23 * len(labels) + 90))
    for label, row in zip(labels, panelists.itertuples(), strict=True):
        figure.add_scatter(
            x=[row.hdi_low, row.hdi_high],
            y=[label, label],
            mode="lines",
            showlegend=False,
            line={"color": ACCENT},
            hoverinfo="skip",
        )
    figure.add_scatter(
        x=panelists["mean"],
        y=labels,
        mode="markers",
        name="Mean",
        showlegend=False,
        cliponaxis=False,
        marker=dict(color=ACCENT),
    )
    endpoints = panelists[["mean", "hdi_low", "hdi_high"]].to_numpy(dtype=float)
    finite = endpoints[np.isfinite(endpoints)]
    upper = float(max(0.0, finite.max(initial=0.0)))
    return figure.update_layout(
        xaxis=dict(title="Panelist d′", range=[0, upper * 1.08 if upper > 0 else 0.1]),
        yaxis_title="Panelist",
        yaxis_type="category",
    )


def parse_hierarchical_csv(
    value: str | bytes,
    enabled_groups: Sequence[str] = (),
) -> pd.DataFrame:
    """Read capped CSV as text, validate counts, and preserve literal ID labels."""
    size = len(value) if isinstance(value, bytes) else len(value.encode("utf-8"))
    if size > _CSV_MAX_BYTES:
        raise ValueError("CSV must be no larger than 1 MB.")
    text = (
        value.decode("utf-8-sig")
        if isinstance(value, bytes)
        else value.removeprefix("\ufeff")
    )
    if '"' in text:
        _check_csv_quotes(text)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        headers = next(reader, [])
        if len(headers) != len(set(headers)):
            raise ValueError("CSV column names must be unique.")
        if not _REQUIRED_COLUMNS.issubset(headers):
            raise ValueError("CSV must include correct and total columns.")
        rows: list[list[str]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError("Each CSV row must have one value per column.")
            if len(rows) == 2000:
                raise ValueError("CSV must have at most 2000 rows.")
            rows.append(row)
    except csv.Error as error:
        raise ValueError(f"Invalid CSV: {error}") from error
    if len(rows) < 2:
        raise ValueError("CSV must have at least two rows.")
    frame = pd.DataFrame(rows, columns=headers)
    for column in ("correct", "total"):
        text_counts = frame[column].str.strip()
        if not text_counts.str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"{column} must contain nonnegative integers.")
        digits = text_counts.str.lstrip("0").replace("", "0")
        if (digits.str.len() > 10).any() or (digits.astype("int64") > _INT32_MAX).any():
            raise ValueError("Counts cannot exceed 2147483647.")
        frame[column] = digits.astype("int64")
    if ((frame["total"] <= 0) | (frame["correct"] > frame["total"])).any():
        raise ValueError("Counts must satisfy 0 ≤ correct ≤ total and total > 0.")

    groups = ["panelist_id"] if "panelist_id" in frame else []
    for group in set(("panelist_id", *GROUP_COLUMNS)).intersection(frame):
        if frame[group].str.contains(r"[\r\n]", regex=True).any():
            raise ValueError(f"{group} cannot contain line breaks.")
    for group in enabled_groups:
        if group not in GROUP_COLUMNS or group not in frame:
            raise ValueError(f"Enabled grouping column {group!r} is missing.")
        groups.append(group)
    for group in groups:
        labels = frame[group]
        if (labels.str.strip() == "").any() or labels.nunique() < 2:
            raise ValueError(f"{group} needs nonblank IDs and at least two levels.")
    return frame


_FORMULA_START = re.compile(r"^[^\S\t\r\n]*[=+\-@\t\r\n]")


def sanitize_csv_for_download(frame: pd.DataFrame, *, index: bool = False) -> str:
    def safe(cell: Any) -> Any:
        return (
            f"'{cell}" if isinstance(cell, str) and _FORMULA_START.match(cell) else cell
        )

    export = frame.reset_index() if index else frame.copy()
    export.columns = export.columns.map(safe)
    return str(
        export.apply(lambda column: column.map(safe)).to_csv(
            index=False, lineterminator="\r\n"
        )
    )


def _call(function: str, options: Mapping[str, Any]) -> str:
    args = "".join(f"    {key}={_code(value)},\n" for key, value in options.items())
    return f"{function}(\n{args})"


def generate_tier1_1d_code(options: Mapping[str, Any], *, delta: float = 0.5) -> str:
    return (
        "from sensbayes import Prior, discrim_bayes\n\n"
        f"fit = {_call('discrim_bayes', options)}\n"
        f"delta = {delta!r}\n"
        'probabilities = {"P(d′ > δ)": fit.prob_different(delta),\n'
        '                 "P(d′ < δ)": fit.prob_similar(delta)}\n'
        "print(fit.summary())\nprint(probabilities)"
    )


generate_tier1_2d_code = generate_tier1_1d_code


def generate_compare_code(
    mode: str, options: Mapping[str, Any], *, delta: float = 0.5
) -> str:
    summaries = (
        f"delta = {delta!r}\n"
        f"summary = comparison_table(fits, delta, {options.get('hdi_prob', 0.95)!r})\n"
        "print(summary)"
    )
    if mode in {"Protocol efficiency", "Compare protocols"}:
        return (
            "from sensbayes import Prior\n"
            "from sensbayes.dashboard.helpers import "
            "comparison_table, compute_protocol_comparison\n\n"
            f"fits = {_call('compute_protocol_comparison', options)}\n"
            f"{summaries}"
        )
    presets = options["presets"]
    selected = ", ".join(
        f"{name!r}: {prior_code(prior)}" for name, prior in presets.items()
    )
    common = {key: value for key, value in options.items() if key != "presets"}
    return (
        "from sensbayes import Prior, discrim_bayes\n\n"
        "from sensbayes.dashboard.helpers import comparison_table\n\n"
        f"priors = {{{selected}}}\noptions = {common!r}\n"
        "fits = {name: discrim_bayes(**options, dprime_prior=prior)\n"
        "        for name, prior in priors.items()}\n"
        f"{summaries}"
    )


def generate_assurance_code(options: Mapping[str, Any]) -> str:
    return (
        "from sensbayes import Prior\n"
        "from sensbayes.dashboard.helpers import compute_assurance_curve\n\n"
        f"curve = {_call('compute_assurance_curve', options)}\n"
        "print(curve.table)"
    )


def generate_hierarchical_code(
    text: str,
    groups: Sequence[str],
    options: Mapping[str, Any],
) -> str:
    arguments = dict(options)
    for group in ("panelist_id", *groups):
        arguments.pop(group, None)
    args = "".join(f"    {key}={_code(value)},\n" for key, value in arguments.items())
    return (
        "from sensbayes import Prior, hierarchical_discrim\n"
        "from sensbayes.dashboard.helpers import parse_hierarchical_csv\n\n"
        f"data = parse_hierarchical_csv({text!r}, {tuple(groups)!r})\n"
        f"groups = {('panelist_id', *groups)!r}\n"
        "fit = hierarchical_discrim(\n"
        "    correct=data['correct'].tolist(), total=data['total'].tolist(),\n"
        f"{args}"
        "    **{name: data[name].tolist() for name in groups if name in data},\n"
        ")\nprint(fit.summary(include_panelists=True))"
    )


@dataclass(frozen=True)
class FrequentistResult:
    d_prime: float
    lower: float
    upper: float
    p_diff: float
    p_sim: float


def psi_inv(probability: float, method: str) -> float:
    """Invert the shipped curve, keeping its far tail in survival space."""
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")
    if probability <= float(psi(0, method)):
        return 0.0
    if probability == 1:
        return math.inf
    if probability <= float(psi(8, method)):
        return float(
            optimize.brentq(
                lambda d: float(psi(d, method)) - probability,
                0,
                8,
                xtol=1e-12,
            )
        )
    target = math.log1p(-probability)
    hi = 16.0
    while float(log1m_psi(hi, method)) > target:
        hi *= 2
    return float(
        optimize.brentq(
            lambda d: float(log1m_psi(d, method)) - target,
            8,
            hi,
            xtol=1e-12,
        )
    )


def compute_frequentist_1d(
    correct: int,
    total: int,
    method: str = "triangle",
    *,
    delta: float = 1.0,
    conf_level: float = 0.95,
) -> FrequentistResult:
    """Exact binomial tests and a transformed two-sided confidence interval."""
    if not isinstance(total, Integral) or isinstance(total, bool) or total < 1:
        raise ValueError("Enter a whole number of trials greater than zero.")
    if (
        not isinstance(correct, Integral)
        or isinstance(correct, bool)
        or not 0 <= correct <= total
    ):
        raise ValueError(
            "Correct must be a whole number between zero and total trials."
        )
    correct, total = int(correct), int(total)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Enter a positive, finite smallest d′ that matters.")
    if not 0 < conf_level < 1:
        raise ValueError("Choose an interval level strictly between 0% and 100%.")
    method = normalize_protocol(method)
    alpha = (1 - conf_level) / 2
    p0, p_delta = float(psi(0, method)), float(psi(delta, method))
    low = float(stats.beta.ppf(alpha, correct, total - correct + 1)) if correct else 0.0
    high = (
        float(stats.beta.isf(alpha, correct + 1, total - correct))
        if correct < total
        else 1.0
    )
    return FrequentistResult(
        psi_inv(correct / total, method),
        psi_inv(low, method),
        psi_inv(high, method),
        float(stats.binom.sf(correct - 1, total, p0)),
        float(stats.binom.cdf(correct, total, p_delta)),
    )


def _fixed(value: float, digits: int, *, scale: int = 1) -> str:
    decimal = Decimal(str(value)) * scale
    rounded = decimal.quantize(Decimal(10) ** -digits, ROUND_HALF_UP)
    return format(rounded.copy_abs() if rounded.is_zero() else rounded, "f")


def format_percent(probability: float) -> str:
    if probability >= 0.9995:
        return ">99.9%"
    if probability < 0.0005:
        return "<0.1%"
    digits = int(probability > 0.99 or probability < 0.01)
    return _fixed(probability, digits, scale=100) + "%"


def format_pvalue(probability: float) -> str:
    if probability < 0.001:
        return "p < 0.001"
    if probability >= 0.995:
        return "p ≈ 1"
    places = 1 - Decimal(str(probability)).adjusted()
    rounded = Decimal(_fixed(probability, places))
    return f"p = {rounded:.{1 - rounded.adjusted()}f}"


def format_dprime(value: float) -> str:
    if math.isinf(value):
        return "∞"
    if abs(value) >= 1e9:
        return f"{value:.2e}"
    return _fixed(value, 2)


def format_interval(lower: float, upper: float) -> str:
    return f"{format_dprime(lower)} to {format_dprime(upper)}"


def format_interval_level(probability: float) -> str:
    return format((Decimal(str(probability)) * 100).normalize(), "f") + "%"


def _range_text(lower: str, upper: str) -> str:
    return lower if lower == upper else f"{lower} to {upper}"


def compute_prior_sensitivity_range(
    correct: int,
    total: int,
    method: str,
    delta: float,
) -> str:
    fits = [
        discrim_bayes(correct, total, method=method, dprime_prior=Prior.half_normal(s))
        for s in (0.75, 1.5, 2.4)
    ]
    probs = [fit.prob_different(delta) for fit in fits]
    label = _range_text(format_percent(min(probs)), format_percent(max(probs)))
    if correct == total:
        means = [fit.mean for fit in fits]
        label += f" (d′ {format_interval(min(means), max(means))})"
    return label


def compare_takeaway(
    correct: int,
    total: int,
    freq: FrequentistResult,
    probability: float,
    upper: float,
    hdi_prob: float,
) -> str:
    if correct == total:
        return (
            "Every answer was correct, so the standard estimate is infinite. "
            "The Bayesian one is finite, but the prior largely sets its size."
        )
    if freq.lower == freq.upper == 0:
        return (
            "This result is worse than guessing. The standard interval collapses "
            "to zero, which looks like certainty. "
            f"The Bayesian {format_interval_level(hdi_prob)} interval "
            f"still reaches {format_dprime(upper)}."
        )
    p = format_percent(probability)
    complement = format_percent(1 - probability)
    if freq.p_diff < 0.05:
        if probability >= 0.95:
            return (
                "Both point to a difference, and it is very likely "
                "big enough to matter."
            )
        if probability <= 0.05:
            return (
                "Significant, but the chance it is too small "
                f"to matter is {complement}."
            )
        return f"There is a difference. The chance it is big enough to matter is {p}."
    if probability <= 0.05:
        return (
            "Not significant, and the chance any difference is too small "
            f"to matter is {complement}."
        )
    if probability >= 0.95:
        return (
            "Not significant, but the prior and data together favour a difference. "
            "Check the prior."
        )
    return (
        "Not significant does not mean the products are the same. "
        f"The chance of a difference that matters is still {p}."
    )


def two_dimensional_takeaway(method: str, delta: float, probability: float) -> str:
    p = format_percent(probability)
    if method == "samediff":
        return f"The chance the difference is big enough to matter is {p}."
    return f"The chance d′ exceeds {format_dprime(delta)} is {p}."


def prior_takeaway(probabilities: Sequence[float]) -> str:
    low = format_percent(min(probabilities))
    high = format_percent(max(probabilities))
    head = "Across these priors, the chance of a difference that matters"
    return f"{head} is {low}." if low == high else f"{head} runs from {low} to {high}."


def protocol_takeaway(protocol: str, d_prime: float) -> str:
    return (
        f"At a true d′ of {format_dprime(d_prime)}, "
        f"{protocol} gives the narrowest interval."
    )


def sample_size_takeaway(
    n: int, probability: float, target: float, reached: bool
) -> str:
    actual, goal = format_percent(probability), format_percent(target)
    if reached:
        return (
            f"Use {n} trials. The chance of success is {actual}, "
            f"meeting the {goal} target."
        )
    if probability < target and actual == goal:
        actual, goal = (_fixed(v, 1, scale=100) + "%" for v in (probability, target))
        if actual == goal:
            return (
                f"At {n} trials, the chance of success is just below "
                f"the {format_percent(target)} target."
            )
    return (
        f"At {n} trials, the chance of success is {actual}, short of the {goal} target."
    )


def panel_takeaway(fit: BayesDiscrimResult) -> str:
    lo, hi = fit.hdi(param="dprime_pop")
    level = format_interval_level(fit.default_hdi_prob)
    return (
        f"Estimated population median d′ is {format_dprime(fit.mean)} "
        f"({level} interval {format_interval(lo, hi)})."
    )


def compare_table(
    freq: FrequentistResult,
    bayes: BayesDiscrimResult,
    delta: float,
    hdi_prob: float,
) -> pd.DataFrame:
    lo, hi = bayes.hdi(prob=hdi_prob)
    return pd.DataFrame(
        [
            dict(
                Approach="Frequentist",
                estimate=freq.d_prime,
                lower=freq.lower,
                upper=freq.upper,
                p_difference=freq.p_diff,
                p_similarity=freq.p_sim,
            ),
            dict(
                Approach="Bayesian",
                estimate=bayes.mean,
                lower=lo,
                upper=hi,
                chance_above=bayes.prob_different(delta),
                chance_below=bayes.prob_similar(delta),
            ),
        ]
    )


def make_compare_figure(
    freq: FrequentistResult,
    bayes: BayesDiscrimResult,
    delta: float,
    hdi_prob: float,
    prior: Prior | None = None,
) -> go.Figure:
    assert (
        bayes.d_grid is not None and bayes.d_pdf is not None and bayes.d_cdf is not None
    )
    _, hi = bayes.hdi(prob=hdi_prob)
    tail = np.interp(0.999, bayes.d_cdf, bayes.d_grid)
    xmax = 1.10 * max(
        delta,
        hi,
        tail,
        0.1,
        *(x for x in (freq.d_prime, freq.lower, freq.upper) if math.isfinite(x)),
    )
    x = bayes.d_grid
    density = bayes.d_pdf
    peak = float(np.max(density))
    figure = _figure(height=280)
    _density_line(figure, x, density, delta=delta)
    if prior is not None and bayes.integration_bounds is not None:
        bounds = bayes.integration_bounds["d_prime"]
        p_axis = np.union1d(np.linspace(*bounds, 401), _prior_axis(bounds, prior))
        p_density = prior_density_on_bounds(p_axis, prior, bounds)
        peak = max(peak, float(np.max(p_density)))
        figure.add_scatter(
            x=p_axis,
            y=p_density,
            name="Prior density",
            mode="lines",
            line=dict(color=GREY, dash="dot"),
        )
    lane = peak * 1.38
    edge = xmax * 0.98 if math.isinf(freq.upper) else freq.upper
    figure.add_scatter(
        x=[freq.lower, edge],
        y=[lane, lane],
        mode="lines",
        line=dict(color=GREY, width=3, dash="dash"),
        showlegend=False,
        name="Frequentist interval",
        hoverinfo="name",
    )
    if math.isfinite(freq.d_prime):
        figure.add_scatter(
            x=[freq.d_prime],
            y=[lane],
            mode="markers",
            name="Frequentist estimate",
            marker=dict(color=GREY, size=9, symbol="diamond"),
            cliponaxis=False,
            showlegend=False,
        )
    if math.isinf(freq.upper) or math.isinf(freq.d_prime):
        figure.add_annotation(
            x=edge,
            y=lane,
            text="→",
            showarrow=False,
            font=dict(color=MUTED, size=21),
        )
    for label, y, color, yshift in (
        ("Frequentist interval", lane, MUTED, 7),
        ("Bayesian density", peak * 1.045, ACCENT, 2),
    ):
        figure.add_annotation(
            x=0.015,
            y=y,
            xref="paper",
            text=label,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            yshift=yshift,
            font=dict(color=color, size=12),
        )
    _threshold(figure, delta, 0, xmax)
    return figure.update_layout(
        xaxis=dict(title="d′", range=[0, xmax], tickfont=dict(size=12)),
        yaxis=dict(range=[0, peak * 1.68], visible=False),
        showlegend=prior is not None,
    )


def generate_compare_tab_code(
    options: Mapping[str, Any],
    *,
    delta: float,
    hdi_prob: float,
) -> str:
    freq_opts = {key: options[key] for key in ("correct", "total", "method")}
    freq_opts.update(delta=delta, conf_level=hdi_prob)
    return (
        "from sensbayes import Prior, discrim_bayes\n"
        "from sensbayes.dashboard.helpers import (\n"
        "    compare_table, compute_frequentist_1d,\n"
        "    compute_prior_sensitivity_range,\n)\n\n"
        f"frequentist = {_call('compute_frequentist_1d', freq_opts)}\n"
        f"bayesian = {_call('discrim_bayes', options)}\n"
        f"comparison = compare_table(frequentist, bayesian, {delta!r}, {hdi_prob!r})\n"
        f"other_priors = compute_prior_sensitivity_range({options['correct']!r}, "
        f"{options['total']!r}, {options['method']!r}, {delta!r})\n"
        "print(comparison.to_string(index=False))\nprint('Other priors:', other_priors)"
    )


HISTORY_PRESETS = {
    "Consistent category": tuple(
        (k, n, "tetrad")
        for k, n in (
            (11, 29),
            (10, 26),
            (20, 27),
            (16, 30),
            (18, 26),
            (17, 34),
            (14, 26),
            (18, 35),
            (17, 32),
            (7, 25),
            (5, 26),
            (21, 35),
            (12, 30),
            (15, 34),
            (20, 31),
            (15, 29),
            (10, 26),
            (17, 29),
            (10, 26),
            (9, 25),
            (15, 33),
            (15, 29),
            (13, 32),
            (15, 30),
            (14, 35),
        )
    ),
    "Prior conflict": tuple(
        (k, n, "tetrad")
        for k, n in (
            (21, 27),
            (22, 27),
            (25, 29),
            (21, 27),
            (22, 31),
            (26, 35),
            (23, 31),
            (21, 29),
            (24, 27),
            (25, 29),
            (16, 25),
            (21, 29),
            (29, 33),
            (19, 26),
            (27, 32),
            (20, 27),
            (22, 29),
            (25, 28),
            (20, 31),
            (24, 30),
        )
    ),
}
HISTORY_SAMPLE_CSV = (
    "correct,total,protocol\n12,30,Triangle\n11,28,Triangle\n"
    "16,31,Tetrad\n13,29,Tetrad\n21,30,2-AFC\n18,28,2-AFC\n"
)
HISTORY_MODELS = ("No history", "History with safeguard", "History, no safeguard")


def parse_historical_csv(source: str | bytes) -> tuple[Study, ...]:
    """Read a compact UTF-8 library with one complete study per line."""
    try:
        raw = source.encode("utf-8") if isinstance(source, str) else source
        if len(raw) > _CSV_MAX_BYTES:
            raise ValueError("Past tests CSV must be no larger than 1 MB.")
        body = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except (UnicodeError, AttributeError) as exc:
        raise ValueError("Save past tests as a UTF-8 CSV.") from exc
    if "\r" in body or "\x00" in body:
        raise ValueError("Use one past test per line, with standard line breaks.")
    try:
        reader = csv.reader(io.StringIO(body, newline=""), strict=True)
        if next(reader, None) != ["correct", "total", "protocol"]:
            raise ValueError("Use exactly these CSV headers: correct,total,protocol.")
        rows: list[Study] = []
        for line, row in enumerate(reader, start=2):
            if len(row) != 3 or reader.line_num != line:
                raise ValueError(f"Line {line} needs correct, total and protocol.")
            if len(rows) == 500:
                raise ValueError("Enter at most 500 past tests.")
            left, right, label = (value.strip() for value in row)
            if not all(re.fullmatch(r"[0-9]{1,10}", value) for value in (left, right)):
                raise ValueError(f"Line {line} needs integer correct and total counts.")
            k, n = int(left), int(right)
            if not 0 <= k <= n <= _INT32_MAX or n == 0:
                raise ValueError(
                    f"Line {line} needs 0 ≤ correct ≤ total ≤ {_INT32_MAX} "
                    "and total ≥ 1."
                )
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _-]*", label):
                raise ValueError(f"Line {line} needs a one-dimensional protocol.")
            try:
                method = normalize_protocol(label)
            except ValueError as exc:
                raise ValueError(
                    f"Line {line} needs a known one-dimensional protocol."
                ) from exc
            if method not in PROTOCOLS_1D_LABELS:
                raise ValueError(f"Line {line} needs a one-dimensional protocol.")
            rows.append((k, n, method))
    except csv.Error as exc:
        raise ValueError("Fix the CSV quoting and use one past test per line.") from exc
    if not rows:
        raise ValueError("Enter at least one past test.")
    return tuple(rows)


@dataclass(frozen=True)
class ScanEndpoint:
    n: int
    chance: float
    stable: bool
    dipped: bool

    def trials_label(
        self,
        minimum: int,
        maximum: int,
        target: float,
        *,
        target_text: str | None = None,
    ) -> str:
        if self.stable:
            return f"{self.n} or fewer" if self.n == minimum > 1 else str(self.n)
        if self.dipped:
            label = target_text or _scan_target_text(target, self.chance)
            return f"Dips below {label} at {maximum}"
        return f"Not reached by {maximum}"


def stable_scan(
    sizes: Sequence[int], values: Sequence[float], target: float
) -> ScanEndpoint:
    probabilities = np.asarray(values)
    below = np.flatnonzero(probabilities < target)
    if probabilities[-1] >= target:
        i = int(below[-1]) + 1 if len(below) else 0
        return ScanEndpoint(int(sizes[i]), float(probabilities[i]), True, False)
    dipped = bool(np.any(probabilities >= target))
    i = len(probabilities) - 1 if dipped else int(np.argmax(probabilities))
    return ScanEndpoint(int(sizes[i]), float(probabilities[i]), False, dipped)


def _window_design(
    design: Prior | float, delta: float, criterion: str
) -> tuple[float, float]:
    if not isinstance(design, Prior):
        if isinstance(design, bool) or not math.isfinite(design) or design < 0:
            raise ValueError("Point design d′ must be nonnegative and finite.")
        return float(design), float(
            design > delta if criterion == "difference" else design < delta
        )
    d, mass = _build_prior_quadrature(design, *_design_bounds(design), [delta])
    on_side = d > delta if criterion == "difference" else d < delta
    return float(mass @ d), float(np.clip(mass[on_side].sum(), 0, 1))


def _rejection_probability(
    criterion: str, sizes: NDArray[np.int64], counts: NDArray[np.int64], p: float
) -> FloatArray:
    value = (
        stats.binom.sf(counts - 1, sizes, p)
        if criterion == "difference"
        else stats.binom.cdf(counts, sizes, p)
    )
    return np.asarray(value, dtype=np.float64)


def compute_frequentist_power_curve(
    *,
    method: str,
    criterion: str,
    design_prior: Prior | float,
    n_min: int,
    n_max: int,
    delta: float,
    prob_threshold: float,
) -> pd.DataFrame:
    """Exact one-sided binomial power and attained size at each sample size."""
    if (
        criterion not in ("difference", "similarity")
        or normalize_protocol(method) not in PROTOCOLS_1D_LABELS
        or not isinstance(n_min, Integral)
        or isinstance(n_min, bool)
        or not isinstance(n_max, Integral)
        or isinstance(n_max, bool)
        or not 1 <= n_min <= n_max
        or not math.isfinite(delta)
        or delta <= 0
        or not 0 < prob_threshold < 1
    ):
        raise ValueError(
            "Choose a one-sided goal, positive threshold and valid sample-size range."
        )
    design, _ = _window_design(design_prior, delta, criterion)
    null = float(psi(delta, method))
    alternative = float(psi(design, method))
    eps = np.finfo(np.float64).eps
    alpha = min((1 - prob_threshold) * (1 + 4 * eps), 1 - eps / 2)
    sizes = np.arange(n_min, n_max + 1, dtype=np.int64)
    lo = np.zeros(len(sizes), dtype=np.int64)
    hi = sizes + 1
    increasing = criterion == "difference"
    # Search on a reversed count axis for the lower-tail rule.
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        counts = mid if increasing else sizes - mid
        qualifies = _rejection_probability(criterion, sizes, counts, null) <= alpha
        hi = np.where(qualifies, mid, hi)
        lo = np.where(qualifies, lo, mid + 1)
    counts = lo if increasing else sizes - lo
    return pd.DataFrame(
        {
            "Frequentist": _rejection_probability(
                criterion, sizes, counts, alternative
            ),
            "Frequentist boundary": _rejection_probability(
                criterion, sizes, counts, null
            ),
            "Frequentist cutoff": counts,
        },
        index=pd.Index(sizes, name="n"),
    )


@dataclass(frozen=True)
class SampleSizeComparison:
    table: pd.DataFrame
    bayesian: ScanEndpoint
    frequentist: ScanEndpoint | None
    design_mean: float
    design_side: float
    prior_side: float

    @property
    def sample_size(self) -> int:
        return self.bayesian.n

    @property
    def curves(self) -> pd.DataFrame:
        columns = ["Bayesian"]
        if self.frequentist is not None:
            columns.append("Frequentist")
        return self.table[columns]


def compute_sample_size_comparison(
    *,
    method: str,
    criterion: str,
    design_prior: Prior | float,
    analysis_prior: Prior,
    n_min: int,
    n_max: int,
    target_assurance: float,
    delta: float,
    prob_threshold: float,
    max_hdi_width: float,
    hdi_prob: float,
    progress: Callable[[float], None] | None = None,
) -> SampleSizeComparison:
    with _warning_lock, warnings.catch_warnings():
        # The comparison reports the prior's certainty explicitly. A structural
        # probability at a support endpoint is expected during the count scan.
        warnings.filterwarnings(
            "ignore",
            message=r"delta=.* is at or (below|above) the .* bound .* for d_prime\.",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="HDI-width acceptance counts are disconnected;.*",
            category=UserWarning,
        )
        curve = compute_assurance_curve(
            method=method,
            criterion=criterion,
            design_prior=design_prior,
            analysis_prior=analysis_prior,
            n_min=n_min,
            n_max=n_max,
            target_assurance=target_assurance,
            delta=delta,
            prob_threshold=prob_threshold,
            max_hdi_width=max_hdi_width,
            hdi_prob=hdi_prob,
            progress=progress,
        )
    table = curve.table.rename(columns={"Assurance": "Bayesian"})
    sizes = list(range(n_min, n_max + 1))
    bayes = stable_scan(sizes, table["Bayesian"].tolist(), target_assurance)
    if criterion == "hdi_width":
        return SampleSizeComparison(table, bayes, None, 0.0, 0.0, 0.0)
    null = float(psi(delta, method))
    boundary = []
    for n, limits in zip(sizes, curve._critical_ranges, strict=True):
        if limits is None:
            boundary.append(0.0)
        elif criterion == "difference":
            boundary.append(float(stats.binom.sf(limits[0] - 1, n, null)))
        else:
            boundary.append(float(stats.binom.cdf(limits[1], n, null)))
    table["Bayesian boundary"] = boundary
    freq = compute_frequentist_power_curve(
        method=method,
        criterion=criterion,
        design_prior=design_prior,
        n_min=n_min,
        n_max=n_max,
        delta=delta,
        prob_threshold=prob_threshold,
    )
    table = table.join(freq)
    mean, side = _window_design(design_prior, delta, criterion)
    _, prior_side = _window_design(analysis_prior, delta, criterion)
    frequentist = stable_scan(sizes, table["Frequentist"].tolist(), target_assurance)
    return SampleSizeComparison(table, bayes, frequentist, mean, side, prior_side)


def _scan_target_text(target: float, *values: float) -> str:
    whole = format_percent(target)
    detailed = f"{_fixed(target, 1, scale=100)}%"
    misses = [value for value in values if value < target]
    precise = any(
        format_percent(value) == whole and _fixed(value, 1, scale=100) + "%" != detailed
        for value in misses
    )
    fractional = not math.isclose(target * 100, round(target * 100), abs_tol=1e-12)
    return detailed if precise or (misses and fractional) else whole


def _miss_percent(value: float, target: float, target_text: str | None = None) -> str:
    label = target_text or _scan_target_text(target, value)
    text = f"{_fixed(value, 1, scale=100)}%" if "." in label else format_percent(value)
    return f"just below {label}" if value < target and text == label else text


def comparison_takeaway(
    result: SampleSizeComparison,
    *,
    criterion: str,
    design_prior: Prior | float,
    n_min: int,
    n_max: int,
    target_assurance: float,
    delta: float,
    prob_threshold: float,
    **_: Any,
) -> str:
    b, f = result.bayesian, result.frequentist
    target = target_assurance
    probabilities = (b.chance,) if f is None else (b.chance, f.chance)
    t = _scan_target_text(target, *probabilities)
    if f is None:
        chance = _miss_percent(b.chance, target, t)
        if b.dipped:
            return (
                f"Bayesian assurance dips to {chance} at {n_max} trials, short of {t}."
            )
        if not b.stable:
            return (
                f"At {b.n} trials, the chance of success is {chance}, "
                f"short of the {t} target."
            )
        return sample_size_takeaway(b.n, b.chance, target, True)
    if result.prior_side >= prob_threshold:
        return (
            f"The analysis prior is already {format_percent(result.prior_side)} "
            "certain before any data, so these trial counts are not comparable."
        )
    if not isinstance(design_prior, Prior) and not result.design_side:
        relationship = (
            "equal to"
            if design_prior == delta
            else "below"
            if design_prior < delta
            else "above"
        )
        goal = "a difference" if criterion == "difference" else "similarity"
        return (
            f"Expected d′ is {format_dprime(design_prior)}, {relationship} the "
            f"{format_dprime(delta)} limit, so this study is not set up "
            f"to confirm {goal}."
        )
    nb = b.trials_label(n_min, n_max, target, target_text=t)
    nf = f.trials_label(n_min, n_max, target, target_text=t)

    def miss(row: ScanEndpoint) -> str:
        value = _miss_percent(row.chance, target, t)
        return (
            f"dips to {value} at {n_max}"
            if row.dipped
            else f"reaches only {value} by {n_max}"
        )

    if b.stable and f.stable:
        if b.n == f.n:
            return (
                f"Both approaches need {nb} trials to stay at or above {t} "
                f"through {n_max}."
            )
        difference = ""
        if nb == str(b.n) and nf == str(f.n):
            difference = f" ({abs(b.n - f.n)} {'fewer' if b.n < f.n else 'more'})"
        return (
            f"Bayesian needs {nb} trials vs. {nf} Frequentist{difference} "
            f"to hold {t} through {n_max}."
        )
    if b.stable:
        return (
            f"Bayesian holds {t} from {nb} through {n_max} trials; "
            f"Frequentist {miss(f)}."
        )
    if f.stable:
        return (
            f"Frequentist holds {t} from {nf} through {n_max} trials; "
            f"Bayesian {miss(b)}."
        )
    if b.dipped or f.dipped:
        return f"Bayesian {miss(b)} and Frequentist {miss(f)}, short of {t}."
    best = (
        f"By {n_max} trials, Bayesian reaches only "
        f"{_miss_percent(b.chance, target, t)} "
        f"and Frequentist {_miss_percent(f.chance, target, t)}"
    )
    if isinstance(design_prior, Prior) and result.design_side < target:
        return (
            f"{best}; the design prior puts only {format_percent(result.design_side)} "
            "on this goal."
        )
    return f"{best}, short of {t}."


def sample_size_table(
    result: SampleSizeComparison, n_min: int, n_max: int, target: float
) -> pd.DataFrame:
    probabilities = [
        row.chance for row in (result.bayesian, result.frequentist) if row is not None
    ]
    target_text = _scan_target_text(target, *probabilities)
    rows = []
    for name, row in (
        ("Bayesian", result.bayesian),
        ("Frequentist", result.frequentist),
    ):
        if row is None:
            continue
        chance = _miss_percent(row.chance, target, target_text)
        item = {
            "Approach": name,
            "Trials needed": row.trials_label(
                n_min, n_max, target, target_text=target_text
            ),
            "Chance at n": chance if row.stable else f"{chance} (n = {row.n})",
        }
        if result.frequentist is not None:
            risk = float(result.table.loc[row.n, f"{name} boundary"])
            item["Wrong call if d′ = δ"] = "0%" if risk == 0 else format_percent(risk)
        rows.append(item)
    return pd.DataFrame(rows).set_index("Approach")


def make_sample_size_figure(result: SampleSizeComparison, target: float) -> go.Figure:
    figure = _figure()
    first, last = result.table.index[[0, -1]]
    single = first == last
    for name, color, dash in (
        ("Bayesian", ACCENT, "solid"),
        ("Frequentist", GREY, "dash"),
    ):
        if name in result.table:
            figure.add_scatter(
                x=result.table.index,
                y=result.table[name],
                name=name,
                mode="markers" if single else "lines",
                marker=dict(color=color, size=9),
                line=dict(color=color, dash=dash, width=3),
            )
    figure.add_scatter(
        x=[first - 0.5, last + 0.5] if single else [first, last],
        y=[target, target],
        name="Target",
        mode="lines",
        line=dict(color=THRESHOLD, dash="dot"),
    )
    return figure.update_layout(
        xaxis_title="Trials",
        xaxis=dict(tickvals=[first]) if single else None,
        yaxis_title="Chance of success",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        margin=dict(l=44, r=18, t=20, b=70),
        legend=dict(orientation="h", y=-0.25, font=dict(size=12)),
    )


def generate_sample_size_code(options: Mapping[str, Any]) -> str:
    return (
        "from sensbayes import Prior\n"
        "from sensbayes.dashboard.helpers import compute_sample_size_comparison\n\n"
        f"comparison = {_call('compute_sample_size_comparison', options)}\n"
        "print(comparison.table)\n"
    )


def history_noise_items(values: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """An adjustment is active only when the entered noise levels differ."""
    return tuple(sorted(values.items())) if len(set(values.values())) > 1 else ()


def history_protocol_warning(message: Warning | str) -> bool:
    return "assume equal perceptual noise (Ennis, 2012)" in str(message)


def history_protocol_notice(
    protocols: Sequence[str],
    method: str,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> str:
    sources = sorted(set(protocols))
    if not sources or sources == [method]:
        return ""
    label = PROTOCOLS_1D_LABELS[method]
    if noise_items:
        values = ", ".join(
            f"{PROTOCOLS_1D_LABELS[key]} = {value:.2f}" for key, value in noise_items
        )
        return (
            f"Past tests are adjusted to the {label} scale using your relative "
            f"perceptual noise settings ({values})."
        )
    names = ", ".join(PROTOCOLS_1D_LABELS[key] for key in sources)
    return (
        f"Past tests use {names} while the current test uses {label}. "
        "Equal perceptual noise across protocols is assumed unless adjusted in Details."
    )


def planning_protocol_notice(priors: Sequence[object], method: str) -> str:
    label = PROTOCOLS_1D_LABELS[method]
    adjusted: set[str] = set()
    unadjusted: set[str] = set()
    for prior in priors:
        if not isinstance(prior, Prior) or not prior.history_protocols:
            continue
        if set(prior.history_protocols) == {method}:
            continue
        if prior.history_noise_calibrated:
            adjusted.update(prior.history_protocols)
        else:
            unadjusted.update(prior.history_protocols)
    parts: list[str] = []
    if adjusted:
        names = ", ".join(PROTOCOLS_1D_LABELS[key] for key in sorted(adjusted))
        parts.append(
            f"Past tests use {names}. They are adjusted to the {label} scale "
            "using your noise settings in Priors and protocols."
        )
    if unadjusted:
        names = ", ".join(PROTOCOLS_1D_LABELS[key] for key in sorted(unadjusted))
        parts.append(
            f"Past tests use {names} while the planned test uses {label}. "
            "Equal perceptual noise is assumed. To change this, choose "
            f"{label} in Priors and protocols and set the noise in Details there."
        )
    return " ".join(parts)


@lru_cache(maxsize=24)
def _dashboard_history_base(
    studies: tuple[Study, ...],
    target_method: str | None = None,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> HistoricalPriorResult:
    return _fit_historical_prior(
        studies,
        robust_weight=0.0,
        target_method=target_method if noise_items else None,
        protocol_noise=dict(noise_items) if noise_items else None,
    )


def fit_dashboard_history(
    studies: tuple[Study, ...],
    safeguard: float,
    target_method: str | None = None,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> tuple[HistoricalPriorResult, tuple[str, ...]]:
    if not math.isfinite(safeguard) or not 0 <= safeguard < 1:
        raise ValueError("Safeguard weight must be at least zero and less than one.")
    base = _dashboard_history_base(
        studies, target_method if noise_items else None, noise_items
    )
    history = (
        replace(
            base,
            prior=Prior.mixture(
                [base.map_prior, base.robust_component], [1.0 - safeguard, safeguard]
            ),
            robust_weight=safeguard,
        )
        if safeguard
        else base
    )
    return history, _historical_fit_messages(base)


@lru_cache(maxsize=64)
def dashboard_history_ess(
    studies: tuple[Study, ...],
    safeguard: float,
    protocol: str,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> PriorESSResult:
    history, _ = fit_dashboard_history(studies, safeguard, protocol, noise_items)
    with _warning_lock, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Historical protocols .* assume equal perceptual noise"
        )
        warnings.filterwarnings(
            "ignore",
            message=(
                "Expected reference posterior variance rose during"
                r" the prior ESS scan\."
            ),
            category=UserWarning,
        )
        result = prior_ess(history.prior, protocol, return_details=True)
    assert isinstance(result, PriorESSResult)
    return result


@lru_cache(maxsize=64)
def history_study_size(
    studies: tuple[Study, ...],
    protocol: str,
    delta: float,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> str:
    history, _ = fit_dashboard_history(studies, 0.0, protocol, noise_items)
    curve = compute_assurance_curve(
        method=protocol,
        criterion="difference",
        design_prior=history.map_prior,
        analysis_prior=Prior.half_normal(),
        n_min=10,
        n_max=100,
        target_assurance=0.8,
        delta=delta,
        prob_threshold=0.95,
        max_hdi_width=1.2,
        hdi_prob=0.95,
    )
    row = stable_scan(list(range(10, 101)), curve.table["Assurance"].tolist(), 0.8)
    name = PROTOCOLS_1D_LABELS[protocol]
    if row.stable:
        n = row.trials_label(10, 100, 0.8)
        return (
            "Planning with these past tests (using no history in the final analysis) "
            f"needs {n} {name} trials to hold an 80% chance of confirming d′ > "
            f"{format_dprime(delta)} through 100."
        )
    target_text = _scan_target_text(0.8, row.chance)
    chance = _miss_percent(row.chance, 0.8, target_text)
    if row.dipped:
        return (
            f"Planning with these past tests dips to {chance} at 100 {name} trials, "
            f"short of {target_text}."
        )
    _, side = _window_design(history.map_prior, delta, "difference")
    prefix = (
        f"By 100 {name} trials, planning with these past tests reaches only {chance}"
    )
    if side < 0.8:
        return (
            f"{prefix} (short of {target_text}); "
            "the historical design prior gives only "
            f"{format_percent(side)} chance that d′ exceeds {format_dprime(delta)}."
        )
    return f"{prefix}, short of {target_text}."


def history_table(
    fits: Mapping[str, BayesDiscrimResult],
    conflict: PriorConflictResult,
    delta: float,
    level: float,
) -> pd.DataFrame:
    rows = []
    weights = (None, 1 - conflict.posterior_robust_weight, 1.0)
    for name, weight in zip(HISTORY_MODELS, weights, strict=True):
        if name not in fits:
            continue
        fit = fits[name]
        lower, upper = fit.hdi(level)
        rows.append(
            {
                "Model": name,
                "d′": format_dprime(fit.mean),
                f"{format_interval_level(level)} interval": format_interval(
                    lower, upper
                ),
                "Chance d′ > δ": format_percent(fit.prob_different(delta)),
                "Weight on history": "—"
                if weight is None
                else "100%"
                if weight == 1
                else format_percent(weight),
            }
        )
    return pd.DataFrame(rows).set_index("Model")


def history_takeaway(
    fits: Mapping[str, BayesDiscrimResult],
    conflict: PriorConflictResult,
    delta: float,
    level: float,
) -> str:
    neutral, robust, bare = HISTORY_MODELS
    active = fits[robust] if robust in fits else fits[bare]
    no, yes = fits[neutral], active
    unusual = conflict.level != "none"
    prob = format_percent(yes.prob_different(delta))
    if unusual and robust not in fits:
        return (
            "This result conflicts with past tests and the safeguard is off. "
            f"The chance of a difference that matters is {prob} with them, "
            f"{format_percent(no.prob_different(delta))} without."
        )
    if unusual:
        before = format_percent(1 - conflict.prior_robust_weight)
        after = format_percent(1 - conflict.posterior_robust_weight)
        if conflict.weight_shift >= 0.10:
            change = (
                "conflicts with past tests. The safeguard cuts"
                if conflict.level == "strong"
                else "is at the edge of past tests. The safeguard lowers"
            )
            return (
                f"This result {change} history’s weight from {before} to {after}, "
                f"so the chance of a difference that matters is {prob}."
            )
        return (
            "This result is unusual given past tests, but history still carries "
            f"{after} "
            "of the weight. Check that the past tests are comparable."
        )
    return (
        "No conflict with past tests. With them, the "
        f"{format_interval_level(level)} interval is "
        f"{format_interval(*yes.hdi(level))}; "
        f"without them, it is {format_interval(*no.hdi(level))}."
    )


def history_footnote(
    count: int, sample: bool, protocol: str, level: str, ess: PriorESSResult | None
) -> str:
    tests = f"{count} past {'test' if count == 1 else 'tests'}" + (
        " (sample data)" if sample else ""
    )
    if level == "strong":
        return f"{tests} · History agreement: Strong conflict"
    assert ess is not None
    name = PROTOCOLS_1D_LABELS[protocol]
    n = int(_fixed(ess.ess, 0))
    if ess.capped:
        equivalent = f"more than 500 {name} trials"
    elif n == 0:
        equivalent = f"less than 1 {name} trial"
    else:
        equivalent = f"about {n} {name} {'trial' if n == 1 else 'trials'}"
    agreement = "Consistent" if level == "none" else "Mild tension"
    return (
        f"{tests} · Before this result, history was worth {equivalent} "
        f"· History agreement: {agreement}"
    )


def make_history_figure(
    fits: Mapping[str, BayesDiscrimResult],
    delta: float,
    priors: Mapping[str, Prior] | None = None,
) -> go.Figure:
    figure = _figure(385 if priors else 345)
    upper = max(delta * 1.10, *(f.mean + 4 * f.sd for f in fits.values()))
    overlay_labels = {
        1: "With safeguard (before data)",
        2: "No safeguard (before data)",
    }
    colors = (GREY, ACCENT, INK)
    styles = ("dash", "solid", "dot")
    for i in (1, 0, 2):
        name = HISTORY_MODELS[i]
        fit = fits.get(name)
        if fit is None:
            continue
        figure.add_scatter(
            x=fit.d_grid,
            y=fit.d_pdf,
            name=name,
            mode="lines",
            line=dict(color=colors[i], dash=styles[i], width=3),
            legendrank=i,
        )
        if priors is not None and name in priors:
            prior = priors[name]
            x, mass = _build_prior_quadrature(prior, *_design_bounds(prior))
            mean = float(x @ mass)
            upper = max(upper, mean + 4 * math.sqrt(float(mass @ (x - mean) ** 2)))
            figure.add_scatter(
                x=x,
                y=prior_density_on_bounds(x, prior, (0, 8)),
                name=overlay_labels[i],
                mode="lines",
                opacity=0.6,
                line=dict(color=colors[i], dash="dashdot"),
            )
    upper = min(8.0, upper)
    _threshold(figure, delta, 0, upper)
    return figure.update_layout(
        xaxis=dict(title="d′", range=[0, upper]),
        yaxis_title="Density",
        margin=dict(l=44, r=18, t=26, b=118 if priors else 87),
        legend=dict(orientation="h", y=-0.28, font=dict(size=12)),
    )


def generate_history_code(
    studies: tuple[Study, ...],
    safeguard: float,
    correct: int,
    total: int,
    protocol: str,
    delta: float,
    level: float,
    noise_items: tuple[tuple[str, float], ...] = (),
) -> str:
    calibration = (
        f", target_method={protocol!r}, protocol_noise={dict(noise_items)!r}"
        if noise_items
        else ""
    )
    return (
        "from sensbayes import Prior, discrim_bayes, prior_from_history\n\n"
        f"studies = {list(studies)!r}\n"
        "history = prior_from_history(studies, "
        f"robust_weight={safeguard!r}{calibration})\n"
        f"new_test = dict(correct={correct}, total={total}, method={protocol!r})\n"
        "conflict = history.evaluate_conflict(**new_test)\n"
        "priors = {'No history': Prior.half_normal(), "
        "'History, no safeguard': history.map_prior}\n"
        "if history.robust_weight:\n"
        "    priors['History with safeguard'] = history.prior\n"
        "for model, prior in priors.items():\n"
        "    fit = discrim_bayes(**new_test, dprime_prior=prior)\n"
        f"    print(model, fit.mean, fit.hdi({level!r}), "
        f"fit.prob_different({delta!r}))\n"
        "print(conflict)\n"
    )


@dataclass(frozen=True)
class RankingData:
    rankings: tuple[tuple[str, ...], ...]
    counts: tuple[int, ...]
    weights: tuple[float, ...]
    products: tuple[str, ...]
    subjects: tuple[str, ...] | None = None

    @property
    def blocks(self) -> tuple[tuple[str, ...], ...]:
        return tuple(tuple(sorted(row)) for row in self.rankings)

    @property
    def effective_trials(self) -> float:
        return math.fsum(n * w for n, w in zip(self.counts, self.weights, strict=True))

    def preview(self) -> pd.DataFrame:
        rows: dict[str, Any] = {
            "Ranking": [";".join(row) for row in self.rankings[:12]],
            "Count": self.counts[:12],
            "Weight": self.weights[:12],
        }
        if self.subjects is not None:
            rows["Subject"] = self.subjects[:12]
        return pd.DataFrame(rows)


_RANKING_PUBLISHED = {
    "Ennis & Ennis (2013) Table 3": ennis2013_table3,
    "McKeon single gifts": mckeon_gifts,
}
RANKING_SAMPLE_CSV = (
    "ranking,count\nA;B;C,16\nA;C;B,8\nB;A;C,4\nB;C;A,2\nC;A;B,1\nC;B;A,1\n"
)
_RANKING_PANEL = (
    ("ABC", 5, "ACB", 1),
    ("ABC", 4, "BAC", 2),
    ("ABC", 4, "ACB", 2),
    ("ABC", 5, "BAC", 1),
    ("ACB", 4, "ABC", 2),
    ("BAC", 4, "ABC", 2),
    ("ABC", 3, "ACB", 3),
    ("ACB", 5, "CAB", 1),
    ("ABC", 6, "", 0),
    ("BAC", 3, "BCA", 3),
    ("ABC", 4, "BAC", 2),
    ("ACB", 3, "BCA", 3),
)
_RANKING_DECIMAL = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_RANKING_INT = re.compile(r"[0-9]+")


def ranking_presets() -> dict[str, RankingData]:
    """Return the five shared, deterministic ranking fixtures."""
    output = {
        "Three-product test": parse_ranking_csv(RANKING_SAMPLE_CSV),
        "Unanimous ranking": parse_ranking_csv("ranking,count\nA;B;C,30\n"),
    }
    for name, loader in _RANKING_PUBLISHED.items():
        data = loader()
        counts = tuple(data["counts"])
        output[name] = RankingData(
            tuple(data["rankings"]),
            counts,
            (1.0,) * len(counts),
            tuple(data["products"]),
        )
    panel = "ranking,count,subject_id\n" + "".join(
        f"{';'.join(row)},{count},P{i:02d}\n"
        for i, (first, n1, second, n2) in enumerate(_RANKING_PANEL, 1)
        for row, count in ((first, n1), (second, n2))
        if count
    )
    output["Subject panel (hierarchical)"] = parse_ranking_csv(panel)
    return output


_CSV_TOKEN = re.compile(r'"[^"]*(?:""[^"]*)*"|[^",\r\n]+|\r\n|[,"\r\n]')
_RANKING_FIELD_LIMIT = 131_072


def _check_csv_quotes(text: str) -> None:
    # csv.reader(strict=True) still treats quotes within an unquoted field as text.
    at_boundary = True
    for match in _CSV_TOKEN.finditer(text):
        token = match.group()
        if token in (",", "\r", "\n", "\r\n"):
            at_boundary = True
        elif at_boundary and token != '"':
            at_boundary = False
        else:
            raise ValueError("CSV contains an unescaped or misplaced quote.")


def parse_ranking_csv(source: str | bytes) -> RankingData:
    """Read structurally valid hard rankings and retain their positive mass."""
    raw = source.encode("utf-8") if isinstance(source, str) else source
    if len(raw) > _CSV_MAX_BYTES:
        raise ValueError("Ranking CSV must be at most 1 MB.")
    if b"\0" in raw:
        raise ValueError("Ranking CSV must not contain NUL bytes.")
    try:
        text = raw.decode("utf-8-sig")
        if '"' in text:
            _check_csv_quotes(text)
        rows = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(rows, [])
        if (
            "ranking" not in header
            or len(header) != len(set(header))
            or set(header) - {"ranking", "count", "weight", "subject_id"}
        ):
            raise ValueError(
                "Use one ranking column and optional count, weight, subject_id columns."
            )
        paths: list[tuple[str, ...]] = []
        counts: list[int] = []
        weights: list[float] = []
        subjects: list[str] | None = [] if "subject_id" in header else None
        row_count = 0
        for row in rows:
            if not row:
                continue
            if any(len(field) > _RANKING_FIELD_LIMIT for field in row):
                raise ValueError(
                    "Ranking CSV fields must be at most 131,072 characters."
                )
            row_count += 1
            if row_count > 2000:
                raise ValueError("Ranking CSV must have 1 to 2,000 rows.")
            if len(row) != len(header):
                raise ValueError(f"Row {row_count} does not match the CSV header.")
            cells = dict(zip(header, row, strict=True))
            path = cells["ranking"]
            if (";" in path and "|" in path) or "\n" in path or "\r" in path:
                raise ValueError(
                    f"Use one separator (; or |) and no line breaks in row {row_count}."
                )
            items = tuple(label.strip() for label in re.split("[;|]", path))
            if (
                not 2 <= len(items) <= 12
                or not all(items)
                or len(set(items)) != len(items)
            ):
                raise ValueError(
                    f"Row {row_count} needs 2 to 12 distinct, nonblank products."
                )
            count_text = cells.get("count", "1").strip()
            if (
                not _RANKING_INT.fullmatch(count_text)
                or len(count_text.lstrip("0")) > 10
            ):
                raise ValueError(
                    f"Row {row_count} count must be an integer from 0 to 2147483647."
                )
            count = int(count_text.lstrip("0") or "0")
            if count > _INT32_MAX:
                raise ValueError(
                    f"Row {row_count} count must be an integer from 0 to 2147483647."
                )
            weight_text = cells.get("weight", "1").strip()
            if not _RANKING_DECIMAL.fullmatch(weight_text):
                raise ValueError(
                    f"Row {row_count} weight must be finite and nonnegative."
                )
            weight = float(weight_text)
            if weight == 0.0 and re.search(r"[1-9]", re.split("[eE]", weight_text)[0]):
                raise ValueError("Nonzero ranking weight is too small to represent.")
            if (
                not math.isfinite(weight)
                or weight < 0
                or not math.isfinite(count * weight)
            ):
                raise ValueError(
                    f"Row {row_count} weight must be finite and nonnegative."
                )
            subject = cells.get("subject_id", "")
            if subjects is not None and (
                not subject.strip() or "\r" in subject or "\n" in subject
            ):
                raise ValueError(
                    f"Row {row_count} subject_id must be nonblank "
                    "and contain no line breaks."
                )
            if count * weight:
                paths.append(items)
                counts.append(count)
                weights.append(weight)
                if subjects is not None:
                    subjects.append(subject.strip())
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Ranking CSV must be valid UTF-8 CSV.") from error

    data = RankingData(
        tuple(paths),
        tuple(counts),
        tuple(weights),
        tuple(dict.fromkeys(item for path in paths for item in path)),
        tuple(subjects) if subjects is not None else None,
    )
    try:
        total = data.effective_trials
    except OverflowError:
        total = math.inf
    if not paths:
        raise ValueError(
            "Ranking CSV needs at least one row with positive effective weight."
        )
    if not 0 < total <= 1e15:
        raise ValueError("Total effective weight must be finite and at most 1e15.")
    if len(data.products) > 20:
        raise ValueError("The Ranking tab supports up to 20 active products.")
    if (
        sum(math.factorial(len(block)) for block in set(data.blocks) if len(block) <= 8)
        > 50_000
    ):
        raise ValueError(
            "The prediction workload exceeds 50,000 permutations. Use smaller blocks."
        )
    return data


def ranking_csv(data: RankingData) -> str:
    """Serialize the canonical ranking rows for cross-language comparison."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    headers = ["ranking", "count", "weight"]
    if data.subjects is not None:
        headers.append("subject_id")
    writer.writerow(headers)
    for i, (path, count, weight) in enumerate(
        zip(data.rankings, data.counts, data.weights, strict=True)
    ):
        row = [";".join(path), str(count), format(weight, ".17g")]
        if data.subjects is not None:
            row.append(data.subjects[i])
        writer.writerow(row)
    return stream.getvalue()


def ranking_reference_choices(products: Sequence[str]) -> dict[str, str]:
    choices = {f"item:{i}": product for i, product in enumerate(products)}
    if "mean" not in products:
        label = "Mean (zero-sum)"
        if label in products:
            label = "Zero-sum centering (average = 0)"
        while label in products:
            label += " [centering]"
        choices["center:mean"] = label
    return choices


def ranking_tier(
    data: RankingData,
    dependency: str,
    hierarchical: bool,
    *,
    draws: int | None = None,
) -> int:
    """Validate the active likelihood groups before looking for a sampler."""
    blocks = data.blocks
    sizes = {len(block) for block in blocks}
    if dependency not in {"equal", "free"}:
        raise ValueError("Choose Equal or Free rank dependency.")
    if dependency == "free" and (len(sizes) != 1 or min(sizes) < 3):
        raise ValueError(
            "Free rank dependency requires one active block size of at least 3."
        )
    if draws is not None and (
        not isinstance(draws, Integral) or not 2 <= draws <= 5000
    ):
        raise ValueError("Draws per chain must be an integer from 2 to 5000.")
    active = list(set(blocks))
    if hierarchical:
        if data.subjects is None or len(set(data.subjects)) < 2:
            raise ValueError(
                "Subject-level variation needs at least two active subjects."
            )
        active = [block for _, block in set(zip(data.subjects, blocks, strict=True))]
    transitions = sum(
        len(block) * (len(block) - 1) * (1 << (len(block) - 2)) for block in active
    )
    if transitions > 250_000:
        raise ValueError(
            "The likelihood exceeds 250,000 DP transitions. "
            "Use blocks of 8 items or fewer."
        )
    return (
        1
        if len(data.products) <= 3 and dependency == "equal" and not hierarchical
        else 2
    )


@dataclass(frozen=True)
class RankingOptions:
    order: str = "low_to_high"
    dependency: str = "equal"
    reference_key: str = "item:0"
    prior_sd: float = 2.5
    delta: float = 0.5
    level: float = 0.95
    hierarchical: bool = False
    concentration: float = 2.0
    sigma: float = 0.5

    def mle_arguments(self, data: RankingData) -> dict[str, Any]:
        """Resolve the inputs shared by both ranking likelihoods."""
        if self.order not in {"low_to_high", "high_to_low"}:
            raise ValueError("Choose a valid rank order.")
        if not math.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("Smallest d′ that matters must be positive and finite.")
        if not 0.5 <= self.level <= 0.99:
            raise ValueError("Interval level must lie between 50 and 99 percent.")
        products = data.products
        choices = ranking_reference_choices(products)
        if self.reference_key not in choices:
            raise ValueError("Choose a reference from the current products.")
        reference: str | None = choices[self.reference_key]
        if self.reference_key == "center:mean":
            reference = "mean"
        elif reference == "mean":
            products = (reference, *(label for label in products if label != reference))
            reference = None
        return dict(
            rankings=data.rankings,
            counts=data.counts,
            weights=data.weights,
            products=products,
            order=self.order,
            reference=reference,
            dependency=self.dependency,
            delta=self.delta,
            conf_level=self.level,
        )

    def arguments(self, data: RankingData) -> dict[str, Any]:
        for value, label in (
            (self.prior_sd, "Contrast prior SD"),
            (
                self.concentration if self.dependency == "free" else 1,
                "Threshold concentration",
            ),
            (self.sigma if self.hierarchical else 1, "Between-subject SD prior scale"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be positive and finite.")
        args = self.mle_arguments(data)
        args["hdi_prob"] = args.pop("conf_level")
        args["r_concentration"] = self.concentration
        prior = Prior.normal(0, self.prior_sd)
        if self.hierarchical:
            args.update(
                subject_id=data.subjects,
                mu_prior=prior,
                sigma_prior=Prior.half_normal(self.sigma),
            )
        else:
            args["dprime_prior"] = prior
        return args


def fit_ranking(
    data: RankingData,
    options: RankingOptions,
    sampling: Mapping[str, Any],
) -> tuple[BayesRankingResult, tuple[str, ...]]:
    runner = hierarchical_ranking_bayes if options.hierarchical else ranking_bayes
    with _warning_lock, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fit = runner(**options.arguments(data), **sampling)
    return fit, tuple(dict.fromkeys(str(warning.message) for warning in captured))


@lru_cache(maxsize=24)
def cached_ranking_quadrature(
    data: RankingData,
    options: RankingOptions,
) -> tuple[BayesRankingResult, tuple[str, ...]]:
    return fit_ranking(data, options, {"backend": "quadrature"})


@lru_cache(maxsize=24)
def _ranking_mle_cache(
    data: RankingData,
    options: RankingOptions,
) -> FrequentistRankingResult:
    with _warning_lock, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Weighted rankings use a pseudo-likelihood"
        )
        return ranking_mle(**options.mle_arguments(data))


def cached_ranking_mle(
    data: RankingData, options: RankingOptions
) -> FrequentistRankingResult:
    """Cache the full active design and the shared likelihood controls."""
    return _ranking_mle_cache(
        data,
        RankingOptions(
            order=options.order,
            dependency=options.dependency,
            reference_key=options.reference_key,
            delta=options.delta,
            level=options.level,
        ),
    )


def generate_ranking_code(
    data: RankingData,
    options: RankingOptions,
    sampling: Mapping[str, Any],
    preset: str,
    *,
    comparison: bool = False,
    mle_only: bool = False,
) -> str:
    calls = []
    imports = []
    prefix = ""
    if not mle_only:
        function = (
            "hierarchical_ranking_bayes" if options.hierarchical else "ranking_bayes"
        )
        imports.extend(["Prior", function])
        calls.append(("fit", function, {**options.arguments(data), **sampling}))
    if (mle_only or comparison) and not options.hierarchical:
        imports.append("ranking_mle")
        calls.append(("mle", "ranking_mle", options.mle_arguments(data)))
    if preset in _RANKING_PUBLISHED:
        loader = _RANKING_PUBLISHED[preset].__name__
        imports.append(loader)
        prefix = f"data = {loader}()\n"
    code = [f"from sensbayes import {', '.join(imports)}\n\n" + prefix]
    for name, function, args in calls:
        if prefix:
            args = {k: v for k, v in args.items() if k not in {"rankings", "counts"}}
            extra = "".join(
                f"    {key}={_code(value)},\n" for key, value in args.items()
            )
            call = (
                f"{function}(\n"
                '    rankings=data["rankings"],\n    counts=data["counts"],\n'
                f"{extra})"
            )
        else:
            call = _call(function, args)
        code.append(f"{name} = {call}\nprint({name}.product_summary)")
    return code[0] + "\n\n".join(code[1:])


def ranking_takeaway(fit: BayesRankingResult, data: RankingData) -> str:
    table = fit.product_summary.set_index("product").loc[list(fit.products)]
    ordered = table.reset_index().sort_values("mean", ascending=False, kind="stable")
    lead, second = ordered.iloc[0], ordered.iloc[1]
    gap = float(lead["mean"] - second["mean"])
    best = table.index[table["prob_best"].max() - table["prob_best"] <= 1e-12]
    close_means = table.index[float(lead["mean"]) - table["mean"] <= 0.01]
    ties = best if len(best) > 1 else close_means
    if len(ties) > 1:
        text = f"Top products are closely tied ({', '.join(map(str, ties))})."
    else:
        centered = fit.reference == "mean" and "mean" not in fit.products
        comparison = "the mean product location" if centered else f"{fit.reference}"
        difference = float(lead["mean"])
        if not centered and lead["product"] == fit.reference:
            comparison = str(second["product"])
            difference = gap
        text = (
            f"{lead['product']} is {format_dprime(difference)} d′ above {comparison} "
            f"and has a {format_percent(float(lead['prob_best']))} "
            "chance of being best."
        )
    if len(set(data.rankings)) == 1:
        text += (
            " All observed rankings agree. "
            "The prior scale helps determine the finite estimates."
        )
    if fit.tau_mu_summary is not None:
        tau = float(fit.tau_mu_summary.iloc[0]["mean"])
        text += f" Between-subject SD is {format_dprime(tau)} d′."
    return text


def ranking_summary_table(fit: BayesRankingResult, level: float) -> pd.DataFrame:
    data = fit.product_summary
    return pd.DataFrame(
        {
            "Product": data["product"],
            "Mean d′": data["mean"].map(format_dprime),
            "SD": data["sd"].map(format_dprime),
            f"{format_interval_level(level)} interval": [
                format_interval(low, high)
                for low, high in zip(data.hdi_low, data.hdi_high, strict=True)
            ],
            "Chance best": data["prob_best"].map(format_percent),
        }
    )


def ranking_tau_table(data: pd.DataFrame, level: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mean": data["mean"].map(format_dprime),
            "SD": data["sd"].map(format_dprime),
            "Median": data["median"].map(format_dprime),
            f"{format_interval_level(level)} interval": [
                format_interval(low, high)
                for low, high in zip(data.hdi_low, data.hdi_high, strict=True)
            ],
        }
    )


def ranking_pairwise_table(fit: BayesRankingResult, level: float) -> pd.DataFrame:
    data = fit.pairwise_summary
    return pd.DataFrame(
        {
            "Pair": [
                f"{a} − {b}"
                for a, b in zip(data.product_a, data.product_b, strict=True)
            ],
            "Mean d′": data["mean"].map(format_dprime),
            f"{format_interval_level(level)} interval": [
                format_interval(low, high)
                for low, high in zip(data.hdi_low, data.hdi_high, strict=True)
            ],
            "Chance A > B": data["prob_greater"].map(format_percent),
            "Chance |d′| > δ": data["prob_different"].map(format_percent),
            "Chance |d′| ≤ δ": data["prob_similar"].map(format_percent),
        }
    )


def ranking_prediction_table(
    fit: BayesRankingResult | FrequentistRankingResult,
) -> pd.DataFrame:
    top = fit.predicted_probs.nlargest(12, "probability")
    return pd.DataFrame(
        {
            "Ranking": ["; ".join(map(str, row)) for row in top["permutation"]],
            "Probability": top["probability"].map(format_percent),
        }
    )


def _ranking_axis_labels(labels: Sequence[Any]) -> list[str]:
    names = list(map(str, labels))
    limit = 29

    def keep_both_ends(name: str, width: int) -> str:
        if len(name) <= width:
            return name
        return f"{name[: width // 2]}…{name[-((width - 1) // 2) :]}"

    shown = [name if len(name) <= limit else name[: limit - 1] + "…" for name in names]
    counts = Counter(shown)
    for i, label in enumerate(shown):
        if counts[label] > 1:
            shown[i] = keep_both_ends(names[i], limit)

    # Reserve every existing label before numbering the remaining collisions.
    counts = Counter(shown)
    reserved = set(shown)
    for i, label in enumerate(shown):
        if counts[label] == 1:
            continue
        number = 1
        while True:
            suffix = f" ({number})"
            candidate = keep_both_ends(names[i], limit - len(suffix)) + suffix
            if candidate not in reserved:
                shown[i] = candidate
                reserved.add(candidate)
                break
            number += 1
    return [html.escape(label) for label in shown]


def make_ranking_forest_figure(fit: BayesRankingResult) -> go.Figure:
    data = fit.product_summary.sort_values("mean", ascending=False, kind="stable")
    short = dict(zip(fit.products, _ranking_axis_labels(fit.products), strict=True))
    labels = [short[product] for product in data["product"]]
    y = np.arange(len(labels))
    figure = _figure(max(265, len(labels) * 26 + 100))
    centered = fit.reference == "mean" and "mean" not in fit.products
    colors = [
        GREY if not centered and name == fit.reference else ACCENT
        for name in data["product"]
    ]
    figure.add_scatter(
        x=data["mean"],
        y=y,
        text=[html.escape(str(label)) for label in data["product"]],
        mode="markers",
        marker=dict(color=colors, size=8),
        error_x=dict(
            type="data",
            array=data["hdi_high"] - data["mean"],
            arrayminus=data["mean"] - data["hdi_low"],
            symmetric=False,
            color=ACCENT,
        ),
        hovertemplate="%{text}: %{x:.2f} d′<extra></extra>",
    )
    figure.add_vline(x=0, line_color=GREY, line_dash="dash")
    figure.update_yaxes(
        tickvals=y,
        ticktext=labels,
        autorange="reversed",
        automargin=True,
        zeroline=False,
    )
    figure.update_xaxes(title="Product location (d′)")
    return figure


def ranking_heatmap_color(value: float) -> tuple[str, str, float]:
    # The ramp stops at a mid terracotta so ink labels stay above 4.5:1 everywhere.
    start, end = (239, 236, 228), (202, 127, 108)
    rgb = tuple(round(a + (b - a) * value) for a, b in zip(start, end, strict=True))

    def luminance(color: Sequence[int]) -> float:
        linear = [
            c / 255 / 12.92
            if c / 255 <= 0.04045
            else ((c / 255 + 0.055) / 1.055) ** 2.4
            for c in color
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    light = luminance(rgb)
    ink = (light + 0.05) / (luminance((26, 39, 33)) + 0.05)
    paper = (luminance((252, 251, 248)) + 0.05) / (light + 0.05)
    return (
        "#" + "".join(f"{c:02x}" for c in rgb),
        INK if ink >= paper else "#FCFBF8",
        max(ink, paper),
    )


def make_ranking_heatmap_figure(fit: BayesRankingResult) -> go.Figure:
    short = dict(zip(fit.products, _ranking_axis_labels(fit.products), strict=True))
    names = fit.rank_probabilities.index
    labels = [short[product] for product in names]
    values = fit.rank_probabilities.to_numpy()
    size = len(labels)
    figure = _figure(max(275, 24 * size + 104))
    # Quantize each cell explicitly so contrast uses the exact painted fill.
    fills = sorted({ranking_heatmap_color(float(value))[0] for value in values.ravel()})
    colors = {fill: i for i, fill in enumerate(fills)}
    z = [
        [colors[ranking_heatmap_color(float(value))[0]] for value in row]
        for row in values
    ]
    count = len(fills)
    scale = [
        [x, fill] for i, fill in enumerate(fills) for x in (i / count, (i + 1) / count)
    ]
    figure.add_heatmap(
        z=z,
        zmin=-0.5,
        zmax=count - 0.5,
        colorscale=scale,
        showscale=False,
        customdata=values,
        text=[[html.escape(str(name))] * size for name in names],
        y=list(range(size)),
        x=list(range(1, size + 1)),
        hovertemplate="%{text}<br>Rank %{x}: %{customdata:.1%}<extra></extra>",
    )
    if size <= 12:
        for y, row in enumerate(values):
            for x, value in enumerate(row, 1):
                _, foreground, _ = ranking_heatmap_color(float(value))
                figure.add_annotation(
                    x=x,
                    y=y,
                    text=f"{value:.0%}",
                    showarrow=False,
                    font=dict(color=foreground, size=8 if size > 8 else 11),
                )
    ranks = list(range(1, size + 1)) if size <= 12 else [1, *range(4, size + 1, 4)]
    figure.update_xaxes(title="Rank (1 is best)", tickvals=ranks, tickangle=0)
    figure.update_yaxes(
        tickvals=list(range(size)),
        ticktext=labels,
        autorange="reversed",
        automargin=True,
    )
    return figure


_RANKING_MLE_COLOR = GREY
RANKING_POOLING_NOTE = (
    "Pooled MLE standard errors and p-values treat repeated rankings from the same "
    "subject as independent."
)
RANKING_MLE_AGGREGATE_NOTE = (
    "Frequentist MLE fits aggregate rankings only. Clear "
    "'Fit subject-level variation' to compare."
)


def _mle_number(value: float) -> str:
    return format_dprime(value) if math.isfinite(value) else "—"


def _mle_interval(low: float, high: float) -> str:
    return (
        format_interval(low, high)
        if math.isfinite(low) and math.isfinite(high)
        else "—"
    )


def _mle_p(value: float) -> str:
    return format_pvalue(value) if math.isfinite(value) else "—"


def ranking_mle_takeaway(fit: FrequentistRankingResult) -> str:
    table = fit.product_summary.set_index("product").loc[list(fit.products)]
    lead = table["estimate"].idxmax()
    high = float(table.loc[lead, "estimate"])
    tied = table.index[high - table["estimate"] <= 0.01].tolist()
    if len(tied) > 1:
        return (
            "Top products are closely tied by MLE (" + ", ".join(map(str, tied)) + ")."
        )
    prefix = f"MLE {format_interval_level(fit.conf_level)} CI"
    if lead == fit.reference and fit.reference in fit.products:
        runner = table.drop(index=lead)["estimate"].idxmax()
        pairs = fit.pairwise_summary
        forward = (pairs.product_a == lead) & (pairs.product_b == runner)
        reverse = (pairs.product_a == runner) & (pairs.product_b == lead)
        row = pairs[forward | reverse].iloc[0]
        diff, low, high = float(row.estimate), float(row.ci_low), float(row.ci_high)
        if row.product_b == lead:
            diff, low, high = -diff, -high, -low
        return (
            f"{lead} leads {runner} by {format_dprime(diff)} d′ "
            f"({prefix} {format_interval(low, high)})."
        )
    ref_label = (
        fit.reference if fit.reference in fit.products else "the mean product location"
    )
    highest = float(table.loc[lead, "estimate"])
    low, high = map(float, table.loc[lead, ["ci_low", "ci_high"]])
    return (
        f"{lead} is {format_dprime(highest)} d′ above {ref_label} "
        f"({prefix} {format_interval(low, high)})."
    )


def ranking_mle_caption(fit: FrequentistRankingResult) -> str:
    if not fit.converged:
        return ""
    if fit.is_weighted_likelihood:
        return (
            "Weighted rankings use a pseudo-likelihood. "
            "The standard errors and intervals are model-based."
        )
    if fit.lrt_stat is not None and fit.lrt_p is not None:
        return (
            "Omnibus LRT (H0: all products equal): "
            f"χ²({fit.lrt_df}) = {format_dprime(fit.lrt_stat)}, "
            f"{format_pvalue(fit.lrt_p)}."
        )
    if fit.dependency_lrt_stat is not None and fit.dependency_lrt_p is not None:
        return (
            "Equal vs. free thresholds LRT (assuming products differ): "
            f"χ²({fit.dependency_lrt_df}) = {format_dprime(fit.dependency_lrt_stat)}, "
            f"{format_pvalue(fit.dependency_lrt_p)}."
        )
    return fit.dependency_lrt_note or ""


def ranking_mle_export(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult | None,
    level: float,
    *,
    pairwise: bool = False,
) -> pd.DataFrame:
    keys = ["product_a", "product_b"] if pairwise else ["product"]
    source = "pairwise_summary" if pairwise else "product_summary"
    base: pd.DataFrame | None = getattr(fit, source) if fit is not None else None
    if mle is None:
        assert base is not None
        return base.assign(hdi_level=level)
    frequentist: pd.DataFrame = getattr(mle, source)
    frequentist = frequentist.rename(
        columns={key: f"mle_{key}" for key in frequentist.columns if key not in keys}
    ).assign(mle_conf_level=mle.conf_level)
    if base is None:
        return frequentist
    return base.assign(hdi_level=level).merge(
        frequentist, on=keys, how="left", sort=False, validate="one_to_one"
    )


def ranking_mle_product_table(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult,
    level: float,
) -> pd.DataFrame:
    data = ranking_mle_export(fit, mle, level)
    ci = f"MLE {format_interval_level(level)} CI"
    estimate = {"MLE d′": data.mle_estimate.map(_mle_number)}
    bounds = {
        ci: [_mle_interval(a, b) for a, b in zip(data.mle_ci_low, data.mle_ci_high)]
    }
    out = {"Product": data["product"]}
    if fit is None:
        out.update(estimate, SE=data.mle_se.map(_mle_number))
        out.update(bounds)
        out["p-value"] = data.mle_p_value.map(_mle_p)
    else:
        out["Bayes d′"] = data["mean"].map(format_dprime)
        out[f"Bayes {format_interval_level(level)} HDI"] = [
            format_interval(a, b) for a, b in zip(data.hdi_low, data.hdi_high)
        ]
        out.update(estimate)
        out.update(bounds)
        out["Chance best"] = data.prob_best.map(format_percent)
    return pd.DataFrame(out)


def ranking_mle_pairwise_table(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult,
    level: float,
) -> pd.DataFrame:
    data = ranking_mle_export(fit, mle, level, pairwise=True)
    if fit is not None:
        out = ranking_pairwise_table(fit, level)
    else:
        out = pd.DataFrame(
            {"Pair": data.product_a.astype(str) + " − " + data.product_b.astype(str)}
        )
    out["MLE diff"] = data.mle_estimate.map(_mle_number)
    if fit is None:
        out["SE"] = data.mle_se.map(_mle_number)
    out[f"MLE {format_interval_level(level)} CI"] = [
        _mle_interval(a, b) for a, b in zip(data.mle_ci_low, data.mle_ci_high)
    ]
    out["MLE p"] = data.mle_p_value.map(_mle_p)
    if not mle.is_weighted_likelihood and "mle_p_similar" in data:
        out["MLE p (similar)"] = data.mle_p_similar.map(_mle_p)
    return out


def ranking_mle_threshold_table(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult | None,
    level: float,
) -> pd.DataFrame:
    bayes = fit.r_summary if fit is not None else None
    frequentist = mle.r_summary if mle is not None else None
    source = frequentist if frequentist is not None else bayes
    assert source is not None
    names = source.loc[source.parameter.str.startswith("r_"), "parameter"]
    out = pd.DataFrame({"Threshold": names.to_numpy()})
    level_label = format_interval_level(level)
    if bayes is not None:
        aligned = bayes.set_index("parameter").reindex(names)
        mean_label = "Mean r" if frequentist is None else "Bayes mean r"
        interval_label = (
            f"{level_label} HDI" if frequentist is None else f"Bayes {level_label} HDI"
        )
        out[mean_label] = aligned["mean"].map(_mle_number).to_numpy()
        out[interval_label] = [
            _mle_interval(a, b) for a, b in zip(aligned.hdi_low, aligned.hdi_high)
        ]
    if frequentist is not None:
        tab = frequentist.set_index("parameter").reindex(names)
        out["MLE r"] = tab.estimate.map(_mle_number).to_numpy()
        out["MLE SE"] = tab.se.map(_mle_number).to_numpy()
        if fit is None:
            out[f"MLE {level_label} CI"] = [
                _mle_interval(a, b) for a, b in zip(tab.ci_low, tab.ci_high)
            ]
    return out


def make_ranking_comparison_figure(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult,
    level: float,
) -> go.Figure:
    if fit is not None and not mle.converged:
        return make_ranking_forest_figure(fit)
    display = fit.product_summary if fit is not None else mle.product_summary
    column = "mean" if fit is not None else "estimate"
    display = display.sort_values(column, ascending=False, kind="stable")
    y = np.arange(len(display))
    figure = _figure(max(265, len(display) * 26 + 100))
    products = fit.products if fit is not None else mle.products
    labels = dict(zip(products, _ranking_axis_labels(products), strict=True))
    short = [labels[product] for product in display["product"]]
    names = [html.escape(str(product)) for product in display["product"]]
    level_text = format_interval_level(level)
    if fit is not None:
        figure.add_scatter(
            x=display["mean"],
            y=y - 0.14,
            text=names,
            mode="markers",
            name=f"Bayesian ({level_text} HDI)",
            marker=dict(color=ACCENT, size=8),
            error_x=dict(
                array=display.hdi_high - display["mean"],
                arrayminus=display["mean"] - display.hdi_low,
                symmetric=False,
                color=ACCENT,
            ),
            hovertemplate="%{text}: %{x:.2f} d′<extra>Bayesian</extra>",
        )
    estimates = mle.product_summary.set_index("product").reindex(display["product"])
    y_mle = y + (0.14 if fit is not None else 0)
    lines_x = [
        v for a, b in zip(estimates.ci_low, estimates.ci_high) for v in (a, b, None)
    ]
    lines_y = [v for j in y_mle for v in (j, j, None)]
    figure.add_scatter(
        x=lines_x,
        y=lines_y,
        mode="lines",
        showlegend=False,
        line=dict(color=_RANKING_MLE_COLOR, dash="dash"),
        hoverinfo="skip",
    )
    figure.add_scatter(
        x=estimates.estimate,
        y=y_mle,
        mode="markers",
        text=names,
        name=f"Frequentist MLE ({level_text} CI)",
        marker=dict(color=_RANKING_MLE_COLOR, size=8, symbol="diamond-open"),
        hovertemplate="%{text}: %{x:.2f} d′<extra>Frequentist MLE</extra>",
    )
    figure.add_vline(x=0, line_color=GREY, line_dash="dash")
    figure.update_yaxes(
        tickvals=y,
        ticktext=short,
        autorange="reversed",
        automargin=True,
        zeroline=False,
    )
    figure.update_xaxes(title="Product location (d′)")
    figure.update_layout(
        margin=dict(t=66),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        showlegend=True,
    )
    return figure


RATINGS_CSV_MAX_BYTES = 512_000
RATINGS_SAMPLE_CSV = "product,1,2,3,4,5\nRef,2,4,8,5,3\nTest,1,3,5,7,6\n"
RATINGS_SCALE_LABELS = {
    "standard": "Hedonic or intensity",
    "jar": "Just-About-Right (JAR)",
    "relative": "Relative to reference",
}
RATINGS_SCALE_SHORT_LABELS = {
    "standard": "Hedonic or intensity",
    "jar": "JAR",
    "relative": "Relative",
}
RATINGS_POOLING_NOTE = (
    "Pooled MLE standard errors and p-values treat repeated ratings from the same "
    "subject as independent."
)
RATINGS_MLE_AGGREGATE_NOTE = (
    "Frequentist MLE fits aggregate ratings only. Clear "
    "'Fit subject scale-usage variation' to compare."
)
_RATINGS_JAR_5_CATS = (
    "Much too low",
    "Slightly too low",
    "Just about right",
    "Slightly too high",
    "Much too high",
)
_RATINGS_SALT_5_CATS = (
    "Much less salty",
    "Slightly less salty",
    "Same as reference",
    "Slightly more salty",
    "Much more salty",
)
RATINGS_PRESET_SCALES = {
    "7-point hedonic (2 products)": "standard",
    "9-point hedonic (4 products)": "standard",
    "9-point sweetness intensity (3 products)": "standard",
    "5-point JAR sweetness (single product)": "jar",
    "5-point JAR sweetness (3 formulations)": "jar",
    "5-point relative saltiness (3 products)": "relative",
    "Panelist scale usage (hierarchical)": "standard",
}


def _hierarchical_ratings_preset_csv() -> str:
    shifts = (-1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 1)
    base_profiles = (
        ("A", (2, 2, 3)),
        ("B", (3, 3, 4)),
        ("C", (4, 4, 5)),
    )
    lines = ["subject_id,product,rating"]
    for idx, shift in enumerate(shifts, start=1):
        sid = f"S{idx:02d}"
        for prod, reps in base_profiles:
            for rep_idx, base in enumerate(reps):
                val = min(5, max(1, base + shift + ((idx + rep_idx) % 3 - 1) // 2))
                lines.append(f"{sid},{prod},{val}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class RatingsData:
    format: str
    products: tuple[str, ...]
    categories: tuple[str, ...]
    n_categories: int
    counts: tuple[tuple[int, ...], ...] | None = None
    rows: tuple[tuple[str, int, int, float, str | None], ...] = ()
    has_count: bool = False
    has_weight: bool = False
    has_subject: bool = False
    subjects: tuple[str, ...] = ()
    effective_trials: float = 0.0
    active_matrix: tuple[tuple[float, ...], ...] = ()

    def frame(self) -> pd.DataFrame:
        data: dict[str, Any] = {
            "product": [row[0] for row in self.rows],
            "rating": [row[1] for row in self.rows],
        }
        if self.has_count:
            data["count"] = [row[2] for row in self.rows]
        if self.has_weight:
            data["weight"] = [row[3] for row in self.rows]
        if self.has_subject:
            data["subject_id"] = [row[4] for row in self.rows]
        return pd.DataFrame(data)

    def preview(self) -> pd.DataFrame:
        def fmt_cell(value: float) -> int | float:
            if value == 0.0:
                return 0
            if value.is_integer():
                return int(value)
            return float(value)

        table_rows = [
            [product, *(fmt_cell(val) for val in row)]
            for product, row in zip(self.products, self.active_matrix, strict=True)
        ]
        # Positional rows prevent collision if a category is named "Product".
        return pd.DataFrame(table_rows, columns=["Product", *self.categories])


def format_ratings_preview(data: RatingsData) -> pd.DataFrame:
    def fmt_display(value: float) -> str:
        if value == 0.0:
            return "0"
        if value.is_integer():
            return str(int(value))
        if abs(value) < 1e-4:
            return f"{value:.4g}"
        return f"{round(value, 4):.4f}".rstrip("0").rstrip(".")

    table_rows = [
        [product, *(fmt_display(val) for val in row)]
        for product, row in zip(data.products, data.active_matrix, strict=True)
    ]
    return pd.DataFrame(table_rows, columns=["Product", *data.categories])


def _wide_ratings_data(
    products: tuple[str, ...],
    categories: tuple[str, ...],
    counts: Sequence[Sequence[int]],
) -> RatingsData:
    counts_tuple = tuple(tuple(int(v) for v in row) for row in counts)
    active = tuple(tuple(float(v) for v in row) for row in counts_tuple)
    total = math.fsum(float(v) for row in counts_tuple for v in row)
    return RatingsData(
        format="wide",
        products=products,
        categories=categories,
        n_categories=len(categories),
        counts=counts_tuple,
        effective_trials=total,
        active_matrix=active,
    )


def ratings_presets() -> dict[str, RatingsData]:
    """Return the seven shared, deterministic ratings presets."""
    return {
        "7-point hedonic (2 products)": _wide_ratings_data(
            ("Ref", "Test"),
            tuple(str(i) for i in range(1, 8)),
            ((2, 4, 3, 5, 8, 5, 7), (4, 5, 3, 2, 3, 1, 3)),
        ),
        "9-point hedonic (4 products)": _wide_ratings_data(
            ("Control", "Blend A", "Blend B", "Blend C"),
            tuple(str(i) for i in range(1, 10)),
            (
                (1, 2, 4, 6, 10, 12, 8, 5, 2),
                (0, 1, 2, 4, 7, 11, 13, 8, 4),
                (0, 1, 2, 3, 6, 10, 14, 9, 5),
                (3, 6, 8, 10, 9, 7, 4, 2, 1),
            ),
        ),
        "9-point sweetness intensity (3 products)": _wide_ratings_data(
            ("2% sucrose", "5% sucrose", "8% sucrose"),
            tuple(str(i) for i in range(1, 10)),
            (
                (6, 10, 9, 7, 4, 2, 1, 1, 0),
                (1, 2, 5, 8, 10, 7, 4, 2, 1),
                (0, 0, 1, 2, 4, 8, 11, 9, 5),
            ),
        ),
        "5-point JAR sweetness (single product)": _wide_ratings_data(
            ("Product 1",),
            _RATINGS_JAR_5_CATS,
            ((10, 15, 20, 25, 18),),
        ),
        "5-point JAR sweetness (3 formulations)": _wide_ratings_data(
            ("Low Sugar", "Target", "High Sugar"),
            _RATINGS_JAR_5_CATS,
            (
                (18, 22, 16, 4, 0),
                (3, 12, 30, 12, 3),
                (1, 5, 15, 24, 15),
            ),
        ),
        "5-point relative saltiness (3 products)": _wide_ratings_data(
            ("30% less salt", "15% less salt", "Sea salt blend"),
            _RATINGS_SALT_5_CATS,
            (
                (14, 19, 12, 4, 1),
                (4, 12, 24, 8, 2),
                (2, 6, 22, 14, 6),
            ),
        ),
        "Panelist scale usage (hierarchical)": parse_ratings_csv(
            _hierarchical_ratings_preset_csv(),
            scale_type="standard",
            n_categories=5,
        ),
    }


def is_long_ratings_csv(source: str | bytes | None) -> bool:
    """Detect whether a ratings CSV uses long format (contains a rating column)."""
    if not source:
        return False
    raw = source.encode("utf-8") if isinstance(source, str) else source
    if len(raw) > RATINGS_CSV_MAX_BYTES or b"\0" in raw:
        return False
    try:
        text = raw.decode("utf-8-sig")
        if '"' in text:
            _check_csv_quotes(text)
        header = next(csv.reader(io.StringIO(text, newline=""), strict=True), [])
    except (UnicodeError, csv.Error, ValueError):
        return False
    return any(col.strip() == "rating" for col in header)


def _parse_ratings_int(text: str, line: int, label: str) -> int:
    if "\r" in text or "\n" in text:
        raise ValueError(f"Line {line}, {label}: enter a single-line whole number.")
    trimmed = text.strip()
    digits = trimmed.lstrip("0")
    if not _RANKING_INT.fullmatch(trimmed) or len(digits) > 10:
        raise ValueError(f"Line {line}, {label}: enter a nonnegative whole number.")
    value = int(digits or "0")
    if value > _INT32_MAX:
        raise ValueError(f"Line {line}, {label}: value exceeds integer limit.")
    return value


def _parse_ratings_weight(text: str, line: int) -> float:
    if "\r" in text or "\n" in text:
        raise ValueError(
            f"Line {line}, weight: enter a finite nonnegative weight on one line."
        )
    trimmed = text.strip()
    if not _RANKING_DECIMAL.fullmatch(trimmed):
        raise ValueError(f"Line {line}, weight: enter a finite nonnegative weight.")
    value = float(trimmed)
    mantissa = re.split("[eE]", trimmed, maxsplit=1)[0]
    if (
        not math.isfinite(value)
        or value < 0.0
        or (value == 0.0 and re.search(r"[1-9]", mantissa) is not None)
    ):
        raise ValueError(f"Line {line}, weight: enter a finite nonnegative weight.")
    return value


def parse_ratings_csv(
    source: str | bytes,
    scale_type: str = "standard",
    n_categories: int | None = None,
) -> RatingsData:
    """Parse and validate wide or long ordered-category ratings CSV."""
    if scale_type not in RATINGS_SCALE_LABELS:
        raise ValueError("Choose a valid rating scale type.")
    if n_categories is not None:
        if (
            isinstance(n_categories, bool)
            or not isinstance(n_categories, Integral)
            or not 2 <= int(n_categories) <= 11
        ):
            raise ValueError("Scale points (K) must be a whole number from 2 to 11.")
        n_categories = int(n_categories)

    raw = source.encode("utf-8") if isinstance(source, str) else source
    if len(raw) > RATINGS_CSV_MAX_BYTES:
        raise ValueError("Ratings CSV must be at most 500 KB.")
    if b"\0" in raw:
        raise ValueError("Ratings CSV must not contain NUL bytes.")
    try:
        text = raw.decode("utf-8-sig")
        if '"' in text:
            _check_csv_quotes(text)
        raw_rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Ratings CSV must be valid UTF-8 CSV.") from error

    if (
        not raw_rows
        or not raw_rows[0]
        or (len(raw_rows[0]) == 1 and raw_rows[0][0] == "")
    ):
        raise ValueError("Line 1: enter a ratings CSV header and at least one row.")
    raw_header = raw_rows[0]
    if any(len(col) > _RANKING_FIELD_LIMIT for col in raw_header):
        raise ValueError("Ratings CSV fields must be at most 131,072 characters.")
    if any("\r" in col or "\n" in col for col in raw_header):
        raise ValueError("Line 1: column headers must be nonblank single-line names.")
    header = [col.strip() for col in raw_header]
    if any(not col for col in header):
        raise ValueError("Line 1: column headers must be nonblank single-line names.")
    if len(set(header)) != len(header):
        raise ValueError("Line 1: duplicate column headers are not allowed.")

    rows = [
        (idx + 2, cells)
        for idx, cells in enumerate(raw_rows[1:])
        if cells and not (len(cells) == 1 and cells[0] == "")
    ]
    if not rows:
        raise ValueError("Enter at least one ratings row.")
    if len(rows) > 2000:
        raise ValueError("Ratings CSV must have at most 2,000 rows.")

    is_relative = scale_type in ("jar", "relative")

    if "rating" in header:
        allowed = {"product", "rating", "count", "weight", "subject_id"}
        if "product" not in header or set(header) - allowed:
            raise ValueError(
                "Line 1: long ratings CSV must use product, rating, and optional "
                "count, weight, subject_id columns."
            )
        p_idx = header.index("product")
        r_idx = header.index("rating")
        c_idx = header.index("count") if "count" in header else None
        w_idx = header.index("weight") if "weight" in header else None
        s_idx = header.index("subject_id") if "subject_id" in header else None

        records: list[tuple[str, int, int, float, str | None]] = []
        products_order: list[str] = []
        products_seen: set[str] = set()
        subjects_order: list[str] = []
        subjects_seen: set[str] = set()
        max_rating = 0
        masses: list[float] = []

        for line, cells in rows:
            if len(cells) != len(header):
                raise ValueError(
                    f"Line {line}: the column count differs from the headers."
                )
            if any(len(cell) > _RANKING_FIELD_LIMIT for cell in cells):
                raise ValueError(
                    "Ratings CSV fields must be at most 131,072 characters."
                )
            raw_prod = cells[p_idx]
            if "\r" in raw_prod or "\n" in raw_prod or not raw_prod.strip():
                raise ValueError(
                    f"Line {line}, product: enter a product name on one line."
                )
            prod = raw_prod.strip()
            rating_val = _parse_ratings_int(cells[r_idx], line, "rating")
            if not 1 <= rating_val <= 11:
                raise ValueError(
                    f"Line {line}, rating: enter a whole category number from 1 to 11."
                )
            cnt = (
                _parse_ratings_int(cells[c_idx], line, "count")
                if c_idx is not None
                else 1
            )
            wt = _parse_ratings_weight(cells[w_idx], line) if w_idx is not None else 1.0
            sid: str | None = None
            if s_idx is not None:
                raw_sid = cells[s_idx]
                if "\r" in raw_sid or "\n" in raw_sid or not raw_sid.strip():
                    raise ValueError(
                        f"Line {line}, subject_id: enter a subject ID on one line."
                    )
                sid = raw_sid.strip()
            mass = cnt * wt
            if not math.isfinite(mass):
                raise ValueError(f"Line {line}: effective weight overflows.")
            if mass == 0.0:
                continue
            masses.append(mass)
            if rating_val > max_rating:
                max_rating = rating_val
            if prod not in products_seen:
                products_seen.add(prod)
                products_order.append(prod)
            if sid is not None and sid not in subjects_seen:
                subjects_seen.add(sid)
                subjects_order.append(sid)
            records.append((prod, rating_val, cnt, wt, sid))

        try:
            total_mass = math.fsum(masses)
        except OverflowError:
            total_mass = math.inf
        if not records or not (0.0 < total_mass <= 1e15):
            raise ValueError("Ratings require positive effective weight up to 1e15.")
        if len(products_order) > 12:
            raise ValueError("Use at most 12 rated products.")
        if len(subjects_order) > 200:
            raise ValueError("Use at most 200 distinct subjects.")
        if is_relative:
            if n_categories is None:
                raise ValueError(
                    "Set Scale points (K) explicitly to an odd integer (3 to 11) "
                    "for long JAR or relative ratings."
                )
            k = n_categories
        else:
            k = n_categories if n_categories is not None else max_rating
        if not 2 <= k <= 11:
            raise ValueError("Use between 2 and 11 ordered categories.")
        if is_relative and (k < 3 or k % 2 == 0):
            raise ValueError(
                "JAR and relative scales require an odd number of categories (3 to 11)."
            )
        if max_rating > k:
            raise ValueError(
                f"Observed rating {max_rating} exceeds the selected {k}-point scale."
            )
        if not is_relative and len(products_order) < 2:
            raise ValueError("Hedonic or intensity ratings need at least 2 products.")

        mass_by_prod = {prod: [0.0] * k for prod in products_order}
        for prod, rating_val, cnt, wt, _ in records:
            mass_by_prod[prod][rating_val - 1] += cnt * wt
        active_matrix = tuple(tuple(mass_by_prod[prod]) for prod in products_order)
        return RatingsData(
            format="long",
            products=tuple(products_order),
            categories=tuple(str(i) for i in range(1, k + 1)),
            n_categories=k,
            counts=None,
            rows=tuple(records),
            has_count=c_idx is not None,
            has_weight=w_idx is not None,
            has_subject=s_idx is not None,
            subjects=tuple(subjects_order),
            effective_trials=total_mass,
            active_matrix=active_matrix,
        )

    if len(header) < 3 or header[0] != "product":
        raise ValueError(
            "Line 1: use product,<cat1>,<cat2>,... for wide counts or "
            "product,rating[,count,weight,subject_id] for long data."
        )
    cat_labels = tuple(header[1:])
    k = len(cat_labels)
    if not 2 <= k <= 11:
        raise ValueError("Wide ratings tables must have 2 to 11 category columns.")
    if n_categories is not None and n_categories != k:
        raise ValueError(
            f"Wide table has {k} category columns, which does not match "
            f"n_categories={n_categories}."
        )
    if is_relative and (k < 3 or k % 2 == 0):
        raise ValueError(
            "JAR and relative scales require an odd number of category columns "
            "(3 to 11)."
        )
    if len(rows) > 12:
        raise ValueError("Use at most 12 rated products.")

    products_order = []
    products_seen = set()
    counts_mat: list[tuple[int, ...]] = []
    total_count = 0.0
    for line, cells in rows:
        if len(cells) != len(header):
            raise ValueError(f"Line {line}: the column count differs from the headers.")
        if any(len(cell) > _RANKING_FIELD_LIMIT for cell in cells):
            raise ValueError("Ratings CSV fields must be at most 131,072 characters.")
        raw_prod = cells[0]
        if "\r" in raw_prod or "\n" in raw_prod or not raw_prod.strip():
            raise ValueError(f"Line {line}, product: enter a product name on one line.")
        prod = raw_prod.strip()
        if prod in products_seen:
            raise ValueError(
                f"Line {line}, product: duplicate product '{prod}' in wide count table."
            )
        products_seen.add(prod)
        products_order.append(prod)
        row_counts = tuple(
            _parse_ratings_int(cells[c + 1], line, cat_labels[c]) for c in range(k)
        )
        row_sum = sum(row_counts)
        if row_sum <= 0:
            raise ValueError(
                f"Line {line}, product: '{prod}' must have at least one observation."
            )
        total_count += float(row_sum)
        counts_mat.append(row_counts)

    if not (0.0 < total_count <= 1e15):
        raise ValueError("Ratings require positive total observations up to 1e15.")
    if not is_relative and len(products_order) < 2:
        raise ValueError("Hedonic or intensity ratings need at least 2 products.")
    return _wide_ratings_data(tuple(products_order), cat_labels, counts_mat)


def validate_ratings_scale(data: RatingsData, scale_type: str) -> None:
    if scale_type not in RATINGS_SCALE_LABELS:
        raise ValueError("Choose a valid rating scale type.")
    is_relative = scale_type in ("jar", "relative")
    if is_relative and (data.n_categories < 3 or data.n_categories % 2 == 0):
        raise ValueError(
            "JAR and relative scales require an odd number of categories (3 to 11)."
        )
    if not is_relative and len(data.products) < 2:
        raise ValueError("Hedonic or intensity ratings need at least 2 products.")


def ratings_reference_choices(products: Sequence[str]) -> dict[str, str]:
    return ranking_reference_choices(products)


def format_ratings_reference(
    reference: Any, scale_type: str, products: Sequence[Any]
) -> str:
    if scale_type == "jar":
        return "Ideal at d′ = 0"
    if scale_type == "relative":
        return "Reference at d′ = 0"
    if str(reference) == "mean" and "mean" not in {str(p) for p in products}:
        return "Mean (zero-sum)"
    return str(reference)


@dataclass(frozen=True)
class RatingsOptions:
    scale_type: str = "standard"
    reference_key: str = "item:0"
    prior_sd: float = 2.5
    tau_sd: float = 2.0
    delta: float = 0.5
    level: float = 0.95
    hierarchical: bool = False
    sigma: float = 0.5

    def _resolved_products_and_reference(
        self, data: RatingsData
    ) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...] | None, str | None]:
        if self.scale_type in ("jar", "relative"):
            return data.products, data.counts, None
        choices = ratings_reference_choices(data.products)
        if self.reference_key not in choices:
            raise ValueError("Choose a reference from the current products.")
        if self.reference_key == "center:mean":
            return data.products, data.counts, "mean"
        chosen = choices[self.reference_key]
        if chosen == "mean":
            order = [i for i, p in enumerate(data.products) if p == "mean"] + [
                i for i, p in enumerate(data.products) if p != "mean"
            ]
            products = tuple(data.products[i] for i in order)
            counts = (
                tuple(data.counts[i] for i in order)
                if data.counts is not None
                else None
            )
            return products, counts, None
        reference = None if self.reference_key == "item:0" else chosen
        return data.products, data.counts, reference

    def mle_arguments(self, data: RatingsData) -> dict[str, Any]:
        validate_ratings_scale(data, self.scale_type)
        if not math.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("Smallest d′ that matters must be positive and finite.")
        if not math.isfinite(self.level) or not 0.5 <= self.level <= 0.99:
            raise ValueError("Interval level must lie between 50 and 99 percent.")
        products, counts, reference = self._resolved_products_and_reference(data)
        args: dict[str, Any] = {}
        if data.format == "wide":
            assert counts is not None
            args["counts"] = (
                list(counts[0]) if len(counts) == 1 else [list(row) for row in counts]
            )
            args["products"] = list(products)
            args["categories"] = list(data.categories)
        else:
            args["data"] = data.frame()
            args["products"] = list(products)
            args["n_categories"] = data.n_categories
        args["scale_type"] = self.scale_type
        args["reference"] = reference
        args["delta"] = self.delta
        args["conf_level"] = self.level
        return args

    def arguments(self, data: RatingsData) -> dict[str, Any]:
        for value, label in (
            (self.prior_sd, "Location prior SD"),
            (self.tau_sd, "Boundary prior SD"),
            (self.sigma if self.hierarchical else 1.0, "Subject SD prior scale"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be positive and finite.")
        if self.hierarchical and (data.format != "long" or len(data.subjects) < 2):
            raise ValueError(
                "Subject scale-usage variation requires long CSV data with at least "
                "two active subjects."
            )
        args = self.mle_arguments(data)
        args["hdi_prob"] = args.pop("conf_level")
        tau_prior = (
            Prior.half_normal(self.tau_sd)
            if self.scale_type in ("jar", "relative")
            else Prior.normal(0.0, self.tau_sd)
        )
        loc_prior = Prior.normal(0.0, self.prior_sd)
        if self.hierarchical:
            args.pop("counts", None)
            args["mu_prior"] = loc_prior
            args["tau_prior"] = tau_prior
            args["sigma_prior"] = Prior.half_normal(self.sigma)
        else:
            args["dprime_prior"] = loc_prior
            args["tau_prior"] = tau_prior
        return args


@lru_cache(maxsize=24)
def _ratings_mle_cache(
    data: RatingsData,
    options: RatingsOptions,
) -> tuple[FrequentistRatingsResult, tuple[str, ...]]:
    with _warning_lock, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        mle = ratings_mle(**options.mle_arguments(data))
    messages = tuple(
        dict.fromkeys(
            str(w.message) for w in captured if issubclass(w.category, UserWarning)
        )
    )
    return mle, messages


def cached_ratings_mle(
    data: RatingsData, options: RatingsOptions
) -> tuple[FrequentistRatingsResult, tuple[str, ...]]:
    return _ratings_mle_cache(
        data,
        RatingsOptions(
            scale_type=options.scale_type,
            reference_key=options.reference_key,
            delta=options.delta,
            level=options.level,
        ),
    )


def fit_ratings(
    data: RatingsData,
    options: RatingsOptions,
    sampling: Mapping[str, Any],
) -> tuple[BayesRatingsResult, tuple[str, ...]]:
    runner = hierarchical_ratings_bayes if options.hierarchical else ratings_bayes
    with _warning_lock, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fit = runner(**options.arguments(data), **sampling)
    return fit, tuple(dict.fromkeys(str(w.message) for w in captured))


def _clamp_zero(value: float) -> float:
    return 0.0 if math.isfinite(value) and abs(value) < 1e-12 else float(value)


def _ratings_num(value: float) -> str:
    return _mle_number(_clamp_zero(value))


def _ratings_interval(low: float, high: float) -> str:
    return _mle_interval(_clamp_zero(low), _clamp_zero(high))


def _ratings_pct(value: float) -> str:
    return format_percent(value) if math.isfinite(value) else "—"


def ratings_takeaway(fit: BayesRatingsResult | FrequentistRatingsResult) -> str:
    return interpret(fit)


def ratings_mle_caption(fit: FrequentistRatingsResult | None) -> str:
    if fit is None or not fit.converged:
        return ""
    if fit.is_weighted_likelihood:
        return (
            "Weighted ratings use a pseudo-likelihood. "
            "The standard errors and intervals are model-based."
        )
    if (
        fit.lrt_stat is not None
        and fit.lrt_p is not None
        and math.isfinite(fit.lrt_stat)
        and math.isfinite(fit.lrt_p)
    ):
        null_desc = (
            "all products matching ideal"
            if fit.scale_type == "jar"
            else "all products matching reference"
            if fit.scale_type == "relative"
            else "equal product locations"
        )
        return (
            f"Omnibus LRT (H0: {null_desc}): "
            f"χ²({fit.lrt_df}) = {format_dprime(fit.lrt_stat)}, "
            f"{format_pvalue(fit.lrt_p)}."
        )
    return ""


def ratings_superiority_matrix(fit: BayesRatingsResult) -> pd.DataFrame | None:
    """Return P(row > col) matrix, skipping JAR/relative baseline contrast rows."""
    n_prod = len(fit.products)
    if n_prod < 2:
        return None
    products = [str(p) for p in fit.products]
    pos = {label: i for i, label in enumerate(products)}
    mat = np.full((n_prod, n_prod), np.nan, dtype=np.float64)
    np.fill_diagonal(mat, 0.5)
    # JAR/relative pairwise_summary starts with P baseline contrasts; skip them so
    # products literally named "Ideal" or "Ideal (0)" cannot corrupt the diagonal.
    pair_rows = (
        fit.pairwise_summary.iloc[n_prod:]
        if fit.scale_type in ("jar", "relative")
        else fit.pairwise_summary
    )
    for row in pair_rows.itertuples(index=False):
        i = pos[str(row.product_a)]
        j = pos[str(row.product_b)]
        p = min(1.0, max(0.0, float(row.prob_greater)))
        q = min(1.0, max(0.0, 1.0 - p))
        mat[i, j] = 0.0 if p == 0.0 else p
        mat[j, i] = 0.0 if q == 0.0 else q
    return pd.DataFrame(mat, index=products, columns=products)


def _clean_mle_estimates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "estimate" in out.columns:
        out["estimate"] = out["estimate"].map(
            lambda v: _clamp_zero(float(v)) if pd.notna(v) else v
        )
    return out


def ratings_product_export(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    use_mle = mle if mle is not None and mle.converged else None
    if fit is None:
        assert use_mle is not None
        raw = _clean_mle_estimates(use_mle.product_summary)
        renamed = raw.rename(
            columns={
                c: f"mle_{c}"
                for c in raw.columns
                if c not in {"product", "rating_mean"}
            }
        )
        return renamed.assign(mle_conf_level=use_mle.conf_level)
    base = fit.product_summary.assign(hdi_level=level)
    if use_mle is None:
        return base
    freq = _clean_mle_estimates(use_mle.product_summary)
    freq = freq.drop(columns=["rating_mean"], errors="ignore")
    freq = freq.rename(
        columns={c: f"mle_{c}" for c in freq.columns if c != "product"}
    ).assign(mle_conf_level=use_mle.conf_level)
    return base.merge(freq, on="product", how="left", sort=False, validate="one_to_one")


def ratings_product_table(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    use_mle = mle if mle is not None and mle.converged else None
    data = ratings_product_export(fit, use_mle, level)
    lvl = format_interval_level(level)
    main = fit if fit is not None else use_mle
    assert main is not None
    is_jar = main.scale_type == "jar"
    multi = len(main.products) >= 2
    out: dict[str, Any] = {
        "Product": data["product"].astype(str),
        "Raw mean": data["rating_mean"].map(_ratings_num),
    }
    if fit is None:
        out["MLE d′"] = data["mle_estimate"].map(_ratings_num)
        out["SE"] = data["mle_se"].map(_ratings_num)
        out[f"MLE {lvl} CI"] = [
            _ratings_interval(a, b)
            for a, b in zip(data["mle_ci_low"], data["mle_ci_high"], strict=True)
        ]
        out["p-value"] = data["mle_p_value"].map(_mle_p)
    else:
        mean_col = "Bayes d′" if use_mle is not None else "Mean d′"
        hdi_col = f"Bayes {lvl} HDI" if use_mle is not None else f"{lvl} HDI"
        out[mean_col] = data["mean"].map(_ratings_num)
        if use_mle is None:
            out["SD"] = data["sd"].map(_ratings_num)
        out[hdi_col] = [
            _ratings_interval(a, b)
            for a, b in zip(data["hdi_low"], data["hdi_high"], strict=True)
        ]
        if use_mle is not None:
            out["MLE d′"] = data["mle_estimate"].map(_ratings_num)
            out[f"MLE {lvl} CI"] = [
                _ratings_interval(a, b)
                for a, b in zip(data["mle_ci_low"], data["mle_ci_high"], strict=True)
            ]
        if multi:
            best_col = "Closest to ideal" if is_jar else "Chance highest"
            out[best_col] = data["prob_best"].map(_ratings_pct)
    return pd.DataFrame(out)


def ratings_pairwise_export(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    use_mle = mle if mle is not None and mle.converged else None
    main = fit if fit is not None else use_mle
    assert main is not None
    baseline_count = len(main.products) if main.scale_type in ("jar", "relative") else 0

    def add_key(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            _is_baseline=[idx < baseline_count for idx in range(len(frame))],
            _pa=frame["product_a"].astype(str),
            _pb=frame["product_b"].astype(str),
        )

    if fit is None:
        assert use_mle is not None
        raw = _clean_mle_estimates(use_mle.pairwise_summary)
        renamed = raw.rename(
            columns={
                c: f"mle_{c}"
                for c in raw.columns
                if c not in {"product_a", "product_b"}
            }
        )
        return renamed.assign(mle_conf_level=use_mle.conf_level)
    base = fit.pairwise_summary.assign(hdi_level=level)
    if use_mle is None:
        return base
    base_k = add_key(base)
    freq = _clean_mle_estimates(use_mle.pairwise_summary)
    freq_k = add_key(freq).drop(columns=["product_a", "product_b"])
    freq_k = freq_k.rename(
        columns={
            c: f"mle_{c}"
            for c in freq_k.columns
            if c not in {"_is_baseline", "_pa", "_pb"}
        }
    ).assign(mle_conf_level=use_mle.conf_level)
    merged = base_k.merge(
        freq_k,
        on=["_is_baseline", "_pa", "_pb"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    return merged.drop(columns=["_is_baseline", "_pa", "_pb"])


def ratings_pairwise_table(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    use_mle = mle if mle is not None and mle.converged else None
    data = ratings_pairwise_export(fit, use_mle, level)
    if data.empty:
        return pd.DataFrame()
    lvl = format_interval_level(level)
    out: dict[str, Any] = {
        "Pair": [
            f"{a} − {b}"
            for a, b in zip(data["product_a"], data["product_b"], strict=True)
        ]
    }
    if fit is not None:
        out["Bayes diff" if use_mle is not None else "Mean d′"] = data["mean"].map(
            _ratings_num
        )
        out[f"Bayes {lvl} HDI" if use_mle is not None else f"{lvl} HDI"] = [
            _ratings_interval(a, b)
            for a, b in zip(data["hdi_low"], data["hdi_high"], strict=True)
        ]
        out["Chance A > B"] = data["prob_greater"].map(_ratings_pct)
        if "prob_different" in data.columns:
            out["Chance |d′| > δ"] = data["prob_different"].map(_ratings_pct)
        if use_mle is None and "prob_similar" in data.columns:
            out["Chance |d′| ≤ δ"] = data["prob_similar"].map(_ratings_pct)
    if use_mle is not None:
        out["MLE diff"] = data["mle_estimate"].map(_ratings_num)
        if fit is None:
            out["SE"] = data["mle_se"].map(_ratings_num)
        out[f"MLE {lvl} CI"] = [
            _ratings_interval(a, b)
            for a, b in zip(data["mle_ci_low"], data["mle_ci_high"], strict=True)
        ]
        out["MLE p"] = data["mle_p_value"].map(_mle_p)
        if not use_mle.is_weighted_likelihood and "mle_p_similar" in data.columns:
            out["MLE p (similar)"] = data["mle_p_similar"].map(_mle_p)
    return pd.DataFrame(out)


def ratings_boundary_export(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    """Align boundaries by exact (cat_left | cat_right) cut using active_categories."""
    use_mle = mle if mle is not None and mle.converged else None
    mle_cats = (
        tuple(str(c) for c in use_mle.active_categories)
        if use_mle is not None and use_mle.active_categories
        else tuple(str(c) for c in use_mle.categories)
        if use_mle is not None
        else ()
    )
    if fit is None:
        assert use_mle is not None
        rows = []
        for idx, row in enumerate(
            _clean_mle_estimates(use_mle.boundary_summary).itertuples(index=False)
        ):
            label = (
                f"{row.boundary} ({mle_cats[idx]} | {mle_cats[idx + 1]})"
                if idx + 1 < len(mle_cats)
                else str(row.boundary)
            )
            rows.append(
                {
                    "boundary": label,
                    "mle_estimate": float(row.estimate),
                    "mle_se": float(row.se),
                    "mle_ci_low": float(row.ci_low),
                    "mle_ci_high": float(row.ci_high),
                    "mle_conf_level": use_mle.conf_level,
                }
            )
        return pd.DataFrame(rows)

    full_cats = tuple(str(c) for c in fit.categories)
    full_index = {cat: idx for idx, cat in enumerate(full_cats)}
    mle_by_cut: dict[tuple[str, str], Any] = {}
    extra_mle: list[tuple[str, Any]] = []
    if use_mle is not None and not use_mle.boundary_summary.empty:
        for idx, row in enumerate(
            _clean_mle_estimates(use_mle.boundary_summary).itertuples(index=False)
        ):
            if idx + 1 < len(mle_cats):
                left, right = mle_cats[idx], mle_cats[idx + 1]
                li, ri = full_index.get(left), full_index.get(right)
                if li is not None and ri is not None and ri == li + 1:
                    mle_by_cut[(left, right)] = row
                else:
                    extra_mle.append((f"MLE ({left} | {right})", row))

    aligned_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(fit.boundary_summary.itertuples(index=False)):
        has_pair = idx + 1 < len(full_cats)
        left = full_cats[idx] if has_pair else ""
        right = full_cats[idx + 1] if has_pair else ""
        label = f"{row.boundary} ({left} | {right})" if has_pair else str(row.boundary)
        entry: dict[str, Any] = {
            "boundary": label,
            "mean": float(row.mean),
            "sd": float(row.sd),
            "median": float(row.median),
            "hdi_low": float(row.hdi_low),
            "hdi_high": float(row.hdi_high),
            "hdi_level": level,
        }
        if use_mle is not None:
            matched = mle_by_cut.get((left, right)) if has_pair else None
            entry["mle_estimate"] = (
                float(matched.estimate) if matched is not None else math.nan
            )
            entry["mle_se"] = float(matched.se) if matched is not None else math.nan
            entry["mle_ci_low"] = (
                float(matched.ci_low) if matched is not None else math.nan
            )
            entry["mle_ci_high"] = (
                float(matched.ci_high) if matched is not None else math.nan
            )
            entry["mle_conf_level"] = use_mle.conf_level
        aligned_rows.append(entry)

    if use_mle is not None:
        for extra_label, row in extra_mle:
            aligned_rows.append(
                {
                    "boundary": extra_label,
                    "mean": math.nan,
                    "sd": math.nan,
                    "median": math.nan,
                    "hdi_low": math.nan,
                    "hdi_high": math.nan,
                    "hdi_level": level,
                    "mle_estimate": float(row.estimate),
                    "mle_se": float(row.se),
                    "mle_ci_low": float(row.ci_low),
                    "mle_ci_high": float(row.ci_high),
                    "mle_conf_level": use_mle.conf_level,
                }
            )
    return pd.DataFrame(aligned_rows)


def ratings_boundary_table(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame:
    use_mle = mle if mle is not None and mle.converged else None
    data = ratings_boundary_export(fit, use_mle, level)
    if data.empty:
        return pd.DataFrame()
    lvl = format_interval_level(level)
    out: dict[str, Any] = {"Boundary": data["boundary"]}
    if fit is not None:
        out["Bayes mean" if use_mle is not None else "Mean"] = data["mean"].map(
            _ratings_num
        )
        out[f"Bayes {lvl} HDI" if use_mle is not None else f"{lvl} HDI"] = [
            _ratings_interval(a, b)
            for a, b in zip(data["hdi_low"], data["hdi_high"], strict=True)
        ]
    if use_mle is not None:
        out["MLE"] = data["mle_estimate"].map(_ratings_num)
        if fit is None:
            out["SE"] = data["mle_se"].map(_ratings_num)
        out[f"MLE {lvl} CI"] = [
            _ratings_interval(a, b)
            for a, b in zip(data["mle_ci_low"], data["mle_ci_high"], strict=True)
        ]
    return pd.DataFrame(out)


def ratings_ideal_table(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> pd.DataFrame | None:
    if fit is not None and fit.ideal_proportions is not None:
        tab = fit.ideal_proportions
        lvl = format_interval_level(level)
        return pd.DataFrame(
            {
                "Category": tab["category"].astype(str),
                "Mean": tab["mean"].map(_ratings_pct),
                f"{lvl} HDI": [
                    f"{_ratings_pct(a)} to {_ratings_pct(b)}"
                    for a, b in zip(tab["hdi_low"], tab["hdi_high"], strict=True)
                ],
            }
        )
    if mle is not None and mle.converged and mle.ideal_proportions is not None:
        tab = mle.ideal_proportions
        return pd.DataFrame(
            {
                "Category": tab["category"].astype(str),
                "Probability": tab["probability"].map(_ratings_pct),
            }
        )
    return None


def ratings_predicted_table(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
) -> pd.DataFrame:
    main = fit if fit is not None else mle
    assert main is not None
    tab = main.predicted_probs
    return pd.DataFrame(
        {
            "Product": tab["product"].astype(str),
            "Category": tab["category"].astype(str),
            "Observed": tab["observed_prob"].map(_ratings_pct),
            "Predicted": tab["predicted_prob"].map(_ratings_pct),
        }
    )


def ratings_subject_table(fit: BayesRatingsResult, level: float) -> pd.DataFrame | None:
    if fit.subject_summary is None:
        return None
    tab = fit.subject_summary
    lvl = format_interval_level(level)
    return pd.DataFrame(
        {
            "Subject": tab["subject_id"].astype(str),
            "Mean": tab["mean"].map(_ratings_num),
            "SD": tab["sd"].map(_ratings_num),
            "Median": tab["median"].map(_ratings_num),
            f"{lvl} HDI": [
                _ratings_interval(a, b)
                for a, b in zip(tab["hdi_low"], tab["hdi_high"], strict=True)
            ],
        }
    )


def make_ratings_forest_figure(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    delta: float,
    level: float,
) -> go.Figure:
    use_mle = mle if mle is not None and mle.converged else None
    main = fit if fit is not None else use_mle
    assert main is not None
    products = tuple(str(p) for p in main.products)
    scale_type = main.scale_type
    if fit is not None:
        display = fit.product_summary.copy()
        display["product"] = display["product"].astype(str)
        if scale_type == "standard":
            display = display.sort_values("mean", ascending=False, kind="stable")
        else:
            display = display.set_index("product").loc[list(products)].reset_index()
    else:
        assert use_mle is not None
        display = _clean_mle_estimates(use_mle.product_summary)
        display["product"] = display["product"].astype(str)
        if scale_type == "standard":
            display = display.sort_values("estimate", ascending=False, kind="stable")
        else:
            display = display.set_index("product").loc[list(products)].reset_index()

    y = np.arange(len(display))
    figure = _figure(max(265, len(display) * 32 + 110))
    label_map = dict(zip(products, _ranking_axis_labels(products), strict=True))
    short = [label_map[p] for p in display["product"]]
    names = [html.escape(p) for p in display["product"]]
    lvl = format_interval_level(level)

    if math.isfinite(delta) and delta > 0:
        figure.add_vrect(
            x0=-delta,
            x1=delta,
            fillcolor="rgba(217, 212, 199, 0.35)",
            line_width=0,
            layer="below",
        )
    figure.add_vline(x=0, line_color=GREY, line_dash="dash")

    paired = fit is not None and use_mle is not None
    if fit is not None:
        means = display["mean"].map(_clamp_zero)
        y_bayes = y - 0.14 if paired else y
        figure.add_scatter(
            x=means,
            y=y_bayes,
            text=names,
            mode="markers",
            name=f"Bayesian ({lvl} HDI)",
            marker=dict(color=ACCENT, size=8),
            error_x=dict(
                type="data",
                array=display["hdi_high"].map(_clamp_zero) - means,
                arrayminus=means - display["hdi_low"].map(_clamp_zero),
                symmetric=False,
                color=ACCENT,
            ),
            hovertemplate="%{text}: %{x:.2f} d′<extra>Bayesian</extra>",
        )

    if use_mle is not None:
        clean_mle = _clean_mle_estimates(use_mle.product_summary)
        clean_mle["product"] = clean_mle["product"].astype(str)
        est = clean_mle.set_index("product").reindex(display["product"])
        y_mle = y + 0.14 if paired else y
        lines_x = [
            v
            for a, b in zip(
                est["ci_low"].map(_clamp_zero),
                est["ci_high"].map(_clamp_zero),
                strict=True,
            )
            for v in (a, b, None)
        ]
        lines_y = [v for j in y_mle for v in (j, j, None)]
        figure.add_scatter(
            x=lines_x,
            y=lines_y,
            mode="lines",
            showlegend=False,
            line=dict(color=_RANKING_MLE_COLOR, dash="dash"),
            hoverinfo="skip",
        )
        figure.add_scatter(
            x=est["estimate"].map(_clamp_zero),
            y=y_mle,
            mode="markers",
            text=names,
            name=f"Frequentist MLE ({lvl} CI)",
            marker=dict(color=_RANKING_MLE_COLOR, size=8, symbol="diamond-open"),
            hovertemplate="%{text}: %{x:.2f} d′<extra>Frequentist MLE</extra>",
        )

    x_vals: list[float] = [0.0]
    if math.isfinite(delta) and delta > 0:
        x_vals.extend((-delta, delta))
    if fit is not None:
        for col in ("mean", "hdi_low", "hdi_high"):
            x_vals.extend(
                float(v) for v in display[col].map(_clamp_zero) if math.isfinite(v)
            )
    if use_mle is not None:
        for col in ("estimate", "ci_low", "ci_high"):
            x_vals.extend(
                float(v) for v in est[col].map(_clamp_zero) if math.isfinite(v)
            )
    x_min, x_max = min(x_vals), max(x_vals)
    x_pad = max(0.08, 0.04 * (x_max - x_min))

    xlabel = (
        "Deviation from ideal (d′)"
        if scale_type == "jar"
        else "Deviation from reference (d′)"
        if scale_type == "relative"
        else "Product location (d′)"
    )
    figure.update_yaxes(
        tickvals=y,
        ticktext=short,
        autorange="reversed",
        automargin=True,
        zeroline=False,
    )
    figure.update_xaxes(title=xlabel, range=[x_min - x_pad, x_max + x_pad])
    figure.update_layout(
        margin=dict(t=66),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        showlegend=True,
    )
    return figure


def make_ratings_prob_best_figure(fit: BayesRatingsResult) -> go.Figure:
    tab = fit.product_summary.copy()
    products = [str(p) for p in fit.products]
    tab["product"] = tab["product"].astype(str)
    tab = tab.set_index("product").loc[products].reset_index()
    short = _ranking_axis_labels(products)
    y = np.arange(len(products))
    probs = tab["prob_best"].to_numpy(dtype=float)
    figure = _figure(max(240, len(products) * 32 + 95))
    figure.add_bar(
        x=probs,
        y=y,
        orientation="h",
        marker_color=ACCENT,
        text=[format_percent(float(v)) for v in probs],
        textposition="outside",
        customdata=[html.escape(p) for p in products],
        hovertemplate="%{customdata}: %{x:.1%}<extra></extra>",
        showlegend=False,
    )
    title = "Chance closest to ideal" if fit.scale_type == "jar" else "Chance highest"
    figure.update_xaxes(title=title, range=[0, 1.15], tickformat=".0%")
    figure.update_yaxes(
        tickvals=y,
        ticktext=short,
        autorange="reversed",
        automargin=True,
        zeroline=False,
    )
    return figure


def make_ratings_ideal_figure(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
) -> go.Figure | None:
    if fit is not None and fit.ideal_proportions is not None:
        tab = fit.ideal_proportions
        values = tab["mean"].to_numpy(dtype=float)
        error_y: dict[str, Any] | None = dict(
            type="data",
            array=tab["hdi_high"].to_numpy(dtype=float) - values,
            arrayminus=values - tab["hdi_low"].to_numpy(dtype=float),
            symmetric=False,
            color=INK,
        )
    elif mle is not None and mle.converged and mle.ideal_proportions is not None:
        tab = mle.ideal_proportions
        values = tab["probability"].to_numpy(dtype=float)
        error_y = None
    else:
        return None

    categories = [str(c) for c in tab["category"]]
    short = _ranking_axis_labels(categories)
    x = np.arange(len(categories))
    figure = _figure(300)
    figure.add_bar(
        x=x,
        y=values,
        marker_color=ACCENT,
        error_y=error_y,
        text=[format_percent(float(v)) for v in values],
        textposition="outside",
        customdata=[html.escape(c) for c in categories],
        hovertemplate="%{customdata}: %{y:.1%}<extra></extra>",
        showlegend=False,
    )
    top = (
        float(np.nanmax(tab["hdi_high"].to_numpy(dtype=float)))
        if error_y is not None
        else float(np.nanmax(values))
    )
    ymax = min(1.18, max(0.35, top * 1.22))
    figure.update_xaxes(tickvals=x, ticktext=short, automargin=True)
    figure.update_yaxes(title="Expected probability", range=[0, ymax], tickformat=".0%")
    return figure


def make_ratings_superiority_figure(fit: BayesRatingsResult) -> go.Figure | None:
    matrix = ratings_superiority_matrix(fit)
    if matrix is None:
        return None
    products = list(matrix.index)
    short = _ranking_axis_labels(products)
    values = matrix.to_numpy(dtype=float)
    size = len(products)
    figure = _figure(max(275, 28 * size + 110))
    fills = sorted({ranking_heatmap_color(float(v))[0] for v in values.ravel()})
    colors = {fill: i for i, fill in enumerate(fills)}
    z = [[colors[ranking_heatmap_color(float(v))[0]] for v in row] for row in values]
    count = len(fills)
    scale = [
        [x, fill] for i, fill in enumerate(fills) for x in (i / count, (i + 1) / count)
    ]
    escaped = [html.escape(p) for p in products]
    hover_labels = [
        [f"{escaped[r]} > {escaped[c]}" for c in range(size)] for r in range(size)
    ]
    figure.add_heatmap(
        z=z,
        zmin=-0.5,
        zmax=count - 0.5,
        colorscale=scale,
        showscale=False,
        customdata=values,
        text=hover_labels,
        x=list(range(size)),
        y=list(range(size)),
        hovertemplate="%{text}: %{customdata:.1%}<extra></extra>",
    )
    for r, row in enumerate(values):
        for c, value in enumerate(row):
            _, foreground, _ = ranking_heatmap_color(float(value))
            figure.add_annotation(
                x=c,
                y=r,
                text=f"{value:.0%}",
                showarrow=False,
                font=dict(color=foreground, size=9 if size > 8 else 11),
            )
    figure.update_xaxes(
        title="Column product",
        tickvals=list(range(size)),
        ticktext=short,
        tickangle=-30 if size > 5 else 0,
        automargin=True,
    )
    figure.update_yaxes(
        title="Row product",
        tickvals=list(range(size)),
        ticktext=short,
        autorange="reversed",
        automargin=True,
    )
    return figure


def generate_ratings_code(
    data: RatingsData,
    options: RatingsOptions,
    sampling: Mapping[str, Any],
    *,
    comparison: bool = False,
    mle_only: bool = False,
) -> str:
    imports: list[str] = []
    preamble: list[str] = []
    if data.format == "long":
        imports.append("import pandas as pd")
        frame = data.frame()
        cols = {col: frame[col].tolist() for col in frame.columns}
        preamble.append(f"data = pd.DataFrame({cols!r})")
    sb_imports: list[str] = []
    calls: list[tuple[str, str, dict[str, Any]]] = []
    default_cats = tuple(str(i) for i in range(1, data.n_categories + 1))

    def build_call(name: str, fn: str, raw_args: dict[str, Any]) -> str:
        args = dict(raw_args)
        if data.format == "long":
            args.pop("data", None)
        if (
            data.format == "wide"
            and "categories" in args
            and tuple(args["categories"]) == default_cats
        ):
            args.pop("categories", None)
        if args.get("scale_type") == "standard":
            args.pop("scale_type", None)
        if args.get("reference") is None:
            args.pop("reference", None)
        lines = []
        if data.format == "long":
            lines.append("    data=data,\n")
        for key, value in args.items():
            lines.append(f"    {key}={_code(value)},\n")
        return f"{name} = {fn}(\n{''.join(lines)})\nprint({name}.product_summary)"

    if not mle_only:
        fn = "hierarchical_ratings_bayes" if options.hierarchical else "ratings_bayes"
        sb_imports.extend(["Prior", fn])
        calls.append(("fit", fn, {**options.arguments(data), **sampling}))
    if (mle_only or comparison) and not options.hierarchical:
        sb_imports.append("ratings_mle")
        calls.append(("mle", "ratings_mle", options.mle_arguments(data)))

    imports.append(f"from sensbayes import {', '.join(sb_imports)}")
    header = "\n".join(imports) + "\n\n"
    if preamble:
        header += "\n".join(preamble) + "\n\n"
    return header + "\n\n".join(build_call(n, fn, a) for n, fn, a in calls)
