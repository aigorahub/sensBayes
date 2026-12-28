"""Generate shared Chebyshev surrogates and cross-language test cases for sensBayes.

This script is the single mathematical source of truth for:
1. Exact Thurstonian psychometric integrals Psi(d') on d' in [0, 8]:
   - Closed-form protocols (documented & verified):
       * 2-AFC (twoafc):  Phi(d' / sqrt(2))
       * Duo-Trio:        1 - Phi(d'/sqrt(2)) - Phi(d'/sqrt(6))
                          + 2 * Phi(d'/sqrt(2)) * Phi(d'/sqrt(6))
   - Chebyshev-approximated protocols (degree 32, max error < 1e-12 on [0, 8]):
       * Triangle:        2 * int_0^inf [Phi(-u*sqrt(3) + d'*sqrt(2/3))
                          + Phi(-u*sqrt(3) - d'*sqrt(2/3))] * phi(u) du
       * 3-AFC (threeafc): int_-inf^inf phi(x - d') * Phi(x)^2 dx
       * Tetrad (unspec): 1 - 2 * int_-inf^inf phi(z) * (2*Phi(z)*Phi(z-d')
                          - Phi(z-d')^2) dz
       * Hexad (unspec):  3 * int_-inf^inf phi(u)*(1-Phi(u))^2 * Phi(u+d')^3 du
                          + 3 * int_-inf^inf phi(x)*(1-Phi(x))^2 * Phi(x-d')^3 dx
2. Export of byte-identical Chebyshev coefficients and C1-smooth tail parameters to:
   - shared/chebyshev_coeffs.json
   - python/src/sensbayes/data/chebyshev_coeffs.json
   - r/inst/extdata/chebyshev_coeffs.json
3. Generation of deterministic cross-language test fixtures (with independent
   high-precision reference posteriors for all unreplicated 1D and 2D cases and
   fixed-seed hierarchical datasets) to:
   - shared/test_cases.json
   - r/tests/testthat/fixtures/test_cases.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from scipy import fft, integrate, optimize, special, stats

DOMAIN: tuple[float, float] = (0.0, 8.0)
DEGREE: int = 32
MAX_ALLOWED_EXACT_ERROR: float = 1e-12

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT6 = 1.0 / math.sqrt(6.0)
_SQRT3 = math.sqrt(3.0)
_SQRT_2_3 = math.sqrt(2.0 / 3.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


# =============================================================================
# Fast Scalar Normal Primitives (20x faster than scipy.stats inside quad)
# =============================================================================


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x * _INV_SQRT2)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


# =============================================================================
# Exact Psychometric Functions
# =============================================================================


def exact_twoafc(d: float) -> float:
    """Exact 2-AFC psychometric function: Phi(d' / sqrt(2))."""
    if d <= 0.0:
        return 0.5
    return _norm_cdf(d * _INV_SQRT2)


def exact_duotrio(d: float) -> float:
    """Exact Duo-Trio psychometric function."""
    if d <= 0.0:
        return 0.5
    p2 = _norm_cdf(d * _INV_SQRT2)
    p6 = _norm_cdf(d * _INV_SQRT6)
    return 1.0 - p2 - p6 + 2.0 * p2 * p6


def exact_triangle(d: float) -> float:
    """Exact Triangle psychometric integral (Ennis 1993)."""
    if d <= 0.0:
        return 1.0 / 3.0
    shift = d * _SQRT_2_3
    val, _ = integrate.quad(
        lambda u: 2.0 * (_norm_cdf(-u * _SQRT3 + shift) + _norm_cdf(-u * _SQRT3 - shift)) * _norm_pdf(u),
        0.0,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    return float(val)


def exact_threeafc(d: float) -> float:
    """Exact 3-AFC psychometric integral."""
    if d <= 0.0:
        return 1.0 / 3.0
    # Shift variable u = x - d so peak stays centered at 0 for all d.
    val, _ = integrate.quad(
        lambda u: _norm_pdf(u) * (_norm_cdf(u + d) ** 2),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    return float(val)


def exact_tetrad(d: float) -> float:
    """Exact unspecified Tetrad psychometric integral (Ennis et al. 1998)."""
    if d <= 0.0:
        return 1.0 / 3.0
    val, _ = integrate.quad(
        lambda z: _norm_pdf(z) * (2.0 * _norm_cdf(z) * _norm_cdf(z - d) - _norm_cdf(z - d) ** 2),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    return float(1.0 - 2.0 * val)


def exact_hexad(d: float) -> float:
    """Exact unspecified Hexad psychometric integral (Ennis & Jesionka 2011).

    For 3 samples from N(0, 1) and 3 samples from N(d', 1) sorted into two
    groups of 3, a correct sorting occurs iff max(X) < min(Y) or max(Y) < min(X).
    """
    if d <= 0.0:
        return 0.1
    p1, _ = integrate.quad(
        lambda u: 3.0 * _norm_pdf(u) * (_norm_sf(u) ** 2) * (_norm_cdf(u + d) ** 3),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    p2, _ = integrate.quad(
        lambda x: 3.0 * _norm_pdf(x) * (_norm_sf(x) ** 2) * (_norm_cdf(x - d) ** 3),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    return float(p1 + p2)


def clenshaw_eval(x: np.ndarray, coeffs: np.ndarray, domain: tuple[float, float]) -> np.ndarray:
    """Evaluate Chebyshev series sum_{k=0}^N c_k T_k(t) via Clenshaw's algorithm."""
    a, b = domain
    t = (2.0 * x - (a + b)) / (b - a)
    b_next = np.zeros_like(t, dtype=np.float64)
    b_next2 = np.zeros_like(t, dtype=np.float64)
    for k in range(len(coeffs) - 1, 0, -1):
        b_cur = coeffs[k] + 2.0 * t * b_next - b_next2
        b_next2 = b_next
        b_next = b_cur
    return coeffs[0] + t * b_next - b_next2


def fit_protocol_chebyshev(
    name: str,
    fn: Callable[[float], float],
    p_guess: float,
    aliases: list[str],
    domain: tuple[float, float] = DOMAIN,
    degree: int = DEGREE,
) -> dict:
    """Fit and verify Chebyshev coefficients + C1 tail parameters for one protocol."""
    a, b = domain
    cheb = Chebyshev.interpolate(
        lambda xs: np.array([fn(float(x)) for x in xs], dtype=np.float64),
        deg=degree,
        domain=[a, b],
    )
    coeffs = np.asarray(cheb.coef, dtype=np.float64)

    # Verify accuracy across a dense grid on [a, b] against exact integrals.
    grid = np.linspace(a, b, 2001)
    exact_vals = np.array([fn(float(x)) for x in grid], dtype=np.float64)
    approx_vals = clenshaw_eval(grid, coeffs, domain)
    max_err = float(np.max(np.abs(approx_vals - exact_vals)))
    if max_err >= MAX_ALLOWED_EXACT_ERROR:
        raise RuntimeError(
            f"Chebyshev error {max_err:.3e} >= {MAX_ALLOWED_EXACT_ERROR:.1e} for {name}"
        )

    # C1-smooth exponential tail parameters at x = b (t = 1):
    # T_k(1) = 1, T'_k(1) = k^2, dt/dx = 2 / (b - a)
    p_max = float(np.sum(coeffs))
    k_idx = np.arange(1, len(coeffs), dtype=np.float64)
    deriv_max = float((2.0 / (b - a)) * np.sum(coeffs[1:] * (k_idx**2)))
    if not (0.0 < p_max < 1.0 and deriv_max > 0.0):
        raise RuntimeError(
            f"Invalid tail boundary for {name}: p_max={p_max}, deriv_max={deriv_max}"
        )
    tail_rate = float(deriv_max / (1.0 - p_max))

    entry = {
        "aliases": aliases,
        "p_guess": p_guess,
        "domain": [a, b],
        "degree": degree,
        "max_abs_error": max_err,
        "p_max": p_max,
        "deriv_max": deriv_max,
        "tail_rate": tail_rate,
        "coeffs": [float(c) for c in coeffs],
    }
    return entry


def verify_closed_forms() -> dict:
    """Verify the chance limits and monotonicity of the closed-form links."""
    grid = np.linspace(0.0, 8.0, 161)
    twoafc_vals = np.array([exact_twoafc(float(d)) for d in grid])
    duotrio_vals = np.array([exact_duotrio(float(d)) for d in grid])

    assert abs(twoafc_vals[0] - 0.5) < 1e-15
    assert abs(duotrio_vals[0] - 0.5) < 1e-15
    assert np.all(np.diff(twoafc_vals) >= -1e-15)
    assert np.all(np.diff(duotrio_vals) >= -1e-15)

    return {
        "twoafc": {
            "aliases": ["2-AFC", "2afc", "twoafc", "twoAFC"],
            "p_guess": 0.5,
            "formula": "Phi(d' / sqrt(2))",
        },
        "duotrio": {
            "aliases": ["duo-trio", "duotrio", "duo"],
            "p_guess": 0.5,
            "formula": (
                "1 - Phi(d' / sqrt(2)) - Phi(d' / sqrt(6)) "
                "+ 2 * Phi(d' / sqrt(2)) * Phi(d' / sqrt(6))"
            ),
        },
    }


# =============================================================================
# Independent High-Precision Brute-Force Reference Posteriors
# =============================================================================


def _eval_psi_vec(proto: str, d: np.ndarray, surrogates: dict) -> np.ndarray:
    if proto == "twoafc":
        return np.clip(special.ndtr(d * _INV_SQRT2), 0.5, 1.0)
    if proto == "duotrio":
        p2 = special.ndtr(d * _INV_SQRT2)
        p6 = special.ndtr(d * _INV_SQRT6)
        return np.clip(1.0 - p2 - p6 + 2.0 * p2 * p6, 0.5, 1.0)
    entry = surrogates["protocols"][proto]
    coeffs = np.asarray(entry["coeffs"], dtype=np.float64)
    a, b = entry["domain"]
    d_clamped = np.clip(d, a, b)
    p_cheb = clenshaw_eval(d_clamped, coeffs, (a, b))
    d_excess = np.maximum(d - b, 0.0)
    p_tail = 1.0 - (1.0 - entry["p_max"]) * np.exp(-entry["tail_rate"] * d_excess)
    return np.clip(np.where(d <= b, p_cheb, p_tail), entry["p_guess"], 1.0)


def _safe_binom_ll(k: int, n: int, p: np.ndarray) -> np.ndarray:
    ll = np.zeros_like(p, dtype=np.float64)
    if k > 0:
        ll += k * np.log(np.maximum(p, 1e-300))
    if n - k > 0:
        ll += (n - k) * np.log(np.maximum(1.0 - p, 1e-300))
    return ll


def _summarize_density_on_grid(d: np.ndarray, log_post: np.ndarray, delta_rope: float = 1.0) -> dict:
    """Compute exact mean, median, SD, continuous 95% HDI, and ROPE probs on a dense grid."""
    m = float(np.max(log_post))
    unnorm = np.exp(log_post - m)
    # Composite trapezoidal cumulative integral on (possibly non-uniform) dense grid
    dx = np.diff(d)
    trap_areas = 0.5 * (unnorm[:-1] + unnorm[1:]) * dx
    cdf = np.empty_like(d)
    cdf[0] = 0.0
    cdf[1:] = np.cumsum(trap_areas)
    total = float(cdf[-1])
    pdf = unnorm / total
    cdf /= total

    mean = float(np.sum(0.5 * (d[:-1] * pdf[:-1] + d[1:] * pdf[1:]) * dx))
    var = float(
        np.sum(
            0.5 * (((d[:-1] - mean) ** 2) * pdf[:-1] + ((d[1:] - mean) ** 2) * pdf[1:]) * dx
        )
    )
    sd = math.sqrt(max(var, 0.0))

    # Median via linear interpolation on monotonic CDF
    median = float(np.interp(0.5, cdf, d))

    # Exact continuous 95% HDI for unimodal posterior via level-set bisection
    mode_idx = int(np.argmax(pdf))
    max_pdf = float(pdf[mode_idx])
    left_d = d[: mode_idx + 1]
    left_pdf = pdf[: mode_idx + 1]
    left_cdf = cdf[: mode_idx + 1]
    right_d = d[mode_idx:]
    right_pdf = pdf[mode_idx:]
    right_cdf = cdf[mode_idx:]

    def hdi_bounds_for_level(level: float) -> tuple[float, float, float]:
        # Left crossing
        if mode_idx == 0 or left_pdf[0] >= level:
            lo = float(d[0])
            cdf_lo = 0.0
        else:
            # Find last index <= mode_idx where left_pdf < level
            idx = int(np.searchsorted(left_pdf, level, side="left"))
            idx = min(max(idx, 1), len(left_pdf) - 1)
            y0, y1 = float(left_pdf[idx - 1]), float(left_pdf[idx])
            frac = 0.0 if y1 == y0 else (level - y0) / (y1 - y0)
            frac = min(max(frac, 0.0), 1.0)
            lo = float(left_d[idx - 1] + frac * (left_d[idx] - left_d[idx - 1]))
            cdf_lo = float(left_cdf[idx - 1] + frac * (left_cdf[idx] - left_cdf[idx - 1]))

        # Right crossing (right_pdf is decreasing from mode)
        if mode_idx == len(d) - 1 or right_pdf[-1] >= level:
            hi = float(d[-1])
            cdf_hi = 1.0
        else:
            # Reverse right_pdf to increasing order for searchsorted
            rev_pdf = right_pdf[::-1]
            ridx = int(np.searchsorted(rev_pdf, level, side="left"))
            ridx = min(max(ridx, 1), len(rev_pdf) - 1)
            i1 = len(right_pdf) - 1 - (ridx - 1)
            i0 = len(right_pdf) - 1 - ridx
            y0, y1 = float(right_pdf[i0]), float(right_pdf[i1])
            frac = 0.0 if y0 == y1 else (y0 - level) / (y0 - y1)
            frac = min(max(frac, 0.0), 1.0)
            hi = float(right_d[i0] + frac * (right_d[i1] - right_d[i0]))
            cdf_hi = float(right_cdf[i0] + frac * (right_cdf[i1] - right_cdf[i0]))

        return lo, hi, cdf_hi - cdf_lo

    lo_lvl, hi_lvl = 0.0, max_pdf
    for _ in range(64):
        mid = 0.5 * (lo_lvl + hi_lvl)
        _, _, mass = hdi_bounds_for_level(mid)
        if mass > 0.95:
            lo_lvl = mid
        else:
            hi_lvl = mid
    hdi_lo, hdi_hi, _ = hdi_bounds_for_level(0.5 * (lo_lvl + hi_lvl))

    prob_sim = float(np.interp(delta_rope, d, cdf))
    prob_diff = float(1.0 - prob_sim)

    return {
        "mean": round(mean, 10),
        "median": round(median, 10),
        "sd": round(sd, 10),
        "hdi_95": [round(hdi_lo, 10), round(hdi_hi, 10)],
        "prob_similar_1": round(prob_sim, 10),
        "prob_different_1": round(prob_diff, 10),
    }


def _build_adaptive_dense_1d_grid(mode: float, lo: float, hi: float, half_width: float) -> np.ndarray:
    """Build a strictly increasing dense grid concentrated around mode plus full outer tails."""
    a = max(lo, mode - half_width)
    b = min(hi, mode + half_width)
    parts = []
    if a > lo + 1e-12:
        parts.append(np.linspace(lo, a, 2001, endpoint=False))
    parts.append(np.linspace(a, b, 16001, endpoint=(b >= hi - 1e-12)))
    if b < hi - 1e-12:
        parts.append(np.linspace(b, hi, 2001))
    return np.concatenate(parts)


def brute_force_1d_reference(proto: str, k: int, n: int, surrogates: dict) -> dict:
    """Compute high-precision reference posterior for a 1D unreplicated case."""
    def log_post_scalar(d_val: float) -> float:
        p = float(_eval_psi_vec(proto, np.array([d_val]), surrogates)[0])
        ll = 0.0
        if k > 0:
            ll += k * math.log(max(p, 1e-300))
        if n - k > 0:
            ll += (n - k) * math.log(max(1.0 - p, 1e-300))
        return ll - 0.5 * (d_val / 1.5) ** 2

    res = optimize.minimize_scalar(lambda x: -log_post_scalar(x), bounds=(0.0, 8.0), method="bounded")
    mode = float(res.x)
    # Estimate local curvature width to capture narrow peaks even at n = 10,000.
    h = 1e-4
    if h < mode < 8.0 - h:
        d2 = (log_post_scalar(mode + h) - 2.0 * log_post_scalar(mode) + log_post_scalar(mode - h)) / (h * h)
        sigma_est = 1.0 / math.sqrt(max(-d2, 0.25))
    else:
        sigma_est = 2.0 / math.sqrt(max(n, 1))
    half_width = max(12.0 * sigma_est, 0.25)

    d_grid = _build_adaptive_dense_1d_grid(mode, 0.0, 8.0, half_width)
    psi = _eval_psi_vec(proto, d_grid, surrogates)
    log_post = _safe_binom_ll(k, n, psi) - 0.5 * (d_grid / 1.5) ** 2
    return _summarize_density_on_grid(d_grid, log_post, delta_rope=1.0)


def _composite_gl(lo: float, hi: float, n_panels: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre nodes and weights on [lo, hi]."""
    gx, gw = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(lo, hi, n_panels + 1)
    xs = []
    ws = []
    for i in range(n_panels):
        a, b = float(edges[i]), float(edges[i + 1])
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        xs.append(mid + half * gx)
        ws.append(half * gw)
    return np.concatenate(xs), np.concatenate(ws)


def _log_norm_cdf_scalar(x: float) -> float:
    if x > -30.0:
        return math.log(_norm_cdf(x))
    t = 1.0 / (x * x)
    # Seven terms of the asymptotic Mills ratio, including the constant.
    correction = t * (-1.0 + t * (3.0 + t * (-15.0 + t * (
        105.0 + t * (-945.0 + t * 10395.0)
    ))))
    return -0.5 * x * x - math.log(-x) - 0.5 * math.log(2.0 * math.pi) + math.log1p(correction)


def brute_force_2d_reference(proto: str, case: dict) -> dict:
    """Compute exact reference marginal d' posterior via per-d' scipy.integrate.quad."""
    tau_lo = -5.0 if proto == "anota" else 1e-6
    tau_hi = 5.0

    # Analytic ridge hints so scipy.integrate.quad never misses sharp n = 10,000 ridges.
    z_h1 = 0.0
    z_h2 = 0.0
    d_hint = 1.0
    if proto == "anota":
        hits, n_a = case["hits"], case["n_a"]
        fa, n_not_a = case["false_alarms"], case["n_not_a"]
        z_h1 = float(special.ndtri((hits + 0.5) / (n_a + 1.0)))
        z_h2 = float(special.ndtri((fa + 0.5) / (n_not_a + 1.0)))
        d_hint = max(0.0, min(8.0, z_h1 - z_h2))

        def log_joint_scalar(d: float, t: float) -> float:
            ll = -0.5 * (d / 1.5) ** 2 - 0.5 * (t / 2.0) ** 2
            if hits > 0:
                ll += hits * _log_norm_cdf_scalar(d - t)
            if n_a - hits > 0:
                ll += (n_a - hits) * _log_norm_cdf_scalar(t - d)
            if fa > 0:
                ll += fa * _log_norm_cdf_scalar(-t)
            if n_not_a - fa > 0:
                ll += (n_not_a - fa) * _log_norm_cdf_scalar(t)
            return ll
    elif proto == "samediff":
        ss, ds, sd, dd = case["ss"], case["ds"], case["sd"], case["dd"]
        z_h1 = math.sqrt(2.0) * float(special.ndtri(0.5 + 0.5 * (ss + 0.5) / (ss + ds + 1.0)))
        p_sd_est = min(max((sd + 0.5) / (sd + dd + 1.0), 0.01), 0.99)
        z_h2 = math.sqrt(2.0) * float(special.ndtri(p_sd_est))
        d_hint = max(0.0, min(8.0, z_h1 - z_h2))

        def log_joint_scalar(d: float, t: float) -> float:
            ll = -0.5 * (d / 1.5) ** 2 - 0.5 * (t / 2.0) ** 2
            zt = t * _INV_SQRT2
            p_ss = max(2.0 * _norm_cdf(zt) - 1.0, 1e-300)
            q_ss = max(2.0 * _norm_sf(zt), 1e-300)
            p_sd = max(
                _norm_cdf((t - d) * _INV_SQRT2) - _norm_cdf((-t - d) * _INV_SQRT2),
                1e-300,
            )
            q_sd = max(1.0 - p_sd, 1e-300)
            if ss > 0:
                ll += ss * math.log(p_ss)
            if ds > 0:
                ll += ds * math.log(q_ss)
            if sd > 0:
                ll += sd * math.log(p_sd)
            if dd > 0:
                ll += dd * math.log(q_sd)
            return ll
    elif proto == "twoac":
        n_a, n_np, n_b = case["n_a"], case["n_no_pref"], case["n_b"]
        tot = n_a + n_np + n_b + 1.5
        za = math.sqrt(2.0) * float(special.ndtri((n_a + 0.5) / tot))
        zb = math.sqrt(2.0) * float(special.ndtri(1.0 - (n_b + 0.5) / tot))
        z_h1 = za
        z_h2 = zb
        d_hint = max(0.0, min(8.0, -0.5 * (za + zb)))

        def log_joint_scalar(d: float, t: float) -> float:
            ll = -0.5 * (d / 1.5) ** 2 - 0.5 * (t / 2.0) ** 2
            z1 = (-t - d) * _INV_SQRT2
            z2 = (t - d) * _INV_SQRT2
            if z1 >= 0.0:
                p_np = 0.5 * (math.erfc(z1 * _INV_SQRT2) - math.erfc(z2 * _INV_SQRT2))
            elif z2 <= 0.0:
                p_np = 0.5 * (math.erfc(-z2 * _INV_SQRT2) - math.erfc(-z1 * _INV_SQRT2))
            else:
                p_np = 0.5 * (math.erf(z2 * _INV_SQRT2) + math.erf(-z1 * _INV_SQRT2))
            p_np = max(p_np, 1e-300)
            if n_a > 0:
                ll += n_a * _log_norm_cdf_scalar(z1)
            if n_np > 0:
                ll += n_np * math.log(p_np)
            if n_b > 0:
                ll += n_b * _log_norm_cdf_scalar(-z2)
            return ll
    else:
        raise ValueError(f"Unknown 2D protocol: {proto}")

    def log_marg_d_scalar(d: float) -> float:
        if proto == "anota":
            cands = [d - z_h1, -z_h2]
        elif proto == "samediff":
            cands = [z_h1, d + z_h2]
        else:
            cands = [max(tau_lo, 0.5 * (z_h2 - z_h1)), d + z_h2, -d - z_h1]
        pts = sorted({t for t in cands if tau_lo < t < tau_hi})
        small_t = (
            [tau_lo + off for off in (1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2) if tau_lo + off < tau_hi]
            if proto != "anota"
            else []
        )
        scan = sorted(set(list(np.linspace(tau_lo, tau_hi, 33)) + small_t + pts))
        vals = [log_joint_scalar(d, float(t)) for t in scan]
        best_i = int(np.argmax(vals))
        lo_b = scan[best_i - 1] if best_i > 0 else tau_lo
        hi_b = scan[best_i + 1] if best_i < len(scan) - 1 else tau_hi
        res_t = optimize.minimize_scalar(
            lambda t: -log_joint_scalar(d, float(t)),
            bounds=(lo_b, hi_b),
            method="bounded",
            options={"xatol": 1e-11},
        )
        t_mode = float(res_t.x)
        m = max(vals[best_i], log_joint_scalar(d, t_mode))
        all_pts = sorted({t for t in pts + [t_mode] if tau_lo < t < tau_hi})
        val, _ = integrate.quad(
            lambda t: math.exp(min(0.0, max(log_joint_scalar(d, t) - m, -700.0))),
            tau_lo,
            tau_hi,
            points=all_pts,
            epsabs=1e-13,
            epsrel=1e-10,
            limit=200,
        )
        return m + math.log(max(val, 1e-300))

    # Locate marginal mode and active width to build an adaptive dense d grid.
    d_probes = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2]
    d_coarse = sorted({*np.linspace(0.0, 8.0, 65).tolist(), *d_probes, d_hint})
    lm_coarse = [log_marg_d_scalar(float(d)) for d in d_coarse]
    i_pk = int(np.argmax(lm_coarse))
    lo_db = d_coarse[i_pk - 1] if i_pk > 0 else 0.0
    hi_db = d_coarse[i_pk + 1] if i_pk < len(d_coarse) - 1 else 8.0
    res_d = optimize.minimize_scalar(
        lambda d: -log_marg_d_scalar(float(d)),
        bounds=(lo_db, hi_db),
        method="bounded",
        options={"xatol": 1e-10},
    )
    d_mode = float(res_d.x)
    lp_mode = max(lm_coarse[i_pk], log_marg_d_scalar(d_mode))
    if lm_coarse[0] >= lp_mode:
        d_mode = 0.0
        lp_mode = lm_coarse[0]
    if lm_coarse[-1] > lp_mode:
        d_mode = 8.0
        lp_mode = lm_coarse[-1]

    # Find exact left/right 12-unit drop window via bisection (handles narrow & boundary peaks).
    tgt = lp_mode - 12.0
    if d_mode <= 1e-12 or lm_coarse[0] >= tgt:
        a_d = 0.0
    else:
        bl, bh = 0.0, d_mode
        for _ in range(32):
            bm = 0.5 * (bl + bh)
            if log_marg_d_scalar(bm) < tgt:
                bl = bm
            else:
                bh = bm
        a_d = max(0.0, d_mode - 1.5 * (d_mode - bl))
    if d_mode >= 8.0 - 1e-12 or lm_coarse[-1] >= tgt:
        b_d = 8.0
    else:
        bl, bh = d_mode, 8.0
        for _ in range(32):
            bm = 0.5 * (bl + bh)
            if log_marg_d_scalar(bm) < tgt:
                bh = bm
            else:
                bl = bm
        b_d = min(8.0, d_mode + 1.5 * (bh - d_mode))

    # Include any ridge-exit cliff (e.g. anota tau_hi + z_h1, samediff/twoac tau_hi - z_h2)
    # as a dense split so the brute-force reference resolves upper-tau boundary transitions cleanly.
    cliff_pts = []
    if proto == "anota":
        for ex in (tau_lo + z_h1, tau_hi + z_h1):
            if 0.0 < ex < 8.0:
                cliff_pts.append(ex)
    elif proto == "samediff":
        ex = tau_hi - z_h2
        if 0.0 < ex < 8.0:
            cliff_pts.append(ex)
    else:
        for ex in (tau_hi - z_h2, -tau_hi - z_h1):
            if 0.0 < ex < 8.0:
                cliff_pts.append(ex)
    anchors = sorted({0.0, a_d, d_mode, b_d, 8.0, *cliff_pts})
    seg_grids = []
    for i in range(len(anchors) - 1):
        sa, sb = anchors[i], anchors[i + 1]
        if sb - sa < 1e-12:
            continue
        is_core = (sa >= a_d - 1e-9) and (sb <= b_d + 1e-9)
        n_pts = 1601 if is_core else 301
        seg_grids.append(np.linspace(sa, sb, n_pts, endpoint=(i == len(anchors) - 2)))
    d_grid = np.concatenate(seg_grids)
    log_marg_d = np.array([log_marg_d_scalar(float(d)) for d in d_grid], dtype=np.float64)
    return _summarize_density_on_grid(d_grid, log_marg_d, delta_rope=1.0)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def generate_test_cases(surrogates: dict) -> dict:
    """Generate shared unreplicated (with brute-force refs) and hierarchical test cases."""
    unreplicated_1d_raw = {
        "twoafc": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 15, "n": 30},
            {"name": "below_chance", "k": 12, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 25, "n": 30},
        ],
        "threeafc": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 10, "n": 30},
            {"name": "below_chance", "k": 7, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 23, "n": 30},
            {"name": "large_n_at_chance", "k": 3333, "n": 10000},
        ],
        "duotrio": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 15, "n": 30},
            {"name": "below_chance", "k": 12, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 21, "n": 30},
        ],
        "triangle": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 10, "n": 30},
            {"name": "below_chance", "k": 8, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 18, "n": 30},
            {"name": "large_n_1000", "k": 550, "n": 1000},
            {"name": "large_n_at_chance", "k": 3333, "n": 10000},
        ],
        "tetrad": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 10, "n": 30},
            {"name": "below_chance", "k": 8, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 20, "n": 30},
            {"name": "large_n_1000", "k": 640, "n": 1000},
            {"name": "large_n_10000", "k": 6400, "n": 10000},
        ],
        "hexad": [
            {"name": "zero_correct", "k": 0, "n": 30},
            {"name": "at_chance", "k": 3, "n": 30},
            {"name": "below_chance", "k": 2, "n": 30},
            {"name": "all_correct", "k": 30, "n": 30},
            {"name": "moderate", "k": 13, "n": 30},
        ],
    }

    unreplicated_1d: dict[str, list[dict]] = {}
    for proto, cases in unreplicated_1d_raw.items():
        enriched = []
        for c in cases:
            ref = brute_force_1d_reference(proto, c["k"], c["n"], surrogates)
            enriched.append({**c, "reference_posterior": ref})
        unreplicated_1d[proto] = enriched

    # A-not-A uses authoritative sensR::AnotA semantics (false_alarms = A-answers on Not-A).
    unreplicated_2d_raw = {
        "anota": [
            {"name": "zero_hits", "hits": 0, "n_a": 20, "false_alarms": 5, "n_not_a": 20, "correct_rejections": 15},
            {"name": "at_chance", "hits": 10, "n_a": 20, "false_alarms": 10, "n_not_a": 20, "correct_rejections": 10},
            {"name": "all_correct", "hits": 20, "n_a": 20, "false_alarms": 0, "n_not_a": 20, "correct_rejections": 20},
            {"name": "asymmetric_sensr_doc", "hits": 10, "n_a": 20, "false_alarms": 3, "n_not_a": 20, "correct_rejections": 17},
            {"name": "asymmetric_moderate", "hits": 16, "n_a": 20, "false_alarms": 5, "n_not_a": 20, "correct_rejections": 15},
            {"name": "large_n_1000", "hits": 800, "n_a": 1000, "false_alarms": 200, "n_not_a": 1000, "correct_rejections": 800},
            {"name": "skewed_zero_fa_10000", "hits": 5000, "n_a": 10000, "false_alarms": 0, "n_not_a": 50, "correct_rejections": 50},
            {"name": "large_n_10000", "hits": 6000, "n_a": 10000, "false_alarms": 4000, "n_not_a": 10000, "correct_rejections": 6000},
            {"name": "skewed_high_hit_10000", "hits": 9500, "n_a": 10000, "false_alarms": 15, "n_not_a": 50, "correct_rejections": 35},
            {"name": "zero_both_50", "hits": 0, "n_a": 50, "false_alarms": 0, "n_not_a": 50, "correct_rejections": 50},
            {"name": "sharp_10000", "hits": 5250, "n_a": 10000, "false_alarms": 432, "n_not_a": 10000, "correct_rejections": 9568},
        ],
        "samediff": [
            {"name": "no_discrimination", "ss": 14, "ds": 6, "sd": 15, "dd": 5},
            {"name": "zero_samediff", "ss": 16, "ds": 4, "sd": 0, "dd": 20},
            {"name": "all_same_response", "ss": 20, "ds": 0, "sd": 20, "dd": 0},
            {"name": "moderate", "ss": 16, "ds": 4, "sd": 7, "dd": 13},
            {"name": "large_n_1000", "ss": 800, "ds": 200, "sd": 350, "dd": 650},
            {"name": "large_n_at_chance", "ss": 2500, "ds": 2500, "sd": 2500, "dd": 2500},
            {"name": "zero_sd_50", "ss": 5, "ds": 45, "sd": 0, "dd": 50},
            {"name": "zero_ss_asym_10000", "ss": 0, "ds": 50, "sd": 1000, "dd": 9000},
            {"name": "tiny_tau_10000", "ss": 36, "ds": 9964, "sd": 26, "dd": 9974},
            {"name": "heavy_tail_gamma", "ss": 4, "ds": 2996, "sd": 0, "dd": 300},
            {"name": "cliff_50_0_9000_1000", "ss": 50, "ds": 0, "sd": 9000, "dd": 1000},
        ],
        "twoac": [
            {"name": "zero_prefer_b", "n_a": 15, "n_no_pref": 5, "n_b": 0},
            {"name": "equal_counts", "n_a": 10, "n_no_pref": 10, "n_b": 10},
            {"name": "all_prefer_b", "n_a": 0, "n_no_pref": 0, "n_b": 20},
            {"name": "moderate", "n_a": 4, "n_no_pref": 8, "n_b": 18},
            {"name": "small_nopref_300", "n_a": 100, "n_no_pref": 3, "n_b": 197},
            {"name": "tiny_nopref_300", "n_a": 65, "n_no_pref": 1, "n_b": 234},
            {"name": "small_nopref_10000", "n_a": 4500, "n_no_pref": 100, "n_b": 5400},
            {"name": "boundary_small_nopref_10000", "n_a": 5000, "n_no_pref": 100, "n_b": 4900},
            {"name": "extreme_boundary_10000", "n_a": 9000, "n_no_pref": 100, "n_b": 900},
            {"name": "zero_a_650_350", "n_a": 0, "n_no_pref": 650, "n_b": 350},
            {"name": "zero_a_8000_2000", "n_a": 0, "n_no_pref": 8000, "n_b": 2000},
            {"name": "zero_a_9000_1000", "n_a": 0, "n_no_pref": 9000, "n_b": 1000},
        ],
    }

    unreplicated_2d: dict[str, list[dict]] = {}
    for proto, cases in unreplicated_2d_raw.items():
        enriched = []
        for c in cases:
            ref = brute_force_2d_reference(proto, c)
            enriched.append({**c, "reference_posterior": ref})
        unreplicated_2d[proto] = enriched

    hierarchical: dict[str, dict] = {}
    specs = [
        ("triangle", 1.8, 0.6, 20260401),
        ("tetrad", 1.5, 0.5, 20260402),
    ]
    sizes = [
        ("small", 20, 4),
        ("medium", 50, 6),
        ("large", 150, 10),
    ]

    for proto, mu_true, sigma_true, base_seed in specs:
        hierarchical[proto] = {}
        for idx, (size_name, n_panelists, n_trials) in enumerate(sizes):
            seed = base_seed + idx * 100
            rng = np.random.default_rng(seed)
            z = rng.standard_normal(n_panelists)
            dprime_i = _softplus(mu_true + sigma_true * z)
            p_i = _eval_psi_vec(proto, dprime_i, surrogates)
            n_arr = np.full(n_panelists, n_trials, dtype=int)
            k_arr = rng.binomial(n_arr, p_i).astype(int)
            hierarchical[proto][size_name] = {
                "protocol": proto,
                "size": size_name,
                "seed": seed,
                "n_panelists": n_panelists,
                "n_trials_per_panelist": n_trials,
                "ground_truth": {
                    "mu_dprime": mu_true,
                    "sigma_dprime": sigma_true,
                    "dprime_panelist": [round(float(x), 8) for x in dprime_i],
                },
                "panelist_id": list(range(n_panelists)),
                "k": [int(x) for x in k_arr],
                "n": [int(x) for x in n_arr],
            }

    # Multi-session hierarchical dataset (24 panelists x 3 sessions x 4 trials)
    rng_sess = np.random.default_rng(20260499)
    n_pan_s, n_sess, n_tr_s = 24, 3, 4
    mu_s, sig_pan_s, sig_sess_s = 1.6, 0.5, 0.35
    z_pan = rng_sess.standard_normal(n_pan_s)
    z_sess = rng_sess.standard_normal(n_sess)
    panelist_ids: list[int] = []
    session_ids: list[int] = []
    k_s: list[int] = []
    n_s: list[int] = []
    for p_idx in range(n_pan_s):
        for s_idx in range(n_sess):
            eta = mu_s + sig_pan_s * z_pan[p_idx] + sig_sess_s * z_sess[s_idx]
            d_ps = float(_softplus(np.array([eta]))[0])
            prob = float(_eval_psi_vec("tetrad", np.array([d_ps]), surrogates)[0])
            panelist_ids.append(p_idx)
            session_ids.append(s_idx)
            n_s.append(n_tr_s)
            k_s.append(int(rng_sess.binomial(n_tr_s, prob)))

    hierarchical_with_session = {
        "protocol": "tetrad",
        "seed": 20260499,
        "n_panelists": n_pan_s,
        "n_sessions": n_sess,
        "n_trials_per_cell": n_tr_s,
        "ground_truth": {
            "mu_dprime": mu_s,
            "sigma_dprime": sig_pan_s,
            "sigma_session": sig_sess_s,
        },
        "panelist_id": panelist_ids,
        "session_id": session_ids,
        "k": k_s,
        "n": n_s,
    }

    return {
        "metadata": {
            "description": "Shared cross-language test cases for Python sensbayes and R sensBayes",
            "default_priors": {
                "d_prime": "HalfNormal(1.5) on [0, 8]",
                "tau_anota": "Normal(0, 2) on [-5, 5]",
                "tau_positive": "HalfNormal(2.0) (positive-truncated Normal(0, 2)) on (0, 5]",
            },
            "anota_convention": "sensR::AnotA (hits = A on A, false_alarms = A on Not-A)",
            "hierarchical_model": (
                "Non-centered softplus: d'_i = softplus(mu_dprime + sigma_dprime * z_i)"
            ),
        },
        "unreplicated_1d": unreplicated_1d,
        "unreplicated_2d": unreplicated_2d,
        "hierarchical": hierarchical,
        "hierarchical_with_session": hierarchical_with_session,
    }


def multidimensional_log_failure(
    effects: np.ndarray, dim: int, protocol: str, order: int = 128
) -> np.ndarray:
    """Integrate the failure probability directly, including near saturation.

    Gaussian radii are integrated in radius coordinates. The omitted radius
    tail on [0, 8] is smaller than 1e-45 for all three protocols.
    """
    nodes, weights = special.roots_legendre(order)
    radius = 11.0 * (nodes + 1)
    if dim == 1:
        # Smaller panels avoid sensitivity to the endpoint weights of one
        # large Gauss rule when the radial density is positive at zero.
        edges = np.array([0.0, 4.0, 9.0, 14.0, 22.0])
        half = np.diff(edges)[:, None] / 2
        radius = (edges[:-1, None] + half * (nodes + 1)).ravel()
        radius_weights = (half * weights).ravel()
    else:
        radius_weights = 22.0 * weights * radius
    square = radius**2

    def radial_density(noncentrality):
        if dim == 1:
            shift = np.sqrt(noncentrality)
            return stats.norm.pdf(radius - shift) + stats.norm.pdf(radius + shift)
        return stats.ncx2.pdf(square, dim, noncentrality)

    r = np.asarray(effects, dtype=float)[..., None] ** 2
    if protocol == "tetrad":
        survival = 2 * special.ndtr(-radius) if dim == 1 else stats.chi2.sf(square, dim)
        integrand = radial_density(r) * survival * (2 - survival)
    elif protocol == "duotrio":
        l0 = r * (2 - np.sqrt(3)) / 6
        l1 = r * (2 + np.sqrt(3)) / 6
        if dim == 1:
            shift = np.sqrt(l0)
            survival = special.ndtr(shift - radius) + special.ndtr(-shift - radius)
        else:
            survival = stats.ncx2.sf(square, dim, l0)
        integrand = radial_density(l1) * survival
    elif protocol == "triangle":
        # Given R=||v||, project u onto v. The parallel component is N(0,1)
        # and the remaining squared length is central chi-square(dim - 1).
        # u=(X1-X2)/sqrt(2); v=(2Y-X1-X2)/sqrt(6).
        cond = 2 * special.ndtr(-radius / np.sqrt(3))
        if dim > 1:
            # t = R*(1-z^2)/sqrt(3) removes the square-root endpoint at dim=2.
            z = 0.5 * (nodes + 1)
            t = radius[:, None] * (1 - z**2) / np.sqrt(3)
            threshold = square[:, None] * z**2 * (4 - z**2) / 3
            cond += np.sum(
                (2 / np.sqrt(6 * np.pi))
                * radius[:, None]
                * weights
                * z
                * np.exp(-0.5 * t**2)
                * stats.chi2.sf(threshold, dim - 1),
                axis=1,
            )
        integrand = radial_density(2 * r / 3) * cond
    else:
        raise ValueError(f"No multidimensional reference for {protocol!r}")
    return np.asarray(np.log(np.sum(radius_weights * integrand, axis=-1)))


def fit_multidimensional() -> dict:
    """Fit log-failure Chebyshev polynomials and validate both scales."""
    degree = 56
    count = degree + 1
    nodes = 4 + 4 * np.cos(np.pi * (np.arange(count) + 0.5) / count)
    grid = np.linspace(0.0, 8.0, 2001)
    p0 = {"triangle": 1 / 3, "tetrad": 1 / 3, "duotrio": 0.5}
    output: dict = {protocol: {} for protocol in p0}
    scalar_oracle = {
        "tetrad": exact_tetrad,
        "triangle": exact_triangle,
        "duotrio": exact_duotrio,
    }
    for protocol, start in p0.items():
        scalar_d = np.linspace(0.0, 8.0, 65)
        radial = -np.expm1(multidimensional_log_failure(scalar_d, 1, protocol))
        scalar_error = float(
            np.max(np.abs(radial - [scalar_oracle[protocol](d) for d in scalar_d]))
        )
        if scalar_error >= 1e-13:
            raise RuntimeError(
                f"{protocol} disagrees with its scalar oracle: {scalar_error:.3g}"
            )
        print(f"{protocol} dim=1: independent scalar oracle error {scalar_error:.3g}")
        for dim in (2, 3):
            lnq = multidimensional_log_failure(nodes, dim, protocol)
            coeffs = fft.dct(lnq, type=2) / count
            coeffs[0] *= 0.5
            polynomial = Chebyshev(coeffs, domain=DOMAIN)
            oracle = multidimensional_log_failure(grid, dim, protocol, 192)
            inclusive = polynomial(grid)
            log_error = float(np.max(np.abs(inclusive - oracle)))
            p_error = float(np.max(np.abs(np.expm1(inclusive) - np.expm1(oracle))))
            lo = grid[2:-2]
            h = 2e-4
            derivative = (
                -multidimensional_log_failure(lo + 2 * h, dim, protocol, 192)
                + 8 * multidimensional_log_failure(lo + h, dim, protocol, 192)
                - 8 * multidimensional_log_failure(lo - h, dim, protocol, 192)
                + multidimensional_log_failure(lo - 2 * h, dim, protocol, 192)
            ) / (12 * h)
            slope_error = float(np.max(np.abs(polynomial.deriv()(lo) - derivative)))
            if max(log_error, p_error) >= 1e-12 or slope_error >= 1e-8:
                raise RuntimeError(
                    f"{protocol} dim={dim}: logq {log_error:.3g}, p {p_error:.3g}, "
                    f"logq slope {slope_error:.3g}"
                )
            if protocol == "tetrad" and dim == 2:
                closed_logq = -(grid**2) / 4 + np.log1p(-np.exp(-(grid**2) / 12) / 3)
                assert np.max(np.abs(np.expm1(oracle) - np.expm1(closed_logq))) < 1e-13
            log_q_max = float(polynomial(8))
            tail_rate = -float(polynomial.deriv()(8))
            assert tail_rate > 0
            output[protocol][str(dim)] = dict(
                p_guess=start,
                domain=list(DOMAIN),
                degree=degree,
                log_survival=True,
                coeffs=coeffs.tolist(),
                max_abs_error=p_error,
                max_abs_log_error=log_error,
                max_abs_log_slope_error=slope_error,
                log_q_max=log_q_max,
                p_max=-math.expm1(log_q_max),
                deriv_max=math.exp(log_q_max) * tail_rate,
                tail_rate=tail_rate,
            )
            print(
                f"{protocol} dim={dim}: error p={p_error:.3g}, "
                f"logq={log_error:.3g}, logq slope={slope_error:.3g}"
            )
    return output


def main(multidimensional_only: bool = False) -> None:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    shared_dir = repo_root / "shared"
    py_data_path = (
        repo_root / "python" / "src" / "sensbayes" / "data" / "chebyshev_coeffs.json"
    )
    r_data_path = repo_root / "r" / "inst" / "extdata" / "chebyshev_coeffs.json"
    r_fixture_path = (
        repo_root / "r" / "tests" / "testthat" / "fixtures" / "test_cases.json"
    )

    if multidimensional_only:
        payload = json.loads(
            (shared_dir / "chebyshev_coeffs.json").read_text(encoding="utf-8")
        )
    else:
        closed_forms = verify_closed_forms()

        protocols = {
            "triangle": fit_protocol_chebyshev(
                "triangle", exact_triangle, 1.0 / 3.0, ["triangle", "tri"]
            ),
            "tetrad": fit_protocol_chebyshev(
                "tetrad", exact_tetrad, 1.0 / 3.0, ["tetrad"]
            ),
            "hexad": fit_protocol_chebyshev("hexad", exact_hexad, 0.1, ["hexad"]),
            "threeafc": fit_protocol_chebyshev(
                "threeafc",
                exact_threeafc,
                1.0 / 3.0,
                ["3-AFC", "3afc", "threeafc", "threeAFC"],
            ),
        }

        payload = {
            "metadata": {
                "domain": list(DOMAIN),
                "degree": DEGREE,
                "convention": "standard_chebyshev_series",
                "formula": "Psi(d') = sum_{k=0}^{N} c_k * T_k(t), t = (2*d' - (a + b)) / (b - a)",
                "tail_formula": "For d' > b: 1 - (1 - p_max) * exp(-tail_rate * (d' - b))",
                "closed_form_protocols": closed_forms,
            },
            "protocols": protocols,
        }

    payload["multidimensional"] = fit_multidimensional()
    shared_coeffs_path = shared_dir / "chebyshev_coeffs.json"
    shared_coeffs_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    for target in (py_data_path, r_data_path):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shared_coeffs_path, target)

    if multidimensional_only:
        return

    test_cases = generate_test_cases(payload)
    test_cases_path = shared_dir / "test_cases.json"
    test_cases_path.write_text(
        json.dumps(test_cases, indent=2) + "\n", encoding="utf-8"
    )
    r_fixture_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(test_cases_path, r_fixture_path)

    elapsed = time.perf_counter() - t0
    print(
        f"Generated Chebyshev surrogates (degree={DEGREE}, domain={DOMAIN}) in {elapsed:.2f}s:"
    )
    for name, info in protocols.items():
        print(
            f"  {name:10s}: max_err={info['max_abs_error']:.3e}, "
            f"p_max={info['p_max']:.12f}, tail_rate={info['tail_rate']:.6f}"
        )
    print(f"Wrote {shared_coeffs_path} (and copies in python/ and r/)")
    print(f"Wrote {test_cases_path} (and copy at {r_fixture_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--multidimensional-only", action="store_true")
    main(parser.parse_args().multidimensional_only)
