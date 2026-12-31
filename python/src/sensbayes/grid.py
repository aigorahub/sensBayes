"""Tier 1 exact deterministic Bayesian inference via adaptive Gauss-Legendre quadrature.

Provides Numba-accelerated mode-centered adaptive composite Gauss-Legendre
quadrature for all six 1D protocols (``2-AFC``, ``3-AFC``, ``duotrio``,
``triangle``, ``tetrad``, ``hexad``) and all three 2D protocols
(``A-not-A``, ``same-different``, ``2-AC``) in under 1 ms after JIT warmup.

For 2D protocols, conditional ``tau`` quadrature is adapted per ``d'`` along
the ridge ``tau_hat(d')`` and the outer marginal ``d'`` grid adapts directly
to ``log p(d' | y)``, maintaining ``< 1e-4`` accuracy even for highly skewed
or large-``n`` designs (e.g. ``n = 10,000``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy import special

from sensbayes.priors import (
    PRIOR_HALF_NORMAL,
    PRIOR_NORMAL,
    PRIOR_TRUNCATED_NORMAL,
    PRIOR_UNIFORM,
    Prior,
    _check_history_protocol,
    _composite_nodes,
    _merge_edges,
    _quadratic_difference,
    default_dprime_prior,
    default_tau_prior,
)
from sensbayes.results import (
    BayesDiscrimResult,
    _hdi_from_grid,
    _hdi_from_grid_njit,
    _invert_cdf_hermite,
)
from sensbayes.surrogates import (
    CHEBYSHEV_PROTOCOLS,
    PROTO_DUOTRIO,
    PROTO_LOG_SURVIVAL,
    PROTO_TWOAFC,
    PROTOCOL_1D_CODES,
    PROTOCOLS_1D,
    PROTOCOLS_2D,
    get_surrogate_spec,
    normalize_protocol,
    validate_dim,
)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)
_INV_SQRT6 = 1.0 / math.sqrt(6.0)
_GOLDEN_RATIO = 0.5 * (math.sqrt(5.0) - 1.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)
_FLOAT_EPS = np.finfo(np.float64).eps

_PROTO2D_ANOTA = 0
_PROTO2D_SAMEDIFF = 1
_PROTO2D_TWOAC = 2

_DUMMY_COEFFS = np.zeros(1, dtype=np.float64)


def _legendre_integration_matrix(
    n: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build n-point Gauss-Legendre nodes, weights, and spectral integration matrix."""
    x, w = np.polynomial.legendre.leggauss(n)
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    p = np.zeros((n + 1, n), dtype=np.float64)
    p[0] = 1.0
    if n >= 1:
        p[1] = x
    for r in range(1, n):
        p[r + 1] = ((2.0 * r + 1.0) * x * p[r] - r * p[r - 1]) / (r + 1.0)
    # Q[i,j] = (w_j/2) * [(x_i+1) + sum_{r=1}^{n-1} P_r(x_j)*(P_{r+1}-P_{r-1})(x_i)]
    q = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        acc = x[i] + 1.0 + np.zeros(n, dtype=np.float64)
        for r in range(1, n):
            acc += p[r] * (p[r + 1, i] - p[r - 1, i])
        q[i] = 0.5 * w * acc
    return x, w, q


_GL32_X, _GL32_W, _Q32 = _legendre_integration_matrix(32)
_GL20_X, _GL20_W, _Q20 = _legendre_integration_matrix(20)
_GL16_X, _GL16_W, _Q16 = _legendre_integration_matrix(16)
_GL12_X, _GL12_W, _Q12 = _legendre_integration_matrix(12)
_GL8_X, _GL8_W, _Q8 = _legendre_integration_matrix(8)


@njit(cache=True)
def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


@njit(cache=True)
def _norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x * _INV_SQRT2)


@njit(cache=True)
def _log_norm_cdf(x: float) -> float:
    if x > -30.0:
        return math.log(_norm_cdf(x))
    t = 1.0 / (x * x)
    # Seven terms of the asymptotic Mills ratio, including the constant.
    correction = t * (
        -1.0 + t * (3.0 + t * (-15.0 + t * (105.0 + t * (-945.0 + t * 10395.0))))
    )
    return -0.5 * x * x - math.log(-x) - _LOG_SQRT_2PI + math.log1p(correction)


@njit(cache=True)
def _norm_ppf_approx(p: float) -> float:
    """Acklam rational approximation to normal quantile for ridge warm-start."""
    if p <= 1e-12:
        return -7.0
    if p >= 1.0 - 1e-12:
        return 7.0
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        num = (
            (
                (
                    (
                        (
                            (
                                2.5090809287301226727e3 * r
                                + 3.3430575583588128105e4
                            )
                            * r
                            + 6.7265770927008700853e4
                        )
                        * r
                        + 4.5921953931549871457e4
                    )
                    * r
                    + 1.3731693765509461125e4
                )
                * r
                + 1.9715909503065514427e3
            )
            * r
            + 1.3314166789178437745e2
        ) * r + 3.3871328727963666080
        den = (
            (
                (
                    (
                        (
                            (
                                5.2264952788528545610e3 * r
                                + 2.8729085735721942674e4
                            )
                            * r
                            + 3.9307895800092710610e4
                        )
                        * r
                        + 2.1213794301586595867e4
                    )
                    * r
                    + 5.3941960214247511077e3
                )
                * r
                + 6.8718700749205790830e2
            )
            * r
            + 4.2313330701600911252e1
        ) * r + 1.0
        return q * num / den
    r = p if q < 0.0 else 1.0 - p
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r -= 1.6
        num = (
            (
                (
                    (
                        (
                            (
                                7.7454501427834140764e-4 * r
                                + 2.27238449892691845833e-2
                            )
                            * r
                            + 2.4178072517745061177e-1
                        )
                        * r
                        + 1.27045825245236838258
                    )
                    * r
                    + 3.64784832476320460504
                )
                * r
                + 5.7694972214606914055
            )
            * r
            + 4.6303378461565452959
        ) * r + 1.42343711074968357734
        den = (
            (
                (
                    (
                        (
                            (
                                1.05075007164441684324e-9 * r
                                + 5.475938084995344946e-4
                            )
                            * r
                            + 1.51986665636164571966e-2
                        )
                        * r
                        + 1.4810397642748007459e-1
                    )
                    * r
                    + 6.8976733498510000455e-1
                )
                * r
                + 1.6763848301838038494
            )
            * r
            + 2.05319162663775882187
        ) * r + 1.0
        val = num / den
    else:
        r -= 5.0
        num = (
            (
                (
                    (
                        (
                            (
                                2.01033439929228813265e-7 * r
                                + 2.71155556874348757815e-5
                            )
                            * r
                            + 1.2426609473880784386e-3
                        )
                        * r
                        + 2.6532189526576123093e-2
                    )
                    * r
                    + 2.9656057182850489123e-1
                )
                * r
                + 1.7848265399172913358
            )
            * r
            + 5.4637849111641143699
        ) * r + 6.6579046435011037772
        den = (
            (
                (
                    (
                        (
                            (
                                2.04426310338993978564e-15 * r
                                + 1.4215117583164458887e-7
                            )
                            * r
                            + 1.8463183175100546818e-5
                        )
                        * r
                        + 7.868691311456132591e-4
                    )
                    * r
                    + 1.48753612908506148525e-2
                )
                * r
                + 1.3692988092273580531e-1
            )
            * r
            + 5.9983220655588793769e-1
        ) * r + 1.0
        val = num / den
    return -val if q < 0.0 else val


@njit(cache=True, inline="always")
def _log_prior_scalar(
    x: float,
    fam: int,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
) -> float:
    """Unnormalized log-prior kernel (normalization cancels in posterior)."""
    if fam == PRIOR_HALF_NORMAL:
        if x < 0.0:
            return -math.inf
        z = x / p1
        return -0.5 * z * z
    if fam == PRIOR_NORMAL:
        z = (x - p1) / p2
        return -0.5 * z * z
    if fam == PRIOR_TRUNCATED_NORMAL:
        if x < p3 or x > p4:
            return -math.inf
        reference = min(max(p1, p3), p4)
        shift = (x - reference) / p2
        return shift * ((p1 - reference) / p2 - 0.5 * shift)
    if fam == PRIOR_UNIFORM:
        if x < p1 or x > p2:
            return -math.inf
        return 0.0
    return -math.inf


@njit(cache=True)
def _psi_1d_scalar(
    d: float,
    proto_code: int,
    coeffs: NDArray[np.float64],
    dom_lo: float,
    dom_hi: float,
    p_guess: float,
    p_max: float,
    tail_rate: float,
) -> tuple[float, float]:
    """Return (psi, log(1 - psi)) stably for scalar d' >= 0."""
    if d <= 0.0:
        return p_guess, math.log(1.0 - p_guess)
    if proto_code == PROTO_TWOAFC:
        z = d * _INV_SQRT2
        p = _norm_cdf(z)
        if p < 0.5:
            p = 0.5
        if p > 1.0:
            p = 1.0
        return p, _log_norm_cdf(-z)
    if proto_code == PROTO_DUOTRIO:
        z2 = d * _INV_SQRT2
        z6 = d * _INV_SQRT6
        p2 = _norm_cdf(z2)
        p6 = _norm_cdf(z6)
        p = 1.0 - p2 - p6 + 2.0 * p2 * p6
        if p < 0.5:
            p = 0.5
        if p > 1.0:
            p = 1.0
        lt1 = _log_norm_cdf(z2) + _log_norm_cdf(-z6)
        lt2 = _log_norm_cdf(-z2) + _log_norm_cdf(z6)
        m = lt1 if lt1 >= lt2 else lt2
        log1m = m + math.log(math.exp(lt1 - m) + math.exp(lt2 - m))
        return p, log1m

    if d <= dom_hi:
        t = (2.0 * d - (dom_lo + dom_hi)) / (dom_hi - dom_lo)
        b_next = 0.0
        b_next2 = 0.0
        for idx in range(len(coeffs) - 1, 0, -1):
            b_cur = coeffs[idx] + 2.0 * t * b_next - b_next2
            b_next2 = b_next
            b_next = b_cur
        p = coeffs[0] + t * b_next - b_next2
        if proto_code == PROTO_LOG_SURVIVAL:
            log1m = min(math.log1p(-p_guess), p)
            return -math.expm1(log1m), log1m
        if p < p_guess:
            p = p_guess
        if p > 1.0:
            p = 1.0
        q = 1.0 - p
        log1m = math.log(q) if q > 1e-300 else -690.7755278982137
        return p, log1m

    d_excess = d - dom_hi
    if proto_code == PROTO_LOG_SURVIVAL:
        # For a log-survival surrogate, the boundary parameter is log(q_max).
        log1m = p_max - tail_rate * d_excess
        return -math.expm1(log1m), log1m
    log1m = math.log(1.0 - p_max) - tail_rate * d_excess
    p = 1.0 - math.exp(log1m)
    if p < p_guess:
        p = p_guess
    if p > 1.0:
        p = 1.0
    return p, log1m


@njit(cache=True)
def _log_post_1d_scalar(
    d: float,
    k: int,
    n: int,
    proto_code: int,
    coeffs: NDArray[np.float64],
    dom_lo: float,
    dom_hi: float,
    p_guess: float,
    p_max: float,
    tail_rate: float,
    pfam: int,
    pp1: float,
    pp2: float,
    pp3: float,
    pp4: float,
) -> float:
    lp = _log_prior_scalar(d, pfam, pp1, pp2, pp3, pp4)
    if not math.isfinite(lp):
        return -math.inf
    p, log1m = _psi_1d_scalar(
        d, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate
    )
    ll = 0.0
    if k > 0:
        ll += k * math.log(p if p > 1e-300 else 1e-300)
    if n - k > 0:
        ll += (n - k) * log1m
    return lp + ll


@njit(cache=True)
def _build_panels_asym(
    lo: float,
    hi: float,
    mode: float,
    sigma_l: float,
    sigma_r: float,
    inner_mult: float,
    outer_mult: float,
) -> NDArray[np.float64]:
    """Return sorted panel edges covering [lo, hi] with asymmetric left/right widths."""
    span = hi - lo
    tol = max(1e-10 * span, 1e-12)
    m = mode
    if m - lo < 0.02 * sigma_l:
        m = lo
    elif hi - m < 0.02 * sigma_r:
        m = hi
    raw = np.empty(9, dtype=np.float64)
    raw[0] = lo
    raw[1] = max(lo, m - 20.0 * sigma_l) if m == hi else lo
    raw[2] = max(lo, m - outer_mult * sigma_l)
    raw[3] = max(lo, m - inner_mult * sigma_l)
    raw[4] = m
    raw[5] = min(hi, m + inner_mult * sigma_r)
    raw[6] = min(hi, m + outer_mult * sigma_r)
    raw[7] = min(hi, m + 20.0 * sigma_r) if m == lo else hi
    raw[8] = hi
    edges = np.empty(9, dtype=np.float64)
    count = 1
    edges[0] = raw[0]
    for i in range(1, 9):
        if raw[i] - edges[count - 1] > tol:
            edges[count] = raw[i]
            count += 1
    if count == 1:
        edges[1] = hi
        count = 2
    else:
        edges[count - 1] = hi
    return edges[:count]


@njit(cache=True, inline="always")
def _prior_scale(
    fam: int, p1: float, p2: float, lo: float, hi: float
) -> tuple[float, float]:
    if fam == PRIOR_HALF_NORMAL:
        return lo, p1
    if fam == PRIOR_TRUNCATED_NORMAL:
        center = min(max(p1, lo), hi)
        return center, p2 / max(1.0, abs(p1 - center) / p2)
    return lo, hi - lo


@njit(cache=True)
def _add_prior_scale_edges(
    edges: NDArray[np.float64], lo: float, hi: float, center: float, width: float
) -> NDArray[np.float64]:
    extra = np.empty(7, dtype=np.float64)
    for i, multiplier in enumerate((-40.0, -9.0, -2.5, 0.0, 2.5, 9.0, 40.0)):
        extra[i] = min(hi, max(lo, center + multiplier * width))
    return np.unique(np.concatenate((edges, extra)))


@njit(cache=True)
def _solve_1d_njit(
    k: int,
    n: int,
    proto_code: int,
    coeffs: NDArray[np.float64],
    dom_lo: float,
    dom_hi: float,
    p_guess: float,
    p_max: float,
    tail_rate: float,
    lo: float,
    hi: float,
    pfam: int,
    pp1: float,
    pp2: float,
    pp3: float,
    pp4: float,
    gl_x: NDArray[np.float64],
    gl_w: NDArray[np.float64],
    q_mat: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    float,
    float,
]:
    """Mode-centered adaptive composite Gauss-Legendre solver for 1D protocols."""
    span = hi - lo
    # Step 1: 65-point coarse scan on [lo, hi] to bracket mode
    n_scan = 65
    best_idx = 0
    best_lp = -math.inf
    step = span / (n_scan - 1)
    for i in range(n_scan):
        x = lo + i * step
        val = _log_post_1d_scalar(
            x, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
            pfam, pp1, pp2, pp3, pp4,
        )
        if val > best_lp:
            best_lp = val
            best_idx = i

    a_g = lo if best_idx == 0 else lo + (best_idx - 1) * step
    b_g = hi if best_idx == n_scan - 1 else lo + (best_idx + 1) * step

    # Step 2: 28 iterations of golden-section search for exact mode
    c_g = b_g - _GOLDEN_RATIO * (b_g - a_g)
    d_g = a_g + _GOLDEN_RATIO * (b_g - a_g)
    fc = _log_post_1d_scalar(
        c_g, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
        pfam, pp1, pp2, pp3, pp4,
    )
    fd = _log_post_1d_scalar(
        d_g, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
        pfam, pp1, pp2, pp3, pp4,
    )
    for _ in range(28):
        if fc > fd:
            b_g = d_g
            d_g = c_g
            fd = fc
            c_g = b_g - _GOLDEN_RATIO * (b_g - a_g)
            fc = _log_post_1d_scalar(
                c_g, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max,
                tail_rate, pfam, pp1, pp2, pp3, pp4,
            )
        else:
            a_g = c_g
            c_g = d_g
            fc = fd
            d_g = a_g + _GOLDEN_RATIO * (b_g - a_g)
            fd = _log_post_1d_scalar(
                d_g, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max,
                tail_rate, pfam, pp1, pp2, pp3, pp4,
            )
    mode = 0.5 * (a_g + b_g)
    lp_mode = _log_post_1d_scalar(
        mode, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
        pfam, pp1, pp2, pp3, pp4,
    )
    lp_lo = _log_post_1d_scalar(
        lo, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
        pfam, pp1, pp2, pp3, pp4,
    )
    if lp_lo >= lp_mode:
        mode = lo
        lp_mode = lp_lo
    lp_hi = _log_post_1d_scalar(
        hi, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
        pfam, pp1, pp2, pp3, pp4,
    )
    if lp_hi > lp_mode:
        mode = hi
        lp_mode = lp_hi

    # Step 3: direct 2-unit log-posterior drop width on each side of mode.
    # Works for interior peaks, sharp large-n peaks, and flat/quadratic boundary modes.
    target_lp = lp_mode - 2.0
    sigma_l = span
    if mode > lo + 1e-12 * span:
        if lp_lo < target_lp:
            bl = lo
            bh = mode
            for _ in range(16):
                bm = 0.5 * (bl + bh)
                val = _log_post_1d_scalar(
                    bm, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max,
                    tail_rate, pfam, pp1, pp2, pp3, pp4,
                )
                if val < target_lp:
                    bl = bm
                else:
                    bh = bm
            sigma_l = 0.5 * (mode - 0.5 * (bl + bh))
        else:
            sigma_l = mode - lo
    if sigma_l < 1e-6 * span:
        sigma_l = 1e-6 * span

    sigma_r = span
    if mode < hi - 1e-12 * span:
        if lp_hi < target_lp:
            bl = mode
            bh = hi
            for _ in range(16):
                bm = 0.5 * (bl + bh)
                val = _log_post_1d_scalar(
                    bm, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max,
                    tail_rate, pfam, pp1, pp2, pp3, pp4,
                )
                if val < target_lp:
                    bh = bm
                else:
                    bl = bm
            sigma_r = 0.5 * (0.5 * (bl + bh) - mode)
        else:
            sigma_r = hi - mode
    if sigma_r < 1e-6 * span:
        sigma_r = 1e-6 * span

    prior_center, prior_width = _prior_scale(pfam, pp1, pp2, lo, hi)
    if pfam == PRIOR_TRUNCATED_NORMAL:
        spacing = np.nextafter(lo, hi) - lo
        if prior_center == lo and lo > 1e4 * max(1.0, span) and prior_width < spacing:
            probe = min(hi, lo + 256.0 * spacing)
            lp_probe = _log_post_1d_scalar(
                probe, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess,
                p_max, tail_rate, pfam, pp1, pp2, pp3, pp4,
            )
            resolved = min(prior_width, (probe - lo) / max(1.0, lp_lo - lp_probe))
            if resolved <= 0.0:
                raise ValueError(
                    "Posterior normalization failed (zero probability mass)."
                )
            grid = np.array([lo, lo + spacing, hi])
            quad = np.array([resolved, 0.0, 0.0])
            pdf = np.array([1.0 / resolved, 0.0, 0.0])
            cdf = np.array([0.0, 1.0, 1.0])
            return grid, quad, pdf, cdf, lo, resolved, math.log(resolved), lp_lo

    # Step 4: composite Gauss-Legendre panels + exact spectral CDF
    edges = _build_panels_asym(lo, hi, mode, sigma_l, sigma_r, 3.0, 10.0)
    if prior_width < 1e-3 * span:
        edges = _add_prior_scale_edges(edges, lo, hi, prior_center, prior_width)
    if prior_width < 1e-2 * span and (prior_center == lo or prior_center == hi):
        # Retain the scan cuts to resolve a secondary interior mode.
        scan = np.linspace(lo, hi, n_scan)[1:-1]
        keep = np.ones(len(scan), dtype=np.bool_)
        for edge in edges:
            keep &= np.abs(scan - edge) > max(1e-12, 1e-10 * span)
        edges = np.sort(np.concatenate((edges, scan[keep])))
    n_panels = len(edges) - 1
    m_gl = len(gl_x)
    n_total = n_panels * m_gl + 2
    grid = np.empty(n_total, dtype=np.float64)
    weights = np.zeros(n_total, dtype=np.float64)
    log_post = np.empty(n_total, dtype=np.float64)

    grid[0] = lo
    log_post[0] = lp_lo
    grid[n_total - 1] = hi
    log_post[n_total - 1] = lp_hi

    max_lp = max(lp_lo, lp_hi)
    pos = 1
    for p_idx in range(n_panels):
        pa = edges[p_idx]
        pb = edges[p_idx + 1]
        mid = 0.5 * (pa + pb)
        half = 0.5 * (pb - pa)
        for j in range(m_gl):
            x = mid + half * gl_x[j]
            val = _log_post_1d_scalar(
                x, k, n, proto_code, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate,
                pfam, pp1, pp2, pp3, pp4,
            )
            grid[pos] = x
            weights[pos] = half * gl_w[j]
            log_post[pos] = val
            if val > max_lp:
                max_lp = val
            pos += 1

    if not math.isfinite(max_lp) or max_lp <= -1e299:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    unnorm = np.exp(log_post - max_lp)
    z_norm = 0.0
    for i in range(1, n_total - 1):
        z_norm += weights[i] * unnorm[i]

    if not math.isfinite(z_norm) or z_norm <= 0:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    pdf = unnorm / z_norm
    mean = 0.0
    for i in range(1, n_total - 1):
        mean += weights[i] * (grid[i] - lo) * pdf[i]
    mean += lo
    var = 0.0
    for i in range(1, n_total - 1):
        diff = grid[i] - mean
        var += weights[i] * diff * diff * pdf[i]
    sd = math.sqrt(var) if var > 0.0 else 0.0

    cdf = np.empty(n_total, dtype=np.float64)
    cdf[0] = 0.0
    cum_base = 0.0
    pos = 1
    for p_idx in range(n_panels):
        pa = edges[p_idx]
        pb = edges[p_idx + 1]
        half = 0.5 * (pb - pa)
        panel_mass = 0.0
        for i in range(m_gl):
            acc = 0.0
            for j in range(m_gl):
                acc += q_mat[i, j] * pdf[pos + j]
            cval = cum_base + half * acc
            if cval < 0.0:
                cval = 0.0
            if cval > 1.0:
                cval = 1.0
            cdf[pos + i] = cval
            panel_mass += half * gl_w[i] * pdf[pos + i]
        cum_base += panel_mass
        pos += m_gl
    cdf[n_total - 1] = 1.0
    for i in range(1, n_total):
        if cdf[i] < cdf[i - 1]:
            cdf[i] = cdf[i - 1]

    return grid, weights, pdf, cdf, mean, sd, max_lp + math.log(z_norm), 0.0


@njit(cache=True)
def _norm_diff(z1: float, z2: float) -> float:
    """Compute Phi(z2) - Phi(z1) for z2 >= z1 without cancellation near 1."""
    if z2 <= z1:
        return 0.0
    if z1 >= 0.0:
        return 0.5 * (math.erfc(z1 * _INV_SQRT2) - math.erfc(z2 * _INV_SQRT2))
    if z2 <= 0.0:
        return 0.5 * (math.erfc(-z2 * _INV_SQRT2) - math.erfc(-z1 * _INV_SQRT2))
    return 0.5 * (math.erf(z2 * _INV_SQRT2) + math.erf(-z1 * _INV_SQRT2))


@njit(cache=True)
def _log_lik_2d_scalar(
    d: float,
    tau: float,
    proto2d: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
) -> float:
    ll = 0.0
    if proto2d == _PROTO2D_ANOTA:
        # c0=hits, c1=n_a - hits, c2=false_alarms, c3=n_not_a - false_alarms
        if c0 > 0:
            ll += c0 * _log_norm_cdf(d - tau)
        if c1 > 0:
            ll += c1 * _log_norm_cdf(tau - d)
        if c2 > 0:
            ll += c2 * _log_norm_cdf(-tau)
        if c3 > 0:
            ll += c3 * _log_norm_cdf(tau)
        return ll
    if proto2d == _PROTO2D_SAMEDIFF:
        if tau <= 0.0:
            return -math.inf
        if c0 > 0 or c1 > 0:
            p_ss = math.erf(0.5 * tau)
            if c0 > 0:
                ll += c0 * math.log(max(p_ss, 1e-300))
            if c1 > 0:
                if p_ss < 0.9:
                    ll += c1 * math.log1p(-p_ss)
                else:
                    ll += c1 * math.log(max(math.erfc(0.5 * tau), 1e-300))
        if c2 > 0 or c3 > 0:
            z1 = (-tau - d) * _INV_SQRT2
            z2 = (tau - d) * _INV_SQRT2
            p_sd = _norm_diff(z1, z2)
            if c2 > 0:
                ll += c2 * math.log(max(p_sd, 1e-300))
            if c3 > 0:
                if p_sd < 0.9:
                    ll += c3 * math.log1p(-p_sd)
                else:
                    q_sd = _norm_cdf(z1) + _norm_sf(z2)
                    ll += c3 * math.log(max(q_sd, 1e-300))
        return ll
    # _PROTO2D_TWOAC: c0=n_a, c1=n_no_pref, c2=n_b
    if tau <= 0.0:
        return -math.inf
    z1 = (-tau - d) * _INV_SQRT2
    z2 = (tau - d) * _INV_SQRT2
    p_np = _norm_diff(z1, z2)
    if c0 > 0:
        ll += c0 * _log_norm_cdf(z1)
    if c1 > 0:
        ll += c1 * math.log(p_np if p_np > 1e-300 else 1e-300)
    if c2 > 0:
        ll += c2 * _log_norm_cdf(-z2)
    return ll


@njit(cache=True)
def _cond_tau_log_post(
    d: float,
    tau: float,
    proto2d: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    tfam: int,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
) -> float:
    lpt = _log_prior_scalar(tau, tfam, tp1, tp2, tp3, tp4)
    if not math.isfinite(lpt):
        return -math.inf
    return lpt + _log_lik_2d_scalar(d, tau, proto2d, c0, c1, c2, c3)


@njit(cache=True)
def _sort_dedup_cands(
    raw: NDArray[np.float64],
    n_raw: int,
    lo: float,
    hi: float,
) -> tuple[NDArray[np.float64], int]:
    """Insertion-sort and deduplicate a small candidate array in [lo, hi]."""
    arr = np.empty(n_raw, dtype=np.float64)
    k = 0
    for i in range(n_raw):
        v = raw[i]
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        arr[k] = v
        k += 1
    for i in range(1, k):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    tol = max(1e-12 * (hi - lo), 1e-14)
    out = np.empty(k, dtype=np.float64)
    out[0] = arr[0]
    m = 1
    for i in range(1, k):
        if arr[i] - out[m - 1] > tol:
            out[m] = arr[i]
            m += 1
    out[0] = lo
    out[m - 1] = hi
    return out, m


@njit(cache=True)
def _insert_panel_edges(
    edges: NDArray[np.float64],
    extra: NDArray[np.float64],
    n_extra: int,
    lo: float,
    hi: float,
) -> NDArray[np.float64]:
    """Merge extra interior breakpoints (e.g. ridge-exit cliffs) into panel edges."""
    if n_extra <= 0:
        return edges
    n_base = len(edges)
    raw = np.empty(n_base + n_extra, dtype=np.float64)
    for i in range(n_base):
        raw[i] = edges[i]
    for i in range(n_extra):
        v = extra[i]
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        raw[n_base + i] = v
    raw.sort()
    span = hi - lo
    tol = max(1e-9 * span, 1e-12)
    out = np.empty(len(raw), dtype=np.float64)
    out[0] = lo
    k = 1
    for i in range(1, len(raw)):
        if raw[i] - out[k - 1] > tol:
            out[k] = raw[i]
            k += 1
    out[k - 1] = hi
    return out[:k]


@njit(cache=True)
def _cond_tau_integrate_njit(
    d: float,
    proto2d: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    t_lo: float,
    t_hi: float,
    tfam: int,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
    z_hint1: float,
    z_hint2: float,
    gl_t_x: NDArray[np.float64],
    gl_t_w: NDArray[np.float64],
    compute_moments: bool,
) -> tuple[float, float, float]:
    """Integrate exp(log_lik + log_prior) over tau centered at tau_hat(d)."""
    span = t_hi - t_lo
    # Step 1: Collect uniform grid, small-tau log probes, protocol ridge hints,
    # and prior center into a sorted candidate array.
    raw = np.empty(16, dtype=np.float64)
    n_raw = 0
    for i in range(5):
        raw[n_raw] = t_lo + i * (0.25 * span)
        n_raw += 1

    if proto2d != _PROTO2D_ANOTA and t_lo < 0.1:
        for off in (1e-5, 1e-4, 1e-3, 1e-2, 5e-2):
            tv = t_lo + off
            if tv < t_hi:
                raw[n_raw] = tv
                n_raw += 1

    if proto2d == _PROTO2D_ANOTA:
        c_t1 = d - z_hint1
        c_t2 = -z_hint2
        c_t3 = 0.5 * (c_t1 + c_t2)
    elif proto2d == _PROTO2D_SAMEDIFF:
        c_t1 = z_hint1
        c_t2 = d + z_hint2
        c_t3 = 0.5 * (c_t1 + c_t2)
    else:
        # twoac: z_hint1 = za, z_hint2 = zb
        c_t1 = max(t_lo, 0.5 * (z_hint2 - z_hint1))
        c_t2 = d + z_hint2
        c_t3 = -d - z_hint1

    for cand in (c_t1, c_t2, c_t3):
        if cand > t_lo and cand < t_hi:
            raw[n_raw] = cand
            n_raw += 1

    if tfam == PRIOR_NORMAL or tfam == PRIOR_TRUNCATED_NORMAL:
        if tp1 > t_lo and tp1 < t_hi:
            raw[n_raw] = tp1
            n_raw += 1

    cands, n_c = _sort_dedup_cands(raw, n_raw, t_lo, t_hi)
    vals = np.empty(n_c, dtype=np.float64)
    best_idx = 0
    best_lp = -math.inf
    for i in range(n_c):
        v = _cond_tau_log_post(
            d, cands[i], proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
        )
        vals[i] = v
        if i == 0 or v > best_lp:
            best_lp = v
            best_idx = i
    if not math.isfinite(best_lp):
        return -math.inf, t_lo, t_lo * t_lo
    lp_lo = vals[0]
    lp_hi = vals[n_c - 1]
    t_mode = cands[best_idx]
    lp_mode = best_lp

    # Tight bracket from immediate sorted neighbors of best_t (never drops best_t).
    a_g = cands[best_idx - 1] if best_idx > 0 else t_lo
    b_g = cands[best_idx + 1] if best_idx < n_c - 1 else t_hi

    # Step 2: Adaptive safeguarded Newton + golden-section mode refinement.
    d2_known = 0.0
    has_d2 = False
    max_iter = 28 if compute_moments else 18
    for _ in range(max_iter):
        w_br = b_g - a_g
        tol_br = max(1e-7 * span, 1e-7 * abs(t_mode), 1e-10)
        if w_br <= tol_br:
            break
        if t_mode - a_g > 1e-11 * span and b_g - t_mode > 1e-11 * span:
            h = min(
                1e-5 * span,
                0.05 * (t_mode - a_g),
                0.05 * (b_g - t_mode),
                1e-5 * max(1.0, abs(t_mode)),
            )
            if h > 1e-13 * max(1.0, abs(t_mode)):
                fm = _cond_tau_log_post(
                    d, t_mode - h, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                fp = _cond_tau_log_post(
                    d, t_mode + h, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                d1 = (fp - fm) / (2.0 * h)
                d2 = (fp - 2.0 * lp_mode + fm) / (h * h)
                if d2 < -1e-6 and math.isfinite(d2):
                    s_est = 1.0 / math.sqrt(-d2)
                    d2_known = d2
                    has_d2 = True
                    t_new = t_mode - d1 / d2
                    converged = (
                        abs(d1) * s_est < 1e-4
                        and lp_mode >= fm
                        and lp_mode >= fp
                    )
                    step_min = 1e-14 * max(1.0, abs(t_mode))
                    if t_new > a_g and t_new < b_g and abs(t_new - t_mode) > step_min:
                        lp_new = _cond_tau_log_post(
                            d, t_new, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                        )
                        if lp_new > lp_mode:
                            if t_new > t_mode:
                                a_g = t_mode
                            else:
                                b_g = t_mode
                            t_mode = t_new
                            lp_mode = lp_new
                            if converged:
                                break
                            continue
                        if t_new > t_mode:
                            b_g = t_new
                        else:
                            a_g = t_new
                        if converged:
                            break
                        continue
                    if converged:
                        break
                # Derivative-guided fallback probe inside the larger or uphill side.
                if d1 > 0.0 and b_g - t_mode > 1e-12 * span:
                    t_try = t_mode + (1.0 - _GOLDEN_RATIO) * (b_g - t_mode)
                elif d1 < 0.0 and t_mode - a_g > 1e-12 * span:
                    t_try = t_mode - (1.0 - _GOLDEN_RATIO) * (t_mode - a_g)
                elif t_mode - a_g > b_g - t_mode:
                    t_try = t_mode - (1.0 - _GOLDEN_RATIO) * (t_mode - a_g)
                else:
                    t_try = t_mode + (1.0 - _GOLDEN_RATIO) * (b_g - t_mode)
                lp_try = _cond_tau_log_post(
                    d, t_try, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                if lp_try > lp_mode:
                    if t_try > t_mode:
                        a_g = t_mode
                    else:
                        b_g = t_mode
                    t_mode = t_try
                    lp_mode = lp_try
                    has_d2 = False
                else:
                    if t_try > t_mode:
                        b_g = t_try
                    else:
                        a_g = t_try
                continue

        # Boundary or near-boundary golden shrink toward t_mode.
        if t_mode - a_g >= b_g - t_mode:
            t_try = t_mode - (1.0 - _GOLDEN_RATIO) * (t_mode - a_g)
        else:
            t_try = t_mode + (1.0 - _GOLDEN_RATIO) * (b_g - t_mode)
        lp_try = _cond_tau_log_post(
            d, t_try, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
        )
        if lp_try > lp_mode:
            if t_try > t_mode:
                a_g = t_mode
            else:
                b_g = t_mode
            t_mode = t_try
            lp_mode = lp_try
            has_d2 = False
        else:
            if t_try > t_mode:
                b_g = t_try
            else:
                a_g = t_try

    if lp_lo >= lp_mode:
        t_mode = t_lo
        lp_mode = lp_lo
        has_d2 = False
    if lp_hi > lp_mode:
        t_mode = t_hi
        lp_mode = lp_hi
        has_d2 = False

    # Step 3: Scale-aware local curvature + 2-point drop verification, with
    # bracket-narrowed 14-step bisection fallback.
    st_l = -1.0
    st_r = -1.0
    bl_l = t_lo
    bh_l = t_mode
    bl_r = t_mode
    bh_r = t_hi

    if t_mode > t_lo + 1e-12 * span and t_mode < t_hi - 1e-12 * span:
        if not has_d2:
            h = min(
                1e-5 * span,
                0.05 * (t_mode - t_lo),
                0.05 * (t_hi - t_mode),
                1e-5 * max(1.0, abs(t_mode)),
            )
            if h > 1e-13 * max(1.0, abs(t_mode)):
                fm = _cond_tau_log_post(
                    d, t_mode - h, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                fp = _cond_tau_log_post(
                    d, t_mode + h, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                d2 = (fp - 2.0 * lp_mode + fm) / (h * h)
                if d2 < -1e-6 and math.isfinite(d2):
                    d2_known = d2
                    has_d2 = True

        if has_d2 and d2_known < -1e-6:
            s_est = 1.0 / math.sqrt(-d2_known)
            tl = max(t_lo, t_mode - 2.0 * s_est)
            if tl <= t_lo + 1e-12 * span:
                if lp_mode - lp_lo <= 2.0:
                    st_l = t_mode - t_lo
            else:
                v_tl = _cond_tau_log_post(
                    d, tl, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                drop_l = lp_mode - v_tl
                if drop_l > 0.35 and drop_l < 12.0:
                    st_l = (t_mode - tl) / math.sqrt(2.0 * drop_l)
                elif drop_l >= 12.0:
                    bl_l = tl
                elif drop_l > 0.0:
                    bh_l = tl

            tr = min(t_hi, t_mode + 2.0 * s_est)
            if tr >= t_hi - 1e-12 * span:
                if lp_mode - lp_hi <= 2.0:
                    st_r = t_hi - t_mode
            else:
                v_tr = _cond_tau_log_post(
                    d, tr, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                drop_r = lp_mode - v_tr
                if drop_r > 0.35 and drop_r < 12.0:
                    st_r = (tr - t_mode) / math.sqrt(2.0 * drop_r)
                elif drop_r >= 12.0:
                    bh_r = tr
                elif drop_r > 0.0:
                    bl_r = tr

    target_lp = lp_mode - 2.0
    if st_l <= 0.0:
        st_l = span
        if t_mode > t_lo + 1e-12 * span:
            if lp_lo < target_lp:
                # Tighten initial bisection bracket using initial scan values.
                for i in range(n_c):
                    ci = cands[i]
                    if ci < t_mode:
                        if vals[i] < target_lp and ci > bl_l:
                            bl_l = ci
                        elif vals[i] >= target_lp and ci < bh_l:
                            bh_l = ci
                for _ in range(14):
                    bm = 0.5 * (bl_l + bh_l)
                    val = _cond_tau_log_post(
                        d, bm, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                    )
                    if val < target_lp:
                        bl_l = bm
                    else:
                        bh_l = bm
                st_l = 0.5 * (t_mode - 0.5 * (bl_l + bh_l))
            else:
                st_l = t_mode - t_lo
    if st_l < 1e-9 * span:
        st_l = 1e-9 * span

    if st_r <= 0.0:
        st_r = span
        if t_mode < t_hi - 1e-12 * span:
            if lp_hi < target_lp:
                for i in range(n_c):
                    ci = cands[i]
                    if ci > t_mode:
                        if vals[i] < target_lp and ci < bh_r:
                            bh_r = ci
                        elif vals[i] >= target_lp and ci > bl_r:
                            bl_r = ci
                for _ in range(14):
                    bm = 0.5 * (bl_r + bh_r)
                    val = _cond_tau_log_post(
                        d, bm, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                    )
                    if val < target_lp:
                        bh_r = bm
                    else:
                        bl_r = bm
                st_r = 0.5 * (0.5 * (bl_r + bh_r) - t_mode)
            else:
                st_r = t_hi - t_mode
    if st_r < 1e-9 * span:
        st_r = 1e-9 * span

    # Step 4: Adaptive 2-to-6 panels centered at tau_hat(d) (±8*st, ±24*st)
    # with 2-pass actual-max normalization (zero overflow, zero clipping).
    t_edges = np.empty(7, dtype=np.float64)
    t_edges[0] = t_lo
    t_edges[1] = max(t_lo, t_mode - 24.0 * st_l)
    t_edges[2] = max(t_lo, t_mode - 8.0 * st_l)
    t_edges[3] = t_mode
    t_edges[4] = min(t_hi, t_mode + 8.0 * st_r)
    t_edges[5] = min(t_hi, t_mode + 24.0 * st_r)
    t_edges[6] = t_hi

    tol = max(1e-12 * span, 1e-14)
    # Check outer left/right tail activity at ±8*st and ±24*st.
    do_p1 = False
    do_p0 = False
    if t_edges[2] - t_edges[1] > tol:
        el1 = _cond_tau_log_post(
            d, t_edges[2], proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
        )
        if el1 - lp_mode > -30.0:
            do_p1 = True
            if t_edges[1] - t_edges[0] > tol:
                el2 = _cond_tau_log_post(
                    d, t_edges[1], proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                if el2 - lp_mode > -30.0:
                    do_p0 = True

    do_p4 = False
    do_p5 = False
    if t_edges[5] - t_edges[4] > tol:
        er1 = _cond_tau_log_post(
            d, t_edges[4], proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
        )
        if er1 - lp_mode > -30.0:
            do_p4 = True
            if t_edges[6] - t_edges[5] > tol:
                er2 = _cond_tau_log_post(
                    d, t_edges[5], proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
                )
                if er2 - lp_mode > -30.0:
                    do_p5 = True

    center, width = _prior_scale(tfam, tp1, tp2, t_lo, t_hi)
    narrow = width < 1e-3 * span
    if narrow:
        t_edges = _add_prior_scale_edges(t_edges, t_lo, t_hi, center, width)
    n_panels = len(t_edges) - 1

    m_t = len(gl_t_x)
    max_nodes = n_panels * m_t
    tau_buf = np.empty(max_nodes, dtype=np.float64)
    w_buf = np.empty(max_nodes, dtype=np.float64)
    lp_buf = np.empty(max_nodes, dtype=np.float64)

    cnt = 0
    actual_max = -math.inf
    for p_idx in range(n_panels):
        if not narrow and (
            (p_idx == 0 and not do_p0)
            or (p_idx == 1 and not do_p1)
            or (p_idx == 4 and not do_p4)
            or (p_idx == 5 and not do_p5)
        ):
            continue
        pa = t_edges[p_idx]
        pb = t_edges[p_idx + 1]
        if pb - pa <= (0.0 if narrow else tol):
            continue
        mid = 0.5 * (pa + pb)
        half = 0.5 * (pb - pa)
        for j in range(m_t):
            tv = mid + half * gl_t_x[j]
            lv = _cond_tau_log_post(
                d, tv, proto2d, c0, c1, c2, c3, tfam, tp1, tp2, tp3, tp4
            )
            tau_buf[cnt] = tv
            w_buf[cnt] = half * gl_t_w[j]
            lp_buf[cnt] = lv
            if lv > actual_max:
                actual_max = lv
            cnt += 1

    if cnt == 0 or actual_max <= -1e299 or not math.isfinite(actual_max):
        return -math.inf, t_mode, t_mode * t_mode

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for i in range(cnt):
        diff_lp = lp_buf[i] - actual_max
        if diff_lp > -700.0:
            wt = w_buf[i] * math.exp(diff_lp)
            s0 += wt
            if compute_moments:
                tv = tau_buf[i]
                s1 += wt * tv
                s2 += wt * tv * tv

    if s0 <= 0.0 or not math.isfinite(s0):
        return -math.inf, t_mode, t_mode * t_mode
    log_int = actual_max + math.log(s0)
    if compute_moments:
        return log_int, s1 / s0, s2 / s0
    return log_int, t_mode, t_mode * t_mode


@njit(cache=True)
def _eval_log_marg_d_njit(
    d: float,
    proto2d: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    t_lo: float,
    t_hi: float,
    dfam: int,
    dp1: float,
    dp2: float,
    dp3: float,
    dp4: float,
    tfam: int,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
    z_hint1: float,
    z_hint2: float,
    gl_t_x: NDArray[np.float64],
    gl_t_w: NDArray[np.float64],
    compute_moments: bool,
) -> tuple[float, float, float]:
    lpd = _log_prior_scalar(d, dfam, dp1, dp2, dp3, dp4)
    if not math.isfinite(lpd):
        return -math.inf, 0.0, 0.0
    li, m1, m2 = _cond_tau_integrate_njit(
        d, proto2d, c0, c1, c2, c3, t_lo, t_hi,
        tfam, tp1, tp2, tp3, tp4, z_hint1, z_hint2,
        gl_t_x, gl_t_w, compute_moments,
    )
    if not math.isfinite(li):
        return -math.inf, 0.0, 0.0
    return lpd + li, m1, m2


@njit(cache=True)
def _solve_2d_njit(
    proto2d: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    d_lo: float,
    d_hi: float,
    tau_lo: float,
    tau_hi: float,
    dfam: int,
    dp1: float,
    dp2: float,
    dp3: float,
    dp4: float,
    tfam: int,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
    gl_d_x: NDArray[np.float64],
    gl_d_w: NDArray[np.float64],
    q_d: NDArray[np.float64],
    gl_t_fast_x: NDArray[np.float64],
    gl_t_fast_w: NDArray[np.float64],
    gl_t_x: NDArray[np.float64],
    gl_t_w: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    float,
    float,
    float,
    float,
    tuple[float, float],
]:
    """Per-d' conditional adaptive tau quadrature + adaptive marginal d' solver."""
    # Precompute analytic ridge hints for conditional tau mode finding.
    z_hint1 = 0.0
    z_hint2 = 0.0
    d_hint = 0.5 * (d_lo + d_hi)
    if proto2d == _PROTO2D_ANOTA:
        p1 = (c0 + 0.5) / (c0 + c1 + 1.0)
        p2 = (c2 + 0.5) / (c2 + c3 + 1.0)
        z_hint1 = _norm_ppf_approx(p1)
        z_hint2 = _norm_ppf_approx(p2)
        d_hint = z_hint1 - z_hint2
    elif proto2d == _PROTO2D_SAMEDIFF:
        p_ss = (c0 + 0.5) / (c0 + c1 + 1.0)
        z_hint1 = _SQRT2 * _norm_ppf_approx(0.5 + 0.5 * p_ss)
        p_sd = (c2 + 0.5) / (c2 + c3 + 1.0)
        z_hint2 = _SQRT2 * _norm_ppf_approx(min(max(p_sd, 1e-4), 1.0 - 1e-4))
        d_hint = max(0.0, z_hint1 - z_hint2)
    else:
        tot = c0 + c1 + c2 + 1.5
        p_a = (c0 + 0.5) / tot
        p_b = (c2 + 0.5) / tot
        za = _SQRT2 * _norm_ppf_approx(p_a)
        zb = _SQRT2 * _norm_ppf_approx(1.0 - p_b)
        z_hint1 = za
        z_hint2 = zb
        d_hint = -0.5 * (za + zb)

    d_span = d_hi - d_lo
    # Step 1: Uniform scan + boundary log-probes + analytic d_hint + prior center.
    raw_d = np.empty(20, dtype=np.float64)
    n_raw = 0
    for i in range(9):
        raw_d[n_raw] = d_lo + i * (0.125 * d_span)
        n_raw += 1
    for frac in (1e-4, 1e-3, 1e-2):
        raw_d[n_raw] = d_lo + frac * d_span
        n_raw += 1
        raw_d[n_raw] = d_hi - frac * d_span
        n_raw += 1
    if d_hint > d_lo and d_hint < d_hi:
        raw_d[n_raw] = d_hint
        n_raw += 1
    if dfam == PRIOR_NORMAL or dfam == PRIOR_TRUNCATED_NORMAL:
        if dp1 > d_lo and dp1 < d_hi:
            raw_d[n_raw] = dp1
            n_raw += 1

    cands_d, n_cd = _sort_dedup_cands(raw_d, n_raw, d_lo, d_hi)
    vals_d = np.empty(n_cd, dtype=np.float64)
    best_idx = 0
    best_lp = -math.inf
    for i in range(n_cd):
        val, _, _ = _eval_log_marg_d_njit(
            cands_d[i], proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
            dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
            z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
        )
        vals_d[i] = val
        if i == 0 or val > best_lp:
            best_lp = val
            best_idx = i
    if not math.isfinite(best_lp):
        raise ValueError("Posterior normalization failed (zero probability mass).")
    lp_lo = vals_d[0]
    lp_hi = vals_d[n_cd - 1]
    d_mode = cands_d[best_idx]
    lp_mode = best_lp

    # Step 2: Neighbor-bracketed Newton + golden-section for marginal d' mode.
    a_g = cands_d[best_idx - 1] if best_idx > 0 else d_lo
    b_g = cands_d[best_idx + 1] if best_idx < n_cd - 1 else d_hi
    d2_known = 0.0
    has_d2 = False
    for _ in range(22):
        w_br = b_g - a_g
        tol_br = max(1e-6 * d_span, 1e-6 * abs(d_mode), 1e-9)
        if w_br <= tol_br:
            break
        if d_mode - a_g > 1e-11 * d_span and b_g - d_mode > 1e-11 * d_span:
            hd = min(
                1e-4 * d_span,
                0.05 * (d_mode - a_g),
                0.05 * (b_g - d_mode),
                1e-4 * max(1.0, abs(d_mode)),
            )
            if hd > 1e-12 * max(1.0, abs(d_mode)):
                fm_d, _, _ = _eval_log_marg_d_njit(
                    d_mode - hd, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                fp_d, _, _ = _eval_log_marg_d_njit(
                    d_mode + hd, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                d1_d = (fp_d - fm_d) / (2.0 * hd)
                d2_d = (fp_d - 2.0 * lp_mode + fm_d) / (hd * hd)
                if d2_d < -1e-5 and math.isfinite(d2_d):
                    s_est = 1.0 / math.sqrt(-d2_d)
                    d2_known = d2_d
                    has_d2 = True
                    d_new = d_mode - d1_d / d2_d
                    converged = (
                        abs(d1_d) * s_est < 1e-3
                        and lp_mode >= fm_d
                        and lp_mode >= fp_d
                    )
                    step_min = 1e-13 * max(1.0, abs(d_mode))
                    if d_new > a_g and d_new < b_g and abs(d_new - d_mode) > step_min:
                        lp_new, _, _ = _eval_log_marg_d_njit(
                            d_new, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                            dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                            z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                        )
                        if lp_new > lp_mode:
                            if d_new > d_mode:
                                a_g = d_mode
                            else:
                                b_g = d_mode
                            d_mode = d_new
                            lp_mode = lp_new
                            if converged:
                                break
                            continue
                        if d_new > d_mode:
                            b_g = d_new
                        else:
                            a_g = d_new
                        if converged:
                            break
                        continue
                    if converged:
                        break
                if d1_d > 0.0 and b_g - d_mode > 1e-12 * d_span:
                    d_try = d_mode + (1.0 - _GOLDEN_RATIO) * (b_g - d_mode)
                elif d1_d < 0.0 and d_mode - a_g > 1e-12 * d_span:
                    d_try = d_mode - (1.0 - _GOLDEN_RATIO) * (d_mode - a_g)
                elif d_mode - a_g > b_g - d_mode:
                    d_try = d_mode - (1.0 - _GOLDEN_RATIO) * (d_mode - a_g)
                else:
                    d_try = d_mode + (1.0 - _GOLDEN_RATIO) * (b_g - d_mode)
                lp_try, _, _ = _eval_log_marg_d_njit(
                    d_try, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                if lp_try > lp_mode:
                    if d_try > d_mode:
                        a_g = d_mode
                    else:
                        b_g = d_mode
                    d_mode = d_try
                    lp_mode = lp_try
                    has_d2 = False
                else:
                    if d_try > d_mode:
                        b_g = d_try
                    else:
                        a_g = d_try
                continue

        if d_mode - a_g >= b_g - d_mode:
            d_try = d_mode - (1.0 - _GOLDEN_RATIO) * (d_mode - a_g)
        else:
            d_try = d_mode + (1.0 - _GOLDEN_RATIO) * (b_g - d_mode)
        lp_try, _, _ = _eval_log_marg_d_njit(
            d_try, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
            dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
            z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
        )
        if lp_try > lp_mode:
            if d_try > d_mode:
                a_g = d_mode
            else:
                b_g = d_mode
            d_mode = d_try
            lp_mode = lp_try
            has_d2 = False
        else:
            if d_try > d_mode:
                b_g = d_try
            else:
                a_g = d_try

    if lp_lo >= lp_mode:
        d_mode = d_lo
        lp_mode = lp_lo
        has_d2 = False
    if lp_hi > lp_mode:
        d_mode = d_hi
        lp_mode = lp_hi
        has_d2 = False

    # Step 3: Scale-aware curvature + 2-point drop verification with candidate-bracketed
    # 16-step bisection fallback.
    sd_l = -1.0
    sd_r = -1.0
    bl_l = d_lo
    bh_l = d_mode
    bl_r = d_mode
    bh_r = d_hi

    if d_mode > d_lo + 1e-12 * d_span and d_mode < d_hi - 1e-12 * d_span:
        if not has_d2:
            hd = min(
                1e-4 * d_span,
                0.05 * (d_mode - d_lo),
                0.05 * (d_hi - d_mode),
                1e-4 * max(1.0, abs(d_mode)),
            )
            if hd > 1e-12 * max(1.0, abs(d_mode)):
                fm_d, _, _ = _eval_log_marg_d_njit(
                    d_mode - hd, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                fp_d, _, _ = _eval_log_marg_d_njit(
                    d_mode + hd, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                d2_d = (fp_d - 2.0 * lp_mode + fm_d) / (hd * hd)
                if d2_d < -1e-5 and math.isfinite(d2_d):
                    d2_known = d2_d
                    has_d2 = True

        if has_d2 and d2_known < -1e-5:
            s_est = 1.0 / math.sqrt(-d2_known)
            dl = max(d_lo, d_mode - 2.0 * s_est)
            if dl <= d_lo + 1e-12 * d_span:
                if lp_mode - lp_lo <= 2.0:
                    sd_l = d_mode - d_lo
            else:
                v_dl, _, _ = _eval_log_marg_d_njit(
                    dl, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                drop_l = lp_mode - v_dl
                if drop_l > 0.35 and drop_l < 12.0:
                    sd_l = (d_mode - dl) / math.sqrt(2.0 * drop_l)
                elif drop_l >= 12.0:
                    bl_l = dl
                elif drop_l > 0.0:
                    bh_l = dl

            dr = min(d_hi, d_mode + 2.0 * s_est)
            if dr >= d_hi - 1e-12 * d_span:
                if lp_mode - lp_hi <= 2.0:
                    sd_r = d_hi - d_mode
            else:
                v_dr, _, _ = _eval_log_marg_d_njit(
                    dr, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                drop_r = lp_mode - v_dr
                if drop_r > 0.35 and drop_r < 12.0:
                    sd_r = (dr - d_mode) / math.sqrt(2.0 * drop_r)
                elif drop_r >= 12.0:
                    bh_r = dr
                elif drop_r > 0.0:
                    bl_r = dr

    target_lp = lp_mode - 2.0
    if sd_l <= 0.0:
        sd_l = d_span
        if d_mode > d_lo + 1e-12 * d_span:
            if lp_lo < target_lp:
                for i in range(n_cd):
                    ci = cands_d[i]
                    if ci < d_mode:
                        if vals_d[i] < target_lp and ci > bl_l:
                            bl_l = ci
                        elif vals_d[i] >= target_lp and ci < bh_l:
                            bh_l = ci
                for _ in range(16):
                    bm = 0.5 * (bl_l + bh_l)
                    val, _, _ = _eval_log_marg_d_njit(
                        bm, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                        dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                        z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                    )
                    if val < target_lp:
                        bl_l = bm
                    else:
                        bh_l = bm
                sd_l = 0.5 * (d_mode - 0.5 * (bl_l + bh_l))
            else:
                sd_l = d_mode - d_lo
    if sd_l < 1e-8 * d_span:
        sd_l = 1e-8 * d_span

    if sd_r <= 0.0:
        sd_r = d_span
        if d_mode < d_hi - 1e-12 * d_span:
            if lp_hi < target_lp:
                for i in range(n_cd):
                    ci = cands_d[i]
                    if ci > d_mode:
                        if vals_d[i] < target_lp and ci < bh_r:
                            bh_r = ci
                        elif vals_d[i] >= target_lp and ci > bl_r:
                            bl_r = ci
                for _ in range(16):
                    bm = 0.5 * (bl_r + bh_r)
                    val, _, _ = _eval_log_marg_d_njit(
                        bm, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                        dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                        z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                    )
                    if val < target_lp:
                        bh_r = bm
                    else:
                        bl_r = bm
                sd_r = 0.5 * (0.5 * (bl_r + bh_r) - d_mode)
            else:
                sd_r = d_hi - d_mode
    if sd_r < 1e-8 * d_span:
        sd_r = 1e-8 * d_span

    # Step 4: composite GL panels on marginal d' + active ridge-exit cliff breakpoints
    # (only when the ridge boundary hits tau_lo or tau_hi inside > exp(-25) mass).
    d_edges = _build_panels_asym(d_lo, d_hi, d_mode, sd_l, sd_r, 2.5, 9.0)
    extra_d = np.empty(10, dtype=np.float64)
    n_extra = 0
    if proto2d == _PROTO2D_ANOTA:
        ex1 = tau_lo + z_hint1
        ex2 = tau_hi + z_hint1
        if ex1 > d_lo + 1e-6 * d_span and ex1 < d_hi - 1e-6 * d_span:
            if d_mode - ex1 < 9.0 * sd_l and ex1 - d_mode < 9.0 * sd_r:
                lp_ex1, _, _ = _eval_log_marg_d_njit(
                    ex1, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                if lp_ex1 - lp_mode > -25.0:
                    extra_d[n_extra] = ex1
                    n_extra += 1
                    sh = max(ex1 - 0.15, d_lo)
                    if sh > d_lo + 1e-6 * d_span:
                        extra_d[n_extra] = sh
                        n_extra += 1
        if ex2 > d_lo + 1e-6 * d_span and ex2 < d_hi - 1e-6 * d_span:
            if d_mode - ex2 < 9.0 * sd_l and ex2 - d_mode < 9.0 * sd_r:
                lp_ex2, _, _ = _eval_log_marg_d_njit(
                    ex2, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                if lp_ex2 - lp_mode > -25.0:
                    extra_d[n_extra] = ex2
                    n_extra += 1
                    sh = min(ex2 + 0.15, d_hi)
                    if sh < d_hi - 1e-6 * d_span:
                        extra_d[n_extra] = sh
                        n_extra += 1
    elif proto2d == _PROTO2D_SAMEDIFF:
        ex2 = tau_hi - z_hint2
        if ex2 > d_lo + 1e-6 * d_span and ex2 < d_hi - 1e-6 * d_span:
            if d_mode - ex2 < 9.0 * sd_l and ex2 - d_mode < 9.0 * sd_r:
                lp_ex2, tau_ex2, _ = _eval_log_marg_d_njit(
                    ex2, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                    dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                    z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                )
                if (
                    lp_ex2 - lp_mode > -25.0
                    and tau_ex2 > tau_lo + 0.85 * (tau_hi - tau_lo)
                ):
                    extra_d[n_extra] = ex2
                    n_extra += 1
                    sh_l = ex2 - 0.18
                    if sh_l > d_lo + 1e-6 * d_span:
                        extra_d[n_extra] = sh_l
                        n_extra += 1
                    sh_r = ex2 + 0.18
                    if sh_r < d_hi - 1e-6 * d_span:
                        extra_d[n_extra] = sh_r
                        n_extra += 1
    else:
        # twoac: ridge tau = d + zb hits tau_hi at d = tau_hi - zb;
        # signed ridge tau = -d - za hits tau_hi at d = -tau_hi - za.
        for ex in (tau_hi - z_hint2, -tau_hi - z_hint1):
            if ex > d_lo + 1e-6 * d_span and ex < d_hi - 1e-6 * d_span:
                if d_mode - ex < 9.0 * sd_l and ex - d_mode < 9.0 * sd_r:
                    lp_ex, tau_ex, _ = _eval_log_marg_d_njit(
                        ex, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                        dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                        z_hint1, z_hint2, gl_t_fast_x, gl_t_fast_w, False,
                    )
                    if (
                        lp_ex - lp_mode > -25.0
                        and tau_ex > tau_lo + 0.85 * (tau_hi - tau_lo)
                    ):
                        extra_d[n_extra] = ex
                        n_extra += 1
                        sh_l = ex - 0.18
                        if sh_l > d_lo + 1e-6 * d_span:
                            extra_d[n_extra] = sh_l
                            n_extra += 1
                        sh_r = ex + 0.18
                        if sh_r < d_hi - 1e-6 * d_span:
                            extra_d[n_extra] = sh_r
                            n_extra += 1
    if n_extra > 0:
        d_edges = _insert_panel_edges(d_edges, extra_d, n_extra, d_lo, d_hi)
    center, width = _prior_scale(dfam, dp1, dp2, d_lo, d_hi)
    if width < 1e-3 * d_span:
        d_edges = _add_prior_scale_edges(d_edges, d_lo, d_hi, center, width)
    n_dp = len(d_edges) - 1
    m_d = len(gl_d_x)
    n_d_tot = n_dp * m_d + 2

    d_grid = np.empty(n_d_tot, dtype=np.float64)
    d_w = np.zeros(n_d_tot, dtype=np.float64)
    log_marg_d = np.empty(n_d_tot, dtype=np.float64)
    tau_m1 = np.zeros(n_d_tot, dtype=np.float64)
    tau_m2 = np.zeros(n_d_tot, dtype=np.float64)

    d_grid[0] = d_lo
    log_marg_d[0], tau_m1[0], tau_m2[0] = _eval_log_marg_d_njit(
        d_lo, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
        dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
        z_hint1, z_hint2, gl_t_x, gl_t_w, False,
    )
    d_grid[n_d_tot - 1] = d_hi
    log_marg_d[n_d_tot - 1], tau_m1[n_d_tot - 1], tau_m2[n_d_tot - 1] = (
        _eval_log_marg_d_njit(
            d_hi, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
            dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
            z_hint1, z_hint2, gl_t_x, gl_t_w, False,
        )
    )

    max_ld = max(log_marg_d[0], log_marg_d[n_d_tot - 1])
    pos = 1
    for p_idx in range(n_dp):
        pa = d_edges[p_idx]
        pb = d_edges[p_idx + 1]
        mid = 0.5 * (pa + pb)
        half = 0.5 * (pb - pa)
        for k in range(m_d):
            dv = mid + half * gl_d_x[k]
            d_grid[pos] = dv
            d_w[pos] = half * gl_d_w[k]
            lm, tm1, tm2 = _eval_log_marg_d_njit(
                dv, proto2d, c0, c1, c2, c3, tau_lo, tau_hi,
                dfam, dp1, dp2, dp3, dp4, tfam, tp1, tp2, tp3, tp4,
                z_hint1, z_hint2, gl_t_x, gl_t_w, True,
            )
            log_marg_d[pos] = lm
            tau_m1[pos] = tm1
            tau_m2[pos] = tm2
            if lm > max_ld:
                max_ld = lm
            pos += 1

    if not math.isfinite(max_ld) or max_ld <= -1e299:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    unnorm = np.exp(log_marg_d - max_ld)
    z_norm = 0.0
    for i in range(1, n_d_tot - 1):
        z_norm += d_w[i] * unnorm[i]
    if not math.isfinite(z_norm) or z_norm <= 0:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    pdf = unnorm / z_norm

    d_mean = 0.0
    t_mean = 0.0
    t_ex2 = 0.0
    for i in range(1, n_d_tot - 1):
        wi = d_w[i] * pdf[i]
        d_mean += wi * d_grid[i]
        t_mean += wi * tau_m1[i]
        t_ex2 += wi * tau_m2[i]
    d_var = 0.0
    for i in range(1, n_d_tot - 1):
        diff = d_grid[i] - d_mean
        d_var += d_w[i] * diff * diff * pdf[i]
    d_sd = math.sqrt(d_var) if d_var > 0.0 else 0.0
    t_var = t_ex2 - t_mean * t_mean
    t_sd = math.sqrt(t_var) if t_var > 0.0 else 0.0

    cdf = np.empty(n_d_tot, dtype=np.float64)
    cdf[0] = 0.0
    cum_base = 0.0
    pos = 1
    for p_idx in range(n_dp):
        pa = d_edges[p_idx]
        pb = d_edges[p_idx + 1]
        half = 0.5 * (pb - pa)
        panel_mass = 0.0
        for i in range(m_d):
            acc = 0.0
            for j in range(m_d):
                acc += q_d[i, j] * pdf[pos + j]
            cval = cum_base + half * acc
            if cval < 0.0:
                cval = 0.0
            if cval > 1.0:
                cval = 1.0
            cdf[pos + i] = cval
            panel_mass += half * gl_d_w[i] * pdf[pos + i]
        cum_base += panel_mass
        pos += m_d
    cdf[n_d_tot - 1] = 1.0
    for i in range(1, n_d_tot):
        if cdf[i] < cdf[i - 1]:
            cdf[i] = cdf[i - 1]

    median = _invert_cdf_hermite(0.5, d_grid, pdf, cdf)
    hdi = _hdi_from_grid_njit(d_grid, pdf, cdf, 0.95)
    return (
        d_grid, d_w, pdf, cdf, d_mean, d_sd, t_mean, t_sd,
        max_ld + math.log(z_norm), median, hdi,
    )


def _validate_nonneg_int(name: str, val: int | None) -> int:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    ival = int(val)
    if ival < 0:
        raise ValueError(f"{name} must be non-negative, got {ival}")
    return ival


def _intersect_bounds(
    bounds: tuple[float, float],
    prior: Prior,
    name: str,
    *,
    min_lower: float | None = None,
) -> tuple[float, float]:
    """Validate user bounds and intersect with prior support."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must have two endpoints")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ValueError(f"{name} must be finite with lo < hi, got ({lo}, {hi})")
    if min_lower is not None and lo < min_lower:
        raise ValueError(f"{name} lower bound must be >= {min_lower}, got {lo}")
    sup_lo, sup_hi = prior.support
    eff_lo = max(lo, sup_lo) if math.isfinite(sup_lo) else lo
    eff_hi = min(hi, sup_hi) if math.isfinite(sup_hi) else hi
    if min_lower is not None:
        eff_lo = max(eff_lo, min_lower)
    if not (math.isfinite(eff_lo) and math.isfinite(eff_hi)) or eff_lo >= eff_hi:
        raise ValueError(
            f"Prior support {prior.support} has empty intersection with "
            f"{name}=({lo}, {hi})"
        )
    width = eff_hi - eff_lo
    minimum = _minimum_width(eff_lo, eff_hi)
    if not math.isfinite(width) or width <= minimum:
        raise ValueError(f"{name} integration width must be greater than {minimum:g}")
    return eff_lo, eff_hi


def _minimum_width(lo: float, hi: float) -> float:
    return max(1e-12, 16 * _FLOAT_EPS * max(1.0, abs(lo), abs(hi)))


def _resolved_support(lo: float, hi: float) -> bool:
    if hi <= lo:
        return False
    if hi - lo <= _minimum_width(lo, hi):
        raise ValueError("unresolved positive-width component on integration bounds.")
    return True


@lru_cache(maxsize=128)
def _quadrature_prior_spec(
    prior: Prior, lo: float, hi: float
) -> tuple[int, float, float, float, float]:
    fam, p1, p2, p3, p4 = prior.numba_spec()
    if fam == PRIOR_HALF_NORMAL and lo > 0:
        fam, p1, p2 = PRIOR_TRUNCATED_NORMAL, 0.0, p1
    if fam in (PRIOR_NORMAL, PRIOR_TRUNCATED_NORMAL):
        if (p1 < lo or p1 > hi) and not (p1 < lo and lo > 1e4 * max(1, hi - lo)):
            endpoint, interior = (lo, hi) if p1 < lo else (hi, lo)
            step = abs(math.nextafter(endpoint, interior) - endpoint) / p2
            distance = abs(p1 - endpoint) / p2
            # Reject a boundary peak whose weight underflows at every interior float.
            log_loss = step * (distance + 0.5 * step)
            if not math.isfinite(distance) or log_loss > -math.log(math.ulp(0.0)):
                raise ValueError(
                    "Posterior normalization failed (zero probability mass)."
                )
        return PRIOR_TRUNCATED_NORMAL, p1, p2, lo, hi
    return fam, p1, p2, p3, p4


def _positive_tau_bounds(
    bounds: tuple[float, float], prior: Prior
) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError("tau_bounds must have two endpoints")
    lo, hi = map(float, bounds)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"tau_bounds must be finite with lo < hi, got {bounds}")
    return _intersect_bounds((max(lo, 1e-6), hi), prior, "tau_bounds", min_lower=1e-6)


def _warn_truncation(
    prior: Prior, bounds: tuple[float, float], name: str, *, stacklevel: int = 3
) -> None:
    outside = prior._mass_outside(*bounds)
    if outside > 1e-3:
        warnings.warn(
            f"{name} prior has {outside:.2%} mass outside integration bounds {bounds}",
            UserWarning,
            stacklevel=stacklevel,
        )


Bounds = tuple[float, float]


@lru_cache(maxsize=2048)
def _log_choose(n: int, k: int) -> float:
    if k == 0 or k == n:
        return 0.0
    return -math.log(n + 1) - float(special.betaln(k + 1, n - k + 1))


@njit(cache=True)
def _project_marginal(
    x: NDArray[np.float64],
    right: NDArray[np.bool_],
    grid: NDArray[np.float64],
    pdf: NDArray[np.float64],
    cdf: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    mass = np.empty_like(x)
    density = np.zeros_like(x)
    for i, point in enumerate(x):
        if point <= grid[0]:
            mass[i] = 0.0
            if point == grid[0] and right[i]:
                density[i] = pdf[0]
        elif point >= grid[-1]:
            mass[i] = 1.0
            if point == grid[-1] and not right[i]:
                density[i] = pdf[-1]
        else:
            j = np.searchsorted(grid, point, side="right") - 1
            width = grid[j + 1] - grid[j]
            t = (point - grid[j]) / width
            t2 = t * t
            change = cdf[j + 1] - cdf[j]
            base = cdf[j]
            projected = (
                base
                + (3.0 * t2 - 2.0 * t2 * t) * change
                + (t2 * t - 2.0 * t2 + t) * width * pdf[j]
                + (t2 * t - t2) * width * pdf[j + 1]
            )
            mass[i] = min(cdf[j + 1], max(base, projected))
            if change == 0.0:
                density[i] = (1.0 - t) * pdf[j] + t * pdf[j + 1]
            else:
                # Use the same cubic derivative as the inverse CDF.
                density[i] = max(
                    0.0,
                    6.0 * t * (1.0 - t) * change / width
                    + (3.0 * t2 - 4.0 * t + 1.0) * pdf[j]
                    + (3.0 * t2 - 2.0 * t) * pdf[j + 1],
                )
    return mass, density


def _mixture_marginal(
    components: tuple[tuple[float, BayesDiscrimResult], ...],
    bounds: Bounds,
    panel_order: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    edges = list(bounds)
    component_grids = []
    boundaries: set[float] = set()
    for _, fit in components:
        assert fit.d_grid is not None and fit.d_weights is not None
        if np.any(np.diff(fit.d_grid) <= 0):
            raise ValueError(
                "Mixture quadrature panel is unresolved at float64 resolution"
            )
        component_grids.append(fit.d_grid)
        ends = (float(fit.d_grid[0]), float(fit.d_grid[-1]))
        edges.extend(ends)
        boundaries.update(x for x in ends if bounds[0] < x < bounds[1])
        if len(fit.d_grid) > 3:
            px = fit.d_grid[1:-1].reshape(-1, panel_order)
            pw = fit.d_weights[1:-1].reshape(-1, panel_order)
            edges.extend((0.5 * (px[:, 0] + px[:, -1]) + 0.5 * pw.sum(axis=1))[:-1])
    panel_edges = _merge_edges(edges)
    nodes, node_weights = _composite_nodes(panel_edges, _GL32_X, _GL32_W)
    panel_nodes = nodes.reshape(-1, len(_GL32_X))
    if (
        np.any(np.diff(nodes) <= 0)
        or np.any(panel_nodes[:, 0] <= panel_edges[:-1])
        or np.any(panel_nodes[:, -1] >= panel_edges[1:])
    ):
        raise ValueError("Mixture quadrature panel is unresolved at float64 resolution")
    # Preserve each component's CDF knots. Two copies of internal support
    # boundaries carry the same CDF and the two one-sided density limits.
    grid = np.sort(
        np.concatenate(
            (
                np.unique(np.concatenate((panel_edges, nodes, *component_grids))),
                np.asarray(sorted(boundaries)),
            )
        )
    )
    right = np.zeros(len(grid), dtype=np.bool_)
    right[:-1] = grid[:-1] < grid[1:]
    weights = np.zeros_like(grid)
    weights[np.searchsorted(grid, nodes)] = node_weights
    pdf = np.zeros_like(grid)
    cdf = np.zeros_like(grid)
    for weight, fit in components:
        assert (
            fit.d_grid is not None and fit.d_pdf is not None and fit.d_cdf is not None
        )
        mass, density = _project_marginal(grid, right, fit.d_grid, fit.d_pdf, fit.d_cdf)
        pdf += weight * density
        cdf += weight * mass
    pdf /= weights @ pdf
    cdf[grid >= max(g[-1] for g in component_grids)] = 1.0
    return grid, weights, pdf, np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))


def _mixture_fit(
    dp: Prior,
    tp: Prior | None,
    db: Bounds,
    tb: Bounds | None,
    hdi_prob: float,
    solve: Callable[[Prior, Prior | None, Bounds, Bounds | None], BayesDiscrimResult],
    *,
    warn_d: bool = True,
    warn_tau: bool = False,
    warn_stacklevel: int = 3,
) -> BayesDiscrimResult:
    d_atoms = dp._atoms()
    t_atoms: tuple[tuple[Prior | None, float], ...] = (
        tp._atoms() if tp else ((None, 0.0),)
    )
    records = []
    for i, (d, wd) in enumerate(d_atoms):
        d_support = d._clip(*db)
        if not _resolved_support(*d_support):
            continue
        for j, (t, wt) in enumerate(t_atoms):
            t_support = t._clip(*tb) if t is not None and tb is not None else None
            if t_support is not None and not _resolved_support(*t_support):
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*prior has .* mass outside integration bounds"
                )
                fit = solve(d, t, d_support, t_support)
            assert fit._evidence_parts is not None
            zd, zt, remainder = fit._evidence_parts
            records.append((i, j, zd, zt, remainder, wd + wt, fit))
    if not records:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    if warn_d:
        _warn_truncation(dp, db, "d-prime", stacklevel=warn_stacklevel)
    if warn_tau and tp is not None and tb is not None:
        _warn_truncation(tp, tb, "tau", stacklevel=warn_stacklevel)

    d_ref = min(record[2] for record in records)
    t_ref = min(record[3] for record in records)
    # Center unweighted evidence before adding log weights. A large common
    # binomial likelihood can otherwise round every component weight to zero.
    likelihood = max(record[-1]._likelihood_anchor for record in records)
    unweighted = np.array([
        (fit._likelihood_anchor - likelihood) + rem
        + _quadratic_difference(zd, d_ref) + _quadratic_difference(zt, t_ref)
        for _, _, zd, zt, rem, _, fit in records
    ])
    anchor = float(np.max(unweighted))
    relative = unweighted - anchor + np.asarray([r[5] for r in records])
    normalizer = float(special.logsumexp(relative))
    combined = anchor + normalizer
    posterior = np.exp(relative - normalizer)
    weights = np.zeros((len(d_atoms), len(t_atoms)))
    for record, weight in zip(records, posterior, strict=True):
        weights[record[0], record[1]] = weight

    parts = tuple(
        (float(w), r[-1]) for r, w in zip(records, posterior, strict=True) if w > 0
    )
    base = parts[0][1]
    origin = base.mean
    mean = origin + math.fsum(weight * (fit.mean - origin) for weight, fit in parts)
    sd = math.sqrt(
        math.fsum(
            weight * (fit.sd**2 + (fit.mean - mean) ** 2) for weight, fit in parts
        )
    )
    tau = base.tau_summary
    if tau is not None:
        t_parts = [(weight, fit.tau_summary or {}) for weight, fit in parts]
        tm = math.fsum(weight * entry["mean"] for weight, entry in t_parts)
        ts = math.sqrt(
            math.fsum(
                weight * (entry["sd"] ** 2 + (entry["mean"] - tm) ** 2)
                for weight, entry in t_parts
            )
        )
        tau = {"mean": tm, "sd": ts}

    dm, tmix = dp.family == "mixture", tp is not None and tp.family == "mixture"
    collapsed = all(
        fit.d_weights is not None and fit.d_weights[0] > 0
        and fit.d_grid is not None
        and base.d_grid is not None
        and np.array_equal(fit.d_grid, base.d_grid)
        for _, fit in parts
    )
    if (
        (collapsed or len(parts) == 1)
        and base.integration_bounds is not None
        and base.integration_bounds["d_prime"] == db
    ):
        grid, quad, pdf, cdf = base.d_grid, base.d_weights, base.d_pdf, base.d_cdf
        median, hdi = base.median, base.hdi_95
    else:
        grid, quad, pdf, cdf = _mixture_marginal(
            parts, db, 32 if tp is None or base.dim > 1 else 16
        )
        median = float(_invert_cdf_hermite(0.5, grid, pdf, cdf))
        hdi = _hdi_from_grid(grid, pdf, cdf)
    saved_priors = {"d_prime": dp.to_dict()}
    saved_bounds = {"d_prime": db}
    if tp is not None and tb is not None:
        saved_priors["tau"] = tp.to_dict()
        saved_bounds["tau"] = tb
    return replace(
        base,
        mean=mean,
        sd=sd,
        median=median,
        hdi_95=hdi,
        tau_summary=tau,
        d_grid=grid,
        d_weights=quad,
        d_pdf=pdf,
        d_cdf=cdf,
        default_hdi_prob=hdi_prob,
        priors=saved_priors,
        integration_bounds=saved_bounds,
        log_marginal_likelihood=likelihood + combined
        + _quadratic_difference(d_ref, 0.0)
        + _quadratic_difference(t_ref, 0.0),
        _evidence_parts=(d_ref, t_ref, combined),
        _likelihood_anchor=likelihood,
        _marginal_components=parts,
        prior_component_weights=dp.weights if dm else None,
        posterior_component_weights=tuple(float(w) for w in weights.sum(axis=1))
        if dm
        else None,
        tau_prior_component_weights=tp.weights if tp is not None and tmix else None,
        tau_posterior_component_weights=tuple(float(w) for w in weights.sum(axis=0))
        if tmix
        else None,
        joint_prior_component_weights=np.outer(dp.weights, tp.weights)
        if tp is not None and dm and tmix
        else None,
        joint_posterior_component_weights=weights if dm and tmix else None,
    )


def discrim_bayes(
    correct: int | None = None,
    total: int | None = None,
    *,
    method: str = "triangle",
    hits: int | None = None,
    n_a: int | None = None,
    false_alarms: int | None = None,
    n_not_a: int | None = None,
    nsamesame: int | None = None,
    ndiffsame: int | None = None,
    nsamediff: int | None = None,
    ndiffdiff: int | None = None,
    data: Sequence[int] | None = None,
    dprime_prior: Prior | None = None,
    tau_prior: Prior | None = None,
    dprime_bounds: tuple[float, float] | None = None,
    tau_bounds: tuple[float, float] | None = None,
    hdi_prob: float = 0.95,
    dim: int = 1,
) -> BayesDiscrimResult:
    """Exact deterministic Bayesian inference (Tier 1) for unreplicated tests.

    Uses Numba-accelerated mode-centered adaptive composite Gauss-Legendre
    quadrature (zero MCMC dependencies) for all six 1D protocols
    (``2-AFC``, ``3-AFC``, ``duotrio``, ``triangle``, ``tetrad``, ``hexad``)
    and all three 2D protocols (``A-not-A``, ``same-different``, ``2-AC``).

    For ``method="anota"`` (``A-not-A``), counts MUST be supplied via the
    keyword-only arguments ``hits``, ``n_a``, ``false_alarms``, and ``n_not_a``
    following ``sensR::AnotA``. A false alarm is an "A" response to a Not-A sample.
    For A-not-A and 2-AC, a signed d-prime prior widens the default domain to
    (-8, 8). The result records the integration bounds after intersecting
    with prior support. Custom priors or bounds warn above 0.1% excluded mass.

    Set ``dim=2`` or ``dim=3`` for equal-covariance Tetrad, Triangle, Duo-Trio,
    or Same-Different. ``dim`` counts sensory dimensions, separately from the
    number of parameters being estimated.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    if dprime_prior is not None and (
        dprime_prior.history_protocols or dprime_prior.history_target_method is not None
    ):
        _check_history_protocol(normalize_protocol(method), dprime_prior)
    return _discrim_bayes(
        correct,
        total,
        method=method,
        hits=hits,
        n_a=n_a,
        false_alarms=false_alarms,
        n_not_a=n_not_a,
        nsamesame=nsamesame,
        ndiffsame=ndiffsame,
        nsamediff=nsamediff,
        ndiffdiff=ndiffdiff,
        data=data,
        dprime_prior=dprime_prior,
        tau_prior=tau_prior,
        dprime_bounds=dprime_bounds,
        tau_bounds=tau_bounds,
        hdi_prob=hdi_prob,
        dim=dim,
    )


def _discrim_bayes(
    correct: int | None = None,
    total: int | None = None,
    *,
    method: str = "triangle",
    hits: int | None = None,
    n_a: int | None = None,
    false_alarms: int | None = None,
    n_not_a: int | None = None,
    nsamesame: int | None = None,
    ndiffsame: int | None = None,
    nsamediff: int | None = None,
    ndiffdiff: int | None = None,
    data: Sequence[int] | None = None,
    dprime_prior: Prior | None = None,
    tau_prior: Prior | None = None,
    dprime_bounds: tuple[float, float] | None = None,
    tau_bounds: tuple[float, float] | None = None,
    hdi_prob: float = 0.95,
    dim: int = 1,
) -> BayesDiscrimResult:
    if not (0.0 < float(hdi_prob) < 1.0):
        raise ValueError(f"hdi_prob must be strictly in (0, 1), got {hdi_prob!r}")
    canon = normalize_protocol(method)
    dim = validate_dim(dim, canon)
    dp_prior = default_dprime_prior() if dprime_prior is None else dprime_prior
    dp_prior._check_history_dim(dim)
    if canon in PROTOCOLS_1D:
        k = _validate_nonneg_int("correct", correct)
        n = _validate_nonneg_int("total", total)
        if n <= 0:
            raise ValueError("total must be a positive integer")
        if k > n:
            raise ValueError(f"correct ({k}) cannot exceed total ({n})")
        raw_bounds = (0.0, 8.0) if dprime_bounds is None else dprime_bounds
        lo, hi = _intersect_bounds(raw_bounds, dp_prior, "dprime_bounds", min_lower=0.0)
        if dp_prior.family == "mixture":
            return _mixture_fit(
                dp_prior,
                None,
                (lo, hi),
                None,
                hdi_prob,
                lambda d, t, db, tb: _discrim_bayes(
                    k,
                    n,
                    method=canon,
                    dprime_prior=d,
                    dprime_bounds=db,
                    dim=dim,
                ),
            )
        pfam, pp1, pp2, pp3, pp4 = _quadrature_prior_spec(dp_prior, lo, hi)

        proto_code = PROTOCOL_1D_CODES[canon]
        if canon in CHEBYSHEV_PROTOCOLS or dim > 1:
            spec = get_surrogate_spec(canon, dim)
            coeffs = spec.coeffs
            dom_lo, dom_hi = spec.domain_low, spec.domain_high
            pg, p_max, tail_rate = spec.p_guess, spec.p_max, spec.tail_rate
            if spec.log_q_max is not None:
                proto_code, p_max = PROTO_LOG_SURVIVAL, spec.log_q_max
        else:
            coeffs = _DUMMY_COEFFS
            dom_lo, dom_hi, pg, p_max, tail_rate = 0.0, 8.0, 0.5, 1.0, 1.0

        grid, weights, pdf, cdf, mean, sd, log_kernel, likelihood = _solve_1d_njit(
            k,
            n,
            proto_code,
            coeffs,
            dom_lo,
            dom_hi,
            pg,
            p_max,
            tail_rate,
            lo,
            hi,
            pfam,
            pp1,
            pp2,
            pp3,
            pp4,
            _GL32_X,
            _GL32_W,
            _Q32,
        )
        if not (math.isfinite(mean) and math.isfinite(sd)):
            raise ValueError("Posterior normalization failed (zero probability mass).")
        if dprime_prior is not None or dprime_bounds is not None:
            _warn_truncation(dp_prior, (lo, hi), "d-prime")
        median = float(_invert_cdf_hermite(0.5, grid, pdf, cdf))
        hdi_95 = _hdi_from_grid(grid, pdf, cdf, prob=0.95)
        z_d, log_d = dp_prior._density_anchor(lo, hi)
        remainder = log_d + log_kernel + _log_choose(n, k)
        return BayesDiscrimResult(
            protocol=canon,
            dim=dim,
            engine="grid",
            mean=float(mean),
            median=median,
            sd=float(sd),
            hdi_95=hdi_95,
            default_hdi_prob=float(hdi_prob),
            data={"correct": k, "total": n},
            priors={"d_prime": dp_prior.to_dict()},
            integration_bounds={"d_prime": (lo, hi)},
            d_grid=grid,
            d_weights=weights,
            d_pdf=pdf,
            d_cdf=cdf,
            log_marginal_likelihood=(
                likelihood + remainder + _quadratic_difference(z_d, 0.0)
            ),
            _evidence_parts=(z_d, 0.0, remainder),
            _likelihood_anchor=likelihood,
        )

    return _discrim_bayes_2d(
        canon, dp_prior, correct=correct, total=total, data=data,
        hits=hits, n_a=n_a, false_alarms=false_alarms, n_not_a=n_not_a,
        nsamesame=nsamesame, ndiffsame=ndiffsame, nsamediff=nsamediff,
        ndiffdiff=ndiffdiff, dprime_prior=dprime_prior, tau_prior=tau_prior,
        dprime_bounds=dprime_bounds, tau_bounds=tau_bounds, hdi_prob=hdi_prob, dim=dim,
    )


# A short function keeps the 2D path at shallow bytecode offsets, where the
# Python 3.12 coverage tracer has less line-table data to scan.
def _discrim_bayes_2d(
    canon: str,
    dp_prior: Prior,
    *,
    correct: int | None,
    total: int | None,
    hits: int | None,
    n_a: int | None,
    false_alarms: int | None,
    n_not_a: int | None,
    nsamesame: int | None,
    ndiffsame: int | None,
    nsamediff: int | None,
    ndiffdiff: int | None,
    data: Sequence[int] | None,
    dprime_prior: Prior | None,
    tau_prior: Prior | None,
    dprime_bounds: Bounds | None,
    tau_bounds: Bounds | None,
    hdi_prob: float,
    dim: int,
) -> BayesDiscrimResult:
    assert canon in PROTOCOLS_2D
    t_prior = default_tau_prior(canon) if tau_prior is None else tau_prior
    t_prior._check_prior_role("tau_prior")
    if canon == "anota":
        if data is not None or correct is not None or total is not None:
            raise ValueError(
                "For method='anota', pass keyword-only counts "
                "(hits=, n_a=, false_alarms=, n_not_a=) following sensR::AnotA "
                "semantics (false_alarms counts Not-A samples called A)."
            )
        h_val = _validate_nonneg_int("hits", hits)
        na_val = _validate_nonneg_int("n_a", n_a)
        fa_val = _validate_nonneg_int("false_alarms", false_alarms)
        nna_val = _validate_nonneg_int("n_not_a", n_not_a)
        if na_val <= 0 or nna_val <= 0:
            raise ValueError("n_a and n_not_a must be positive integers")
        if h_val > na_val or fa_val > nna_val:
            raise ValueError(
                "hits cannot exceed n_a and false_alarms cannot exceed n_not_a"
            )
        proto2d = _PROTO2D_ANOTA
        c0, c1, c2, c3 = h_val, na_val - h_val, fa_val, nna_val - fa_val
        raw_d = (
            dprime_bounds
            if dprime_bounds is not None
            else ((0.0, 8.0) if dp_prior.is_nonnegative else (-8.0, 8.0))
        )
        raw_t = (-5.0, 5.0) if tau_bounds is None else tau_bounds
        data_dict: dict[str, int] = {
            "hits": h_val,
            "n_a": na_val,
            "false_alarms": fa_val,
            "n_not_a": nna_val,
        }
    elif canon == "samediff":
        if correct is not None or total is not None:
            raise ValueError("samediff does not accept correct or total")
        if data is not None:
            if any(x is not None for x in (nsamesame, ndiffsame, nsamediff, ndiffdiff)):
                raise ValueError("Pass samediff data or named counts, not both")
            if len(data) != 4:
                raise ValueError("samediff data must have length 4: (ss, ds, sd, dd)")
            ss_v, ds_v, sd_v, dd_v = (
                _validate_nonneg_int(f"data[{i}]", data[i]) for i in range(4)
            )
        else:
            ss_v = _validate_nonneg_int("nsamesame", nsamesame)
            ds_v = _validate_nonneg_int("ndiffsame", ndiffsame)
            sd_v = _validate_nonneg_int("nsamediff", nsamediff)
            dd_v = _validate_nonneg_int("ndiffdiff", ndiffdiff)
        if ss_v + ds_v + sd_v + dd_v <= 0:
            raise ValueError("samediff counts must sum to a positive integer")
        proto2d = _PROTO2D_SAMEDIFF
        c0, c1, c2, c3 = ss_v, ds_v, sd_v, dd_v
        raw_d = (0.0, 8.0) if dprime_bounds is None else dprime_bounds
        raw_t = (1e-6, 5.0) if tau_bounds is None else tau_bounds
        data_dict = {"ss": ss_v, "ds": ds_v, "sd": sd_v, "dd": dd_v}
    else:  # twoac
        if correct is not None or total is not None:
            raise ValueError("twoac does not accept correct or total")
        if data is None or len(data) != 3:
            raise ValueError("twoac requires data=(n_a, n_no_pref, n_b) of length 3")
        na_v, nnp_v, nb_v = (
            _validate_nonneg_int(f"data[{i}]", data[i]) for i in range(3)
        )
        if na_v + nnp_v + nb_v <= 0:
            raise ValueError("twoac counts must sum to a positive integer")
        proto2d = _PROTO2D_TWOAC
        c0, c1, c2, c3 = na_v, nnp_v, nb_v, 0
        raw_d = (
            dprime_bounds
            if dprime_bounds is not None
            else ((0.0, 8.0) if dp_prior.is_nonnegative else (-8.0, 8.0))
        )
        raw_t = (1e-6, 5.0) if tau_bounds is None else tau_bounds
        data_dict = {"n_a": na_v, "n_no_pref": nnp_v, "n_b": nb_v}

    if dprime_prior is None and dprime_bounds is None:
        d_lo, d_hi = 0.0, 8.0
    else:
        d_lo, d_hi = _intersect_bounds(
            raw_d, dp_prior, "dprime_bounds",
            min_lower=0.0 if canon == "samediff" else None,
        )
    if tau_prior is None and tau_bounds is None:
        tau_lo, tau_hi = raw_t
    elif canon == "anota":
        tau_lo, tau_hi = _intersect_bounds(raw_t, t_prior, "tau_bounds")
    else:
        tau_lo, tau_hi = _positive_tau_bounds(raw_t, t_prior)

    if dp_prior.family == "mixture" or t_prior.family == "mixture":

        def solve(
            d: Prior, t: Prior | None, db: Bounds, tb: Bounds | None
        ) -> BayesDiscrimResult:
            if canon == "anota":
                return _discrim_bayes(
                    method=canon,
                    hits=c0,
                    n_a=c0 + c1,
                    false_alarms=c2,
                    n_not_a=c2 + c3,
                    dprime_prior=d,
                    tau_prior=t,
                    dprime_bounds=db,
                    tau_bounds=tb,
                )
            counts = (c0, c1, c2, c3) if canon == "samediff" else (c0, c1, c2)
            return _discrim_bayes(
                method=canon,
                data=counts,
                dim=dim,
                dprime_prior=d,
                tau_prior=t,
                dprime_bounds=db,
                tau_bounds=tb,
            )

        return _mixture_fit(
            dp_prior,
            t_prior,
            (d_lo, d_hi),
            (tau_lo, tau_hi),
            hdi_prob,
            solve,
            warn_d=dprime_prior is not None or dprime_bounds is not None,
            warn_tau=tau_prior is not None or tau_bounds is not None,
            warn_stacklevel=4,
        )

    if dim > 1:
        from sensbayes._samediff import solve as solve_samediff

        (
            grid,
            weights,
            pdf,
            cdf,
            d_mean,
            d_sd,
            t_mean,
            t_sd,
            log_kernel,
        ) = solve_samediff(
            (c0, c1, c2, c3),
            dim,
            dp_prior,
            t_prior,
            (d_lo, d_hi),
            (tau_lo, tau_hi),
            _GL32_X,
            _GL32_W,
            _Q32,
        )
        median = float(_invert_cdf_hermite(0.5, grid, pdf, cdf))
        hdi_95 = _hdi_from_grid(grid, pdf, cdf, prob=0.95)
    else:
        pfam, pp1, pp2, pp3, pp4 = _quadrature_prior_spec(dp_prior, d_lo, d_hi)
        tfam, tp1, tp2, tp3, tp4 = _quadrature_prior_spec(t_prior, tau_lo, tau_hi)
        (
            grid,
            weights,
            pdf,
            cdf,
            d_mean,
            d_sd,
            t_mean,
            t_sd,
            log_kernel,
            median,
            hdi_95,
        ) = _solve_2d_njit(
            proto2d,
            c0,
            c1,
            c2,
            c3,
            float(d_lo),
            float(d_hi),
            float(tau_lo),
            float(tau_hi),
            pfam,
            pp1,
            pp2,
            pp3,
            pp4,
            tfam,
            tp1,
            tp2,
            tp3,
            tp4,
            _GL16_X,
            _GL16_W,
            _Q16,
            _GL8_X,
            _GL8_W,
            _GL12_X,
            _GL12_W,
        )
    if not (math.isfinite(d_mean) and math.isfinite(d_sd)):
        raise ValueError("Posterior normalization failed (zero probability mass).")
    if dprime_prior is not None or dprime_bounds is not None:
        _warn_truncation(dp_prior, (d_lo, d_hi), "d-prime", stacklevel=4)
    if tau_prior is not None or tau_bounds is not None:
        _warn_truncation(t_prior, (tau_lo, tau_hi), "tau", stacklevel=4)
    z_d, log_d = dp_prior._density_anchor(d_lo, d_hi)
    z_t, log_t = t_prior._density_anchor(tau_lo, tau_hi)
    if canon == "twoac":
        combinatorial = _log_choose(c0 + c1 + c2, c0) + _log_choose(c1 + c2, c1)
    else:
        combinatorial = _log_choose(c0 + c1, c0) + _log_choose(c2 + c3, c2)
    remainder = log_d + log_t + log_kernel + combinatorial
    return BayesDiscrimResult(
        protocol=canon,
        dim=dim,
        engine="grid",
        mean=float(d_mean),
        median=median,
        sd=float(d_sd),
        hdi_95=hdi_95,
        default_hdi_prob=float(hdi_prob),
        data=data_dict,
        priors={"d_prime": dp_prior.to_dict(), "tau": t_prior.to_dict()},
        integration_bounds={"d_prime": (d_lo, d_hi), "tau": (tau_lo, tau_hi)},
        d_grid=grid,
        d_weights=weights,
        d_pdf=pdf,
        d_cdf=cdf,
        tau_summary={"mean": float(t_mean), "sd": float(t_sd)},
        log_marginal_likelihood=remainder
        + _quadratic_difference(z_d, 0.0)
        + _quadratic_difference(z_t, 0.0),
        _evidence_parts=(z_d, z_t, remainder),
    )
