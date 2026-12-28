"""Exact chi-square response probabilities for multidimensional same-different."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special, stats

from sensbayes.priors import Prior, _composite_nodes, _merge_edges, _prior_panel_edges

FloatArray = NDArray[np.float64]


def _gamma_log_tail(shape: FloatArray, x: FloatArray, upper: bool) -> FloatArray:
    result = np.full(np.broadcast_shapes(shape.shape, x.shape), -np.inf)
    a, z = np.broadcast_arrays(shape, x)
    probability = special.gammaincc(a, z) if upper else special.gammainc(a, z)
    np.log(probability, out=result, where=probability > 0)
    missing = (probability == 0) & (z > 0) & np.isfinite(z)
    if np.any(missing):
        a, z = a[missing], z[missing]
        # Positive lower-tail series, or upper-tail expansion in its underflow region.
        term = np.ones_like(z)
        total = term.copy()
        for i in range(1, 128):
            term *= (a - i) / z if upper else z / (a + i)
            total += term
            if np.all(np.abs(term) <= 1e-16 * total):
                break
        result[missing] = (
            a * np.log(z)
            - z
            - special.gammaln(a + (0 if upper else 1))
            - (np.log(z) if upper else 0)
            + np.log(total)
        )
    return result


def _noncentral_log_tail(
    x: FloatArray, df: int, ncp: FloatArray, upper: bool
) -> FloatArray:
    evaluate = stats.ncx2.logsf if upper else stats.ncx2.logcdf
    x, ncp = np.broadcast_arrays(x, ncp)
    logp = np.asarray(evaluate(x, df, ncp))
    missing = ~np.isfinite(logp) & (x > 0) & np.isfinite(x) & np.isfinite(ncp)
    for index in zip(*np.nonzero(np.atleast_1d(missing)), strict=True):
        key = index if logp.ndim else ()
        rate = ncp[key] / 2
        z = np.asarray(x[key] / 2)
        # The product of Poisson and gamma terms is largest near the Poisson
        # mode or the mode of its lower/upper-tail reweighted series.
        last = int(
            max(rate, math.sqrt(rate * float(z))) + 16 * math.sqrt(rate + z + 1) + 80
        )
        if last > 200_000:
            raise ValueError("Same-different tail exceeds numerical integration range.")
        j = np.arange(last + 1, dtype=float)
        terms = stats.poisson.logpmf(j, rate) + _gamma_log_tail(df / 2 + j, z, upper)
        logp[key] = special.logsumexp(terms)
    return logp


def _response_logs(
    d: FloatArray, tau: FloatArray, dim: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    x = tau**2 / 2
    df_half = np.asarray(dim / 2)
    return (
        _gamma_log_tail(df_half, x / 2, False),
        _gamma_log_tail(df_half, x / 2, True),
        _noncentral_log_tail(x, dim, d**2 / 2, False),
        _noncentral_log_tail(x, dim, d**2 / 2, True),
    )


def _panel_edges(
    counts: tuple[int, int, int, int],
    dim: int,
    dp: Prior,
    tp: Prior,
    db: tuple[float, float],
    tb: tuple[float, float],
) -> tuple[FloatArray, FloatArray]:
    # Add tighter panels around the empirical response rates for large studies.
    # The half-count correction also gives useful breaks for boundary outcomes.
    def rates(yes: int, no: int) -> FloatArray:
        n = yes + no + 1
        p = (yes + 0.5) / n
        sd = math.sqrt(p * (1 - p) / n)
        return np.asarray(
            np.clip(p + sd * np.array([-9, -3, 0, 3, 9]), 0.5 / n, 1 - 0.5 / n)
        )

    ss, ds, sd_count, dd = counts
    ns, nd = ss + ds, sd_count + dd
    t_extra = np.sqrt(
        2 * stats.chi2.ppf(rates(ss, ds) if ns else rates(sd_count, dd), dim)
    )
    d_extra = []
    if ns + nd > 1000 and (ss + sd_count == 0 or ds + dd == 0):
        # Resolve one-sided boundary layers for unanimous response rows.
        edge = tb[0] if ss + sd_count == 0 else tb[1]
        sign = 1 if edge == tb[0] else -1
        t_extra = np.r_[
            t_extra, edge + sign * (tb[1] - tb[0]) * np.geomspace(1e-8, 0.1, 8)
        ]
    if ns and nd and ss * nd < sd_count * ns:
        # Reversed response rates put the mode near d'=0 and the pooled rate.
        p = (ss + sd_count + 0.5) / (ns + nd + 1)
        pooled = stats.chi2.ppf(p, dim)
        t_extra = np.r_[
            t_extra, np.sqrt(2 * stats.chi2.ppf(rates(ss + sd_count, ds + dd), dim))
        ]
        curvature = (
            (sd_count - nd * p)
            / (2 * p * (1 - p))
            * (p - stats.chi2.cdf(pooled, dim + 2))
        )
        if curvature > 0:
            d_extra.extend(np.clip(np.array([1, 3, 9]) / math.sqrt(curvature), *db))
    if ns and nd:
        for t in np.clip(t_extra, *tb):
            for p in rates(*counts[2:]):

                def residual(d: float) -> float:
                    return float(stats.ncx2.cdf(t * t / 2, dim, d * d / 2)) - float(p)

                if residual(db[0]) > 0 > residual(db[1]):
                    d_extra.append(optimize.brentq(residual, *db, xtol=1e-13))

    def edges(
        prior: Prior, bounds: tuple[float, float], extra: FloatArray
    ) -> FloatArray:
        return _merge_edges(
            [
                *np.linspace(*bounds, 17),
                *_prior_panel_edges(prior, *bounds),
                *np.clip(extra, *bounds),
            ]
        )

    return edges(dp, db, np.asarray(d_extra)), edges(tp, tb, t_extra)


def solve(
    counts: tuple[int, int, int, int],
    dim: int,
    dp: Prior,
    tp: Prior,
    db: tuple[float, float],
    tb: tuple[float, float],
    roots: FloatArray,
    weights: FloatArray,
    spectral: FloatArray,
) -> tuple[
    FloatArray, FloatArray, FloatArray, FloatArray, float, float, float, float, float
]:
    """Integrate the joint posterior and project its d-prime marginal."""
    de, te = _panel_edges(counts, dim, dp, tp, db, tb)
    d, dw = _composite_nodes(de, roots, weights)
    tau, tw = _composite_nodes(te, roots, weights)
    deval = np.r_[db[0], d, db[1]]
    log_post = dp._log_kernel_on_interval(deval, *db)[
        :, None
    ] + tp._log_kernel_on_interval(tau, *tb)
    for count, logp in zip(
        counts, _response_logs(deval[:, None], tau, dim), strict=True
    ):
        if count:
            log_post += count * logp
    peak = float(np.max(log_post))
    if not math.isfinite(peak):
        raise ValueError("Posterior normalization failed (zero probability mass).")
    joint = np.exp(log_post - peak) * tw
    density = joint.sum(axis=1)
    normalizer = float(density[1:-1] @ dw)
    if normalizer <= 0:
        raise ValueError("Posterior normalization failed (zero probability mass).")
    pdf = density / normalizer
    d_mass = pdf[1:-1] * dw
    t_mass = dw @ joint[1:-1, :] / normalizer
    d_mean, t_mean = float(d_mass @ d), float(t_mass @ tau)
    d_sd = math.sqrt(float(d_mass @ (d - d_mean) ** 2))
    t_sd = math.sqrt(float(t_mass @ (tau - t_mean) ** 2))
    half = np.diff(de) * 0.5
    local = (pdf[1:-1].reshape(-1, len(roots)) @ spectral.T) * half[:, None]
    base = np.r_[0.0, np.cumsum(d_mass.reshape(-1, len(roots)).sum(axis=1))[:-1]]
    cdf = np.maximum.accumulate(
        np.r_[0.0, np.clip((local + base[:, None]).ravel(), 0, 1), 1.0]
    )
    return (
        deval,
        np.r_[0.0, d_mass, 0.0],
        pdf,
        cdf,
        d_mean,
        d_sd,
        t_mean,
        t_sd,
        peak + math.log(normalizer),
    )
