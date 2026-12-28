"""Exact chi-square response probabilities for multidimensional same-different."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special, stats

from sensbayes.priors import Prior, _composite_nodes, _merge_edges, _prior_panel_edges
from sensbayes.surrogates import validate_dim

FloatArray = NDArray[np.float64]


def _gamma_log_tail(shape: FloatArray, x: FloatArray, upper: bool) -> FloatArray:
    result = np.full(np.broadcast_shapes(shape.shape, x.shape), -np.inf)
    a, z = np.broadcast_arrays(shape, x)
    probability = special.gammaincc(a, z) if upper else special.gammainc(a, z)
    np.log(probability, out=result, where=probability > 0)
    missing = (result < -650) & (z > 0) & np.isfinite(z)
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


def _radial_log_tail(radius: float, center: float, dim: int, upper: bool) -> float:
    """Integrate a noncentral chi tail on a centered, endpoint-scaled radius."""
    dim = validate_dim(dim, "samediff")
    radius, center = float(radius), float(center)
    if radius == 0:
        return 0.0 if upper else -math.inf
    offset = radius - center
    if (offset < 0) == upper:
        small = _radial_log_tail(radius, center, dim, not upper)
        return math.log1p(-math.exp(small)) if small < 0 else -math.inf
    if abs(offset) > math.sqrt(np.finfo(float).max) * math.sqrt(2):
        return -math.inf

    # Peel off the endpoint exponent, then integrate over roughly 40 tail scales.
    scale = 1 / max(abs(offset), 1.0)
    direction = 1 if upper else -1
    endpoint = min(40.0, radius / scale) if not upper else 40.0
    nodes, weights = _RADIAL_RULE
    steps = (nodes + 1) * (endpoint / 2)
    radial = radius + direction * (steps * scale)
    log_density = -abs(offset) * (steps * scale) - 0.5 * (steps * scale) ** 2
    if center == 0:
        log_density += (dim - 1) * np.log(radial) - (
            (dim / 2 - 1) * math.log(2) + special.gammaln(dim / 2)
        )
    else:
        log_product = np.log(radial) + math.log(center)
        if dim == 2:
            moderate = log_product < math.log(1e6)
            adjustment = np.empty_like(radial)
            product = np.exp(log_product[moderate])
            adjustment[moderate] = np.log(special.i0e(product))
            inverse = np.exp(-log_product[~moderate])
            adjustment[~moderate] = -0.5 * (
                math.log(2 * math.pi) + log_product[~moderate]
            ) + np.log1p(inverse * (1 / 8 + inverse * 9 / 128))
            log_density += np.log(radial) + adjustment
        else:
            cross = np.exp(np.minimum(log_product, math.log(400)))
            log_density -= 0.5 * math.log(2 * math.pi)
            if dim == 1:
                log_density += np.log1p(np.exp(-2 * cross))
            else:
                log_density += (
                    np.log(radial) - math.log(center) + np.log(-np.expm1(-2 * cross))
                )
    value = -0.5 * offset * offset + math.log(scale) + math.log(endpoint / 2)
    return float(value + special.logsumexp(log_density, b=weights))


_RADIAL_RULE = special.roots_legendre(64)


def _noncentral_log_tail(
    x: FloatArray, df: int, ncp: FloatArray, upper: bool
) -> FloatArray:
    evaluate = stats.ncx2.logsf if upper else stats.ncx2.logcdf
    x, ncp = np.broadcast_arrays(x, ncp)
    validate_dim(df, "samediff")
    logp = np.empty_like(x)
    direct = (ncp < 100_000) & (x <= 1e7)
    logp[direct] = evaluate(x[direct], df, ncp[direct])
    for index in zip(*np.nonzero(np.atleast_1d(~direct)), strict=True):
        key = index if logp.ndim else ()
        logp[key] = _radial_log_tail(math.sqrt(x[key]), math.sqrt(ncp[key]), df, upper)
    missing = direct & (x > 0) & (~np.isfinite(logp) | (logp < -650))
    for index in zip(*np.nonzero(np.atleast_1d(missing)), strict=True):
        key = index if logp.ndim else ()
        rate = ncp[key] / 2
        z = np.asarray(x[key] / 2)
        # The product of Poisson and gamma terms is largest near the Poisson
        # mode or the mode of its lower/upper-tail reweighted series.
        limit = (
            max(rate, math.sqrt(rate) * math.sqrt(z))
            + 16 * math.sqrt(rate + z + 1)
            + 80
        )
        if not math.isfinite(limit) or limit > 200_000:
            # Evaluate the log tail without forming a probability near zero.
            logp[key] = _radial_log_tail(
                math.sqrt(x[key]), math.sqrt(ncp[key]), df, upper
            )
            continue
        last = math.ceil(limit)
        j = np.arange(last + 1, dtype=float)
        terms = stats.poisson.logpmf(j, rate) + _gamma_log_tail(df / 2 + j, z, upper)
        logp[key] = special.logsumexp(terms)
    return logp


def _response_logs(
    d: FloatArray, tau: FloatArray, dim: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    dim = validate_dim(dim, "samediff")
    radius, center = np.broadcast_arrays(
        np.abs(tau) / math.sqrt(2), np.abs(d) / math.sqrt(2)
    )
    square_limit = math.sqrt(np.finfo(float).max)
    square = np.full_like(radius, np.inf)
    np.square(radius, out=square, where=radius < square_limit)
    noncentrality = np.full_like(center, np.inf)
    np.square(center, out=noncentrality, where=center < square_limit)
    df_half = np.asarray(dim / 2)

    # Work on the radius scale when squaring would overflow or the exact
    # Poisson series would require a prohibitive number of terms.
    extreme = (noncentrality >= 100_000) | (square > 1e7)
    diff: list[FloatArray] = []
    for upper in (False, True):
        values = np.empty_like(radius)
        values[~extreme] = _noncentral_log_tail(
            square[~extreme], dim, noncentrality[~extreme], upper
        )
        for key in zip(*np.nonzero(np.atleast_1d(extreme)), strict=True):
            index = key if radius.ndim else ()
            values[index] = _radial_log_tail(radius[index], center[index], dim, upper)
        diff.append(values)
    return (
        _gamma_log_tail(df_half, square / 2, False),
        _gamma_log_tail(df_half, square / 2, True),
        diff[0],
        diff[1],
    )


def _rate_breaks(yes: int, no: int) -> FloatArray:
    n = yes + no + 1
    p = (yes + 0.5) / n
    sd = math.sqrt(p * (1 - p) / n)
    return np.asarray(
        np.clip(p + sd * np.array([-9, -3, 0, 3, 9]), 0.5 / n, 1 - 0.5 / n)
    )


def _panel_edges(
    counts: tuple[int, int, int, int],
    dim: int,
    dp: Prior,
    tp: Prior,
    db: tuple[float, float],
    tb: tuple[float, float],
) -> tuple[FloatArray, FloatArray]:
    dim = validate_dim(dim, "samediff")
    ss, ds, sd_count, dd = counts
    ns, nd = ss + ds, sd_count + dd
    t_extra = np.sqrt(
        2
        * stats.chi2.ppf(
            _rate_breaks(ss, ds) if ns else _rate_breaks(sd_count, dd), dim
        )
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
            t_extra,
            np.sqrt(2 * stats.chi2.ppf(_rate_breaks(ss + sd_count, ds + dd), dim)),
        ]
        curvature = (
            (sd_count - nd * p)
            / (2 * p * (1 - p))
            * (p - stats.chi2.cdf(pooled, dim + 2))
        )
        if curvature > 0:
            d_extra.extend(np.clip(np.array([1, 3, 9]) / math.sqrt(curvature), *db))
    if nd >= 1000 or (ns and nd):
        for t in np.unique(np.r_[np.clip(t_extra, *tb), tb]):
            for p in _rate_breaks(*counts[2:]):

                def residual(d: float) -> float:
                    if d >= math.sqrt(200_000) or t > math.sqrt(2e7):
                        log_cdf = _radial_log_tail(
                            t / math.sqrt(2), d / math.sqrt(2), dim, False
                        )
                        return math.exp(log_cdf) - float(p)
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


def _conditional_integrals(
    d: FloatArray,
    common: FloatArray,
    counts: tuple[int, int, int, int],
    dim: int,
    prior: Prior,
    bounds: tuple[float, float],
    roots: FloatArray,
    weights: FloatArray,
    sharp: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    dim = validate_dim(dim, "samediff")
    log_density, means, seconds = (np.empty_like(d) for _ in range(3))
    for start in range(0, len(d), 64):
        block = slice(start, start + 64)
        values = d[block, None]
        if sharp:
            # At each d', put breaks near the empirical different-pair
            # probability. A common tau stencil can miss an entire ridge.
            rates = _rate_breaks(*counts[2:])
            native = values[:, 0] < math.sqrt(200_000)
            # For enormous locations the normal limit only supplies knot hints.
            # The quadrature still evaluates the radial likelihood there.
            ridge = values + math.sqrt(2) * special.ndtri(rates)
            ridge[native] = np.sqrt(
                2 * stats.ncx2.ppf(rates, dim, values[native] ** 2 / 2)
            )
            ridge = np.clip(ridge, *bounds)
            fixed = np.broadcast_to(common, (len(values), common.size))
            edges = np.sort(np.concatenate((fixed, ridge), axis=1), axis=1)
        else:
            edges = common[None, :]
        half = np.diff(edges, axis=1)[:, :, None] / 2
        tau = (edges[:, :-1, None] + half * (roots + 1)).reshape(len(edges), -1)
        tw = (half * weights).reshape(len(edges), -1)
        log_post = np.broadcast_to(
            prior._log_kernel_on_interval(tau, *bounds), (len(values), tau.shape[1])
        ).copy()
        for count, logp in zip(counts, _response_logs(values, tau, dim), strict=True):
            if count:
                log_post += count * logp
        np.copyto(log_post, -np.inf, where=tw == 0)
        peak = np.max(log_post, axis=1)
        live = np.isfinite(peak)
        mass = np.exp(log_post - np.where(live, peak, 0.0)[:, None]) * tw
        total = mass.sum(axis=1)
        log_mass = np.full_like(total, -np.inf)
        np.log(total, out=log_mass, where=total > 0)
        norm = np.where(total > 0, total, 1.0)
        log_density[block] = peak + log_mass
        means[block] = np.sum(mass * tau, axis=1) / norm
        seconds[block] = np.sum(mass * tau**2, axis=1) / norm
    return log_density, means, seconds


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
    dim = validate_dim(dim, "samediff")
    de, te = _panel_edges(counts, dim, dp, tp, db, tb)
    sharp = sum(counts[2:]) >= 1000

    def integrate(
        edges: FloatArray,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        float,
        float,
        float,
        float,
        float,
    ]:
        d, dw = _composite_nodes(edges, roots, weights)
        grid = np.r_[db[0], d, db[1]]
        log_density, tau_mean, tau_second = _conditional_integrals(
            grid, te, counts, dim, tp, tb, roots, weights, sharp
        )
        log_density += dp._log_kernel_on_interval(grid, *db)
        peak = float(np.max(log_density))
        if not math.isfinite(peak):
            raise ValueError("Posterior normalization failed (zero probability mass).")
        density = np.exp(log_density - peak)
        norm = float(density[1:-1] @ dw)
        if norm <= 0:
            raise ValueError("Posterior normalization failed (zero probability mass).")
        pdf = density / norm
        mass = pdf[1:-1] * dw
        dm = float(mass @ d)
        tm = float(mass @ tau_mean[1:-1])
        ds = math.sqrt(float(mass @ (d - dm) ** 2))
        ts = math.sqrt(max(0.0, float(mass @ tau_second[1:-1]) - tm * tm))
        return grid, dw, pdf, mass, dm, ds, tm, ts, peak + math.log(norm)

    result = integrate(de)
    if sharp:
        for _ in range(3):
            de = np.sort(np.r_[de, (de[1:] + de[:-1]) * 0.5])
            refined = integrate(de)
            changes = np.abs(np.asarray(refined[4:]) - result[4:])
            tolerance = max(1e-7, 8 * np.spacing(abs(refined[-1])))
            if np.max(changes[:-1]) < 1e-7 and changes[-1] < tolerance:
                result = refined
                break
            result = refined
        else:
            raise ValueError("Same-different quadrature did not converge.")
    deval, _, pdf, d_mass, d_mean, d_sd, t_mean, t_sd, log_evidence = result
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
        log_evidence,
    )
