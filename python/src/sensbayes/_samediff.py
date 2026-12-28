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


def _radial_log_tails(
    radius: FloatArray, center: FloatArray, dim: int
) -> tuple[FloatArray, FloatArray]:
    """Integrate one tail in bounded batches and recover its complement."""
    dim = validate_dim(dim, "samediff")
    radius, center = np.broadcast_arrays(radius, center)
    offset = radius - center
    right = (offset >= 0) & (radius > 0)
    limit = math.sqrt(np.finfo(float).max) * math.sqrt(2)
    live = (radius > 0) & (np.abs(offset) <= limit)
    radii, centers, offsets = radius[live], center[live], offset[live]
    integrated = np.empty_like(radii)
    nodes, weights = _RADIAL_RULE
    for start in range(0, len(radii), 2048):
        block = slice(start, start + 2048)
        r, c, delta = radii[block], centers[block], offsets[block]
        magnitude = np.abs(delta)
        scale = 1 / np.maximum(magnitude, 1)
        direction = np.where(delta >= 0, 1, -1)
        endpoint = np.full_like(r, 40)
        # Limit the integration to 40 tail scales or to radius zero.
        np.divide(r, scale, out=endpoint, where=(delta < 0) & (r < 40 * scale))
        shift = ((nodes + 1) * (endpoint[:, None] / 2)) * scale[:, None]
        radial = r[:, None] + direction[:, None] * shift
        log_radial = np.log(radial)
        density = -magnitude[:, None] * shift - 0.5 * shift**2

        central = c == 0
        density[central] += (dim - 1) * log_radial[central] - (
            (dim / 2 - 1) * math.log(2) + special.gammaln(dim / 2)
        )
        noncentral = ~central
        log_center = np.log(c[noncentral])[:, None]
        log_product = log_radial[noncentral] + log_center
        if dim == 2:
            moderate = log_product < math.log(1e6)
            adjustment = np.empty_like(log_product)
            adjustment[moderate] = np.log(special.i0e(np.exp(log_product[moderate])))
            inverse = np.exp(-log_product[~moderate])
            adjustment[~moderate] = -0.5 * (
                math.log(2 * math.pi) + log_product[~moderate]
            ) + np.log1p(inverse * (1 / 8 + inverse * 9 / 128))
            density[noncentral] += log_radial[noncentral] + adjustment
        else:
            cross = np.exp(np.minimum(log_product, math.log(400)))
            density[noncentral] -= 0.5 * math.log(2 * math.pi)
            if dim == 1:
                density[noncentral] += np.log1p(np.exp(-2 * cross))
            else:
                density[noncentral] += (
                    log_radial[noncentral] - log_center + np.log(-np.expm1(-2 * cross))
                )

        with np.errstate(over="ignore"):
            value = -0.5 * delta * delta + np.log(scale) + np.log(endpoint / 2)
        integrated[block] = value + special.logsumexp(density, b=weights, axis=1)

    small = np.full_like(radius, -np.inf)
    small[live] = integrated
    complement = np.full_like(small, -np.inf)
    probability = np.exp(small)
    np.log1p(-probability, out=complement, where=probability < 1)
    return np.where(right, complement, small), np.where(right, small, complement)


def _radial_log_tail(radius: float, center: float, dim: int, upper: bool) -> float:
    return float(_radial_log_tails(np.asarray(radius), np.asarray(center), dim)[upper])


_RADIAL_RULE = special.roots_legendre(64)
_TAU_CHECK_RULE = special.roots_legendre(16)


def _noncentral_log_tail(
    x: FloatArray, df: int, ncp: FloatArray, upper: bool
) -> FloatArray:
    evaluate = stats.ncx2.logsf if upper else stats.ncx2.logcdf
    x, ncp = np.broadcast_arrays(x, ncp)
    validate_dim(df, "samediff")
    logp = np.empty_like(x)
    # Boost can return finite but inaccurate log tails at large noncentrality.
    direct = (ncp < 80) & (x <= 1e7)
    logp[direct] = evaluate(x[direct], df, ncp[direct])
    if not direct.all():
        logp[~direct] = _radial_log_tails(
            np.sqrt(x[~direct]), np.sqrt(ncp[~direct]), df
        )[upper]
    missing = direct & (x > 0) & (~np.isfinite(logp) | (logp < -450))
    for index in zip(*np.nonzero(np.atleast_1d(missing)), strict=True):
        key = index if logp.ndim else ()
        rate = ncp[key] / 2
        z = np.asarray(x[key] / 2)
        # The product peaks near the Poisson mode or its tail-reweighted mode.
        # The direct-path cutoffs keep rate < 40 and z <= 5e6, so limit is finite.
        limit = (
            max(rate, math.sqrt(rate) * math.sqrt(z))
            + 16 * math.sqrt(rate + z + 1)
            + 80
        )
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

    # Only the chi-square argument can overflow here. The radial upper tail
    # can still have a representable log probability.
    central_overflow = ~np.isfinite(square)
    central = center == 0.0
    # Boost can return finite but inaccurate log tails at large noncentrality.
    radial = (~central) & ((noncentrality >= 80) | (square > 1e7))
    native = ~(radial | central)
    radial_tails = (
        _radial_log_tails(radius[radial], center[radial], dim) if radial.any() else None
    )
    central_tails = None
    if central_overflow.any():
        r = radius[central_overflow]
        central_tails = _radial_log_tails(r, np.zeros_like(r), dim)
    same: list[FloatArray] = []
    diff: list[FloatArray] = []
    for upper in (False, True):
        central_values = _gamma_log_tail(df_half, square / 2, upper)
        if central_tails is not None:
            central_values[central_overflow] = central_tails[upper]
        values = central_values.copy()
        values[native] = _noncentral_log_tail(
            square[native], dim, noncentrality[native], upper
        )
        if radial_tails is not None:
            values[radial] = radial_tails[upper]
        same.append(central_values)
        diff.append(values)
    return same[0], same[1], diff[0], diff[1]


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


def _boundary_knots(
    d: FloatArray,
    counts: tuple[int, int, int, int],
    dim: int,
    bounds: tuple[float, float],
) -> FloatArray:
    """Estimate how far inward each endpoint loses one log-likelihood unit."""
    outputs = []
    for edge, direction in ((bounds[0], 1), (bounds[1], -1)):
        span = bounds[1] - bounds[0]
        step = min(
            span / 4,
            max(8 * math.ulp(edge), min(span * 1e-6, abs(edge) * 1e-4)),
        )
        inward = edge + direction * step
        response = _response_logs(d, np.array([edge, inward]), dim)
        drop = np.zeros(len(d))
        for count, logp in zip(counts, response, strict=True):
            if count:
                finite = np.isfinite(logp).all(axis=1)
                drop[finite] += count * (logp[finite, 0] - logp[finite, 1])
        scale = np.zeros_like(drop)
        np.divide(abs(inward - edge), np.maximum(drop, 1e-8), out=scale, where=drop > 0)
        # Skip inactive endpoints by repeating the endpoint itself.
        offsets = np.minimum(scale[:, None] * np.array([0.25, 1, 4, 16, 48]), span)
        outputs.append(np.clip(edge + direction * offsets, *bounds))
    return np.column_stack(outputs)


def _joint_tau_knots(
    d: float,
    counts: tuple[int, int, int, int],
    dim: int,
    prior: Prior,
    bounds: tuple[float, float],
) -> FloatArray:
    """Resolve a narrow conditional mode between the two row-specific modes."""

    def log_density(tau: float) -> float:
        t = np.array([tau])
        response = _response_logs(np.array([d]), t, dim)
        return float(prior._log_kernel_on_interval(t, *bounds)[0]) + sum(
            n * float(logp[0]) for n, logp in zip(counts, response, strict=True) if n
        )

    span = bounds[1] - bounds[0]
    mode = float(
        optimize.minimize_scalar(
            lambda tau: -log_density(tau),
            bounds=bounds,
            method="bounded",
            options={"xatol": span * 1e-11},
        ).x
    )
    step = span * 1e-5
    lo, hi = mode - step, mode + step
    if lo <= bounds[0] or hi >= bounds[1]:
        return np.full(7, bounds[0])
    peak = log_density(mode)
    drop = (peak - log_density(lo)) + (peak - log_density(hi))
    scale = step / math.sqrt(drop) if math.isfinite(drop) and drop > 0 else step
    return np.asarray(
        np.clip(mode + scale * np.array([-9, -3, -1, 0, 1, 3, 9]), *bounds)
    )


def _split_tau_panels(edges: FloatArray) -> FloatArray:
    midpoint = edges[:, :-1] + np.diff(edges, axis=1) / 2
    return np.sort(np.concatenate((edges, midpoint), axis=1), axis=1)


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
    size = len(d)
    diff_total = sum(counts[2:])
    if diff_total == 0:
        # The same-pair likelihood is independent of d-prime.
        d = np.zeros(1)
    log_density, means, variances = (np.empty_like(d) for _ in range(3))
    for start in range(0, len(d), 64):
        block = slice(start, start + 64)
        values = d[block, None]
        edges = common[None, :]
        if sharp:
            fixed = np.broadcast_to(common, (len(values), common.size))
            knots = [fixed, _boundary_knots(values, counts, dim, bounds)]
            if diff_total:
                # Resolve the different-pair ridge at each fixed d-prime.
                rates = _rate_breaks(*counts[2:])
                native = values[:, 0] < math.sqrt(200_000)
                ridge = values + math.sqrt(2) * special.ndtri(rates)
                ridge[native] = np.sqrt(
                    2 * stats.ncx2.ppf(rates, dim, values[native] ** 2 / 2)
                )
                knots.append(np.clip(ridge, *bounds))
            edges = np.sort(np.concatenate(knots, axis=1), axis=1)

        # Do not evaluate nodes of panels that are empty in every row.
        edges = edges[:, np.r_[True, np.any(np.diff(edges, axis=1) > 0, axis=0)]]

        def integrate(
            panels: FloatArray, rule: tuple[FloatArray, FloatArray]
        ) -> tuple[FloatArray, FloatArray, FloatArray]:
            nodes, node_weights = rule
            half = np.diff(panels, axis=1)[:, :, None] / 2
            tau = (panels[:, :-1, None] + half * (nodes + 1)).reshape(len(panels), -1)
            tw = (half * node_weights).reshape(len(panels), -1)
            log_post = np.broadcast_to(
                prior._log_kernel_on_interval(tau, *bounds), (len(values), tau.shape[1])
            ).copy()
            for count, logp in zip(
                counts, _response_logs(values, tau, dim), strict=True
            ):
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
            offset = tau - bounds[0]
            mean = np.sum(mass * offset, axis=1) / norm
            variance = np.sum(mass * (offset - mean[:, None]) ** 2, axis=1) / norm
            return peak + log_mass, mean, variance

        def agrees(
            first: tuple[FloatArray, FloatArray, FloatArray],
            second: tuple[FloatArray, FloatArray, FloatArray],
        ) -> NDArray[np.bool_]:
            live = np.isfinite(second[0])
            match = live == np.isfinite(first[0])
            comparable = live & match
            tol = np.maximum(1e-7, 8 * np.spacing(np.abs(second[0][comparable])))
            match[comparable] = (
                (np.abs(second[0][comparable] - first[0][comparable]) <= tol)
                & (np.abs(second[1][comparable] - first[1][comparable]) <= 1e-7)
                & (
                    np.abs(
                        np.sqrt(second[2][comparable]) - np.sqrt(first[2][comparable])
                    )
                    <= 1e-7
                )
            )
            return np.asarray(match, dtype=np.bool_)

        rule = (roots, weights)
        result = integrate(edges, rule)
        if sharp:
            match = agrees(integrate(edges, _TAU_CHECK_RULE), result)
            if not match.all():
                if diff_total and sum(counts[:2]):
                    # Two sharp rows can place their joint mode between both
                    # sets of rate knots. Only search the unresolved slices.
                    cuts = np.full((len(values), 7), bounds[0])
                    for i in np.flatnonzero(~match):
                        cuts[i] = _joint_tau_knots(
                            float(values[i, 0]), counts, dim, prior, bounds
                        )
                    edges = np.sort(np.column_stack((edges, cuts)), axis=1)
                    result = integrate(edges, rule)
                for _ in range(3):
                    edges = _split_tau_panels(edges)
                    refined = integrate(edges, rule)
                    match = agrees(result, refined)
                    result = refined
                    if match.all():
                        break
                else:
                    raise ValueError(
                        "Same-different inner tau quadrature did not converge."
                    )
        log_density[block], means[block], variances[block] = result
    if diff_total == 0:
        return (
            np.full(size, log_density[0]),
            np.full(size, means[0]),
            np.full(size, variances[0]),
        )
    return log_density, means, variances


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
    sharp = max(sum(counts[:2]), sum(counts[2:])) >= 1000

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
        log_density, tau_mean, tau_variance = _conditional_integrals(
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
        ts = math.sqrt(float(mass @ (tau_variance[1:-1] + (tau_mean[1:-1] - tm) ** 2)))
        return grid, dw, pdf, mass, dm, ds, tb[0] + tm, ts, peak + math.log(norm)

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
