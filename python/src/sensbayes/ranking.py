"""Bayesian Thurstonian ranking with rank-induced dependencies."""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from functools import lru_cache
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import NDArray
from scipy import optimize, special

from sensbayes.backends import load_backend
from sensbayes.priors import Prior
from sensbayes.results import (
    _hdi_from_grid,
    _hdi_from_samples,
    _invert_cdf_hermite,
    _to_jsonable,
)

_Float = NDArray[np.float64]
_Int = NDArray[np.int64]
_Label = str | int | float
_EPSILON_DELTA = 1e-30


def _validate_order(order: str) -> None:
    if order not in ("low_to_high", "high_to_low"):
        raise ValueError("order must be 'low_to_high' or 'high_to_low'")


def _validate_size(t: int) -> None:
    if not 2 <= t <= 12:
        raise ValueError(
            "Ranking block size must be 2 through 12 due to O(t^2 2^t) scaling. "
            "Consider incomplete blocks of size at most 8."
        )


def _label(value: Any) -> _Label:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Product and subject labels must be strings or numbers")
    if isinstance(value, str) and not value.strip():
        raise ValueError("Product and subject labels must not be blank")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Product and subject labels must be non-missing and finite")
    return value


def _items(values: Any) -> tuple[_Label, ...]:
    if isinstance(values, (str, bytes, set, frozenset)):
        raise ValueError(
            "A ranking or presented block must be an ordered sequence of labels"
        )
    try:
        labels = tuple(_label(value) for value in values)
    except TypeError as exc:
        raise ValueError("A ranking or presented block must be a sequence") from exc
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate items or ties are invalid")
    return labels


def _helmert(m: int) -> _Float:
    q = np.zeros((m, m - 1))
    for k in range(1, m):
        scale = math.sqrt(k * (k + 1))
        q[:k, k - 1] = -1 / scale
        q[k, k - 1] = k / scale
    return q


@dataclass(frozen=True)
class _Layer:
    previous: _Int
    source: _Int
    target: _Int


@lru_cache(maxsize=11)
def _layers(t: int) -> tuple[_Layer, ...]:
    _validate_size(t)
    previous = {(1 << i, i): i for i in range(t)}
    output = []
    for cardinality in range(2, t + 1):
        states: dict[tuple[int, int], int] = {}
        parents, sources, targets = [], [], []
        for subset in itertools.combinations(range(t), cardinality):
            mask = sum(1 << i for i in subset)
            for v in subset:
                states[(mask, v)] = len(states)
                sources.append([u for u in subset if u != v])
                parents.append([previous[(mask ^ (1 << v), u)] for u in sources[-1]])
                targets.append([v] * (cardinality - 1))
        output.append(
            _Layer(np.asarray(parents), np.asarray(sources), np.asarray(targets))
        )
        previous = states
    return tuple(output)


@lru_cache(maxsize=11)
def _flat_layers(t: int) -> tuple[_Int, _Int, _Int, _Int]:
    offset = 0
    ends = [t]
    parents, sources, targets = [], [], []
    for layer in _layers(t):
        parents.extend((layer.previous + offset).ravel().tolist())
        sources.extend(layer.source.ravel().tolist())
        targets.extend(layer.target.ravel().tolist())
        offset = ends[-1]
        ends.append(offset + len(layer.previous))
    return (
        np.asarray(ends),
        np.asarray(parents),
        np.asarray(sources),
        np.asarray(targets),
    )


@njit(cache=True)
def _log_z_numba(
    edges: _Float, ends: _Int, parents: _Int, sources: _Int, targets: _Int
) -> float:
    dp = np.zeros(ends[-1])
    cursor = 0
    for step in range(len(ends) - 1):
        for state in range(ends[step], ends[step + 1]):
            best = -np.inf
            for j in range(cursor, cursor + step + 1):
                value = dp[parents[j]] + edges[step, sources[j], targets[j]]
                best = max(best, value)
            if np.isfinite(best):
                total = 0.0
                for j in range(cursor, cursor + step + 1):
                    value = dp[parents[j]] + edges[step, sources[j], targets[j]]
                    total += np.exp(value - best)
                dp[state] = best + np.log(total)
            else:
                dp[state] = best
            cursor += step + 1
    last = dp[ends[-2] :]
    best = np.max(last)
    return float(best + np.log(np.sum(np.exp(last - best))))


@njit(cache=True)
def _log_z_batch(edges, ends, parents, sources, targets):
    result = np.empty(edges.shape[0])
    for i in range(edges.shape[0]):
        result[i] = _log_z_numba(edges[i], ends, parents, sources, targets)
    return result


def _edge_logs(mu: _Float, delta: _Float) -> _Float:
    with np.errstate(over="ignore"):
        diff = mu[..., None, :] - mu[..., :, None]
        return np.asarray(
            special.log_ndtr(
                diff[..., None, :, :]
                / np.sqrt(2 * delta[..., :, None, None] + _EPSILON_DELTA)
            )
        )


def _mu_array(mu: Sequence[float] | _Float) -> _Float:
    result = np.asarray(mu, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError("mu must be a vector of finite means")
    _validate_size(len(result))
    return result


def ranking_log_z(
    mu: Sequence[float] | _Float, delta: Sequence[float] | _Float
) -> float:
    """Evaluate the log normalizer of a single presented block in log space."""
    means = _mu_array(mu)
    steps = np.asarray(delta, dtype=np.float64)
    if (
        steps.shape != (len(means) - 1,)
        or not np.all(np.isfinite(steps))
        or np.any(steps < 0)
        or abs(float(steps.sum()) - 1) > 1e-6
    ):
        raise ValueError(
            "delta must contain t-1 finite nonnegative increments summing to 1"
        )
    return _log_z_numba(_edge_logs(means, steps), *_flat_layers(len(means)))


@lru_cache(maxsize=7)
def _permutations(t: int) -> _Int:
    return np.asarray(list(itertools.permutations(range(t))), dtype=np.int64)


def ranking_probs(
    mu: Sequence[float] | _Float,
    r: Sequence[float] | _Float | None = None,
    *,
    products: Sequence[_Label] | None = None,
    order: str = "low_to_high",
    permutation: Sequence[_Label] | None = None,
) -> dict[str, Any]:
    """Evaluate all permutations for t <= 8, or one requested permutation."""
    _validate_order(order)
    means = _mu_array(mu)
    t = len(means)
    labels = tuple(range(1, t + 1)) if products is None else _items(products)
    if len(labels) != t:
        raise ValueError("products and mu must have the same length")
    threshold = np.linspace(0, 1, t) if r is None else np.asarray(r, dtype=np.float64)
    if (
        threshold.shape != (t,)
        or not np.all(np.isfinite(threshold))
        or threshold[0] != 0
        or threshold[-1] != 1
        or np.any(np.diff(threshold) < 0)
    ):
        raise ValueError("r must be non-decreasing from 0 to 1 and have length t")
    if permutation is None:
        if t > 8:
            raise ValueError("For t > 8 pass permutation= to evaluate one permutation")
        paths = _permutations(t)
    else:
        path = _items(permutation)
        if set(path) != set(labels):
            raise ValueError("permutation must order every product exactly once")
        paths = np.asarray([[labels.index(x) for x in path]], dtype=np.int64)
    canonical = paths if order == "low_to_high" else paths[:, ::-1]
    edges = _edge_logs(means, np.diff(threshold))
    log_z = _log_z_numba(edges, *_flat_layers(t))
    logp = edges[np.arange(t - 1), canonical[:, :-1], canonical[:, 1:]].sum(axis=1)
    logp -= log_z
    keys = [tuple(labels[i] for i in path) for path in paths]
    return {
        "permutations": keys,
        "probs": np.exp(logp),
        "log_probs": logp,
        "log_z": log_z,
        "Z": math.exp(log_z),
    }


@dataclass(frozen=True)
class _Group:
    items: _Int
    subjects: _Int
    weight: _Float
    observed_block: _Int
    observed_step: _Int
    observed_source: _Int
    observed_target: _Int
    observed_mass: _Float


@dataclass(frozen=True)
class _RankingData:
    products: tuple[_Label, ...]
    subjects: tuple[_Label, ...]
    groups: tuple[_Group, ...]
    q: _Float
    ref: int | None
    dependency: str
    order: str
    weighted: bool
    hierarchical: bool
    has_soft_rankings: bool
    has_non_unit_weights: bool
    disconnected: bool

    @property
    def blocks(self) -> list[tuple[int, ...]]:
        return sorted({tuple(row) for group in self.groups for row in group.items})


def _weight(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("weights must be finite nonnegative numbers")
    try:
        mass = float(value)
    except OverflowError as exc:
        raise ValueError("weights must be finite nonnegative numbers") from exc
    if not math.isfinite(mass) or mass < 0:
        raise ValueError("weights must be finite nonnegative numbers")
    return mass


def _prepare(
    rankings: Any,
    counts: Any,
    weights: Any,
    soft_pmfs: Any,
    products: Sequence[_Label] | None,
    reference: _Label | None,
    dependency: str,
    order: str,
    hierarchical: bool = False,
    subject_id: Any = None,
    *,
    warn_disconnected: bool = True,
    reject_soft_underflow: bool = False,
) -> _RankingData:
    _validate_order(order)
    if dependency not in ("equal", "free"):
        raise ValueError("dependency must be 'equal' or 'free'")
    declared = None if products is None else _items(products)
    if isinstance(rankings, (str, bytes, set, frozenset)):
        raise ValueError("rankings must be an ordered sequence of rows")
    for name, vector in (
        ("counts", counts),
        ("weights", weights),
        ("subject_id", subject_id),
    ):
        if isinstance(vector, (str, bytes, set, frozenset)):
            raise ValueError(f"{name} must be an ordered sequence")
    hard = [] if rankings is None else list(rankings)
    counts = [1] * len(hard) if counts is None else list(counts)
    weights = [1.0] * len(hard) if weights is None else list(weights)
    ids = [None] * len(hard) if subject_id is None else list(subject_id)
    if not (len(counts) == len(weights) == len(ids) == len(hard)):
        raise ValueError("counts, weights and subject_id must align with hard rankings")

    rows: list[
        tuple[
            tuple[_Label, ...],
            dict[tuple[_Label, ...], float],
            float,
            _Label | None,
            bool,
        ]
    ] = []

    def add(
        block: tuple[_Label, ...],
        pmf: dict[tuple[_Label, ...], float],
        mass: float,
        subject: Any,
        weighted: bool,
    ) -> None:
        _validate_size(len(block))
        if declared is not None and not set(block).issubset(declared):
            raise ValueError("A ranking contains an unknown product")
        ident = _label(subject) if hierarchical else None
        if not math.isfinite(mass):
            raise ValueError("Effective row weight overflows")
        if mass > 0:
            rows.append((block, pmf, mass, ident, weighted))

    for row, count, weight, subject in zip(hard, counts, weights, ids, strict=True):
        block = _items(row)
        if (
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or not 0 <= int(count) <= 2**31 - 1
        ):
            raise ValueError("counts must be integers in 0..INT32_MAX")
        w = _weight(weight)
        path = block if order == "low_to_high" else block[::-1]
        add(block, {path: 1.0}, int(count) * w, subject, w != 1.0)
    active_hard = len(rows)
    if soft_pmfs is not None:
        for record in soft_pmfs:
            if not isinstance(record, dict) or not isinstance(
                record.get("probs"), dict
            ):
                raise ValueError(
                    "A soft record requires items and a permutation-to-probability map"
                )
            unknown = set(record) - {"items", "probs", "weight", "subject_id"}
            if unknown:
                raise ValueError(f"Unknown soft PMF record keys: {unknown!r}")
            block = _items(record.get("items"))
            pmf = {}
            for key, value in record["probs"].items():
                if not isinstance(key, tuple):
                    raise ValueError("Soft PMF keys must be ordered permutation tuples")
                path = _items(key)
                if set(path) != set(block):
                    raise ValueError(
                        "Each soft permutation must order the full presented block"
                    )
                pmf[path if order == "low_to_high" else path[::-1]] = _weight(value)
            try:
                total = math.fsum(pmf.values())
            except OverflowError as exc:
                raise ValueError("Soft probabilities must sum to 1") from exc
            if abs(total - 1.0) > 1e-6:
                raise ValueError("Soft probabilities must sum to 1")
            weight = _weight(record.get("weight", 1.0))
            probabilities = {path: q / total for path, q in pmf.items() if q > 0}
            if (
                reject_soft_underflow
                and weight > 0
                and any(weight * q == 0 for q in probabilities.values())
            ):
                raise ValueError("Positive soft PMF mass underflows float64")
            add(
                block,
                probabilities,
                weight,
                record.get("subject_id"),
                True,
            )
    if not rows:
        raise ValueError("At least one row with positive effective weight is required")
    sizes = sorted({len(block) for block, *_ in rows})
    if dependency == "free" and (len(sizes) != 1 or sizes[0] < 3):
        raise ValueError(
            "dependency='free' requires a uniform active block size of at least 3"
        )
    labels = (
        declared
        if declared is not None
        else tuple(dict.fromkeys(item for block, *_ in rows for item in block))
    )
    product_index = {item: i for i, item in enumerate(labels)}
    subjects = tuple(
        dict.fromkeys(ident for _, _, _, ident, _ in rows if ident is not None)
    )
    subject_index = {item: i for i, item in enumerate(subjects)}
    if hierarchical and len(subjects) < 2:
        raise ValueError("Hierarchical ranking requires at least two active subjects")
    if reference == "mean":
        if "mean" in labels:
            raise ValueError(
                "reference='mean' is ambiguous. Rename product 'mean' "
                "or use reference=None"
            )
        ref = None
    elif reference is None:
        ref = 0
    elif reference in product_index:
        ref = product_index[reference]
    else:
        raise ValueError(f"Unknown reference product {reference!r}")

    block_rows: dict[tuple[int, tuple[int, ...]], list[float]] = {}
    edge_rows: dict[tuple[int, tuple[int, ...]], dict[tuple[int, int, int], float]] = {}
    neighbors = [set([i]) for i in range(len(labels))]
    for block, pmf, mass, ident, _ in rows:
        indexes = tuple(sorted(product_index[item] for item in block))
        local = {labels[i]: j for j, i in enumerate(indexes)}
        for i in indexes:
            neighbors[i].update(indexes)
        key = (0 if ident is None else subject_index[ident], indexes)
        block_rows.setdefault(key, []).append(mass)
        edges = edge_rows.setdefault(key, {})
        for path, probability in pmf.items():
            for step, (left, right) in enumerate(zip(path, path[1:], strict=False)):
                edge = (step, local[left], local[right])
                weighted_mass = mass * probability
                if weighted_mass > 0:
                    edges[edge] = edges.get(edge, 0.0) + weighted_mass

    remaining = set(range(len(labels)))
    components = []
    while remaining:
        todo = [min(remaining)]
        seen: set[int] = set()
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                todo.extend(neighbors[i] - seen)
        components.append([labels[i] for i in sorted(seen)])
        remaining -= seen
    if warn_disconnected and len(components) > 1:
        warnings.warn(
            f"Disconnected comparison graph: {components!r}. "
            "Relative component offsets are prior-driven.",
            UserWarning,
            stacklevel=3,
        )

    groups = []
    total_weights = []
    for size in sizes:
        blocks = sorted(key for key in block_rows if len(key[1]) == size)
        observed = [
            (i, *edge, mass)
            for i, key in enumerate(blocks)
            for edge, mass in sorted(edge_rows[key].items())
        ]
        ix = np.asarray([row[:4] for row in observed], dtype=np.int64).reshape(-1, 4)
        try:
            block_weight = np.asarray([math.fsum(block_rows[key]) for key in blocks])
        except OverflowError as exc:
            raise ValueError("Effective block weight overflows") from exc
        total_weights.extend(block_weight.tolist())
        groups.append(
            _Group(
                np.asarray([key[1] for key in blocks]),
                np.asarray([key[0] for key in blocks], dtype=np.int64),
                block_weight,
                ix[:, 0],
                ix[:, 1],
                ix[:, 2],
                ix[:, 3],
                np.asarray([row[4] for row in observed], dtype=np.float64),
            )
        )
    try:
        math.fsum(total_weights)
    except OverflowError as exc:
        raise ValueError("Total effective weight overflows") from exc
    return _RankingData(
        labels,
        subjects,
        tuple(groups),
        _helmert(len(labels)),
        ref,
        dependency,
        order,
        any(row[4] for row in rows),
        hierarchical,
        len(rows) > active_hard,
        any(row[4] for row in rows[:active_hard]),
        len(components) > 1,
    )


def _group_edges(values: _Float, group: _Group, steps: _Float) -> _Float:
    return _edge_logs(values[..., group.items], steps)


def _core_log_likelihood(mu: _Float, data: _RankingData) -> _Float:
    ll = np.zeros(mu.shape[:-1])
    for group in data.groups:
        t = group.items.shape[1]
        edges = _group_edges(mu, group, np.full(t - 1, 1 / (t - 1)))
        flat = edges.reshape(-1, t - 1, t, t)
        # The two opposite probit comparisons sum to one analytically.
        z = (
            np.zeros(edges.shape[:-3])
            if t == 2
            else _log_z_batch(flat, *_flat_layers(t)).reshape(edges.shape[:-3])
        )
        # Sparse indexing avoids multiplying a zero count by a tail log probability.
        observed = edges[
            ...,
            group.observed_block,
            group.observed_step,
            group.observed_source,
            group.observed_target,
        ]
        ll += np.sum(observed * group.observed_mass, axis=-1) - z @ group.weight
    return ll


def _centered_core_likelihood(
    data: _RankingData, anchor: _Float
) -> Callable[[_Float], _Float]:
    # At high counts, subtracting two complete log likelihoods loses the
    # variations that determine quadrature convergence. Center each edge first.
    references = []
    paths = _permutations(3)
    for group in data.groups:
        t = group.items.shape[1]
        denom = math.sqrt(2 / (t - 1))
        local = anchor[group.items]
        x0 = (local[:, None, :] - local[:, :, None]) / denom
        base = special.log_ndtr(x0)
        path_mass = None
        if t == 3:
            log_paths = (
                base[:, paths[:, 0], paths[:, 1]] + base[:, paths[:, 1], paths[:, 2]]
            )
            path_mass = log_paths - special.logsumexp(log_paths, axis=1, keepdims=True)
        references.append((group, denom, x0, base, path_mass))

    def evaluate(mu_delta: _Float) -> _Float:
        ll = np.zeros(len(mu_delta))
        for group, denom, x0, base, path_mass in references:
            local = mu_delta[:, group.items]
            dx = (local[..., None, :] - local[..., :, None]) / denom
            diff = special.log_ndtr(x0 + dx) - base
            # Integrate the inverse Mills ratio on short shifts to avoid
            # cancellation in the subtraction of log-CDFs.
            near = (np.abs(dx) < 0.05) & (dx != 0)
            if near.any():
                half = dx[near] / 2
                x = np.broadcast_to(x0, dx.shape)[near, None] + half[:, None] * (
                    1 + _GL4_X
                )
                mills = np.exp(
                    -(x**2) / 2 - math.log(2 * math.pi) / 2 - special.log_ndtr(x)
                )
                diff[near] = half * (mills @ _GL4_W)
            observed = diff[
                :, group.observed_block, group.observed_source, group.observed_target
            ]
            ll += observed @ group.observed_mass
            if path_mass is not None:
                change = (
                    diff[:, :, paths[:, 0], paths[:, 1]]
                    + diff[:, :, paths[:, 1], paths[:, 2]]
                )
                near_path = np.max(np.abs(change), axis=-1) < 0.1
                normalizer = special.logsumexp(path_mass + change, axis=-1)
                normalizer[near_path] = np.log1p(
                    np.sum(
                        np.broadcast_to(np.exp(path_mass), change.shape)[near_path]
                        * np.expm1(change[near_path]),
                        axis=-1,
                    )
                )
                ll -= normalizer @ group.weight
        return ll

    return evaluate


@dataclass
class BayesRankingResult:
    """Posterior summaries for aggregate or hierarchical Thurstonian ranking."""

    products: tuple[_Label, ...]
    reference: _Label
    dependency: str
    order: str
    engine: str
    sampler: str | None
    is_hierarchical: bool
    is_weighted_likelihood: bool
    product_summary: pd.DataFrame
    pairwise_summary: pd.DataFrame
    rank_probabilities: pd.DataFrame
    r_summary: pd.DataFrame | None
    correlation_matrix: _Float | None
    tau_mu_summary: pd.DataFrame | None
    subject_summary: pd.DataFrame | None
    predicted_probs: pd.DataFrame
    log_marginal_likelihood: float | None
    diagnostics: dict[str, Any]
    hdi_prob: float = 0.95
    has_soft_rankings: bool = False
    has_non_unit_weights: bool = False
    disconnected: bool = False

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the leading products and fitted intervals in plain English."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def summary(self) -> pd.DataFrame:
        """Return posterior product summaries on the requested reference scale."""
        return self.product_summary.copy()

    def plot(self) -> Any:
        """Return a forest plot of product locations and their HDIs."""
        import plotly.graph_objects as go

        tab = self.product_summary
        mean, low, high = tab["mean"], tab["hdi_low"], tab["hdi_high"]
        return go.Figure(
            go.Scatter(
                x=mean,
                y=tab["product"],
                mode="markers",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": high - mean,
                    "arrayminus": mean - low,
                },
            )
        ).update_layout(
            xaxis_title="Product location (d′ scale)", yaxis_title="Product"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert summaries to JSON-compatible records."""
        result = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "rank_probabilities":
                value = value.rename_axis("product").reset_index()
            if isinstance(value, pd.DataFrame):
                value = value.to_dict(orient="records")
            result[field.name] = _to_jsonable(value)
        return result

    def to_json(self, **kwargs: Any) -> str:
        """Serialize summaries to JSON."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_INDEX = np.polynomial.legendre.legvander(_GL_X, 15)
_GL_COEF = np.linalg.inv(_GL_INDEX)
_DENSE_X = np.linspace(-1, 1, 129)
_LIKELIHOOD_CUTS = np.array([0.0, 0.25, 1.0, 3.0, 7.0, 15.0])
_SIGNED_CUTS = np.r_[-_LIKELIHOOD_CUTS[:0:-1], _LIKELIHOOD_CUTS]
_DENSE_LEG = np.polynomial.legendre.legvander(_DENSE_X, 16)


_TRANSITION_OFFSETS = np.array([-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0])


def _merge_transition_points(points: _Float) -> _Float:
    ordered = np.sort(points.ravel())
    if ordered.size < 2:
        return ordered
    gap = 64 * np.finfo(float).eps * np.maximum(1.0, np.abs(ordered[1:]))
    return ordered[np.r_[True, np.diff(ordered) > gap]]


def _transition_cuts(
    max_weights: dict[int, float], scale: float, separated: bool
) -> tuple[_Float, _Float]:
    # A block of W observations changes sharply near a probit tail of mass 1/W.
    minimum = 50 if scale > 5 else 500 if separated else 10_000
    centers = np.asarray(
        [
            -float(special.ndtri(0.5 / weight)) * math.sqrt(2 / (size - 1))
            for size, weight in sorted(max_weights.items())
            if weight >= minimum
        ]
    )
    cuts = np.abs(centers[:, None] + _TRANSITION_OFFSETS)
    return _merge_transition_points(cuts), centers


def _integration_moments(nodes: _Float, weights: _Float) -> _Float:
    means = np.asarray(weights @ nodes)
    sd = np.asarray(np.sqrt(weights @ (nodes - means) ** 2))
    return np.concatenate((np.atleast_1d(means), np.atleast_1d(sd)))


def _outer_converged(
    log_integral: float,
    moments: _Float,
    ref_integral: float,
    ref_moments: _Float,
) -> bool:
    return abs(log_integral - ref_integral) <= 1e-7 and _moments_agree(
        moments, ref_moments, 1e-7
    )


def _moments_agree(moments: _Float, reference: _Float, tolerance: float) -> bool:
    deviations = np.abs(moments - reference).reshape(2, -1)
    sds = np.maximum(1.0, reference[reference.size // 2 :])
    return bool(np.all(deviations <= tolerance * sds))


def _panel_nodes(edges: _Float) -> tuple[_Float, _Float]:
    half = np.diff(edges) / 2
    center = edges[:-1] + half
    return center[:, None] + half[:, None] * _GL_X, half[:, None] * _GL_W


def _edges(
    lo: float, hi: float, mode: float, sd: float, extra: Sequence[float] = ()
) -> _Float:
    local = [mode + u * sd for u in (-7, -3, -1, 0, 1, 3, 7)]
    return np.unique([lo, hi, *(x for x in (*local, *extra) if lo < x < hi)])


def _bounded_edges(
    fn: Callable[[_Float], _Float],
    mode: float,
    spread: float,
    prior_sd: float,
    extra: Sequence[float],
    expansion: float,
    bounds: tuple[float, float] | None = None,
) -> _Float:
    if bounds is not None:
        return _edges(*bounds, mode, spread, extra)
    lo = min(mode - 12 * spread, -12 * prior_sd) * expansion
    hi = max(mode + 12 * spread, 12 * prior_sd) * expansion
    peak = float(fn(np.array([mode]))[0])
    for _ in range(12):
        ends = fn(np.array([lo, hi]))
        if max(ends) < peak - 40:
            return _edges(lo, hi, mode, spread, extra)
        if ends[0] >= peak - 40:
            lo -= hi - lo
        if ends[1] >= peak - 40:
            hi += hi - lo
    raise ValueError("Ranking quadrature tails did not converge")


def _subdivide(edges: _Float, refinement: int) -> _Float:
    if refinement == 1:
        return edges
    return np.unique(
        np.concatenate(
            [
                np.linspace(left, right, refinement + 1)
                for left, right in zip(edges[:-1], edges[1:], strict=True)
            ]
        )
    )


@dataclass
class _Marginal:
    nodes: _Float
    weights: _Float
    log_evidence: float
    grid: _Float
    pdf: _Float
    cdf: _Float

    def summary(self, prob: float) -> dict[str, float]:
        mean = float(self.nodes @ self.weights)
        sd = math.sqrt(float((self.nodes - mean) ** 2 @ self.weights))
        low, high = _hdi_from_grid(self.grid, self.pdf, self.cdf, prob)
        return {
            "mean": mean,
            "sd": sd,
            "median": float(_invert_cdf_hermite(0.5, self.grid, self.pdf, self.cdf)),
            "hdi_low": low,
            "hdi_high": high,
        }


def _make_marginal(edges: _Float, fn: Callable[[_Float], _Float]) -> _Marginal:
    nodes, weights = _panel_nodes(edges)
    logf = fn(nodes.ravel()).reshape(nodes.shape)
    peak = float(np.max(logf))
    if not math.isfinite(peak):
        raise ValueError("Ranking quadrature returned no finite posterior mass")
    centered = logf - peak
    integral = float(special.logsumexp(centered + np.log(weights)))
    posterior = np.exp(centered - integral)
    normalized = posterior * weights
    correction = float(normalized.sum())
    posterior /= correction
    normalized /= correction
    evidence = peak + integral
    # Integrate the polynomial interpolant independently in each GL panel. The
    # dense CDF preserves spectral panel accuracy for the Hermite HDI inversion.
    coefficients = posterior @ _GL_COEF.T
    antiderivative = np.polynomial.legendre.legint(coefficients, lbnd=-1, axis=1)
    dense_pdf = np.maximum(coefficients @ _DENSE_LEG[:, :16].T, 0)
    half = np.diff(edges) / 2
    mass = (posterior * weights).sum(axis=1)
    cumulative = np.r_[0.0, np.cumsum(mass)]
    partial = (antiderivative @ _DENSE_LEG.T) * half[:, None]
    grid = edges[:-1, None] + half[:, None] * (_DENSE_X + 1)
    cdf = np.clip(partial, 0, mass[:, None]) + cumulative[:-1, None]
    flat_x = np.r_[grid[:, :-1].ravel(), edges[-1]]
    flat_pdf = np.r_[dense_pdf[:, :-1].ravel(), dense_pdf[-1, -1]]
    flat_cdf = np.maximum.accumulate(np.r_[cdf[:, :-1].ravel(), 1.0])
    keep = np.r_[True, np.diff(flat_x) > 0.0]
    return _Marginal(
        nodes.ravel(),
        normalized.ravel(),
        evidence,
        flat_x[keep],
        flat_pdf[keep],
        flat_cdf[keep],
    )


def _m2_marginal(
    a: float,
    b: float,
    scale: float,
    delta: float | None,
    *,
    bounds: tuple[float, float] | None = None,
    refinement: int = 1,
    expansion: float = 1.0,
) -> _Marginal:
    root2 = math.sqrt(2)
    log_prior = math.log(scale) + math.log(2 * math.pi) / 2

    def log_density(x: _Float) -> _Float:
        d = x / root2
        return np.asarray(
            -log_prior
            - (x / scale) ** 2 / 2
            + a * special.log_ndtr(d)
            + b * special.log_ndtr(-d)
        )

    def gradient(x: float) -> float:
        d = x / root2
        c = -d * d / 2 - math.log(2 * math.pi) / 2
        return float(
            -(x / scale) / scale
            + (
                a * math.exp(c - special.log_ndtr(d))
                - b * math.exp(c - special.log_ndtr(-d))
            )
            / root2
        )

    span = min(16.0, 4 * scale)
    while gradient(-span) < 0 or gradient(span) > 0:
        span *= 2
        if not math.isfinite(span):
            raise ValueError("Could not bracket the signed ranking mode")
    mode = float(optimize.brentq(gradient, -span, span, xtol=min(5e-15, scale * 1e-12)))
    step = min(scale, max(abs(mode), 1.0) * 1e-4)
    curvature = (gradient(mode - step) - gradient(mode + step)) / (2 * step)
    spread = 1 / math.sqrt(curvature)
    peak = float(log_density(np.array([mode]))[0])

    def centered(x: _Float) -> _Float:
        out = log_density(x) - peak
        if a + b >= 1e7:
            nearby = np.abs(x - mode) < 0.05
            # Integrate the score near the mode so large counts do not round
            # away the local log-density differences.
            half = (x[nearby] - mode) / 2
            t = (mode + half[:, None] * (1 + _GL_X)) / root2
            phi = -t * t / 2 - math.log(2 * math.pi) / 2
            score = (
                a * np.exp(phi - special.log_ndtr(t))
                - b * np.exp(phi - special.log_ndtr(-t))
            ) / root2 - (t * root2 / scale) / scale
            out[nearby] = half * (score @ _GL_W)
        return out

    transitions = list(_SIGNED_CUTS)
    for weight, direction in ((a, 1), (b, -1)):
        if weight >= 25:
            cliff = -direction * root2 * float(special.ndtri(0.5 / weight))
            transitions.extend(cliff + _TRANSITION_OFFSETS)
    prior_knots = scale * np.array(
        [-8, -4, -2, -1, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1, 2, 4, 8]
    )
    extra = [*prior_knots, *_merge_transition_points(np.asarray(transitions))]
    if delta is not None:
        extra.extend([-delta, delta])
    edges = _bounded_edges(centered, mode, spread, scale, extra, expansion, bounds)
    result = _make_marginal(_subdivide(edges, refinement), centered)
    if refinement == 1:
        for n in (2, 4, 8):
            fine = _make_marginal(_subdivide(edges, n), centered)
            u = float(result.nodes @ result.weights)
            v = float(fine.nodes @ fine.weights)
            sd = math.sqrt(float((fine.nodes - v) ** 2 @ fine.weights))
            old_sd = math.sqrt(float((result.nodes - u) ** 2 @ result.weights))
            # centered() uses the same peak for both grids. Compare the
            # log-integrals on that scale before restoring the log-density peak.
            log_integral_error = abs(result.log_evidence - fine.log_evidence)
            if log_integral_error <= 1e-8 and max(
                abs(u - v), abs(old_sd - sd)
            ) <= 1e-10 * max(1.0, sd):
                break
            result = fine
        else:
            raise ValueError("M=2 ranking quadrature did not converge")
    result.log_evidence += peak
    return result


def _mode_cov(fn: Callable[[_Float], _Float], sd: float) -> tuple[_Float, _Float]:
    def objective(z: _Float) -> float:
        return -float(fn(z[None, :])[0])

    opt = optimize.minimize(
        objective, np.zeros(2), method="BFGS", options={"gtol": 1e-7}
    )
    mode = np.asarray(opt.x, dtype=np.float64)
    cov = _mode_covariance(fn, sd, mode)
    if np.linalg.norm(mode) < 1e-7 * min(1.0, sd):
        mode = np.zeros(2)
    return mode, cov


def _mode_covariance(fn: Callable[[_Float], _Float], sd: float, mode: _Float) -> _Float:
    def objective(z: _Float) -> float:
        return -float(fn(z[None, :])[0])

    h = min(1e-4, sd * 1e-3)
    a, b = np.eye(2) * h
    center = objective(mode)
    cross = (
        objective(mode + a + b)
        + objective(mode - a - b)
        - objective(mode + a - b)
        - objective(mode - a + b)
    ) / (4 * h * h)
    hessian = np.array(
        [
            [(objective(mode + a) + objective(mode - a) - 2 * center) / h**2, cross],
            [cross, (objective(mode + b) + objective(mode - b) - 2 * center) / h**2],
        ]
    )
    eigenvalues, vectors = np.linalg.eigh(hessian)
    return np.asarray((vectors / np.maximum(eigenvalues, 0.01 / sd**2)) @ vectors.T)


def _local_quadrature_cov(
    posterior: Callable[[_Float], _Float], mode: _Float, cov: _Float
) -> _Float:
    # Heavy, symmetric ranking counts can leave quartic directions whose local
    # width is poorly described by a Hessian. Measure the drop along each axis.
    eig, axes = np.linalg.eigh(cov)
    scales = np.sqrt(eig)
    for i, axis in enumerate(axes.T):

        def drop(distance: float) -> float:
            points = mode + np.array([-distance, distance])[:, None] * axis
            return float(max(posterior(points))) + 0.5

        right = float(scales[i])
        for _ in range(20):
            if drop(right) <= 0:
                scales[i] = optimize.brentq(drop, 0.0, right, xtol=right * 1e-10)
                break
            right *= 2
    return np.asarray((axes * scales**2) @ axes.T)


def _axis_marginal(
    posterior: Callable[[_Float], _Float],
    mode: _Float,
    cov: _Float,
    contrast: _Float,
    prior_sd: float,
    delta: float | None,
    refinement: int,
    expansion: float,
    q: _Float,
    transition_cuts: _Float | None = None,
    transition_centers: _Float | None = None,
    *,
    check_outer: bool = True,
) -> _Marginal:
    norm = float(np.linalg.norm(contrast))
    e1 = contrast / norm
    e2 = np.array([-e1[1], e1[0]])
    y0 = float(contrast @ mode)
    v0 = float(e2 @ mode)
    yvar = float(contrast @ cov @ contrast)
    coupling = float(e2 @ cov @ contrast) / yvar
    vsd = math.sqrt(max(float(e2 @ cov @ e2) - coupling**2 * yvar, 1e-14 * prior_sd**2))
    ysd = math.sqrt(yvar)
    prior_knots = (
        np.array([-12, -8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8, 12]) * prior_sd
    )

    lines = q[[1, 2, 2]] - q[[0, 0, 1]]
    slopes = lines @ e2
    active = np.abs(slopes) > 1e-12
    crossings = -(lines[active] @ e1) / (norm * slopes[active])
    cuts_at_transition = np.empty(0) if transition_cuts is None else transition_cuts
    signed = np.r_[-cuts_at_transition, cuts_at_transition]
    transition_offsets = signed / np.abs(slopes[active, None])
    offsets = np.asarray([-12, -7, -3, -1, 0, 1, 3, 7, 12]) * vsd

    def log_density(y: _Float) -> _Float:
        result = []
        for low in range(0, y.size, 32):
            yy = y[low : low + 32]
            origins = (yy / norm)[:, None] * e1
            centers = v0 + coupling * (yy - y0)
            intersections = yy[:, None] * crossings
            transition = intersections[:, :, None] + np.concatenate(
                (
                    np.broadcast_to(_SIGNED_CUTS, (len(crossings), len(_SIGNED_CUTS))),
                    transition_offsets,
                ),
                axis=1,
            )
            knots = np.concatenate(
                (
                    centers[:, None] + offsets,
                    np.broadcast_to(prior_knots, (yy.size, prior_knots.size)),
                    transition.reshape(yy.size, -1),
                ),
                axis=1,
            )
            halfwidth = max(12 * vsd, 12 * prior_sd) * expansion
            lo = -halfwidth + np.minimum(centers, 0)
            hi = halfwidth + np.maximum(centers, 0)
            probes = np.c_[
                centers,
                np.zeros_like(centers),
                np.clip(knots, lo[:, None], hi[:, None]),
            ]
            peak = posterior(
                (origins[:, None, :] + probes[..., None] * e2).reshape(-1, 2)
            )
            peak = peak.reshape(yy.size, -1).max(axis=1)
            for _ in range(12):
                tails = posterior(
                    (origins[:, None, :] + np.c_[lo, hi][..., None] * e2).reshape(-1, 2)
                ).reshape(-1, 2)
                peak = np.maximum(peak, tails.max(axis=1))
                extend = tails - peak[:, None] >= -40
                if not extend.any():
                    break
                width = hi - lo
                lo -= width * extend[:, 0]
                hi += width * extend[:, 1]
            else:
                raise ValueError("Ranking marginal inner tails did not converge")
            cuts = np.c_[lo, np.clip(knots, lo[:, None], hi[:, None]), hi]
            v, weights = _slice_nodes(cuts, refinement)
            post = posterior((origins[:, None, :] + v[..., None] * e2).reshape(-1, 2))
            post = post.reshape(v.shape)
            peak = post.max(axis=1)
            with np.errstate(divide="ignore"):
                result.append(
                    peak
                    + special.logsumexp(post - peak[:, None] + np.log(weights), axis=1)
                    - math.log(norm)
                )
        return np.concatenate(result)

    narrow = math.sqrt(float(np.linalg.eigvalsh(cov)[0]))
    extra = [
        *(norm * narrow * np.array([-7, -3, -1, 0, 1, 3, 7])),
        *(norm * prior_knots),
        *(norm * _SIGNED_CUTS),
        *(norm / math.sqrt(2) * signed),
    ]
    if transition_centers is not None and transition_centers.size:
        # A slice changes where two comparison transitions cross. Their
        # projections include sums of adjacent gaps in separated full rankings.
        levels = np.r_[-transition_centers, 0.0, transition_centers]
        projections = []
        for i, j in itertools.combinations(range(3), 2):
            coeff = np.linalg.solve(lines[[i, j]].T, contrast)
            projections.append(
                np.add.outer(coeff[0] * levels, coeff[1] * levels).ravel()
            )
        extra.extend(_merge_transition_points(np.concatenate(projections)))
    if delta is not None:
        extra.extend([-delta, delta])
    edges = _bounded_edges(log_density, y0, ysd, norm * prior_sd, extra, expansion)
    result = _make_marginal(_subdivide(edges, refinement), log_density)
    if refinement > 1 or not check_outer:
        return result
    moments = _integration_moments(result.nodes, result.weights)
    for n in (2, 4, 8, 16):
        fine = _make_marginal(_subdivide(edges, n), log_density)
        ref = _integration_moments(fine.nodes, fine.weights)
        if _outer_converged(result.log_evidence, moments, fine.log_evidence, ref):
            return result
        result, moments = fine, ref
    raise ValueError("M=3 ranking marginal outer panels did not converge")


def _slice_nodes(cuts: _Float, refinement: int) -> tuple[_Float, _Float]:
    cuts.sort(axis=1)
    width = np.diff(cuts, axis=1) / refinement
    offsets = np.arange(refinement)[:, None] + (1 + _GL_X) / 2
    nodes = cuts[:, :-1, None, None] + width[:, :, None, None] * offsets
    weights = np.broadcast_to(width[:, :, None, None] * _GL_W / 2, nodes.shape)
    return nodes.reshape(len(cuts), -1), weights.reshape(len(cuts), -1)


def _cones(
    posterior: Callable[[_Float], _Float],
    mode: _Float,
    cov: _Float,
    data: _RankingData,
    scale: float,
    refinement: int,
    expansion: float,
    transition_cuts: _Float,
    transition_centers: _Float,
    *,
    check_outer: bool = True,
) -> tuple[_Float, _Float, _Int, float]:
    prior = np.array([0, 0.05, 0.25, 0.75, 2, 4.5, 9, 16]) * scale / 2.5
    upper = max(16 * scale, 25.0, 2 * np.max(np.abs(data.q @ mode))) * expansion
    # In coordinates (s, a), the ordered locations are
    # (-(s+a), 2a-s, 2s-a)/3 and the Helmert Jacobian is 1/sqrt(3).
    transform = np.array([[-1.0, -1.0], [-1.0, 2.0], [2.0, -1.0]]) / 3
    likelihood_cuts = _merge_transition_points(np.r_[_LIKELIHOOD_CUTS, transition_cuts])
    narrow = math.sqrt(2 * float(np.linalg.eigvalsh(cov)[0]))
    corner_cuts = narrow * np.array([1, 3, 7, 12])
    center_sums = np.asarray(
        [
            a + b
            for a, b in itertools.combinations_with_replacement(transition_centers, 2)
        ]
    )
    crossing_cuts = _merge_transition_points(center_sums[:, None] + _TRANSITION_OFFSETS)
    peak = float(posterior(mode[None, :])[0])

    def integrate(outer_refinement: int) -> tuple[_Float, _Float, _Int, float]:
        powers, points, ranks = [], [], []
        for order in _permutations(3):
            basis = data.q[order]
            coordinate = np.vstack((basis[2] - basis[0], basis[1] - basis[0]))
            loc = coordinate @ mode
            sigma = coordinate @ cov @ coordinate.T
            slope = sigma[1, 0] / sigma[0, 0]
            outer_sd = math.sqrt(sigma[0, 0])
            inner_sd = math.sqrt(
                max(sigma[1, 1] - slope**2 * sigma[0, 0], 1e-14 * scale**2)
            )
            mapping = transform.T @ basis
            offsets = np.array([-7, -3, -1, 0, 1, 3, 7]) * inner_sd

            def slice_nodes(gap: _Float) -> tuple[_Float, _Float]:
                gap = gap[:, None]
                center = np.clip(loc[1] + slope * (gap - loc[0]), 0, gap)
                cuts = np.c_[
                    gap * 0,
                    gap,
                    center + offsets,
                    np.broadcast_to(likelihood_cuts, (len(gap), len(likelihood_cuts))),
                    gap - likelihood_cuts,
                ]
                return _slice_nodes(np.clip(cuts, 0, gap), refinement)

            right = upper
            for _ in range(12):
                v, _ = slice_nodes(np.array([right]))
                boundary = np.c_[np.full(v.size, right), v.ravel()] @ mapping
                if np.max(posterior(boundary)) < peak - 40:
                    break
                right *= 2
            else:
                raise ValueError("Ranking cone quadrature tails did not converge")
            # The conditional ridge can enter the cone through either short gap.
            short = np.vstack((coordinate[1], coordinate[0] - coordinate[1]))
            short_sd = np.sqrt(np.diag(short @ cov @ short.T))
            knots = [*prior, *likelihood_cuts, *corner_cuts, *crossing_cuts]
            for center, sd in zip(short @ mode, short_sd, strict=True):
                knots.extend(abs(center) + sd * np.array([-7, -3, -1, 0, 1, 3, 7]))
            cuts = _subdivide(
                _edges(0.0, right, max(0.0, loc[0]), outer_sd, knots), outer_refinement
            )
            s_nodes, s_weights = _panel_nodes(cuts)
            gap = s_nodes.ravel()
            a, a_weights = slice_nodes(gap)
            mask = a_weights > 0
            coords = np.c_[np.broadcast_to(gap[:, None], a.shape)[mask], a[mask]]
            z = coords @ mapping
            weights = (s_weights.ravel()[:, None] * a_weights)[mask]
            powers.append((posterior(z) - peak) + np.log(weights) - math.log(3) / 2)
            points.append(z @ data.q.T)
            ranks.append(np.broadcast_to(order[::-1], (len(z), 3)))
        log_mass = np.concatenate(powers)
        evidence = float(special.logsumexp(log_mass))
        weights = np.exp(log_mass - evidence)
        weights /= weights.sum()
        return np.concatenate(points), weights, np.concatenate(ranks), evidence

    values, weights, ranks, integral = integrate(refinement)
    if refinement == 1 and check_outer:
        moments = _integration_moments(values, weights)
        for n in (2, 4, 8, 16):
            fine_values, fine_weights, fine_ranks, fine_integral = integrate(n)
            ref = _integration_moments(fine_values, fine_weights)
            if _outer_converged(integral, moments, fine_integral, ref):
                break
            values, weights, ranks, integral = (
                fine_values,
                fine_weights,
                fine_ranks,
                fine_integral,
            )
            moments = ref
        else:
            raise ValueError("M=3 ranking cone outer panels did not converge")
    return values, weights, ranks, peak + integral


def _prediction(
    values: _Float,
    weights: _Float,
    data: _RankingData,
    delta: _Float | None,
) -> pd.DataFrame:
    frames = []
    for block in data.blocks:
        t = len(block)
        if t > 8:
            continue
        paths = _permutations(t)
        mean = np.zeros(len(paths))
        chunk = max(1, 180_000 // (len(paths) * (t - 1)))
        for start in range(0, len(values), chunk):
            sl = slice(start, start + chunk)
            steps = np.full(t - 1, 1 / (t - 1)) if delta is None else delta[sl]
            edges = _edge_logs(values[sl][:, block], steps)
            lps = edges[:, np.arange(t - 1), paths[:, :-1], paths[:, 1:]].sum(axis=-1)
            probability = np.exp(lps - special.logsumexp(lps, axis=1, keepdims=True))
            mean += weights[sl] @ probability
        labels = tuple(data.products[i] for i in block)
        display = paths if data.order == "low_to_high" else paths[:, ::-1]
        frames.append(
            pd.DataFrame(
                {
                    "block": [labels] * len(paths),
                    "permutation": [tuple(labels[i] for i in path) for path in display],
                    "probability": mean / mean.sum(),
                }
            )
        )
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["block", "permutation", "probability"])
    )


def _summary_samples(values: _Float, prob: float) -> dict[str, float]:
    low, high = _hdi_from_samples(values, prob)
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "median": float(np.median(values)),
        "hdi_low": low,
        "hdi_high": high,
    }


def _report(
    data: _RankingData,
    values: _Float,
    weights: _Float,
    ranks: _Int,
    delta: float | None,
    prob: float,
    *,
    engine: str,
    sampler: str | None = None,
    evidence: float | None = None,
    marginal: Callable[[_Float], _Marginal] | None = None,
    diagnostics: dict[str, Any] | None = None,
    steps: _Float | None = None,
    tau: _Float | None = None,
    subject_values: _Float | None = None,
) -> BayesRankingResult:
    m = len(data.products)
    basis = np.eye(m)
    ranked = np.empty((m, m))
    for i in range(m):
        ranked[i] = np.sum((ranks == i) * weights[:, None], axis=0)
    ranked /= ranked.sum(axis=1, keepdims=True)

    def summarize(c: _Float) -> tuple[dict[str, float], _Float, _Float]:
        if not c.any():
            return (
                dict.fromkeys(["mean", "sd", "median", "hdi_low", "hdi_high"], 0.0),
                np.zeros(1),
                np.ones(1),
            )
        if marginal is not None:
            dist = marginal(c)
            return dist.summary(prob), dist.nodes, dist.weights
        contrast = values @ c
        return _summary_samples(contrast, prob), contrast, weights

    reported = basis if data.ref is None else basis - basis[data.ref]
    products = [
        {"product": label, **summarize(reported[i])[0], "prob_best": ranked[i, 0]}
        for i, label in enumerate(data.products)
    ]
    pairs = []
    for a, b in itertools.combinations(range(m), 2):
        stats, samples, mass = summarize(basis[a] - basis[b])
        row = {
            "product_a": data.products[a],
            "product_b": data.products[b],
            **stats,
            "prob_greater": float(np.sum(mass[samples > 0])),
        }
        if delta is not None:
            similar = float(np.sum(mass[np.abs(samples) <= delta]))
            far = np.abs(samples) > delta
            row.update(prob_similar=similar, prob_different=float(np.sum(mass[far])))
        pairs.append(row)
    sizes = {group.items.shape[1] for group in data.groups}
    r_summary = None
    correlation = None
    if len(sizes) == 1:
        t = sizes.pop()
        increments = np.full((1, t - 1), 1 / (t - 1)) if steps is None else steps
        thresholds = np.column_stack(
            (np.zeros(len(increments)), np.cumsum(increments, axis=1))
        )
        thresholds[:, -1] = 1.0
        items = [(f"r_{i + 1}", col) for i, col in enumerate(thresholds.T)]
        items += [(f"delta_{i + 1}", col) for i, col in enumerate(increments.T)]
        r_summary = pd.DataFrame(
            [
                {
                    "parameter": name,
                    **(
                        _summary_samples(col, prob)
                        if np.any(col != col[0])
                        else {
                            "mean": col[0],
                            "sd": 0.0,
                            "median": col[0],
                            "hdi_low": col[0],
                            "hdi_high": col[0],
                        }
                    ),
                }
                for name, col in items
            ]
        )
        r_mean = thresholds.mean(axis=0)
        correlation = 1 - np.abs(r_mean[:, None] - r_mean[None, :])
    tau_summary = None if tau is None else pd.DataFrame([_summary_samples(tau, prob)])
    subject_summary = None
    if subject_values is not None:
        outcome = subject_values @ reported.T
        subject_summary = pd.DataFrame(
            [
                {
                    "subject_id": subject,
                    "product": product,
                    **_summary_samples(outcome[:, j, i], prob),
                }
                for j, subject in enumerate(data.subjects)
                for i, product in enumerate(data.products)
            ]
        )
    return BayesRankingResult(
        data.products,
        "mean" if data.ref is None else data.products[data.ref],
        data.dependency,
        data.order,
        engine,
        sampler,
        data.hierarchical,
        data.weighted,
        pd.DataFrame(products),
        pd.DataFrame(pairs),
        pd.DataFrame(
            ranked, index=pd.Index(data.products), columns=np.arange(1, m + 1)
        ),
        r_summary,
        correlation,
        tau_summary,
        subject_summary,
        _prediction(values, weights, data, steps),
        evidence,
        diagnostics or {},
        hdi_prob=prob,
        has_soft_rankings=data.has_soft_rankings,
        has_non_unit_weights=data.has_non_unit_weights,
        disconnected=data.disconnected,
    )


def _base_geometry_agrees(
    values: _Float,
    weights: _Float,
    evidence: float,
    marginal: Callable[[_Float], _Marginal],
    centered_reference: bool,
) -> bool:
    basis = np.eye(3)
    pairs = [basis[i] - basis[j] for i, j in itertools.combinations(range(3), 2)]
    contrasts = pairs + list(basis) if centered_reference else pairs
    for contrast in contrasts:
        axis = marginal(contrast)
        projection = values @ contrast
        cone_moments = _integration_moments(projection, weights)
        axis_moments = _integration_moments(axis.nodes, axis.weights)
        cone_positive = weights[projection > 0].sum() if (contrast < 0).any() else 0.0
        axis_positive = (
            axis.weights[axis.nodes > 0].sum() if (contrast < 0).any() else 0.0
        )
        if (
            abs(evidence - axis.log_evidence) > 1e-8
            or not _moments_agree(cone_moments, axis_moments, 1e-8)
            or abs(cone_positive - axis_positive) > 1e-8
        ):
            return False
    return True


def _fit_quadrature(
    data: _RankingData,
    scale: float,
    delta: float | None,
    prob: float,
    *,
    refinement: int = 1,
    expansion: float = 1.0,
) -> BayesRankingResult:
    if not 1e-100 <= scale <= 1e12:
        raise ValueError("Prior scale is outside the resolved ranking quadrature range")
    m = len(data.products)
    marginal: Callable[[_Float], _Marginal]
    if m == 2:
        g = data.groups[0]
        a = float(g.observed_mass[g.observed_source == 0].sum())
        b = float(g.observed_mass[g.observed_source == 1].sum())
        dist = _m2_marginal(
            a, b, scale, delta, refinement=refinement, expansion=expansion
        )
        values = np.column_stack((-dist.nodes, dist.nodes)) / 2
        weights = dist.weights
        ranks = np.argsort(-values, axis=1)
        evidence = dist.log_evidence

        def signed_marginal(c: _Float) -> _Marginal:
            factor = float((c[1] - c[0]) / 2)
            if factor > 0:
                return _Marginal(
                    factor * dist.nodes,
                    dist.weights,
                    evidence,
                    factor * dist.grid,
                    dist.pdf / factor,
                    dist.cdf,
                )
            return _Marginal(
                factor * dist.nodes,
                dist.weights,
                evidence,
                factor * dist.grid[::-1],
                dist.pdf[::-1] / -factor,
                1 - dist.cdf[::-1],
            )

        marginal = signed_marginal
    else:
        pconst = math.log(math.pi) + 2 * math.log(scale)

        def posterior(z: _Float) -> _Float:
            return (
                _core_log_likelihood(z @ data.q.T, data)
                - pconst
                - np.sum((z / scale) ** 2, axis=1)
            )

        prior_sd = scale / math.sqrt(2)
        mode, cov = _mode_cov(posterior, prior_sd)
        total_weight = math.fsum(
            float(weight) for group in data.groups for weight in group.weight
        )
        max_weights = {
            group.items.shape[1]: float(np.max(group.weight)) for group in data.groups
        }
        peak = float(posterior(mode[None, :])[0])

        if total_weight >= 1e7 and peak < -1e7:

            def center_at(anchor: _Float) -> Callable[[_Float], _Float]:
                ll_difference = _centered_core_likelihood(data, anchor @ data.q.T)

                def centered_density(z: _Float) -> _Float:
                    dz = z - anchor
                    prior_difference = np.sum(
                        (dz / scale) * ((z + anchor) / scale), axis=1
                    )
                    return ll_difference(dz @ data.q.T) - prior_difference

                return centered_density

            initial_centered = center_at(mode)
            polished = optimize.minimize(
                lambda z: -float(initial_centered(z[None, :])[0]),
                mode,
                method="BFGS",
                options={"eps": 1e-8, "gtol": 1e-10},
            )
            # A narrow ridge can trigger BFGS's precision-loss flag at a usable mode.
            gain = float(initial_centered(polished.x[None, :])[0])
            if math.isfinite(gain) and gain >= 0:
                mode = np.asarray(polished.x)
                peak += gain
            centered = center_at(mode)
            cov = _mode_covariance(centered, prior_sd, mode)
        else:

            def centered(z: _Float) -> _Float:
                return posterior(z) - peak

        separated = bool(np.max(np.abs(data.q @ mode)) > 3.0)
        transition_cuts, transition_centers = _transition_cuts(
            max_weights, scale, separated
        )
        wide_or_separated = scale > 5 or separated
        if total_weight >= 1e5:
            cov = _local_quadrature_cov(centered, mode, cov)

        def geometry(
            check_outer: bool,
        ) -> tuple[_Float, _Float, _Int, float, Callable[[_Float], _Marginal]]:
            values, weights, ranks, evidence = _cones(
                centered,
                mode,
                cov,
                data,
                scale,
                refinement,
                expansion,
                transition_cuts,
                transition_centers,
                check_outer=check_outer,
            )
            marginals: dict[tuple[float, ...], _Marginal] = {}

            def axis(c: _Float) -> _Marginal:
                key = tuple(c)
                if key in marginals:
                    return marginals[key]
                opposite = marginals.get(tuple(-c))
                if opposite is not None:
                    # A signed contrast and its negation share the same integral.
                    marginals[key] = _Marginal(
                        -opposite.nodes,
                        opposite.weights,
                        opposite.log_evidence,
                        -opposite.grid[::-1],
                        opposite.pdf[::-1],
                        1 - opposite.cdf[::-1],
                    )
                else:
                    marginals[key] = _axis_marginal(
                        centered,
                        mode,
                        cov,
                        c @ data.q,
                        prior_sd,
                        delta,
                        refinement,
                        expansion,
                        data.q,
                        transition_cuts,
                        transition_centers,
                        check_outer=check_outer,
                    )
                return marginals[key]

            return values, weights, ranks, evidence, axis

        # Ordinary grids are usually already resolved. Compare independent
        # integrations before paying for another full set of posterior calls.
        check_outer = bool(wide_or_separated or transition_centers.size)
        values, weights, ranks, evidence, marginal = geometry(check_outer)
        if (
            refinement == 1
            and not check_outer
            and not _base_geometry_agrees(
                values, weights, evidence, marginal, data.ref is None
            )
        ):
            values, weights, ranks, evidence, marginal = geometry(True)
        evidence += peak

    return _report(
        data,
        values,
        weights,
        ranks,
        delta,
        prob,
        engine="quadrature",
        evidence=evidence,
        marginal=marginal,
    )


@dataclass(frozen=True)
class _Sampling:
    chains: int
    tune: int
    draws: int
    target_accept: float
    random_seed: int | None
    cores: int | None


def _fit(
    data: _RankingData,
    scale_prior: Prior | None,
    sigma_prior: Prior | None,
    r_concentration: float,
    delta: float | None,
    hdi_prob: float,
    backend: str,
    sampler: str | None,
    sampling: _Sampling,
) -> BayesRankingResult:
    prior = Prior.normal(0.0, 2.5) if scale_prior is None else scale_prior
    if not isinstance(prior, Prior) or prior.family != "normal" or prior.loc != 0:
        raise ValueError("The contrast prior must be Normal(0, positive scale)")
    sigma_prior = Prior.half_normal(0.5) if sigma_prior is None else sigma_prior
    if (
        not isinstance(sigma_prior, Prior)
        or sigma_prior.family != "half_normal"
        or sigma_prior.loc != 0
    ):
        raise ValueError("sigma_prior must be HalfNormal(positive scale)")
    if (
        isinstance(r_concentration, (bool, np.bool_))
        or not math.isfinite(r_concentration)
        or r_concentration <= 0
    ):
        raise ValueError("r_concentration must be positive and finite")
    if delta is not None and (
        isinstance(delta, (bool, np.bool_)) or not math.isfinite(delta) or delta <= 0
    ):
        raise ValueError("delta must be positive and finite")
    if not 0 < hdi_prob < 1:
        raise ValueError("hdi_prob must be strictly between zero and one")
    if isinstance(sampling.cores, (bool, np.bool_)):
        raise ValueError("cores must be an integer")
    engine = backend.strip().lower()
    quadrature = (
        not data.hierarchical
        and data.dependency == "equal"
        and len(data.products) in (2, 3)
    )
    if engine == "auto":
        if sampler is not None and sampler.strip().lower() == "nuts":
            engine = "numpyro"
        elif quadrature:
            engine = "quadrature"
        else:
            deps = (
                "pymc",
                "arviz",
                "nutpie"
                if sampler is None or sampler.strip().lower() == "nutpie"
                else "numpyro",
            )
            engine = (
                "pymc"
                if all(importlib.util.find_spec(dep) is not None for dep in deps)
                else "numpyro"
            )
    if engine == "quadrature":
        if not quadrature:
            raise ValueError(
                "Quadrature requires an aggregate equal-dependency fit "
                "with 2 or 3 products"
            )
        if sampler is not None:
            raise ValueError("sampler is available only for MCMC")
        return _fit_quadrature(data, prior.scale, delta, hdi_prob)
    if (
        any(
            isinstance(x, bool) or not isinstance(x, Integral)
            for x in (sampling.chains, sampling.tune, sampling.draws)
        )
        or sampling.chains < 1
        or sampling.tune < 0
        or sampling.draws < 2
        or not 0 < sampling.target_accept < 1
        or (
            sampling.cores is not None
            and (not isinstance(sampling.cores, Integral) or sampling.cores < 1)
        )
    ):
        raise ValueError("Invalid MCMC chains, tune, draws, target_accept, or cores")
    module = load_backend(engine, sampler=sampler)
    runner = (
        module.fit_hierarchical_ranking if data.hierarchical else module.fit_ranking
    )
    result: BayesRankingResult = runner(
        data=data,
        scale=prior.scale,
        sigma_scale=sigma_prior.scale,
        concentration=r_concentration,
        delta=delta,
        prob=hdi_prob,
        sampler=sampler,
        sampling=sampling,
    )
    return result


def ranking_bayes(
    rankings: Any = None,
    *,
    counts: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    reference: _Label | None = None,
    dependency: str = "equal",
    order: str = "low_to_high",
    dprime_prior: Prior | None = None,
    r_concentration: float = 2.0,
    delta: float | None = None,
    hdi_prob: float = 0.95,
    backend: str = "auto",
    sampler: str | None = None,
    chains: int = 4,
    tune: int = 1000,
    draws: int = 2000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    cores: int | None = None,
) -> BayesRankingResult:
    """Fit aggregate hard, soft, or combined Thurstonian ranking observations.

    With the native NumPyro backend, ``diagnostics["sample_sec"]`` includes the
    JAX JIT compilation performed during the sampling run.
    """
    data = _prepare(
        rankings, counts, weights, soft_pmfs, products, reference, dependency, order
    )
    return _fit(
        data,
        dprime_prior,
        None,
        r_concentration,
        delta,
        hdi_prob,
        backend,
        sampler,
        _Sampling(chains, tune, draws, target_accept, random_seed, cores),
    )


def hierarchical_ranking_bayes(
    rankings: Any = None,
    *,
    subject_id: Any = None,
    counts: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    reference: _Label | None = None,
    dependency: str = "equal",
    order: str = "low_to_high",
    mu_prior: Prior | None = None,
    sigma_prior: Prior | None = None,
    r_concentration: float = 2.0,
    delta: float | None = None,
    hdi_prob: float = 0.95,
    backend: str = "pymc",
    sampler: str | None = None,
    chains: int = 4,
    tune: int = 1000,
    draws: int = 2000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    cores: int | None = None,
) -> BayesRankingResult:
    """Fit population locations and isotropic subject variation on the d′ scale.

    With the native NumPyro backend, ``diagnostics["sample_sec"]`` includes the
    JAX JIT compilation performed during the sampling run.
    """
    data = _prepare(
        rankings,
        counts,
        weights,
        soft_pmfs,
        products,
        reference,
        dependency,
        order,
        hierarchical=True,
        subject_id=subject_id,
    )
    return _fit(
        data,
        mu_prior,
        sigma_prior,
        r_concentration,
        delta,
        hdi_prob,
        backend,
        sampler,
        _Sampling(chains, tune, draws, target_accept, random_seed, cores),
    )


def ennis2013_table3() -> dict[str, Any]:
    """Return the 1,000 rankings in Ennis & Ennis (2013), Table 3."""
    products = ("1", "2", "3", "4")
    return {
        "rankings": list(itertools.permutations(products))[::-1],
        "counts": [
            22,
            25,
            18,
            32,
            21,
            32,
            24,
            25,
            19,
            50,
            23,
            54,
            29,
            37,
            27,
            55,
            52,
            78,
            42,
            50,
            43,
            77,
            68,
            97,
        ],
        "products": products,
        "order": "low_to_high",
        "source": "Ennis & Ennis (2013), Table 3, p. 141",
    }


def mckeon_gifts() -> dict[str, Any]:
    """Return the 178 single-gift rankings in Ennis & Ennis (2013), Table 4c."""
    products = ("1", "2", "3", "4")
    return {
        "rankings": [path[::-1] for path in itertools.permutations(products)],
        "counts": [
            13,
            3,
            10,
            7,
            5,
            4,
            14,
            9,
            15,
            13,
            2,
            5,
            4,
            4,
            7,
            9,
            8,
            9,
            6,
            6,
            4,
            10,
            4,
            7,
        ],
        "products": products,
        "order": "low_to_high",
        "source": "Ennis & Ennis (2013), Table 4c, pp. 142–143",
    }


@njit(cache=True)
def _ranking_edge_marginals(
    edges: _Float, ends: _Int, parents: _Int, sources: _Int, targets: _Int
) -> tuple[float, _Float]:
    """Differentiate the forward log-sum recursion in reverse order."""
    forward = np.zeros(ends[-1])
    cursor = 0
    for step in range(len(ends) - 1):
        for state in range(ends[step], ends[step + 1]):
            scores = np.empty(step + 1)
            for j in range(step + 1):
                k = cursor + j
                scores[j] = forward[parents[k]] + edges[step, sources[k], targets[k]]
            peak = np.max(scores)
            forward[state] = peak + np.log(np.sum(np.exp(scores - peak)))
            cursor += step + 1
    final = forward[ends[-2] :]
    peak = np.max(final)
    total = peak + np.log(np.sum(np.exp(final - peak)))
    adjoint = np.zeros_like(forward)
    adjoint[ends[-2] :] = np.exp(final - total)
    edge_mass = np.zeros_like(edges)
    for step in range(len(ends) - 2, -1, -1):
        for state in range(ends[step + 1] - 1, ends[step] - 1, -1):
            for _ in range(step + 1):
                cursor -= 1
                parent = parents[cursor]
                u, v = sources[cursor], targets[cursor]
                prob = adjoint[state] * np.exp(
                    forward[parent] + edges[step, u, v] - forward[state]
                )
                adjoint[parent] += prob
                edge_mass[step, u, v] += prob
    return float(total), edge_mass


def _mills(a: _Float) -> tuple[_Float, _Float]:
    tail = a < -8
    upper = a > 40
    m = a.copy()
    h = a.copy()
    m[upper] = h[upper] = 0.0
    x = -a[tail]
    cf = np.zeros_like(x)
    for k in range(30, 0, -1):
        cf = k / (x + cf)
    m[tail] = x + cf
    finite = np.isfinite(x)
    tail_h = np.ones_like(x)
    tail_h[finite] = (x[finite] + cf[finite]) * cf[finite]
    h[tail] = tail_h
    middle = (a >= -8) & (a <= 40)
    mid = a[middle]
    ratio = np.exp(-0.5 * math.log(2 * math.pi) - 0.5 * mid**2 - special.log_ndtr(mid))
    m[middle] = ratio
    h[middle] = ratio * (mid + ratio)
    return m, h


def _dp_logz_and_grad(mu: _Float, delta: _Float) -> tuple[float, _Float, _Float]:
    t = len(mu)
    if t == 2:
        return 0.0, np.zeros(2), np.zeros(1)
    inverse = 1 / np.sqrt(2 * delta + _EPSILON_DELTA)
    a = (mu[None, :] - mu[:, None])[None, :, :] * inverse[:, None, None]
    log_z, mass = _ranking_edge_marginals(special.log_ndtr(a), *_flat_layers(t))
    m, _ = _mills(a)
    score = mass * m
    location = (score.sum(axis=1) - score.sum(axis=2)).T @ inverse
    increment = -(score * a).sum(axis=(1, 2)) * inverse**2
    return log_z, location, increment


def _mle_steps(t: int, eta: _Float) -> tuple[_Float, _Float]:
    if not len(eta):
        return np.full(t - 1, 1 / (t - 1)), np.empty((t - 1, 0))
    steps = special.softmax(np.r_[0.0, eta])
    jac = steps[:, None] * (np.eye(t - 1)[:, 1:] - steps[1:])
    return steps, jac


@dataclass(frozen=True)
class _MLEBlock:
    items: _Int
    weight: float
    step: _Int
    source: _Int
    target: _Int
    mass: _Float
    contrast: _Float


def _mle_blocks(data: _RankingData) -> list[_MLEBlock]:
    output = []
    for group in data.groups:
        for i, items in enumerate(group.items):
            selected = group.observed_block == i
            source = group.observed_source[selected]
            target = group.observed_target[selected]
            eye = np.eye(len(items))
            output.append(
                _MLEBlock(
                    items,
                    float(group.weight[i]),
                    group.observed_step[selected],
                    source,
                    target,
                    group.observed_mass[selected],
                    eye[target] - eye[source],
                )
            )
    return output


class _MLEObjective:
    def __init__(self, data: _RankingData, blocks: list[_MLEBlock], free: bool):
        self.q = data.q
        self.blocks = blocks
        self.weight = math.fsum(block.weight for block in blocks)
        self.nz = self.q.shape[1]
        self.ne = len(blocks[0].items) - 2 if free else 0
        self.size = self.nz + self.ne

    def evaluate(
        self, theta: _Float, *, hessian: bool = False
    ) -> tuple[float, _Float, _Float]:
        mu, eta = self.q @ theta[: self.nz], theta[self.nz :]
        location_score = np.zeros(len(mu))
        eta_score = np.zeros(self.ne)
        full_hessian = np.zeros((len(mu) + self.ne, len(mu) + self.ne))
        losses = []
        steps_by_size = {}
        for block in self.blocks:
            ix, k = block.items, block.step
            t = len(ix)
            local = mu[ix]
            if t not in steps_by_size:
                steps_by_size[t] = _mle_steps(t, eta)
            steps, jac = steps_by_size[t]
            inv = 1 / np.sqrt(2 * steps[k] + _EPSILON_DELTA)
            a = (local[block.target] - local[block.source]) * inv
            dmu = block.contrast * inv[:, None]
            m, h = _mills(a)
            mass = block.mass / self.weight
            ratio = block.weight / self.weight
            da_step = -a * inv**2
            deta = da_step[:, None] * jac[k]
            log_z, zmu, zstep = _dp_logz_and_grad(local, steps)
            losses.append(ratio * log_z - mass @ special.log_ndtr(a))
            location_score[ix] += ratio * zmu - (mass * m) @ dmu
            eta_score += ratio * (zstep @ jac) - (mass * m) @ deta
            if not hessian:
                continue
            da = np.c_[dmu, deta]
            observed = da.T @ ((mass * h)[:, None] * da)
            if self.ne:
                cross = dmu.T @ ((mass * m * inv**2)[:, None] * jac[k])
                observed[:t, t:] += cross
                observed[t:, :t] += cross.T
                softmax_cov = np.diag(steps[1:]) - np.outer(steps[1:], steps[1:])
                for i, j in enumerate(k):
                    j_outer = np.outer(jac[j], jac[j])
                    d2_step = (
                        j_outer / steps[j] - steps[j] * softmax_cov
                        if steps[j]
                        else j_outer
                    )
                    observed[t:, t:] -= (
                        mass[i]
                        * m[i]
                        * (3 * a[i] * inv[i] ** 4 * j_outer + da_step[i] * d2_step)
                    )
            if t > 2:
                norm_h = self._normalizer_hessian(local, eta)
                observed += ratio * norm_h
            where = np.r_[ix, np.arange(len(mu), len(mu) + self.ne)]
            full_hessian[np.ix_(where, where)] += observed
        result_h = np.empty((0, 0))
        if hessian:
            basis = np.zeros((len(mu) + self.ne, self.size))
            basis[: len(mu), : self.nz] = self.q
            basis[len(mu) :, self.nz :] = np.eye(self.ne)
            result_h = basis.T @ full_hessian @ basis
            result_h = (result_h + result_h.T) / 2
        return math.fsum(losses), np.r_[self.q.T @ location_score, eta_score], result_h

    def _normalizer_hessian(self, local: _Float, eta: _Float) -> _Float:
        t = len(local)
        point = np.r_[local, eta]

        def gradient(x: _Float) -> _Float:
            steps, jac = _mle_steps(t, x[t:])
            _, dmu, dd = _dp_logz_and_grad(x[:t], steps)
            return np.concatenate((dmu, dd @ jac))

        out = np.column_stack(
            [
                (gradient(point + offset) - gradient(point - offset)) / 2e-6
                for offset in 1e-6 * np.eye(len(point))
            ]
        )
        out[:t, :] -= out[:t, :].mean(axis=0)
        out[:, :t] -= out[:, :t].mean(axis=1, keepdims=True)
        return np.asarray(out)

    def difference(
        self, theta: _Float, baseline: _Float, *, null: bool = False
    ) -> float:
        """Compute likelihood differences before aggregating blocks."""
        fitted = self.q @ theta[: self.nz]
        reference = self.q @ baseline[: self.nz]
        pieces = []
        for b in self.blocks:
            t = len(b.items)
            steps, _ = _mle_steps(t, theta[self.nz :])
            step0, _ = _mle_steps(t, baseline[self.nz :])
            mu, mu0 = fitted[b.items], reference[b.items]
            edge = _edge_logs(mu, steps)
            edge0 = _edge_logs(mu0, step0)
            terms = edge[b.step, b.source, b.target] - edge0[b.step, b.source, b.target]
            if null:
                a = (mu[b.target] - mu[b.source]) / np.sqrt(
                    2 * steps[b.step] + _EPSILON_DELTA
                )
                near = np.abs(a) < 1
                terms[near] = np.log1p(special.erf(a[near] / math.sqrt(2)))
            if t == 2:
                null_z = z = 0.0
            else:
                z = _log_z_numba(edge, *_flat_layers(t))
                null_z = _log_z_numba(edge0, *_flat_layers(t))
            log_ratio = z - null_z
            if null and t > 2:
                scale = np.sqrt(4 * steps + 2 * _EPSILON_DELTA)
                edge_a = (mu[None, :] - mu[:, None]) / scale[:, None, None]
                if np.max(np.abs(edge_a)) < 0.01:
                    log_ratio = _mle_near_null_log_z(special.erf(edge_a), t)
            pieces.append(float(b.mass @ (terms - log_ratio / (t - 1))))
        return math.fsum(pieces)


def _mle_near_null_log_z(relative_edge: _Float, size: int) -> float:
    # Normalize each state by its uniform mass and retain only its deviation from one.
    dev = np.zeros(size)
    for step, layer in enumerate(_layers(size)):
        old = dev[layer.previous]
        edge = relative_edge[step, layer.source, layer.target]
        dev = np.mean(old + edge + old * edge, axis=1)
    return math.log1p(float(dev.mean()))


def _mle_certified(h: _Float) -> bool:
    if not np.all(np.isfinite(h)):
        return False
    values = np.linalg.eigvalsh(h)
    low, high = float(values[0]), float(values[-1])
    return low > 1e-10 * max(1, high) and high / low <= 1e12


@dataclass(frozen=True)
class _MLEOptimum:
    point: _Float
    loss: float
    hessian: _Float
    status: str


def _mle_step(h: _Float, g: _Float) -> _Float | None:
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(g)):
        return None
    try:
        eigenvalues = np.linalg.eigvalsh(h)
        if eigenvalues[0] <= 1e-12 * max(1, eigenvalues[-1]):
            return None
        step = -np.linalg.solve(h, g)
    except np.linalg.LinAlgError:
        return None
    return step if np.all(np.isfinite(step)) else None


def _mle_boundary_beats(
    obj: _MLEObjective,
    point: _Float,
    loss: float,
) -> bool:
    steps, _ = _mle_steps(obj.ne + 2, point[obj.nz :])
    for i in range(len(steps)):
        # Profile the locations on a near-boundary slice through this increment.
        near = steps.copy()
        near[i] = 0.0
        near *= (1 - 1e-5) / near.sum()
        near[i] = 1e-5
        eta = np.log(near[1:] / near[0])

        def profile(z: _Float) -> tuple[float, _Float]:
            f, g, _ = obj.evaluate(np.r_[z, eta])
            return f, g[: obj.nz]

        fit = optimize.minimize(
            profile,
            point[: obj.nz],
            method="BFGS",
            jac=True,
            options={"maxiter": 500, "gtol": 1e-10},
        )
        if np.all(np.isfinite(fit.x)) and fit.fun < loss - 64 * np.finfo(
            float
        ).eps * max(1, abs(loss)):
            return True
    return False


def _fit_mle_objective(obj: _MLEObjective, initial: list[_Float]) -> _MLEOptimum:
    def value(x: _Float) -> tuple[float, _Float]:
        f, g, _ = obj.evaluate(x)
        return f, g

    best = initial[0]
    best_loss, _ = value(best)

    def search(starts: list[_Float]) -> None:
        nonlocal best, best_loss
        for start in starts:
            result = optimize.minimize(
                value,
                start,
                method="BFGS",
                jac=True,
                options={"maxiter": 500, "gtol": 1e-12},
            )
            if np.all(np.isfinite(result.x)) and result.fun < best_loss:
                best, best_loss = result.x, float(result.fun)

    search(initial)
    f, g, h = obj.evaluate(best, hessian=True)
    if obj.ne and np.max(np.abs(g)) <= 1e-5 and np.all(np.isfinite(h)):
        eig, directions = np.linalg.eigh(h)
        if eig[0] < -1e-8:
            offset = 0.05 * directions[:, 0]
            search([best + offset, best - offset])
            f, g, h = obj.evaluate(best, hessian=True)
    for _ in range(8):
        step = _mle_step(h, g)
        if step is None:
            break
        score = np.linalg.norm(g, np.inf)
        if max(score, np.linalg.norm(step, np.inf)) <= 1e-12:
            break
        for backtrack in range(24):
            candidate = best + (0.5**backtrack) * step
            if not np.all(np.isfinite(candidate)):
                continue
            f_new, g_new = value(candidate)
            if not math.isfinite(f_new) or not np.all(np.isfinite(g_new)):
                continue
            if np.linalg.norm(g_new, np.inf) < score and f_new <= f + 8 * np.finfo(
                float
            ).eps * max(1, abs(f)):
                best = candidate
                f, g, h = obj.evaluate(best, hessian=True)
                break
        else:
            break
    stationary = np.linalg.norm(g, np.inf) <= 1e-7
    certified = _mle_certified(h)
    status = "did_not_converge"
    mu = obj.q @ best[: obj.nz]
    steps, _ = _mle_steps(len(obj.blocks[0].items), best[obj.nz :])
    if obj.ne and np.min(steps) < 1e-4:
        status = "boundary_threshold"
    elif obj.ne and np.max(np.abs(mu)) < 1e-6 and not certified:
        status = "unidentified_thresholds"
    elif stationary and not certified:
        status = "non_pd_hessian"
    elif stationary and certified:
        step = _mle_step(h, g)
        if step is not None and np.linalg.norm(step, np.inf) <= 1e-7:
            status = (
                "boundary_threshold"
                if obj.ne and _mle_boundary_beats(obj, best, f)
                else "ok"
            )
    return _MLEOptimum(best, f, h, status)


def _mle_graph(data: _RankingData, blocks: list[_MLEBlock]) -> tuple[str, str]:
    m = len(data.products)
    arcs = np.zeros((m, m), dtype=bool)
    presented = np.eye(m, dtype=bool)
    for block in blocks:
        arcs[block.items[block.source], block.items[block.target]] = True
        presented[np.ix_(block.items, block.items)] = True

    def reachable(edges: NDArray[np.bool_]) -> NDArray[np.bool_]:
        paths = edges | np.eye(m, dtype=bool)
        for k in range(m):
            paths |= paths[:, k, None] & paths[None, k, :]
        return paths

    if not reachable(presented).all():
        return "disconnected", (
            "The comparison graph is disconnected. "
            "Relative locations across groups are unidentified."
        )
    paths = reachable(arcs)
    if paths.all():
        return "ok", ""
    remaining = set(range(m))
    sinks: list[str] = []
    sources: list[str] = []
    while remaining:
        first = min(remaining)
        members = np.flatnonzero(paths[first] & paths[:, first])
        remaining.difference_update(members)
        labels = ", ".join(str(data.products[i]) for i in members)
        for qualifying, output, direction in (
            (paths[first].sum(), sinks, "below"),
            (paths[:, first].sum(), sources, "above"),
        ):
            if qualifying == len(members):
                output.append(
                    f"{labels} was never ranked {direction} another product"
                    if len(members) == 1
                    else f"no product in {{{labels}}} was ever ranked {direction} "
                    "a product outside that group"
                )
    return "separated", (
        "The frequentist MLE does not exist for these data because the rankings "
        "are separated: " + "; ".join(sinks + sources) + "."
    )


_MLE_MESSAGES = {
    "ok": "",
    "boundary_threshold": (
        "A free rank-threshold increment approached zero, so interior Wald standard "
        "errors are unavailable. Try Equal dependency or the Bayesian model."
    ),
    "unidentified_thresholds": (
        "Rank thresholds are unidentified when product locations coincide."
    ),
    "non_pd_hessian": (
        "The observed Fisher information is singular or ill-conditioned, so "
        "Wald standard errors are unavailable."
    ),
    "did_not_converge": "The likelihood optimization did not converge.",
}
_MLE_WEIGHT_NOTE = (
    "Weighted rankings use a pseudo-likelihood. "
    "The standard errors and intervals are model-based."
)


@dataclass(frozen=True)
class FrequentistRankingResult:
    """Maximum likelihood estimates and observed-information intervals."""

    products: tuple[_Label, ...]
    reference: _Label
    dependency: str
    order: str
    conf_level: float
    is_weighted_likelihood: bool
    converged: bool
    status: str
    status_message: str
    product_summary: pd.DataFrame
    pairwise_summary: pd.DataFrame
    r_summary: pd.DataFrame | None
    correlation_matrix: _Float | None
    predicted_probs: pd.DataFrame
    log_likelihood: float | None
    null_log_likelihood: float | None
    n_params: int
    total_weight: float
    aic: float | None
    bic: float | None
    lrt_stat: float | None
    lrt_df: int | None
    lrt_p: float | None
    wald_stat: float | None
    wald_df: int | None
    wald_p: float | None
    dependency_lrt_stat: float | None
    dependency_lrt_df: int | None
    dependency_lrt_p: float | None
    dependency_lrt_note: str | None

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the maximum likelihood fit or its failure status."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def summary(self) -> pd.DataFrame:
        """Return a copy of the product estimates."""
        return self.product_summary.copy()

    def to_dict(self) -> dict[str, Any]:
        """Convert estimates and metadata to JSON-compatible values."""
        output = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, pd.DataFrame):
                value = value.to_dict(orient="records")
            output[field.name] = _to_jsonable(value)
        return output

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the fit to JSON."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def _mle_inference(
    est: _Float, se: _Float, critical: float, *, weighted: bool
) -> dict[str, _Float]:
    score = np.full(len(est), np.nan)
    if not weighted:
        np.divide(est, se, out=score, where=se > 0)
    return {
        "estimate": est,
        "se": se,
        "ci_low": est - critical * se,
        "ci_high": est + critical * se,
        "z_stat": score,
        "p_value": 2 * special.ndtr(-np.abs(score)),
    }


def _mle_report(
    data: _RankingData,
    obj: _MLEObjective,
    opt: _MLEOptimum | None,
    status: str,
    message: str,
    conf_level: float,
    delta: float | None,
    dependency_test: tuple[float, int] | None,
) -> FrequentistRankingResult:
    from scipy import linalg, stats

    labels = data.products
    m = len(labels)
    first, second = np.triu_indices(m, 1)
    left = [labels[i] for i in first]
    right = [labels[i] for i in second]
    means = product_se = np.full(m, np.nan)
    diff = diff_se = np.full(len(first), np.nan)
    r_summary: pd.DataFrame | None = None
    correlation = None
    prediction = pd.DataFrame(columns=["block", "permutation", "probability"])
    ll = null_ll = aic = bic = None
    lrt: tuple[float | None, int | None, float | None] = (None, None, None)
    wald: tuple[float | None, int | None, float | None] = lrt
    dependency: tuple[float | None, int | None, float | None] = lrt
    critical = float(stats.norm.isf((1 - conf_level) / 2))
    sizes = {len(block.items) for block in obj.blocks}
    steps = None
    if opt is not None and status == "ok":
        z, eta = opt.point[: obj.nz], opt.point[obj.nz :]
        location = data.q @ z
        ll = -obj.weight * opt.loss
        null_ll = -math.fsum(
            b.weight * math.lgamma(len(b.items) + 1) for b in obj.blocks
        )
        factor = linalg.cho_factor(opt.hessian, lower=True)
        chol = np.tril(factor[0])
        basis = data.q
        if data.ref is not None:
            basis = basis - basis[data.ref]
        means = basis @ z

        def standard_errors(jac: _Float) -> _Float:
            whitened = linalg.solve_triangular(chol, jac.T, lower=True)
            return np.asarray(np.linalg.norm(whitened, axis=0) / math.sqrt(obj.weight))

        product_se = standard_errors(np.c_[basis, np.zeros((m, obj.ne))])
        pairs = data.q[first] - data.q[second]
        diff = pairs @ z
        diff_se = standard_errors(np.c_[pairs, np.zeros((len(first), obj.ne))])
        if len(sizes) == 1:
            t = min(sizes)
            steps, jac = _mle_steps(t, eta)
            r = np.r_[0.0, np.cumsum(steps)]
            r[-1] = 1.0
            r_jac = np.vstack([np.zeros(obj.ne), np.cumsum(jac, axis=0)])
            r_jac[-1] = 0.0
            table_jac = np.vstack([r_jac, jac])
            se = standard_errors(np.c_[np.zeros((2 * t - 1, obj.nz)), table_jac])
            table = _mle_inference(np.r_[r, steps], se, critical, weighted=True)
            r_summary = pd.DataFrame(
                {
                    "parameter": [f"r_{i}" for i in range(1, t + 1)]
                    + [f"delta_{i}" for i in range(1, t)],
                    **{k: table[k] for k in ("estimate", "se", "ci_low", "ci_high")},
                }
            )
            correlation = 1 - np.abs(r[:, None] - r[None, :])
        prediction = _prediction(
            location[None, :],
            np.ones(1),
            data,
            steps[None, :] if obj.ne and steps is not None else None,
        )
        if not data.weighted:
            aic = 2 * obj.size - 2 * ll
            bic = math.log(obj.weight) * obj.size - 2 * ll
            if data.dependency == "equal":
                lr = max(
                    0.0, 2 * obj.difference(opt.point, np.zeros(obj.size), null=True)
                )
                w = float(z @ opt.hessian @ z * obj.weight)
                lrt = lr, obj.nz, float(stats.chi2.sf(lr, obj.nz))
                wald = w, obj.nz, float(stats.chi2.sf(w, obj.nz))
            elif dependency_test is not None:
                lr, df = dependency_test
                dependency = lr, df, float(stats.chi2.sf(lr, df))
    elif len(sizes) == 1:
        t = min(sizes)
        r_summary = pd.DataFrame(
            {
                "parameter": [f"r_{i}" for i in range(1, t + 1)]
                + [f"delta_{i}" for i in range(1, t)],
                **{
                    k: np.full(2 * t - 1, np.nan)
                    for k in ("estimate", "se", "ci_low", "ci_high")
                },
            }
        )
    p = _mle_inference(means, product_se, critical, weighted=data.weighted)
    contrasts = _mle_inference(diff, diff_se, critical, weighted=data.weighted)
    if delta is not None:
        similarity = np.full(len(diff), np.nan)
        if not data.weighted:
            np.divide(np.abs(diff) - delta, diff_se, out=similarity, where=diff_se > 0)
        contrasts["p_similar"] = special.ndtr(similarity)
    return FrequentistRankingResult(
        products=labels,
        reference="mean" if data.ref is None else labels[data.ref],
        dependency=data.dependency,
        order=data.order,
        conf_level=conf_level,
        is_weighted_likelihood=data.weighted,
        converged=status == "ok",
        status=status,
        status_message=message,
        product_summary=pd.DataFrame({"product": labels, **p}),
        pairwise_summary=pd.DataFrame(
            {"product_a": left, "product_b": right, **contrasts}
        ),
        r_summary=r_summary,
        correlation_matrix=correlation,
        predicted_probs=prediction,
        log_likelihood=ll,
        null_log_likelihood=null_ll,
        n_params=obj.size,
        total_weight=obj.weight,
        aic=aic,
        bic=bic,
        lrt_stat=lrt[0],
        lrt_df=lrt[1],
        lrt_p=lrt[2],
        wald_stat=wald[0],
        wald_df=wald[1],
        wald_p=wald[2],
        dependency_lrt_stat=dependency[0],
        dependency_lrt_df=dependency[1],
        dependency_lrt_p=dependency[2],
        dependency_lrt_note=(
            "The equal-vs-free likelihood ratio test requires a regular "
            "equal fit with differing products."
            if status == "ok"
            and obj.ne
            and not data.weighted
            and dependency_test is None
            else None
        ),
    )


def ranking_mle(
    rankings: Any = None,
    *,
    counts: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    reference: _Label | None = None,
    dependency: str = "equal",
    order: str = "low_to_high",
    delta: float | None = None,
    conf_level: float = 0.95,
) -> FrequentistRankingResult:
    """Fit aggregate Thurstonian rankings and report observed-information intervals.

    Inputs follow ranking_bayes. With weighted observations, p-values and model
    comparison statistics are unavailable. Delta sets the practical similarity
    threshold and conf_level sets the coverage of Wald intervals.
    """
    if (
        isinstance(conf_level, bool)
        or not isinstance(conf_level, Real)
        or not 0 < conf_level < 1
    ):
        raise ValueError("conf_level must be finite and in (0, 1)")
    if delta is not None and (
        isinstance(delta, bool)
        or not isinstance(delta, Real)
        or not math.isfinite(delta)
        or delta <= 0
    ):
        raise ValueError("delta must be finite and positive")
    data = _prepare(
        rankings,
        counts,
        weights,
        soft_pmfs,
        products,
        reference,
        dependency,
        order,
        warn_disconnected=False,
        reject_soft_underflow=True,
    )
    blocks = _mle_blocks(data)
    obj = _MLEObjective(data, blocks, dependency == "free")
    status, message = _mle_graph(data, blocks)
    if status != "ok":
        return _mle_report(data, obj, None, status, message, conf_level, delta, None)
    equal = _MLEObjective(data, blocks, False)
    eq_fit = _fit_mle_objective(equal, [np.zeros(equal.size)])
    if eq_fit.status == "ok":
        # The equal-threshold likelihood can have several peaks.
        starts = [eq_fit.point, -eq_fit.point]
        starts.extend(sign * row for row in equal.q for sign in (1.0, -1.0))
        eq_fit = _fit_mle_objective(equal, starts)
    fit = eq_fit
    dependency_test = None
    if obj.ne:
        nested = np.r_[eq_fit.point, np.zeros(obj.ne)]
        starts = [nested, np.zeros(obj.size)]
        for j in range(obj.ne + 1):
            for skew in (-3.0, 3.0, -8.0, 8.0):
                logits = np.zeros(obj.ne + 1)
                logits[j] = skew
                starts.append(np.r_[eq_fit.point, logits[1:] - logits[0]])
        fit = _fit_mle_objective(obj, starts)
        improvement = obj.difference(fit.point, nested)
        tolerance = max(
            1e-10, 64 * np.finfo(float).eps * max(1, abs(eq_fit.loss * obj.weight))
        )
        if not math.isfinite(improvement) or improvement < -tolerance:
            fit = _MLEOptimum(fit.point, fit.loss, fit.hessian, "did_not_converge")
        if (
            fit.status == eq_fit.status == "ok"
            and not data.weighted
            and np.max(np.abs(data.q @ eq_fit.point)) > 1e-5
            and _mle_certified(obj.evaluate(nested, hessian=True)[2])
        ):
            dependency_test = max(0.0, 2 * improvement), obj.ne
    if data.weighted and fit.status == "ok":
        warnings.warn(_MLE_WEIGHT_NOTE, UserWarning, stacklevel=2)
    return _mle_report(
        data,
        obj,
        fit,
        fit.status,
        _MLE_MESSAGES[fit.status],
        conf_level,
        delta,
        dependency_test,
    )
