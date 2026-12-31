"""Thurstonian ordered-category ratings analysis (frequentist MLE and Bayesian)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, fields
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import linalg, optimize, special, stats

from sensbayes.backends import load_backend
from sensbayes.priors import Prior
from sensbayes.ranking import _helmert, _label, _mills, _Sampling, _weight
from sensbayes.results import _hdi_from_samples, _to_jsonable

_Float = NDArray[np.float64]
_Int = NDArray[np.int64]
_Label = str | int | float

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)

_RATINGS_MLE_MESSAGES = {
    "ok": "",
    "boundary": (
        "Category boundaries collapsed or diverged, so interior Wald standard "
        "errors are unavailable."
    ),
    "singular": (
        "The observed Fisher information is singular or ill-conditioned, so "
        "Wald standard errors are unavailable."
    ),
    "insufficient_data": (
        "Insufficient active categories or product observations to identify "
        "the ordered-category model."
    ),
    "did_not_converge": "The likelihood optimization did not converge.",
}
_RATINGS_MLE_WEIGHT_NOTE = (
    "Weighted ratings use a pseudo-likelihood. "
    "The standard errors and intervals are model-based."
)


def _normalize_scale_type(scale_type: str) -> str:
    if not isinstance(scale_type, str):
        raise ValueError("scale_type must be 'standard', 'jar', or 'relative'")
    canon = scale_type.strip().lower()
    if canon not in ("standard", "jar", "relative"):
        raise ValueError("scale_type must be 'standard', 'jar', or 'relative'")
    return canon


def _unique_labels(values: Any, name: str) -> tuple[_Label, ...]:
    if isinstance(values, (str, bytes, set, frozenset)):
        raise ValueError(f"{name} must be an ordered sequence of unique labels")
    try:
        labels = tuple(_label(v) for v in values)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be an ordered sequence of unique labels"
        ) from exc
    if not labels:
        raise ValueError(f"{name} must not be empty")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{name} must not contain duplicate labels")
    return labels


def _is_count_int(value: Any) -> int:
    if isinstance(value, np.generic):
        value = value.item()
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= int(value) <= 2**31 - 1
    ):
        raise ValueError("counts must contain integers in 0..INT32_MAX")
    return int(value)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class _RatingsData:
    products: tuple[_Label, ...]
    categories: tuple[_Label, ...]
    subjects: tuple[_Label, ...]
    scale_type: str
    ref: int | None  # None for reference="mean" or JAR/relative
    q: _Float  # (P, P-1) Helmert basis for standard; empty for JAR/relative
    cell_mass: _Float  # (P, K) aggregated effective mass per product & category
    rating_means: _Float  # (P,) weighted raw mean on 1..K scale (NaN if mass==0)
    hier_subject: _Int  # (N_cells,)
    hier_product: _Int  # (N_cells,)
    hier_mass: _Float  # (N_cells, K)
    hierarchical: bool
    weighted: bool
    has_soft_ratings: bool
    has_non_unit_weights: bool
    unobserved_products: tuple[_Label, ...]

    @property
    def is_relative(self) -> bool:
        return self.scale_type in ("jar", "relative")

    @property
    def sigma(self) -> float:
        return _SQRT2 if self.is_relative else 1.0

    @property
    def baseline_label(self) -> str:
        base = "Ideal" if self.scale_type == "jar" else "Reference"
        if base not in self.products:
            return base
        label = f"{base} (0)"
        suffix = 2
        while label in self.products:
            label = f"{base} (0, {suffix})"
            suffix += 1
        return label

    @property
    def reference_label(self) -> _Label:
        if self.scale_type == "jar":
            return "ideal"
        if self.scale_type == "relative":
            return "reference"
        return "mean" if self.ref is None else self.products[self.ref]


def _prepare_ratings(
    *,
    counts: Any = None,
    data: Any = None,
    product: Any = None,
    rating: Any = None,
    subject_id: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    categories: Sequence[_Label] | None = None,
    n_categories: int | None = None,
    reference: _Label | None = None,
    scale_type: str = "standard",
    hierarchical: bool = False,
    reject_soft_underflow: bool = False,
) -> _RatingsData:
    canon_scale = _normalize_scale_type(scale_type)
    is_relative = canon_scale in ("jar", "relative")

    if is_relative and reference is not None:
        raise ValueError(
            "reference cannot be set for scale_type='jar' or 'relative'; "
            "the middle category anchors ideal/reference at 0"
        )

    declared_products = (
        None if products is None else _unique_labels(products, "products")
    )
    declared_categories = (
        None if categories is None else _unique_labels(categories, "categories")
    )
    if n_categories is not None:
        k_int = _positive_int(n_categories, "n_categories")
        if k_int < 2:
            raise ValueError("n_categories must be at least 2")
        if declared_categories is not None and len(declared_categories) != k_int:
            raise ValueError("len(categories) must match n_categories")
        k_declared: int | None = k_int
    else:
        k_declared = (
            len(declared_categories) if declared_categories is not None else None
        )

    has_counts = counts is not None
    has_data = data is not None
    has_long = product is not None or rating is not None

    if sum(bool(x) for x in (has_counts, has_data, has_long)) > 1:
        raise ValueError(
            "Specify at most one hard-data input: counts, data, or product/rating"
        )
    if hierarchical and has_counts:
        raise ValueError(
            "Hierarchical ratings require individual-level observations with "
            "subject_id (pass data, product/rating, or soft_pmfs with subject_id)"
        )
    if has_long and (product is None or rating is None):
        raise ValueError("Both product and rating must be provided together")

    long_counts: list[int] | None = None
    if has_data:
        if not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a pandas DataFrame")
        if "product" not in data.columns or "rating" not in data.columns:
            raise ValueError("data must contain 'product' and 'rating' columns")
        if weights is not None and (
            "weight" in data.columns or "weights" in data.columns
        ):
            raise ValueError(
                "Pass weights either as an argument or a data column, not both"
            )
        if subject_id is not None and "subject_id" in data.columns:
            raise ValueError(
                "Pass subject_id either as an argument or a data column, not both"
            )
        product = data["product"].tolist()
        rating = data["rating"].tolist()
        if "subject_id" in data.columns:
            subject_id = data["subject_id"].tolist()
        if "weight" in data.columns and "weights" in data.columns:
            raise ValueError("data cannot contain both 'weight' and 'weights' columns")
        if "count" in data.columns and "counts" in data.columns:
            raise ValueError("data cannot contain both 'count' and 'counts' columns")
        if "weight" in data.columns:
            weights = data["weight"].tolist()
        elif "weights" in data.columns:
            weights = data["weights"].tolist()
        if "count" in data.columns:
            long_counts = [_is_count_int(v) for v in data["count"].tolist()]
        elif "counts" in data.columns:
            long_counts = [_is_count_int(v) for v in data["counts"].tolist()]
        has_long = True

    if hierarchical and has_long and subject_id is None:
        raise ValueError(
            "Hierarchical ratings require subject_id aligned with hard observations"
        )

    inferred_products: list[_Label] = []
    inferred_categories: tuple[_Label, ...] | None = declared_categories
    count_matrix: _Float | None = None
    count_row_products: tuple[_Label, ...] = ()
    has_non_unit_weights = False

    if has_counts:
        if isinstance(counts, pd.DataFrame):
            if declared_products is None and not isinstance(
                counts.index, pd.RangeIndex
            ):
                count_row_products = _unique_labels(counts.index, "counts index")
            if inferred_categories is None and not isinstance(
                counts.columns, pd.RangeIndex
            ):
                inferred_categories = _unique_labels(counts.columns, "counts columns")
            raw_arr = counts.to_numpy()
        elif isinstance(counts, pd.Series):
            if not is_relative:
                raise ValueError(
                    "counts must be a 2D product-by-category matrix for "
                    "scale_type='standard'"
                )
            if inferred_categories is None and not isinstance(
                counts.index, pd.RangeIndex
            ):
                inferred_categories = _unique_labels(counts.index, "counts index")
            raw_arr = counts.to_numpy()[None, :]
        else:
            raw_arr = np.asarray(counts)
            if raw_arr.ndim == 1:
                if not is_relative:
                    raise ValueError(
                        "counts must be a 2D product-by-category matrix for "
                        "scale_type='standard'"
                    )
                raw_arr = raw_arr[None, :]
            elif raw_arr.ndim != 2:
                raise ValueError("counts must be a 2D product-by-category matrix")

        p_mat, k_mat = raw_arr.shape
        if p_mat < 1 or k_mat < 2:
            raise ValueError("counts must have at least 1 product and 2 categories")
        if k_declared is not None and k_mat != k_declared:
            raise ValueError(
                f"counts has {k_mat} columns, expected {k_declared} categories"
            )
        k_declared = k_mat

        validated = np.empty((p_mat, k_mat), dtype=np.float64)
        for i in range(p_mat):
            for c in range(k_mat):
                validated[i, c] = float(_is_count_int(raw_arr[i, c]))

        if weights is not None:
            if isinstance(weights, (str, bytes, set, frozenset)):
                raise ValueError(
                    "weights must be a sequence of finite nonnegative numbers"
                )
            if isinstance(weights, Real) and not isinstance(weights, bool):
                w_list = [_weight(weights)] * p_mat if p_mat == 1 else None
                if w_list is None:
                    raise ValueError("weights length must match the number of products")
            else:
                w_list = [_weight(w) for w in weights]
                if len(w_list) != p_mat:
                    raise ValueError("weights length must match the number of products")
            for i, w in enumerate(w_list):
                row_sum = float(validated[i].sum())
                if row_sum > 0 and w > 0:
                    if not math.isfinite(row_sum * w):
                        raise ValueError("Effective row weight overflows")
                    if w != 1.0:
                        has_non_unit_weights = True
                validated[i] *= w

        if declared_products is not None:
            if len(declared_products) != p_mat:
                raise ValueError(
                    f"products has length {len(declared_products)}, "
                    f"but counts has {p_mat} rows"
                )
            count_row_products = declared_products
        elif not count_row_products:
            count_row_products = tuple(f"P{i + 1}" for i in range(p_mat))
        inferred_products.extend(count_row_products)
        count_matrix = validated

    hard_records: list[tuple[_Label, Any, float, _Label | None]] = []
    if has_long:
        for name, vec in (
            ("product", product),
            ("rating", rating),
            ("weights", weights),
            ("subject_id", subject_id),
        ):
            if vec is not None and (
                isinstance(vec, (str, bytes, set, frozenset))
                or not hasattr(vec, "__iter__")
                or (isinstance(vec, np.ndarray) and vec.ndim == 0)
            ):
                raise ValueError(f"{name} must be an ordered sequence")
        prod_list = list(product)
        rat_list = list(rating)
        n_obs = len(prod_list)
        if len(rat_list) != n_obs:
            raise ValueError("product and rating must have equal length")
        w_vec = [1.0] * n_obs if weights is None else list(weights)
        s_vec = [None] * n_obs if subject_id is None else list(subject_id)
        c_vec = [1] * n_obs if long_counts is None else long_counts
        if not (len(w_vec) == len(s_vec) == len(c_vec) == n_obs):
            raise ValueError(
                "weights and subject_id must align with product and rating"
            )
        for p_val, r_val, cnt, w_val, s_val in zip(
            prod_list, rat_list, c_vec, w_vec, s_vec, strict=True
        ):
            plab = _label(p_val)
            if declared_products is not None and plab not in declared_products:
                raise ValueError(f"Unknown product {plab!r} not in declared products")
            w = _weight(w_val)
            mass = float(cnt) * w
            if not math.isfinite(mass):
                raise ValueError("Effective observation weight overflows")
            if hierarchical:
                if s_val is None:
                    raise ValueError(
                        "Hierarchical ratings require non-missing subject_id"
                    )
                slab: _Label | None = _label(s_val)
            else:
                slab = None
            # Validate rating even if mass == 0
            if isinstance(r_val, np.generic):
                r_val = r_val.item()
            if inferred_categories is not None:
                rlab = _label(r_val)
                if rlab not in inferred_categories:
                    raise ValueError(
                        f"Rating {rlab!r} not in declared categories "
                        f"{inferred_categories!r}"
                    )
                r_parsed: Any = rlab
            else:
                if isinstance(r_val, bool) or not isinstance(r_val, Real):
                    raise ValueError(
                        "When categories is omitted, ratings must be positive "
                        "integers in 1..K"
                    )
                try:
                    r_float = float(r_val)
                except OverflowError as exc:
                    raise ValueError(
                        "When categories is omitted, ratings must be positive "
                        "integers in 1..K"
                    ) from exc
                if (
                    not math.isfinite(r_float)
                    or r_float != math.floor(r_float)
                    or r_float < 1.0
                    or r_float > 2**31 - 1
                ):
                    raise ValueError(
                        "When categories is omitted, ratings must be positive "
                        "integers in 1..K"
                    )
                r_int = int(r_float)
                if k_declared is not None and r_int > k_declared:
                    raise ValueError(
                        f"Rating {r_int} exceeds n_categories={k_declared}"
                    )
                r_parsed = r_int
            if mass > 0:
                if w != 1.0:
                    has_non_unit_weights = True
                hard_records.append((plab, r_parsed, mass, slab))
                inferred_products.append(plab)

    soft_records: list[tuple[_Label, _Float, float, _Label | None]] = []
    has_soft_ratings = False
    if soft_pmfs is not None:
        if isinstance(soft_pmfs, (str, bytes, dict)):
            raise ValueError("soft_pmfs must be a sequence of record dicts")
        for rec in soft_pmfs:
            if not isinstance(rec, dict):
                raise ValueError("Each soft_pmfs entry must be a dict")
            unknown = set(rec) - {"product", "probs", "weight", "subject_id"}
            if unknown:
                raise ValueError(f"Unknown soft PMF record keys: {unknown!r}")
            if "product" not in rec or "probs" not in rec:
                raise ValueError("Each soft PMF record requires 'product' and 'probs'")
            plab = _label(rec["product"])
            if declared_products is not None and plab not in declared_products:
                raise ValueError(f"Unknown product {plab!r} not in declared products")
            raw_probs = rec["probs"]
            if isinstance(raw_probs, (str, bytes, dict, set, frozenset)):
                raise ValueError(
                    "soft_pmfs 'probs' must be an ordered sequence of K probabilities"
                )
            probs_list = [_weight(v) for v in raw_probs]
            if len(probs_list) < 2:
                raise ValueError("soft_pmfs 'probs' must have at least 2 categories")
            if k_declared is None:
                k_declared = len(probs_list)
            elif len(probs_list) != k_declared:
                raise ValueError(
                    f"soft_pmfs 'probs' length {len(probs_list)} does not match "
                    f"K={k_declared} categories"
                )
            try:
                prob_sum = math.fsum(probs_list)
            except OverflowError as exc:
                raise ValueError("Soft probabilities must sum to 1") from exc
            if abs(prob_sum - 1.0) > 1e-6:
                raise ValueError("Soft probabilities must sum to 1")
            probs_arr = np.asarray(probs_list, dtype=np.float64) / prob_sum
            w = _weight(rec.get("weight", 1.0))
            if hierarchical:
                if rec.get("subject_id") is None:
                    raise ValueError(
                        "Hierarchical soft_pmfs records require 'subject_id'"
                    )
                slab = _label(rec["subject_id"])
            else:
                slab = None
            if (
                reject_soft_underflow
                and w > 0
                and any(w * float(p) == 0.0 for p in probs_arr if p > 0.0)
            ):
                raise ValueError("Positive soft PMF mass underflows float64")
            if w > 0:
                has_soft_ratings = True
                soft_records.append((plab, probs_arr, w, slab))
                inferred_products.append(plab)

    if k_declared is None:
        if is_relative:
            raise ValueError(
                f"For scale_type='{canon_scale}' with long rating data, "
                "specify n_categories or categories so the middle "
                "(ideal/reference) category is fixed unambiguously"
            )
        if hard_records:
            k_declared = max(int(r) for _, r, _, _ in hard_records)
            if k_declared < 2:
                raise ValueError(
                    "At least 2 categories are required; pass n_categories or "
                    "categories if only category 1 was observed"
                )
        else:
            raise ValueError(
                "At least one observation with positive weight is required"
            )

    if k_declared < 2:
        raise ValueError("At least 2 ordered categories are required")
    if is_relative and (k_declared < 3 or k_declared % 2 == 0):
        raise ValueError(
            f"scale_type='{canon_scale}' requires an odd number of categories "
            f"K >= 3 (got K={k_declared})"
        )

    if inferred_categories is None:
        cat_labels: tuple[_Label, ...] = tuple(range(1, k_declared + 1))
    else:
        if len(inferred_categories) != k_declared:
            raise ValueError(
                f"categories length ({len(inferred_categories)}) does not match "
                f"K={k_declared}"
            )
        cat_labels = inferred_categories
    cat_index = {c: idx for idx, c in enumerate(cat_labels)}

    if declared_products is not None:
        prod_labels = declared_products
    else:
        prod_labels = tuple(dict.fromkeys(inferred_products))
    if not prod_labels:
        raise ValueError("At least one observation with positive weight is required")
    if not is_relative and len(prod_labels) < 2:
        raise ValueError("scale_type='standard' requires at least 2 products")
    prod_index = {p: i for i, p in enumerate(prod_labels)}
    n_prod = len(prod_labels)

    if is_relative:
        ref: int | None = None
    elif reference == "mean":
        if "mean" in prod_labels:
            raise ValueError(
                "reference='mean' is ambiguous. Rename product 'mean' "
                "or use reference=None"
            )
        ref = None
    elif reference is None:
        ref = 0
    elif reference in prod_index:
        ref = prod_index[reference]
    else:
        raise ValueError(f"Unknown reference product {reference!r}")

    cell_mass = np.zeros((n_prod, k_declared), dtype=np.float64)
    if count_matrix is not None:
        for row_i, plab in enumerate(count_row_products):
            cell_mass[prod_index[plab]] += count_matrix[row_i]

    hier_map: dict[tuple[_Label, int], _Float] = {}
    subjects_order: list[_Label] = []
    subjects_seen: set[_Label] = set()

    def _add_hier(slab: _Label, p_idx: int, vec: _Float) -> None:
        if slab not in subjects_seen:
            subjects_seen.add(slab)
            subjects_order.append(slab)
        key = (slab, p_idx)
        if key not in hier_map:
            hier_map[key] = vec.copy()
        else:
            hier_map[key] += vec

    for plab, r_parsed, mass, slab in hard_records:
        p_idx = prod_index[plab]
        if declared_categories is not None:
            c_idx = cat_index[r_parsed]
        else:
            r_int_val = int(r_parsed)
            if r_int_val > k_declared:
                raise ValueError(
                    f"Rating {r_int_val} exceeds K={k_declared} categories"
                )
            c_idx = r_int_val - 1
        cell_mass[p_idx, c_idx] += mass
        if hierarchical and slab is not None:
            v = np.zeros(k_declared, dtype=np.float64)
            v[c_idx] = mass
            _add_hier(slab, p_idx, v)

    for plab, probs_arr, w, slab in soft_records:
        p_idx = prod_index[plab]
        weighted_vec = w * probs_arr
        cell_mass[p_idx] += weighted_vec
        if hierarchical and slab is not None:
            _add_hier(slab, p_idx, weighted_vec)

    total_mass = float(math.fsum(cell_mass.ravel().tolist()))
    if not math.isfinite(total_mass):
        raise ValueError("Total effective weight overflows")
    if total_mass <= 0.0:
        raise ValueError(
            "At least one observation with positive effective weight is required"
        )

    if hierarchical:
        if len(subjects_order) < 2:
            raise ValueError(
                "Hierarchical ratings require at least two active subjects"
            )
        subj_index = {s: idx for idx, s in enumerate(subjects_order)}
        h_subj = np.empty(len(hier_map), dtype=np.int64)
        h_prod = np.empty(len(hier_map), dtype=np.int64)
        h_mass = np.empty((len(hier_map), k_declared), dtype=np.float64)
        for idx, ((slab, p_idx), vec) in enumerate(hier_map.items()):
            h_subj[idx] = subj_index[slab]
            h_prod[idx] = p_idx
            h_mass[idx] = vec
    else:
        h_subj = np.empty(0, dtype=np.int64)
        h_prod = np.empty(0, dtype=np.int64)
        h_mass = np.empty((0, k_declared), dtype=np.float64)

    cat_scores = np.arange(1, k_declared + 1, dtype=np.float64)
    row_totals = cell_mass.sum(axis=1)
    rating_means = np.full(n_prod, np.nan, dtype=np.float64)
    positive_rows = row_totals > 0.0
    rating_means[positive_rows] = (cell_mass[positive_rows] @ cat_scores) / row_totals[
        positive_rows
    ]
    unobserved = tuple(prod_labels[i] for i in range(n_prod) if row_totals[i] <= 0.0)

    q = np.empty((0, 0), dtype=np.float64) if is_relative else _helmert(n_prod)
    return _RatingsData(
        products=prod_labels,
        categories=cat_labels,
        subjects=tuple(subjects_order),
        scale_type=canon_scale,
        ref=ref,
        q=q,
        cell_mass=cell_mass,
        rating_means=rating_means,
        hier_subject=h_subj,
        hier_product=h_prod,
        hier_mass=h_mass,
        hierarchical=hierarchical,
        weighted=has_soft_ratings or has_non_unit_weights,
        has_soft_ratings=has_soft_ratings,
        has_non_unit_weights=has_non_unit_weights,
        unobserved_products=unobserved,
    )


def _log1mexp(x: _Float) -> _Float:
    """Compute log(1 - exp(-x)) accurately for x > 0."""
    out = np.empty_like(x, dtype=np.float64)
    small = x <= _LOG_2
    out[small] = np.log(-np.expm1(-x[small]))
    out[~small] = np.log1p(-np.exp(-x[~small]))
    return out


def _log_phi_diff_scalar(lo: float, hi: float) -> float:
    """Evaluate log(Phi(hi) - Phi(lo)) stably for -inf <= lo < hi <= +inf."""
    if not math.isfinite(lo):
        return float(special.log_ndtr(hi))
    if not math.isfinite(hi):
        return float(special.log_ndtr(-lo))
    if lo >= 0.0:
        lp_b = float(special.log_ndtr(-lo))
        lp_a = float(special.log_ndtr(-hi))
        diff = lp_b - lp_a
        if diff <= 0.0:
            return -math.inf
        return lp_b + (
            math.log(-math.expm1(-diff))
            if diff <= _LOG_2
            else math.log1p(-math.exp(-diff))
        )
    if hi <= 0.0:
        lp_b = float(special.log_ndtr(hi))
        lp_a = float(special.log_ndtr(lo))
        diff = lp_b - lp_a
        if diff <= 0.0:
            return -math.inf
        return lp_b + (
            math.log(-math.expm1(-diff))
            if diff <= _LOG_2
            else math.log1p(-math.exp(-diff))
        )
    # lo < 0 < hi
    tail_sum = float(special.ndtr(-hi) + special.ndtr(lo))
    if tail_sum < 0.5:
        return math.log1p(-tail_sum)
    return math.log(
        0.5
        * (float(special.erf(hi * _INV_SQRT2)) + float(special.erf(-lo * _INV_SQRT2)))
    )


def _cell_logp_and_derivs(
    lo: float, hi: float
) -> tuple[float, float, float, float, float, float]:
    """Return (L, r_l, r_u, H_ll, H_lu, H_uu) for L = log(Phi(hi) - Phi(lo)).

    Here:
        dL/d(lo) = -r_l,       dL/d(hi) = r_u
        -d^2 L / d(lo)^2 = H_ll = r_l * (r_l - lo)
        -d^2 L / d(lo)d(hi) = H_lu = -r_u * r_l
        -d^2 L / d(hi)^2 = H_uu = r_u * (r_u + hi)
    """
    if not math.isfinite(lo):
        lp = float(special.log_ndtr(hi))
        m_arr, h_arr = _mills(np.array([hi], dtype=np.float64))
        ru = float(m_arr[0])
        huu = float(h_arr[0])
        return lp, 0.0, ru, 0.0, 0.0, huu
    if not math.isfinite(hi):
        lp = float(special.log_ndtr(-lo))
        m_arr, h_arr = _mills(np.array([-lo], dtype=np.float64))
        rl = float(m_arr[0])
        hll = float(h_arr[0])
        return lp, rl, 0.0, hll, 0.0, 0.0
    lp = _log_phi_diff_scalar(lo, hi)
    log_phi_u = -_LOG_SQRT_2PI - 0.5 * hi * hi
    log_phi_l = -_LOG_SQRT_2PI - 0.5 * lo * lo
    ru = math.exp(log_phi_u - lp)
    rl = math.exp(log_phi_l - lp)
    hll = rl * (rl - lo)
    huu = ru * (ru + hi)
    hlu = -ru * rl
    return lp, rl, ru, hll, hlu, huu


def _ordered_probit_probs(deltas: _Float, boundaries: _Float, sigma: float) -> _Float:
    """Evaluate (P, K) category probabilities from deltas and K-1 boundaries."""
    n_prod = len(deltas)
    n_cat = len(boundaries) + 1
    b_full = np.concatenate(([-np.inf], boundaries, [np.inf]))
    probs = np.empty((n_prod, n_cat), dtype=np.float64)
    for i in range(n_prod):
        for c in range(n_cat):
            lo = (b_full[c] - deltas[i]) / sigma
            hi = (b_full[c + 1] - deltas[i]) / sigma
            probs[i, c] = math.exp(_log_phi_diff_scalar(lo, hi))
        probs[i] /= probs[i].sum()
    return probs


def _check_mle_identifiability(
    mass: _Float, products: tuple[_Label, ...], scale_type: str
) -> tuple[str, str]:
    """Exact necessary-and-sufficient check for finite interior ordered-probit MLE."""
    n_prod, n_cat = mass.shape
    row_totals = mass.sum(axis=1)
    unobserved = [products[i] for i in range(n_prod) if row_totals[i] <= 0.0]
    if unobserved:
        labels = ", ".join(str(p) for p in unobserved)
        return "insufficient_data", (
            f"Product(s) {{{labels}}} have zero effective observations, so "
            "their locations are unidentified by MLE."
        )

    col_totals = mass.sum(axis=0)
    is_relative = scale_type in ("jar", "relative")

    if not is_relative:
        if n_cat < 2:
            return "insufficient_data", (
                "Fewer than two active categories remain after dropping empty "
                "categories."
            )
        # Every active category has positive mass after dropping empty ones.
        lows = np.array([int(np.flatnonzero(mass[i] > 0)[0]) for i in range(n_prod)])
        highs = np.array([int(np.flatnonzero(mass[i] > 0)[-1]) for i in range(n_prod)])

        extreme_low = [str(products[i]) for i in range(n_prod) if highs[i] == 0]
        extreme_high = [str(products[i]) for i in range(n_prod) if lows[i] == n_cat - 1]
        if extreme_low or extreme_high:
            parts = []
            if extreme_low:
                parts.append(
                    f"{{{', '.join(extreme_low)}}} received only the lowest "
                    "active category"
                )
            if extreme_high:
                parts.append(
                    f"{{{', '.join(extreme_high)}}} received only the highest "
                    "active category"
                )
            return "separated", (
                "The frequentist MLE does not exist because the ratings are "
                "separated: " + "; ".join(parts) + "."
            )

        # Recession cone test: every interior category c in 1..K-2 must be
        # strictly straddled by at least one product (low_i < c < high_i).
        for c in range(1, n_cat - 1):
            if not np.any((lows < c) & (highs > c)):
                return "separated", (
                    "The frequentist MLE does not exist because the ratings are "
                    "separated: no product spans strictly across category "
                    f"position {c + 1}."
                )
        return "ok", ""

    # JAR / relative scale: K = 2m + 1, odd >= 3, never drop categories.
    m = (n_cat - 1) // 2
    if col_totals[m] <= 0.0:
        return "boundary", (
            "The middle (ideal/reference) category has zero observations, so "
            "the inner symmetric boundary collapses to zero."
        )
    for j in range(1, m + 1):
        if col_totals[m - j] <= 0.0 and col_totals[m + j] <= 0.0:
            return "boundary", (
                f"Both symmetric categories ({m + 1 - j} and {m + 1 + j}) have "
                "zero observations, leaving the symmetric boundary unidentified."
            )

    lows = np.array([int(np.flatnonzero(mass[i] > 0)[0]) for i in range(n_prod)])
    highs = np.array([int(np.flatnonzero(mass[i] > 0)[-1]) for i in range(n_prod)])
    extreme_low = [str(products[i]) for i in range(n_prod) if highs[i] == 0]
    extreme_high = [str(products[i]) for i in range(n_prod) if lows[i] == n_cat - 1]
    if extreme_low or extreme_high:
        parts = []
        if extreme_low:
            parts.append(
                f"{{{', '.join(extreme_low)}}} received only the lowest category"
            )
        if extreme_high:
            parts.append(
                f"{{{', '.join(extreme_high)}}} received only the highest category"
            )
        return "separated", (
            "The frequentist MLE does not exist because the ratings are "
            "separated: " + "; ".join(parts) + "."
        )

    # Symmetric boundary-stretch recession cone tests for s = 1..m:
    # s = 1: middle category m must be strictly straddled (low_i < m < high_i).
    if not np.any((lows < m) & (highs > m)):
        return "separated", (
            "The frequentist MLE does not exist because no product has ratings "
            "both below and above the middle (ideal/reference) category."
        )
    # s = 2..m: categories c_minus = m + 1 - s and c_plus = m - 1 + s
    for s in range(2, m + 1):
        c_minus = m + 1 - s
        c_plus = m - 1 + s
        if not np.any(
            ((lows < c_minus) & (highs > c_minus))
            | ((lows < c_plus) & (highs > c_plus))
        ):
            return "separated", (
                "The frequentist MLE does not exist because the ratings are "
                "separated across symmetric category pair "
                f"({c_minus + 1}, {c_plus + 1})."
            )
    return "ok", ""


class _RatingsMLEObjective:
    """Exact negative log-likelihood, analytical gradient, and observed Hessian."""

    def __init__(self, mass: _Float, q: _Float, is_relative: bool):
        self.mass = mass
        self.n_prod, self.n_cat = mass.shape
        self.is_relative = is_relative
        self.sigma = _SQRT2 if is_relative else 1.0
        self.inv_sigma = 1.0 / self.sigma
        self.q = q
        self.total_weight = float(math.fsum(mass.ravel().tolist()))
        self.nz = self.n_prod if is_relative else self.n_prod - 1
        self.nt = (self.n_cat - 1) // 2 if is_relative else self.n_cat - 1
        self.size = self.nz + self.nt
        nz_i, nz_c = np.nonzero(mass > 0.0)
        self.nz_i = nz_i.astype(np.int64)
        self.nz_c = nz_c.astype(np.int64)
        self.nz_w = mass[nz_i, nz_c] / self.total_weight

    def unpack_unconstrained(self, eta: _Float) -> tuple[_Float, _Float, _Float]:
        """Map unconstrained eta -> (deltas_or_z, tau_params, full_boundaries)."""
        z = eta[: self.nz]
        t_raw = eta[self.nz :]
        if not self.is_relative:
            t1 = float(t_raw[0])
            if self.nt == 1:
                taus = np.array([t1], dtype=np.float64)
            else:
                taus = np.concatenate(([t1], t1 + np.cumsum(np.exp(t_raw[1:]))))
            b_full = np.concatenate(([-np.inf], taus, [np.inf]))
            return z, taus, b_full
        taus = np.cumsum(np.exp(t_raw))
        b_full = np.concatenate(([-np.inf], -taus[::-1], taus, [np.inf]))
        return z, taus, b_full

    def pack_constrained(self, z: _Float, taus: _Float) -> _Float:
        if not self.is_relative:
            if self.nt == 1:
                return np.concatenate((z, taus))
            return np.concatenate((z, [taus[0]], np.log(np.diff(taus))))
        diffs = np.concatenate(([taus[0]], np.diff(taus)))
        return np.concatenate((z, np.log(diffs)))

    def evaluate_constrained(
        self, z: _Float, taus: _Float, *, hessian: bool = False
    ) -> tuple[float, _Float, _Float]:
        """Evaluate average NLL, exact gradient, and observed Hessian in (z, taus)."""
        if not self.is_relative:
            deltas = self.q @ z
            b_full = np.concatenate(([-np.inf], taus, [np.inf]))
        else:
            deltas = z
            b_full = np.concatenate(([-np.inf], -taus[::-1], taus, [np.inf]))

        grad_delta = np.zeros(self.n_prod, dtype=np.float64)
        grad_tau = np.zeros(self.nt, dtype=np.float64)
        h_dd = np.zeros(self.n_prod, dtype=np.float64)
        h_dt = np.zeros((self.n_prod, self.nt), dtype=np.float64)
        h_tt = np.zeros((self.nt, self.nt), dtype=np.float64)

        losses: list[float] = []
        inv_s = self.inv_sigma
        inv_s2 = inv_s * inv_s
        m = self.nt

        for idx in range(len(self.nz_w)):
            i = int(self.nz_i[idx])
            c = int(self.nz_c[idx])
            w = float(self.nz_w[idx])
            lo = (b_full[c] - deltas[i]) * inv_s
            hi = (b_full[c + 1] - deltas[i]) * inv_s
            lp, rl, ru, hll, hlu, huu = _cell_logp_and_derivs(lo, hi)
            losses.append(-w * lp)

            # dl/d(delta_i) = -inv_s, du/d(delta_i) = -inv_s
            # d(-L)/d(delta_i) = (ru - rl) * inv_s
            grad_delta[i] += w * (ru - rl) * inv_s

            # Boundary indices and signs for lo (b_full[c]) and hi (b_full[c+1])
            lo_idx, lo_sgn = self._boundary_map(c, m)
            hi_idx, hi_sgn = self._boundary_map(c + 1, m)
            if lo_idx >= 0:
                # d(-L)/d(lo) = +rl; d(lo)/d(tau_{lo_idx}) = lo_sgn * inv_s
                grad_tau[lo_idx] += w * rl * lo_sgn * inv_s
            if hi_idx >= 0:
                # d(-L)/d(hi) = -ru; d(hi)/d(tau_{hi_idx}) = hi_sgn * inv_s
                grad_tau[hi_idx] -= w * ru * hi_sgn * inv_s

            if hessian:
                h_dd[i] += w * (hll + 2.0 * hlu + huu) * inv_s2
                if lo_idx >= 0:
                    h_dt[i, lo_idx] += -w * (hll + hlu) * lo_sgn * inv_s2
                    h_tt[lo_idx, lo_idx] += w * hll * inv_s2
                if hi_idx >= 0:
                    h_dt[i, hi_idx] += -w * (hlu + huu) * hi_sgn * inv_s2
                    h_tt[hi_idx, hi_idx] += w * huu * inv_s2
                if lo_idx >= 0 and hi_idx >= 0:
                    cross = w * hlu * lo_sgn * hi_sgn * inv_s2
                    h_tt[lo_idx, hi_idx] += cross
                    h_tt[hi_idx, lo_idx] += cross

        grad_z = grad_delta if self.is_relative else self.q.T @ grad_delta
        grad = np.concatenate((grad_z, grad_tau))
        if not hessian:
            return math.fsum(losses), grad, np.empty((0, 0), dtype=np.float64)

        h_out = np.zeros((self.size, self.size), dtype=np.float64)
        if self.is_relative:
            h_out[: self.nz, : self.nz] = np.diag(h_dd)
            h_out[: self.nz, self.nz :] = h_dt
            h_out[self.nz :, : self.nz] = h_dt.T
        else:
            h_out[: self.nz, : self.nz] = self.q.T @ (h_dd[:, None] * self.q)
            qt_hdt = self.q.T @ h_dt
            h_out[: self.nz, self.nz :] = qt_hdt
            h_out[self.nz :, : self.nz] = qt_hdt.T
        h_out[self.nz :, self.nz :] = h_tt
        h_out = 0.5 * (h_out + h_out.T)
        return math.fsum(losses), grad, h_out

    def _boundary_map(self, b_pos: int, m: int) -> tuple[int, float]:
        """Map b_full index in 0..K to (tau_index, sign), or (-1, 0) for +/-inf."""
        if b_pos <= 0 or b_pos >= self.n_cat:
            return -1, 0.0
        if not self.is_relative:
            return b_pos - 1, 1.0
        # b_full = [-inf, -t_m, ..., -t_1, +t_1, ..., +t_m, +inf]
        if b_pos <= m:
            return m - b_pos, -1.0
        return b_pos - m - 1, 1.0

    def evaluate_unconstrained(self, eta: _Float) -> tuple[float, _Float]:
        if np.any(np.abs(eta[self.nz :]) > 40.0):
            return math.inf, np.zeros_like(eta)
        z, taus, _ = self.unpack_unconstrained(eta)
        if not np.all(np.isfinite(taus)):
            return math.inf, np.zeros_like(eta)
        loss, grad_c, _ = self.evaluate_constrained(z, taus, hessian=False)
        if not math.isfinite(loss) or not np.all(np.isfinite(grad_c)):
            return math.inf, np.zeros_like(eta)
        gz = grad_c[: self.nz]
        gt = grad_c[self.nz :]
        if not self.is_relative:
            if self.nt == 1:
                g_eta_t = gt
            else:
                cum_gt = np.cumsum(gt[::-1])[::-1]
                g_eta_t = np.empty(self.nt, dtype=np.float64)
                g_eta_t[0] = cum_gt[0]
                g_eta_t[1:] = cum_gt[1:] * np.exp(eta[self.nz + 1 :])
        else:
            cum_gt = np.cumsum(gt[::-1])[::-1]
            g_eta_t = cum_gt * np.exp(eta[self.nz :])
        return loss, np.concatenate((gz, g_eta_t))


def _initial_starts(obj: _RatingsMLEObjective) -> list[_Float]:
    """Generate smart empirical-probit and zero-location starting points."""
    pooled = obj.mass.sum(axis=0)
    n_tot = float(pooled.sum())
    if not obj.is_relative:
        cum = np.cumsum(pooled[:-1]) / n_tot
        cum = np.clip(cum, 0.5 / (n_tot + 1.0), 1.0 - 0.5 / (n_tot + 1.0))
        taus = special.ndtri(cum)
        for k in range(1, len(taus)):
            if taus[k] <= taus[k - 1] + 0.05:
                taus[k] = taus[k - 1] + 0.05
        row_t = obj.mass.sum(axis=1, keepdims=True)
        row_cum = np.cumsum(obj.mass[:, :-1], axis=1) / row_t
        row_cum = np.clip(row_cum, 0.5 / (row_t + 1.0), 1.0 - 0.5 / (row_t + 1.0))
        # Phi(tau_k - delta_i) ~= row_cum => delta_i ~= mean_k(tau_k - Phi^-1(row_cum))
        est_delta = np.mean(taus[None, :] - special.ndtri(row_cum), axis=1)
        est_delta -= est_delta.mean()
        z_emp = obj.q.T @ est_delta
        return [
            obj.pack_constrained(z_emp, taus),
            obj.pack_constrained(np.zeros(obj.nz, dtype=np.float64), taus),
        ]
    m = obj.nt
    sym_p = np.empty(m, dtype=np.float64)
    for j in range(1, m + 1):
        sym_p[j - 1] = 0.5 * (pooled[m - j] + pooled[m + j]) / n_tot
    # Inner cumulative mass: P(|Z| <= tau_j / sqrt(2)) = pooled[m]/n + 2*sum sym_p
    mid_p = pooled[m] / n_tot
    taus = np.empty(m, dtype=np.float64)
    running = mid_p
    for j in range(m):
        # Phi(tau_{j+1}/sqrt(2)) = 0.5 + running / 2
        q_val = min(
            max(0.5 + 0.5 * running, 0.5 + 0.25 / (n_tot + 1.0)),
            1.0 - 0.5 / (n_tot + 1.0),
        )
        t_val = _SQRT2 * float(special.ndtri(q_val))
        if j > 0 and t_val <= taus[j - 1] + 0.05:
            t_val = taus[j - 1] + 0.05
        taus[j] = max(t_val, 0.05)
        running += 2.0 * sym_p[j]
    scores = np.arange(-m, m + 1, dtype=np.float64)
    emp_delta = (obj.mass @ scores) / obj.mass.sum(axis=1) * 0.5
    return [
        obj.pack_constrained(emp_delta, taus),
        obj.pack_constrained(np.zeros(obj.nz, dtype=np.float64), taus),
    ]


@dataclass(frozen=True)
class _RatingsMLEOptimum:
    z: _Float
    taus: _Float
    loss: float
    hessian: _Float
    status: str


def _valid_taus(taus: _Float, is_relative: bool) -> bool:
    if not np.all(np.isfinite(taus)):
        return False
    if is_relative and taus[0] <= 1e-12:
        return False
    if len(taus) > 1 and np.any(np.diff(taus) <= 1e-12):
        return False
    return True


def _certified_hessian(h: _Float) -> bool:
    if not np.all(np.isfinite(h)):
        return False
    eigvals = np.linalg.eigvalsh(h)
    low, high = float(eigvals[0]), float(eigvals[-1])
    return low > 1e-10 * max(1.0, high) and high / low <= 1e12


def _fit_ratings_mle_objective(obj: _RatingsMLEObjective) -> _RatingsMLEOptimum:
    starts = _initial_starts(obj)
    best_eta = starts[0]
    best_loss, _ = obj.evaluate_unconstrained(best_eta)

    for start in starts:
        res = optimize.minimize(
            obj.evaluate_unconstrained,
            start,
            method="BFGS",
            jac=True,
            options={"maxiter": 500, "gtol": 1e-11},
        )
        if np.all(np.isfinite(res.x)) and math.isfinite(float(res.fun)):
            if float(res.fun) < best_loss:
                best_eta = np.asarray(res.x, dtype=np.float64)
                best_loss = float(res.fun)

    z, taus, _ = obj.unpack_unconstrained(best_eta)
    loss, grad, hess = obj.evaluate_constrained(z, taus, hessian=True)

    for _ in range(25):
        grad_norm = float(np.linalg.norm(grad, np.inf))
        if grad_norm <= 1e-13:
            break
        if not np.all(np.isfinite(hess)):
            break
        try:
            eigvals = np.linalg.eigvalsh(hess)
            if eigvals[0] <= 1e-12 * max(1.0, eigvals[-1]):
                break
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        step_norm = float(np.linalg.norm(step, np.inf))
        if max(grad_norm, step_norm) <= 1e-12:
            break
        alpha = 1.0
        accepted = False
        for _ in range(30):
            z_new = z + alpha * step[: obj.nz]
            t_new = taus + alpha * step[obj.nz :]
            if _valid_taus(t_new, obj.is_relative):
                l_new, g_new, _ = obj.evaluate_constrained(z_new, t_new, hessian=False)
                if math.isfinite(l_new) and np.all(np.isfinite(g_new)):
                    if l_new <= loss + 16.0 * np.finfo(float).eps * max(
                        1.0, abs(loss)
                    ) and (
                        float(np.linalg.norm(g_new, np.inf)) < grad_norm or l_new < loss
                    ):
                        z, taus = z_new, t_new
                        loss, grad, hess = obj.evaluate_constrained(
                            z, taus, hessian=True
                        )
                        accepted = True
                        break
            alpha *= 0.5
        if not accepted:
            break

    stationary = float(np.linalg.norm(grad, np.inf)) <= 1e-7
    certified = _certified_hessian(hess)
    min_gap = float(np.min(np.diff(taus))) if len(taus) > 1 else math.inf
    boundary_ok = (not obj.is_relative or float(taus[0]) > 1e-10) and min_gap > 1e-10

    if not boundary_ok:
        status = "boundary"
    elif stationary and not certified:
        status = "singular"
    elif stationary and certified:
        status = "ok"
    else:
        status = "did_not_converge"

    return _RatingsMLEOptimum(z=z, taus=taus, loss=loss, hessian=hess, status=status)


def _null_probs(mass: _Float, is_relative: bool) -> _Float:
    pooled = mass.sum(axis=0)
    n_tot = float(math.fsum(pooled.tolist()))
    if not is_relative:
        return pooled / n_tot
    n_cat = len(pooled)
    m = (n_cat - 1) // 2
    p0 = np.zeros(n_cat, dtype=np.float64)
    p0[m] = float(pooled[m]) / n_tot
    for j in range(1, m + 1):
        p_sym = float(pooled[m - j] + pooled[m + j]) / (2.0 * n_tot)
        p0[m - j] = p_sym
        p0[m + j] = p_sym
    return p0


def _null_log_likelihood(mass: _Float, is_relative: bool) -> float:
    """Exact null log-likelihood under H0: delta_1 = ... = delta_P = 0."""
    pooled = mass.sum(axis=0)
    p0 = _null_probs(mass, is_relative)
    terms = [
        float(c) * math.log(float(prob))
        for c, prob in zip(pooled, p0, strict=True)
        if c > 0.0
    ]
    return math.fsum(terms)


def _centered_lrt_stat(mass: _Float, pred_probs: _Float, is_relative: bool) -> float:
    p0 = _null_probs(mass, is_relative)
    row_totals = mass.sum(axis=1)
    terms: list[float] = []
    for i in range(mass.shape[0]):
        n_i = float(row_totals[i])
        if n_i <= 0.0:
            continue
        for c in range(mass.shape[1]):
            m_ic = float(mass[i, c])
            p_hat = float(pred_probs[i, c])
            p_null = float(p0[c])
            diff = p_hat - p_null
            if m_ic == 0.0:
                terms.append(-n_i * diff)
                continue
            if p_null <= 0.0 or p_hat <= 0.0:
                continue
            u = diff / p_null
            if abs(u) < 1e-4:
                log1p_minus_u = -(u * u) * (
                    0.5 - u / 3.0 + (u * u) * 0.25 - (u**3) * 0.2 + (u**4) / 6.0
                )
                terms.append((m_ic - n_i * p_null) * u + m_ic * log1p_minus_u)
            elif abs(u) < 0.5:
                terms.append(m_ic * math.log1p(u) - n_i * diff)
            else:
                terms.append(m_ic * (math.log(p_hat) - math.log(p_null)) - n_i * diff)
    return max(0.0, 2.0 * math.fsum(terms))


def _mle_wald_inference(
    est: _Float, se: _Float, critical: float, *, weighted: bool
) -> dict[str, _Float]:
    z_stat = np.full(len(est), np.nan, dtype=np.float64)
    if not weighted:
        np.divide(est, se, out=z_stat, where=se > 0.0)
    return {
        "estimate": est,
        "se": se,
        "ci_low": est - critical * se,
        "ci_high": est + critical * se,
        "z_stat": z_stat,
        "p_value": 2.0 * special.ndtr(-np.abs(z_stat)),
    }


@dataclass(frozen=True)
class FrequentistRatingsResult:
    """Maximum likelihood estimates and observed-information intervals for ratings."""

    products: tuple[_Label, ...]
    categories: tuple[_Label, ...]
    active_categories: tuple[_Label, ...]
    dropped_categories: tuple[_Label, ...]
    scale_type: str
    reference: _Label
    conf_level: float
    is_weighted_likelihood: bool
    has_soft_ratings: bool
    has_non_unit_weights: bool
    converged: bool
    status: str
    status_message: str
    product_summary: pd.DataFrame
    boundary_summary: pd.DataFrame
    pairwise_summary: pd.DataFrame
    predicted_probs: pd.DataFrame
    ideal_proportions: pd.DataFrame | None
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

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the maximum likelihood ratings fit or its failure status."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def summary(self) -> pd.DataFrame:
        """Return a copy of the product estimates."""
        return self.product_summary.copy()

    def plot(self) -> Any:
        """Return a forest plot of MLE product locations and Wald CIs."""
        import plotly.graph_objects as go

        tab = self.product_summary
        est, low, high = tab["estimate"], tab["ci_low"], tab["ci_high"]
        fig = go.Figure(
            go.Scatter(
                x=est,
                y=tab["product"],
                mode="markers",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": high - est,
                    "arrayminus": est - low,
                },
            )
        )
        fig.add_vline(x=0.0, line_dash="dash", line_color="gray")
        xlabel = (
            "Deviation from ideal (d′ scale)"
            if self.scale_type == "jar"
            else "Deviation from reference (d′ scale)"
            if self.scale_type == "relative"
            else "Product location (d′ scale)"
        )
        return fig.update_layout(xaxis_title=xlabel, yaxis_title="Product")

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


@dataclass
class BayesRatingsResult:
    """Posterior summaries for aggregate or hierarchical Thurstonian ratings."""

    products: tuple[_Label, ...]
    categories: tuple[_Label, ...]
    scale_type: str
    reference: _Label
    engine: str
    sampler: str | None
    is_hierarchical: bool
    is_weighted_likelihood: bool
    product_summary: pd.DataFrame
    boundary_summary: pd.DataFrame
    pairwise_summary: pd.DataFrame
    predicted_probs: pd.DataFrame
    ideal_proportions: pd.DataFrame | None
    tau_subject_summary: pd.DataFrame | None
    subject_summary: pd.DataFrame | None
    diagnostics: dict[str, Any]
    hdi_prob: float = 0.95
    has_soft_ratings: bool = False
    has_non_unit_weights: bool = False
    unobserved_products: tuple[_Label, ...] = ()

    def interpret(self, delta: float | None = None, prob: float | None = None) -> str:
        """Describe the Bayesian ratings fit in plain English."""
        from sensbayes.interpret import interpret

        return interpret(self, delta, prob)

    def summary(self) -> pd.DataFrame:
        """Return posterior product summaries on the requested reference scale."""
        return self.product_summary.copy()

    def plot(self) -> Any:
        """Return a forest plot of posterior product locations and HDIs."""
        import plotly.graph_objects as go

        tab = self.product_summary
        mean, low, high = tab["mean"], tab["hdi_low"], tab["hdi_high"]
        fig = go.Figure(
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
        )
        fig.add_vline(x=0.0, line_dash="dash", line_color="gray")
        xlabel = (
            "Deviation from ideal (d′ scale)"
            if self.scale_type == "jar"
            else "Deviation from reference (d′ scale)"
            if self.scale_type == "relative"
            else "Product location (d′ scale)"
        )
        return fig.update_layout(xaxis_title=xlabel, yaxis_title="Product")

    def to_dict(self) -> dict[str, Any]:
        """Convert summaries to JSON-compatible records."""
        output = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, pd.DataFrame):
                value = value.to_dict(orient="records")
            output[field.name] = _to_jsonable(value)
        return output

    def to_json(self, **kwargs: Any) -> str:
        """Serialize summaries to JSON."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def _build_mle_result(
    data: _RatingsData,
    active_mass: _Float,
    active_cats: tuple[_Label, ...],
    dropped_cats: tuple[_Label, ...],
    obj: _RatingsMLEObjective | None,
    opt: _RatingsMLEOptimum | None,
    status: str,
    message: str,
    conf_level: float,
    delta: float | None,
) -> FrequentistRatingsResult:
    labels = data.products
    n_prod = len(labels)
    n_cat_active = len(active_cats)
    n_bounds = max(0, n_cat_active - 1)
    boundary_names = [f"tau_{k + 1}" for k in range(n_bounds)]
    critical = float(stats.norm.isf((1.0 - conf_level) / 2.0))

    pair_a: list[_Label] = []
    pair_b: list[_Label] = []
    if data.is_relative:
        base = data.baseline_label
        for i in range(n_prod):
            pair_a.append(labels[i])
            pair_b.append(base)
    for i, j in itertools.combinations(range(n_prod), 2):
        pair_a.append(labels[i])
        pair_b.append(labels[j])
    n_pairs = len(pair_a)

    prod_est = np.full(n_prod, np.nan, dtype=np.float64)
    prod_se = np.full(n_prod, np.nan, dtype=np.float64)
    bound_est = np.full(n_bounds, np.nan, dtype=np.float64)
    bound_se = np.full(n_bounds, np.nan, dtype=np.float64)
    pair_est = np.full(n_pairs, np.nan, dtype=np.float64)
    pair_se = np.full(n_pairs, np.nan, dtype=np.float64)

    row_totals = active_mass.sum(axis=1)
    obs_probs = np.full_like(active_mass, np.nan)
    pos_rows = row_totals > 0.0
    obs_probs[pos_rows] = active_mass[pos_rows] / row_totals[pos_rows, None]
    pred_probs_mat = np.full_like(active_mass, np.nan)

    ideal_df: pd.DataFrame | None = (
        pd.DataFrame(
            {
                "category": list(active_cats),
                "probability": np.full(n_cat_active, np.nan),
            }
        )
        if data.is_relative
        else None
    )

    ll: float | None = None
    null_ll: float | None = None
    aic: float | None = None
    bic: float | None = None
    lrt_stat: float | None = None
    lrt_df: int | None = None
    lrt_p: float | None = None
    wald_stat: float | None = None
    wald_df: int | None = None
    wald_p: float | None = None

    total_weight = float(math.fsum(data.cell_mass.ravel().tolist()))
    n_params = obj.size if obj is not None else 0

    if opt is not None and obj is not None and status == "ok":
        z, taus = opt.z, opt.taus
        ll = -obj.total_weight * opt.loss
        null_ll = _null_log_likelihood(active_mass, data.is_relative)

        factor = linalg.cho_factor(opt.hessian, lower=True)
        chol = np.tril(factor[0])

        def standard_errors(jac: _Float) -> _Float:
            whitened = linalg.solve_triangular(chol, jac.T, lower=True)
            return np.asarray(
                np.linalg.norm(whitened, axis=0) / math.sqrt(obj.total_weight),
                dtype=np.float64,
            )

        if not data.is_relative:
            deltas_cen = data.q @ z
            if data.ref is None:
                basis = data.q
                ref_row = np.zeros(obj.nz, dtype=np.float64)
                shift = 0.0
            else:
                ref_row = data.q[data.ref]
                basis = data.q - ref_row
                shift = float(deltas_cen[data.ref])

            prod_est = basis @ z
            prod_se = standard_errors(np.c_[basis, np.zeros((n_prod, obj.nt))])
            if data.ref is not None:
                prod_est[data.ref] = 0.0
                prod_se[data.ref] = 0.0

            bound_est = taus - shift
            # d(tau_k - delta_ref) / d(z, tau) = [-ref_row, e_k]
            bound_jac = np.c_[
                np.broadcast_to(-ref_row, (obj.nt, obj.nz)), np.eye(obj.nt)
            ]
            bound_se = standard_errors(bound_jac)

            if n_pairs > 0:
                pair_rows = np.array(
                    [
                        data.q[i] - data.q[j]
                        for i, j in itertools.combinations(range(n_prod), 2)
                    ],
                    dtype=np.float64,
                )
                pair_est = pair_rows @ z
                pair_se = standard_errors(np.c_[pair_rows, np.zeros((n_pairs, obj.nt))])

            pred_probs_mat = _ordered_probit_probs(deltas_cen, taus, 1.0)
        else:
            deltas_rep = z
            prod_est = deltas_rep.copy()
            prod_se = standard_errors(np.c_[np.eye(n_prod), np.zeros((n_prod, obj.nt))])

            # Symmetric boundaries: [-t_m, ..., -t_1, +t_1, ..., +t_m]
            m = obj.nt
            bound_est = np.concatenate((-taus[::-1], taus))
            sym_t_jac = np.zeros((2 * m, m), dtype=np.float64)
            for idx_b in range(m):
                sym_t_jac[idx_b, m - 1 - idx_b] = -1.0
                sym_t_jac[m + idx_b, idx_b] = 1.0
            bound_jac = np.c_[np.zeros((2 * m, n_prod)), sym_t_jac]
            bound_se = standard_errors(bound_jac)

            pair_jac_rows = []
            for i in range(n_prod):
                row = np.zeros(n_prod, dtype=np.float64)
                row[i] = 1.0
                pair_jac_rows.append(row)
            for i, j in itertools.combinations(range(n_prod), 2):
                row = np.zeros(n_prod, dtype=np.float64)
                row[i] = 1.0
                row[j] = -1.0
                pair_jac_rows.append(row)
            pair_mat = np.asarray(pair_jac_rows, dtype=np.float64)
            pair_est = pair_mat @ deltas_rep
            pair_se = standard_errors(np.c_[pair_mat, np.zeros((n_pairs, obj.nt))])

            pred_probs_mat = _ordered_probit_probs(deltas_rep, bound_est, _SQRT2)
            ideal_probs = _ordered_probit_probs(
                np.zeros(1, dtype=np.float64), bound_est, _SQRT2
            )[0]
            ideal_df = pd.DataFrame(
                {"category": list(active_cats), "probability": ideal_probs}
            )

        if not data.weighted:
            aic = 2.0 * n_params - 2.0 * ll
            bic = math.log(obj.total_weight) * n_params - 2.0 * ll
            lr = _centered_lrt_stat(active_mass, pred_probs_mat, obj.is_relative)
            df_omni = obj.nz
            lrt_stat = lr
            lrt_df = df_omni
            lrt_p = float(stats.chi2.sf(lr, df_omni))

            # Omnibus Wald test for H0: z = 0 using marginal Cov(z) = (H^{-1})_zz
            cov_full = linalg.cho_solve(factor, np.eye(obj.size)) / obj.total_weight
            cov_zz = cov_full[: obj.nz, : obj.nz]
            w_stat = float(z @ linalg.solve(cov_zz, z, assume_a="pos"))
            wald_stat = max(0.0, w_stat)
            wald_df = df_omni
            wald_p = float(stats.chi2.sf(wald_stat, df_omni))

    prod_inf = _mle_wald_inference(prod_est, prod_se, critical, weighted=data.weighted)
    pair_inf = _mle_wald_inference(pair_est, pair_se, critical, weighted=data.weighted)
    if delta is not None:
        sim = np.full(n_pairs, np.nan, dtype=np.float64)
        if not data.weighted:
            np.divide(np.abs(pair_est) - delta, pair_se, out=sim, where=pair_se > 0.0)
        pair_inf["p_similar"] = special.ndtr(sim)

    product_df = pd.DataFrame(
        {"product": list(labels), "rating_mean": data.rating_means, **prod_inf}
    )
    boundary_df = pd.DataFrame(
        {
            "boundary": boundary_names,
            "estimate": bound_est,
            "se": bound_se,
            "ci_low": bound_est - critical * bound_se,
            "ci_high": bound_est + critical * bound_se,
        }
    )
    pairwise_df = pd.DataFrame({"product_a": pair_a, "product_b": pair_b, **pair_inf})

    pred_rows = [
        {
            "product": labels[i],
            "category": active_cats[c],
            "observed_prob": float(obs_probs[i, c]),
            "predicted_prob": float(pred_probs_mat[i, c]),
        }
        for i in range(n_prod)
        for c in range(n_cat_active)
    ]
    predicted_df = pd.DataFrame(pred_rows)

    return FrequentistRatingsResult(
        products=labels,
        categories=data.categories,
        active_categories=active_cats,
        dropped_categories=dropped_cats,
        scale_type=data.scale_type,
        reference=data.reference_label,
        conf_level=conf_level,
        is_weighted_likelihood=data.weighted,
        has_soft_ratings=data.has_soft_ratings,
        has_non_unit_weights=data.has_non_unit_weights,
        converged=status == "ok",
        status=status,
        status_message=message,
        product_summary=product_df,
        boundary_summary=boundary_df,
        pairwise_summary=pairwise_df,
        predicted_probs=predicted_df,
        ideal_proportions=ideal_df,
        log_likelihood=ll,
        null_log_likelihood=null_ll,
        n_params=n_params,
        total_weight=total_weight,
        aic=aic,
        bic=bic,
        lrt_stat=lrt_stat,
        lrt_df=lrt_df,
        lrt_p=lrt_p,
        wald_stat=wald_stat,
        wald_df=wald_df,
        wald_p=wald_p,
    )


def ratings_mle(
    counts: Any = None,
    *,
    data: Any = None,
    product: Any = None,
    rating: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    categories: Sequence[_Label] | None = None,
    n_categories: int | None = None,
    reference: _Label | None = None,
    scale_type: str = "standard",
    delta: float | None = None,
    conf_level: float = 0.95,
) -> FrequentistRatingsResult:
    """Fit Thurstonian ordered-category ratings by maximum likelihood.

    Supports standard ordered-category scales (``scale_type="standard"``,
    unit perceptual variance, reference product anchored at 0 or zero-sum
    ``reference="mean"``) and Just-About-Right / Relative scales
    (``scale_type="jar"`` or ``"relative"``, odd ``K >= 3`` categories with
    symmetric boundaries around ideal/reference at 0 and difference variance 2).

    Uses exact analytical gradients and exact observed Fisher information
    Hessians with explicit separation and boundary diagnostics. For
    ``scale_type="jar"`` or ``"relative"`` with long rating data, pass
    ``n_categories`` or ``categories`` to fix the middle category unambiguously.
    """
    if (
        isinstance(conf_level, bool)
        or not isinstance(conf_level, Real)
        or not math.isfinite(float(conf_level))
        or not 0.0 < float(conf_level) < 1.0
    ):
        raise ValueError("conf_level must be finite and in (0, 1)")
    if delta is not None and (
        isinstance(delta, bool)
        or not isinstance(delta, Real)
        or not math.isfinite(float(delta))
        or float(delta) <= 0.0
    ):
        raise ValueError("delta must be finite and positive")

    conf_level = float(conf_level)
    delta_val = None if delta is None else float(delta)

    prep = _prepare_ratings(
        counts=counts,
        data=data,
        product=product,
        rating=rating,
        weights=weights,
        soft_pmfs=soft_pmfs,
        products=products,
        categories=categories,
        n_categories=n_categories,
        reference=reference,
        scale_type=scale_type,
        hierarchical=False,
        reject_soft_underflow=True,
    )

    active_mass = prep.cell_mass
    active_cats = prep.categories
    dropped_cats: tuple[_Label, ...] = ()
    if not prep.is_relative:
        col_totals = active_mass.sum(axis=0)
        keep = col_totals > 0.0
        if not np.all(keep):
            dropped_cats = tuple(
                prep.categories[c] for c in range(len(prep.categories)) if not keep[c]
            )
            active_cats = tuple(
                prep.categories[c] for c in range(len(prep.categories)) if keep[c]
            )
            active_mass = active_mass[:, keep]
            warnings.warn(
                f"Dropped empty rating categories for standard scale MLE: "
                f"{list(dropped_cats)!r}.",
                UserWarning,
                stacklevel=2,
            )

    status, message = _check_mle_identifiability(
        active_mass, prep.products, prep.scale_type
    )
    if status != "ok":
        return _build_mle_result(
            prep,
            active_mass,
            active_cats,
            dropped_cats,
            None,
            None,
            status,
            message,
            conf_level,
            delta_val,
        )

    obj = _RatingsMLEObjective(active_mass, prep.q, prep.is_relative)
    opt = _fit_ratings_mle_objective(obj)
    if prep.weighted and opt.status == "ok":
        warnings.warn(_RATINGS_MLE_WEIGHT_NOTE, UserWarning, stacklevel=2)
    return _build_mle_result(
        prep,
        active_mass,
        active_cats,
        dropped_cats,
        obj,
        opt,
        opt.status,
        _RATINGS_MLE_MESSAGES[opt.status],
        conf_level,
        delta_val,
    )


def _sample_summary(samples: _Float, prob: float) -> dict[str, float]:
    low, high = _hdi_from_samples(samples, prob)
    return {
        "mean": float(np.mean(samples)),
        "sd": float(np.std(samples, ddof=1)),
        "median": float(np.median(samples)),
        "hdi_low": low,
        "hdi_high": high,
    }


def _report_ratings_bayes(
    data: _RatingsData,
    deltas: _Float,  # (n_draws, P) centered (standard) or direct vs ideal (JAR/rel)
    boundaries: _Float,  # (n_draws, K-1) centered (standard) or symmetric (JAR/rel)
    delta: float | None,
    prob: float,
    *,
    engine: str,
    sampler: str | None,
    diagnostics: dict[str, Any],
    tau_subject: _Float | None = None,  # (n_draws,)
    subject_shifts: _Float | None = None,  # (n_draws, S)
) -> BayesRatingsResult:
    n_draws, n_prod = deltas.shape
    n_cat = len(data.categories)

    if not data.is_relative and data.ref is not None:
        shift = deltas[:, [data.ref]]
        rep_deltas = deltas - shift
        rep_bounds = boundaries - shift
    else:
        rep_deltas = deltas
        rep_bounds = boundaries

    # prob_best: closest to ideal (min |delta|) for JAR; highest location otherwise
    if data.scale_type == "jar":
        winners = np.argmin(np.abs(deltas), axis=1)
    else:
        winners = np.argmax(deltas, axis=1)
    prob_best = np.bincount(winners, minlength=n_prod).astype(np.float64) / n_draws

    prod_rows = []
    for i, plab in enumerate(data.products):
        if not data.is_relative and data.ref == i:
            stats_d = dict.fromkeys(
                ["mean", "sd", "median", "hdi_low", "hdi_high"], 0.0
            )
        else:
            stats_d = _sample_summary(rep_deltas[:, i], prob)
        prod_rows.append(
            {
                "product": plab,
                "rating_mean": float(data.rating_means[i]),
                **stats_d,
                "prob_best": float(prob_best[i]),
            }
        )

    bound_rows = [
        {"boundary": f"tau_{k + 1}", **_sample_summary(rep_bounds[:, k], prob)}
        for k in range(n_cat - 1)
    ]

    pair_rows = []

    def _add_pair(a_lab: _Label, b_lab: _Label, contrast: _Float) -> None:
        row: dict[str, Any] = {
            "product_a": a_lab,
            "product_b": b_lab,
            **_sample_summary(contrast, prob),
            "prob_greater": float(np.mean(contrast > 0.0)),
        }
        if delta is not None:
            row["prob_similar"] = float(np.mean(np.abs(contrast) <= delta))
            row["prob_different"] = float(np.mean(np.abs(contrast) > delta))
        pair_rows.append(row)

    if data.is_relative:
        base = data.baseline_label
        for i in range(n_prod):
            _add_pair(data.products[i], base, deltas[:, i])
    for i, j in itertools.combinations(range(n_prod), 2):
        _add_pair(data.products[i], data.products[j], deltas[:, i] - deltas[:, j])

    inv_s_pred: float | _Float = (
        1.0 / np.sqrt(data.sigma * data.sigma + tau_subject[:, None] ** 2)
        if tau_subject is not None
        else 1.0 / data.sigma
    )
    row_totals = data.cell_mass.sum(axis=1)
    obs_probs = np.full_like(data.cell_mass, np.nan)
    pos_rows = row_totals > 0.0
    obs_probs[pos_rows] = data.cell_mass[pos_rows] / row_totals[pos_rows, None]

    pred_mean = np.empty((n_prod, n_cat), dtype=np.float64)
    for i in range(n_prod):
        scaled = (boundaries - deltas[:, [i]]) * inv_s_pred
        cdfs = special.ndtr(scaled)
        p_mat = np.empty((n_draws, n_cat), dtype=np.float64)
        p_mat[:, 0] = cdfs[:, 0]
        if n_cat > 2:
            p_mat[:, 1:-1] = np.maximum(0.0, np.diff(cdfs, axis=1))
        p_mat[:, -1] = np.maximum(0.0, 1.0 - cdfs[:, -1])
        m_p = p_mat.mean(axis=0)
        pred_mean[i] = m_p / m_p.sum()

    pred_rows = [
        {
            "product": data.products[i],
            "category": data.categories[c],
            "observed_prob": float(obs_probs[i, c]),
            "predicted_prob": float(pred_mean[i, c]),
        }
        for i in range(n_prod)
        for c in range(n_cat)
    ]

    ideal_df: pd.DataFrame | None = None
    if data.is_relative:
        cdfs_ideal = special.ndtr(boundaries * inv_s_pred)
        ideal_mat = np.empty((n_draws, n_cat), dtype=np.float64)
        ideal_mat[:, 0] = cdfs_ideal[:, 0]
        if n_cat > 2:
            ideal_mat[:, 1:-1] = np.maximum(0.0, np.diff(cdfs_ideal, axis=1))
        ideal_mat[:, -1] = np.maximum(0.0, 1.0 - cdfs_ideal[:, -1])
        ideal_rows = [
            {"category": data.categories[c], **_sample_summary(ideal_mat[:, c], prob)}
            for c in range(n_cat)
        ]
        ideal_df = pd.DataFrame(ideal_rows)

    tau_subj_df = (
        None
        if tau_subject is None
        else pd.DataFrame([_sample_summary(tau_subject, prob)])
    )
    subj_df = (
        None
        if subject_shifts is None
        else pd.DataFrame(
            [
                {"subject_id": slab, **_sample_summary(subject_shifts[:, s], prob)}
                for s, slab in enumerate(data.subjects)
            ]
        )
    )

    return BayesRatingsResult(
        products=data.products,
        categories=data.categories,
        scale_type=data.scale_type,
        reference=data.reference_label,
        engine=engine,
        sampler=sampler,
        is_hierarchical=data.hierarchical,
        is_weighted_likelihood=data.weighted,
        product_summary=pd.DataFrame(prod_rows),
        boundary_summary=pd.DataFrame(bound_rows),
        pairwise_summary=pd.DataFrame(pair_rows),
        predicted_probs=pd.DataFrame(pred_rows),
        ideal_proportions=ideal_df,
        tau_subject_summary=tau_subj_df,
        subject_summary=subj_df,
        diagnostics=diagnostics,
        hdi_prob=prob,
        has_soft_ratings=data.has_soft_ratings,
        has_non_unit_weights=data.has_non_unit_weights,
        unobserved_products=data.unobserved_products,
    )


def _fit_ratings_bayes(
    data: _RatingsData,
    location_prior: Prior | None,
    tau_prior: Prior | None,
    sigma_prior: Prior | None,
    delta: float | None,
    hdi_prob: float,
    backend: str,
    sampler: str | None,
    sampling: _Sampling,
) -> BayesRatingsResult:
    d_prior = Prior.normal(0.0, 2.5) if location_prior is None else location_prior
    if not isinstance(d_prior, Prior) or d_prior.family != "normal" or d_prior.loc != 0:
        raise ValueError("Location prior must be Normal(0, positive scale)")

    if data.is_relative:
        t_prior = Prior.half_normal(2.0) if tau_prior is None else tau_prior
        if (
            not isinstance(t_prior, Prior)
            or t_prior.family != "half_normal"
            or t_prior.loc != 0
        ):
            raise ValueError(
                "For scale_type='jar' or 'relative', tau_prior must be "
                "HalfNormal(positive scale)"
            )
    else:
        t_prior = Prior.normal(0.0, 2.0) if tau_prior is None else tau_prior
        if (
            not isinstance(t_prior, Prior)
            or t_prior.family != "normal"
            or t_prior.loc != 0
        ):
            raise ValueError(
                "For scale_type='standard', tau_prior must be Normal(0, positive scale)"
            )

    s_prior = Prior.half_normal(0.5) if sigma_prior is None else sigma_prior
    if (
        not isinstance(s_prior, Prior)
        or s_prior.family != "half_normal"
        or s_prior.loc != 0
    ):
        raise ValueError("sigma_prior must be HalfNormal(positive scale)")

    if delta is not None and (
        isinstance(delta, (bool, np.bool_))
        or not isinstance(delta, Real)
        or not math.isfinite(float(delta))
        or float(delta) <= 0.0
    ):
        raise ValueError("delta must be positive and finite")
    delta_val = None if delta is None else float(delta)

    if (
        isinstance(hdi_prob, (bool, np.bool_))
        or not isinstance(hdi_prob, Real)
        or not 0.0 < float(hdi_prob) < 1.0
    ):
        raise ValueError("hdi_prob must be strictly between zero and one")
    hdi_val = float(hdi_prob)

    if isinstance(sampling.cores, (bool, np.bool_)):
        raise ValueError("cores must be an integer")
    if (
        any(
            isinstance(x, bool) or not isinstance(x, Integral)
            for x in (sampling.chains, sampling.tune, sampling.draws)
        )
        or sampling.chains < 1
        or sampling.tune < 0
        or sampling.draws < 2
        or not 0.0 < sampling.target_accept < 1.0
        or (
            sampling.cores is not None
            and (not isinstance(sampling.cores, Integral) or sampling.cores < 1)
        )
    ):
        raise ValueError("Invalid MCMC chains, tune, draws, target_accept, or cores")

    if data.unobserved_products:
        warnings.warn(
            f"Unobserved product(s) {list(data.unobserved_products)!r}: "
            "posterior locations for these products are prior-driven.",
            UserWarning,
            stacklevel=3,
        )

    if data.weighted:
        warnings.warn(
            "Scalar weights or soft PMFs produce a tempered cross-entropy "
            "pseudo-posterior. Credible intervals depend on the chosen weights "
            "rather than an independent human sample size.",
            UserWarning,
            stacklevel=3,
        )

    engine = backend.strip().lower()
    if engine == "auto":
        if sampler is not None and sampler.strip().lower() == "nuts":
            engine = "numpyro"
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
    if engine not in ("pymc", "numpyro"):
        raise ValueError(
            f"Unsupported ratings backend {backend!r}; expected "
            "'auto', 'pymc', or 'numpyro'"
        )

    module = load_backend(engine, sampler=sampler)
    runner = (
        module.fit_hierarchical_ratings if data.hierarchical else module.fit_ratings
    )
    result: BayesRatingsResult = runner(
        data=data,
        dprime_scale=float(d_prior.scale),
        tau_scale=float(t_prior.scale),
        sigma_scale=float(s_prior.scale),
        delta=delta_val,
        prob=hdi_val,
        sampler=sampler,
        sampling=sampling,
    )
    return result


def ratings_bayes(
    counts: Any = None,
    *,
    data: Any = None,
    product: Any = None,
    rating: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    categories: Sequence[_Label] | None = None,
    n_categories: int | None = None,
    reference: _Label | None = None,
    scale_type: str = "standard",
    dprime_prior: Prior | None = None,
    tau_prior: Prior | None = None,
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
) -> BayesRatingsResult:
    """Fit Bayesian Thurstonian ordered-category ratings via MCMC.

    Handles standard ordered-category scales (``scale_type="standard"``) and
    Just-About-Right / Relative scales (``scale_type="jar"`` or ``"relative"``),
    including zero-variance or separated products, empty categories, and
    weighted ``soft_pmfs`` (such as probabilistic SSR category distributions).
    Non-unit weights and active soft PMFs trigger a pseudo-posterior warning.
    """
    prep = _prepare_ratings(
        counts=counts,
        data=data,
        product=product,
        rating=rating,
        weights=weights,
        soft_pmfs=soft_pmfs,
        products=products,
        categories=categories,
        n_categories=n_categories,
        reference=reference,
        scale_type=scale_type,
        hierarchical=False,
    )
    return _fit_ratings_bayes(
        prep,
        dprime_prior,
        tau_prior,
        None,
        delta,
        hdi_prob,
        backend,
        sampler,
        _Sampling(chains, tune, draws, target_accept, random_seed, cores),
    )


def hierarchical_ratings_bayes(
    data: Any = None,
    *,
    product: Any = None,
    rating: Any = None,
    subject_id: Any = None,
    weights: Any = None,
    soft_pmfs: Any = None,
    products: Sequence[_Label] | None = None,
    categories: Sequence[_Label] | None = None,
    n_categories: int | None = None,
    reference: _Label | None = None,
    scale_type: str = "standard",
    mu_prior: Prior | None = None,
    tau_prior: Prior | None = None,
    sigma_prior: Prior | None = None,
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
) -> BayesRatingsResult:
    """Fit hierarchical Thurstonian ordered-category ratings with subject intercepts.

    Models individual-level panelist scale-usage shifts via a non-centered
    random intercept ``u_subject = tau_subject * z_subject`` alongside
    population product locations on the d′ scale and ordered category boundaries.
    Requires at least two active subjects. Non-unit weights and active soft
    PMFs trigger a pseudo-posterior warning.
    """
    prep = _prepare_ratings(
        counts=None,
        data=data,
        product=product,
        rating=rating,
        subject_id=subject_id,
        weights=weights,
        soft_pmfs=soft_pmfs,
        products=products,
        categories=categories,
        n_categories=n_categories,
        reference=reference,
        scale_type=scale_type,
        hierarchical=True,
    )
    return _fit_ratings_bayes(
        prep,
        mu_prior,
        tau_prior,
        sigma_prior,
        delta,
        hdi_prob,
        backend,
        sampler,
        _Sampling(chains, tune, draws, target_accept, random_seed, cores),
    )
