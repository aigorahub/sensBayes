"""Shared Chebyshev psychometric surrogates and closed-form link functions.

Loads the shared degree-32 Chebyshev coefficients packaged in
``sensbayes/data/chebyshev_coeffs.json`` and evaluates ``Psi(d')`` and
``log(1 - Psi(d'))`` with C1-smooth exponential tail extrapolation for ``d' > 8``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT6 = 1.0 / math.sqrt(6.0)

PROTOCOLS_1D: tuple[str, ...] = (
    "twoafc",
    "threeafc",
    "duotrio",
    "triangle",
    "tetrad",
    "hexad",
)
PROTOCOLS_2D: tuple[str, ...] = ("anota", "samediff", "twoac")
CHEBYSHEV_PROTOCOLS: tuple[str, ...] = ("triangle", "tetrad", "hexad", "threeafc")
CLOSED_FORM_PROTOCOLS: tuple[str, ...] = ("twoafc", "duotrio")

# Protocol integer codes shared with Numba kernels.
PROTO_TWOAFC = 0
PROTO_DUOTRIO = 1
PROTO_TRIANGLE = 2
PROTO_THREEAFC = 3
PROTO_TETRAD = 4
PROTO_HEXAD = 5
PROTO_LOG_SURVIVAL = 6

PROTOCOL_1D_CODES: dict[str, int] = {
    "twoafc": PROTO_TWOAFC,
    "duotrio": PROTO_DUOTRIO,
    "triangle": PROTO_TRIANGLE,
    "threeafc": PROTO_THREEAFC,
    "tetrad": PROTO_TETRAD,
    "hexad": PROTO_HEXAD,
}

_PROTOCOL_ALIASES: dict[str, str] = {
    "2afc": "twoafc",
    "twoafc": "twoafc",
    "3afc": "threeafc",
    "threeafc": "threeafc",
    "duotrio": "duotrio",
    "duo": "duotrio",
    "triangle": "triangle",
    "tri": "triangle",
    "tetrad": "tetrad",
    "hexad": "hexad",
    "anota": "anota",
    "samediff": "samediff",
    "samedifferent": "samediff",
    "2ac": "twoac",
    "twoac": "twoac",
}


@dataclass(frozen=True)
class SurrogateSpec:
    """Parameters describing a Chebyshev psychometric surrogate."""

    name: str
    p_guess: float
    domain_low: float
    domain_high: float
    p_max: float
    deriv_max: float
    tail_rate: float
    coeffs: NDArray[np.float64]
    log_q_max: float | None = field(default=None, repr=False)


def normalize_protocol(protocol: str) -> str:
    """Normalize a 1D or 2D protocol name/alias to its canonical lowercase key."""
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError("protocol must be a non-empty string")
    cleaned = (
        protocol.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    )
    if cleaned in _PROTOCOL_ALIASES:
        return _PROTOCOL_ALIASES[cleaned]
    valid = ", ".join(PROTOCOLS_1D + PROTOCOLS_2D)
    raise ValueError(f"Unknown protocol {protocol!r}. Supported protocols: {valid}")


@lru_cache(maxsize=1)
def load_chebyshev_data() -> dict[str, Any]:
    """Load the packaged ``chebyshev_coeffs.json`` payload."""
    data_file = resources.files("sensbayes.data").joinpath("chebyshev_coeffs.json")
    data: dict[str, Any] = json.loads(data_file.read_text(encoding="utf-8"))
    return data


def validate_dim(dim: int, protocol: str | None = None) -> int:
    """Validate the perceptual dimension and its protocol scope."""
    if (
        isinstance(dim, (bool, np.bool_))
        or not isinstance(dim, Integral)
        or dim not in (1, 2, 3)
    ):
        raise ValueError("dim must be an integer in {1, 2, 3}")
    if dim != 1 and protocol is not None:
        if protocol == "hexad":
            raise ValueError("Multidimensional hexad is not yet supported.")
        if protocol not in ("triangle", "duotrio", "tetrad", "samediff"):
            raise ValueError(
                f"Protocol {protocol!r} is single-axis and requires dim=1."
            )
    return int(dim)


_TETRAD_RULE = "Summed squared distances (maximum pair-centroid separation)."


def _dimension_metadata(dim: int, protocols: Collection[str]) -> dict[str, int | str]:
    if dim == 1:
        return {}
    metadata: dict[str, int | str] = {"dim": dim}
    if "tetrad" in protocols:
        metadata["decision_rule"] = _TETRAD_RULE
    return metadata


def _dimension_note(dim: int, protocols: Collection[str]) -> str:
    if dim == 1:
        return ""
    text = f" This model uses {dim} sensory dimensions."
    if "tetrad" in protocols:
        text += (
            " For Tetrad it minimizes summed squared distances, which maximizes "
            "the separation between pair centroids."
        )
    elif "samediff" in protocols:
        text += " It calls a pair the same when distance < tau."
    return text


def get_surrogate_spec(protocol: str, dim: int = 1) -> SurrogateSpec:
    """Return the Chebyshev specification for the protocol and dimension.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    canon = normalize_protocol(protocol)
    dim = validate_dim(dim, canon)
    if dim == 1 and canon not in CHEBYSHEV_PROTOCOLS:
        raise ValueError(
            f"Protocol {protocol!r} ({canon}) is not a Chebyshev protocol; "
            f"Chebyshev protocols are {CHEBYSHEV_PROTOCOLS}"
        )
    return _surrogate_spec(canon, dim)


@lru_cache(maxsize=16)
def _surrogate_spec(canon: str, dim: int) -> SurrogateSpec:
    specs = load_chebyshev_data()
    entries = specs["protocols"] if dim == 1 else specs["multidimensional"]
    if canon not in entries:
        raise ValueError(
            f"Protocol {canon!r} has no Chebyshev surrogate for dim={dim}."
        )
    raw = entries[canon] if dim == 1 else entries[canon][str(dim)]
    return SurrogateSpec(
        name=canon,
        p_guess=float(raw["p_guess"]),
        domain_low=float(raw["domain"][0]),
        domain_high=float(raw["domain"][1]),
        p_max=float(raw["p_max"]),
        deriv_max=float(raw["deriv_max"]),
        tail_rate=float(raw["tail_rate"]),
        coeffs=np.asarray(raw["coeffs"], dtype=np.float64),
        log_q_max=None if dim == 1 else float(raw["log_q_max"]),
    )


def p_guess(protocol: str) -> float:
    """Return the chance guessing probability for a 1D protocol."""
    canon = normalize_protocol(protocol)
    if canon in ("twoafc", "duotrio"):
        return 0.5
    if canon in ("triangle", "threeafc", "tetrad"):
        return 1.0 / 3.0
    if canon == "hexad":
        return 0.1
    raise ValueError(
        f"Protocol {protocol!r} ({canon}) is a 2D protocol without a single p_guess"
    )


def clenshaw_numpy(
    d_prime: NDArray[np.float64],
    coeffs: NDArray[np.float64],
    domain_low: float = 0.0,
    domain_high: float = 8.0,
) -> NDArray[np.float64]:
    """Evaluate a Chebyshev series via Clenshaw recurrence on [lo, hi]."""
    t = (2.0 * d_prime - (domain_low + domain_high)) / (domain_high - domain_low)
    b_next = np.zeros_like(t, dtype=np.float64)
    b_next2 = np.zeros_like(t, dtype=np.float64)
    for k in range(len(coeffs) - 1, 0, -1):
        b_cur = coeffs[k] + 2.0 * t * b_next - b_next2
        b_next2 = b_next
        b_next = b_cur
    return np.asarray(coeffs[0] + t * b_next - b_next2, dtype=np.float64)


def _multidim_log_failure(
    d: NDArray[np.float64], protocol: str, dim: int
) -> NDArray[np.float64]:
    spec = _surrogate_spec(protocol, dim)
    assert spec.log_q_max is not None
    clamped = np.clip(d, spec.domain_low, spec.domain_high)
    body = clenshaw_numpy(clamped, spec.coeffs, spec.domain_low, spec.domain_high)
    tail = spec.log_q_max - spec.tail_rate * np.maximum(d - spec.domain_high, 0.0)
    chance = math.log1p(-spec.p_guess)
    return np.asarray(
        np.where(
            d <= 0.0,
            chance,
            np.minimum(np.where(d <= spec.domain_high, body, tail), chance),
        )
    )


def psi(d_prime: ArrayLike, protocol: str, dim: int = 1) -> NDArray[np.float64]:
    """Evaluate psychometric probability ``Psi(d')`` for any supported 1D protocol.

    For ``d' <= 0`` returns ``p_guess``. On ``[0, 8]`` uses exact closed forms
    (``twoafc``, ``duotrio``) or degree-32 Chebyshev Clenshaw evaluation
    (``triangle``, ``threeafc``, ``tetrad``, ``hexad``). Above ``d' = 8``,
    Chebyshev protocols transition with C1 continuity to
    ``1 - (1 - p_max) * exp(-tail_rate * (d' - 8))``.
    For ``dim=2`` or ``dim=3``, Tetrad, Triangle and Duo-Trio use a
    degree-56 Chebyshev approximation to the log failure probability.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    canon = normalize_protocol(protocol)
    dim = validate_dim(dim, canon)
    d = np.asarray(d_prime, dtype=np.float64)
    if dim != 1 and canon in PROTOCOLS_1D:
        return np.asarray(
            np.where(
                d <= 0.0,
                p_guess(canon),
                -np.expm1(_multidim_log_failure(d, canon, dim)),
            )
        )
    scalar = d.ndim == 0
    d_1d = np.atleast_1d(d)
    d_pos = np.maximum(d_1d, 0.0)

    if canon == "twoafc":
        out = np.where(d_1d <= 0.0, 0.5, special.ndtr(d_pos * _INV_SQRT2))
        out = np.clip(out, 0.5, 1.0)
    elif canon == "duotrio":
        p2 = special.ndtr(d_pos * _INV_SQRT2)
        p6 = special.ndtr(d_pos * _INV_SQRT6)
        val = 1.0 - p2 - p6 + 2.0 * p2 * p6
        out = np.where(d_1d <= 0.0, 0.5, val)
        out = np.clip(out, 0.5, 1.0)
    elif canon in CHEBYSHEV_PROTOCOLS:
        spec = get_surrogate_spec(canon)
        d_clamped = np.clip(d_pos, spec.domain_low, spec.domain_high)
        p_cheb = clenshaw_numpy(
            d_clamped, spec.coeffs, spec.domain_low, spec.domain_high
        )
        d_excess = np.maximum(d_pos - spec.domain_high, 0.0)
        p_tail = 1.0 - (1.0 - spec.p_max) * np.exp(-spec.tail_rate * d_excess)
        val = np.where(d_pos <= spec.domain_high, p_cheb, p_tail)
        out = np.where(d_1d <= 0.0, spec.p_guess, val)
        out = np.clip(out, spec.p_guess, 1.0)
    else:
        raise ValueError(
            f"Protocol {protocol!r} ({canon}) is a 2D protocol; "
            f"psi() supports 1D protocols {PROTOCOLS_1D}"
        )

    return np.asarray(out[0], dtype=np.float64) if scalar else out


def log1m_psi(d_prime: ArrayLike, protocol: str, dim: int = 1) -> NDArray[np.float64]:
    """Compute ``log(1 - Psi(d'))`` stably without hitting ``-inf`` at large ``d'``.

    Uses ``log_ndtr`` for closed-form tails and the direct analytic log-tail
    ``log(1 - p_max) - tail_rate * (d' - 8)`` for ``d' > 8`` on Chebyshev protocols.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    canon = normalize_protocol(protocol)
    dim = validate_dim(dim, canon)
    d = np.asarray(d_prime, dtype=np.float64)
    if dim != 1 and canon in PROTOCOLS_1D:
        return _multidim_log_failure(d, canon, dim)
    scalar = d.ndim == 0
    d_1d = np.atleast_1d(d)
    d_pos = np.maximum(d_1d, 0.0)

    if canon == "twoafc":
        # 1 - Phi(d/sqrt(2)) = Phi(-d/sqrt(2))
        out = np.where(
            d_1d <= 0.0, math.log(0.5), special.log_ndtr(-d_pos * _INV_SQRT2)
        )
    elif canon == "duotrio":
        # 1 - Psi = p2*(1-p6) + (1-p2)*p6
        log_t1 = special.log_ndtr(d_pos * _INV_SQRT2) + special.log_ndtr(
            -d_pos * _INV_SQRT6
        )
        log_t2 = special.log_ndtr(-d_pos * _INV_SQRT2) + special.log_ndtr(
            d_pos * _INV_SQRT6
        )
        val = np.logaddexp(log_t1, log_t2)
        out = np.where(d_1d <= 0.0, math.log(0.5), val)
    elif canon in CHEBYSHEV_PROTOCOLS:
        spec = get_surrogate_spec(canon)
        d_clamped = np.clip(d_pos, spec.domain_low, spec.domain_high)
        p_cheb = clenshaw_numpy(
            d_clamped, spec.coeffs, spec.domain_low, spec.domain_high
        )
        # Bound interior complement away from 0 only against rounding near d'=8.
        log1m_interior = np.log(np.maximum(1.0 - p_cheb, 1e-300))
        d_excess = np.maximum(d_pos - spec.domain_high, 0.0)
        log1m_tail = math.log(1.0 - spec.p_max) - spec.tail_rate * d_excess
        val = np.where(d_pos <= spec.domain_high, log1m_interior, log1m_tail)
        out = np.where(d_1d <= 0.0, math.log(1.0 - spec.p_guess), val)
    else:
        raise ValueError(
            f"Protocol {protocol!r} ({canon}) is not a 1D protocol; "
            f"expected one of {PROTOCOLS_1D}"
        )

    return np.asarray(out[0], dtype=np.float64) if scalar else out
