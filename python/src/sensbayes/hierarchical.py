"""High-level Tier 2 hierarchical panelist discrimination modeling API."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sensbayes.backends import load_backend
from sensbayes.priors import Prior, default_mu_prior, default_sigma_prior
from sensbayes.results import BayesDiscrimResult
from sensbayes.surrogates import PROTOCOLS_1D, normalize_protocol, validate_dim


def _count_vector(values: ArrayLike, name: str) -> NDArray[np.int64]:
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    # Stan data and R integers share this upper bound.
    upper = np.iinfo(np.int32).max
    for value in arr:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must contain integer counts")
        try:
            count = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} contains an out-of-range integer count") from exc
        if not 0 <= count <= upper or count != int(count):
            raise ValueError(
                f"{name} must contain integer counts between 0 and {upper}"
            )
    return arr.astype(np.int64)


def _encode_group_ids(
    values: Sequence[Any] | NDArray[Any],
    n_obs: int,
    name: str,
) -> tuple[NDArray[np.int64], list[str]]:
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1 or len(arr) != n_obs:
        raise ValueError(
            f"{name} must be a 1D sequence of length {n_obs}, got shape {arr.shape}"
        )
    pandas = sys.modules.get("pandas")
    for value in arr:
        missing = pandas.isna(value) if pandas is not None else False
        if (
            value is None
            or (isinstance(missing, (bool, np.bool_)) and bool(missing))
            or (isinstance(value, (np.datetime64, np.timedelta64)) and np.isnat(value))
            or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
            or (isinstance(value, str) and not value.strip())
        ):
            raise ValueError(f"{name} cannot contain missing, nonfinite, or empty IDs")
    # Preserve the sorting and common-type coercion of valid legacy labels.
    try:
        uniques, inv = np.unique(np.asarray(values), return_inverse=True)
    except TypeError:
        uniques, inv = np.unique([str(v) for v in arr], return_inverse=True)
    if len(uniques) < 2:
        raise ValueError(
            f"{name} must have at least 2 distinct levels, got {len(uniques)}"
        )
    return inv.astype(np.int64), [str(u) for u in uniques]


def hierarchical_discrim(
    correct: ArrayLike,
    total: ArrayLike,
    *,
    method: str = "triangle",
    panelist_id: Sequence[Any] | NDArray[Any] | None = None,
    session_id: Sequence[Any] | NDArray[Any] | None = None,
    batch_id: Sequence[Any] | NDArray[Any] | None = None,
    product_pair: Sequence[Any] | NDArray[Any] | None = None,
    backend: str = "pymc",
    sampler: str | None = None,
    mu_prior: Prior | None = None,
    sigma_prior: Prior | None = None,
    re_prior: Prior | None = None,
    chains: int = 4,
    tune: int = 1000,
    draws: int = 2000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    cores: int | None = None,
    dim: int = 1,
) -> BayesDiscrimResult:
    """Fit the non-centered hierarchical Thurstonian discrimination model.

    Model specification (identical across PyMC, NumPyro, and Stan):

    - ``mu_dprime ~ Normal(0, 1.5)`` (default; configurable, including HalfNormal)
    - ``sigma_dprime ~ HalfNormal(0.5)`` (configurable)
    - ``z_panelist ~ Normal(0, 1)``
    - Optional random effects (``session_id``, ``batch_id``, ``product_pair``):
      ``sigma_g ~ HalfNormal(0.5)``, ``z_g ~ Normal(0, 1)``
    - ``eta_j = mu_dprime + sigma_dprime * z_panelist[j] + sum_g sigma_g * z_g[j]``
    - ``dprime_j = softplus(eta_j) = log(1 + exp(eta_j))``
    - ``correct_j ~ Binomial(total_j, Psi(dprime_j))``

    Notes
    -----
    ``mu_dprime`` is the latent pre-softplus location parameter (not on the ``d'``
    scale); ``dprime_pop = softplus(mu_dprime)`` is tracked on the ``d'`` scale.
    A nonnegative prior on ``mu_dprime``, such as
    ``mu_prior=Prior.half_normal(1.5)``, bounds ``dprime_pop`` below by ``log(2)``.
    JAX samplers use float64 for the duration of the fit. JAX fixes the number
    of host devices at backend initialization. Use ``cores=1`` for sequential
    JAX chains.

    In dimensions 2 and 3, Tetrad minimizes the sum of within-pair squared
    distances, equivalently maximizing the separation between pair centroids.
    Summed unsquared distances and closest-pair-first can select other pairings.
    Ennis et al. (1998) is the univariate unspecified Tetrad reference, where
    the two summed-distance rules coincide.
    """
    canon = normalize_protocol(method)
    dim = validate_dim(dim, canon)
    if canon not in PROTOCOLS_1D:
        raise ValueError(
            f"hierarchical_discrim() supports 1D protocols {PROTOCOLS_1D}, "
            f"got {method!r}"
        )

    k_int = _count_vector(correct, "correct")
    n_int = _count_vector(total, "total")
    if k_int.shape != n_int.shape:
        raise ValueError("correct and total must be 1D arrays of identical length")
    if np.any(n_int <= 0) or np.any(k_int < 0) or np.any(k_int > n_int):
        raise ValueError("Counts must satisfy 0 <= correct <= total and total > 0")

    n_obs = len(k_int)
    if panelist_id is None:
        if n_obs < 2:
            raise ValueError("panelist_id requires at least 2 distinct panelists")
        pan_idx = np.arange(n_obs, dtype=np.int64)
        pan_labels = [str(i) for i in range(n_obs)]
    else:
        pan_idx, pan_labels = _encode_group_ids(panelist_id, n_obs, "panelist_id")

    extra_effects: dict[str, tuple[NDArray[np.int64], list[str]]] = {}
    for eff_name, arg, eff_vals in (
        ("session", "session_id", session_id),
        ("batch", "batch_id", batch_id),
        ("product_pair", "product_pair", product_pair),
    ):
        if eff_vals is not None:
            extra_effects[eff_name] = _encode_group_ids(eff_vals, n_obs, arg)

    for role, prior in (
        ("mu_prior", mu_prior),
        ("sigma_prior", sigma_prior),
        ("re_prior", re_prior),
    ):
        if isinstance(prior, Prior):
            prior._check_prior_role(role)
    if any(
        isinstance(prior, Prior) and prior.family == "mixture"
        for prior in (mu_prior, sigma_prior, re_prior)
    ):
        raise ValueError(
            "Mixture priors are supported by Tier 1 inference and assurance only."
        )
    mu_p = default_mu_prior() if mu_prior is None else mu_prior
    if not isinstance(mu_p, Prior) or mu_p.family not in ("half_normal", "normal"):
        raise ValueError(
            "mu_prior must be 'half_normal' or 'normal' for hierarchical_discrim, "
            f"got {mu_p!r}"
        )
    sig_p = default_sigma_prior() if sigma_prior is None else sigma_prior
    if not isinstance(sig_p, Prior) or sig_p.family != "half_normal":
        raise ValueError(
            f"sigma_prior must be 'half_normal' for hierarchical_discrim, got {sig_p!r}"
        )
    re_p = default_sigma_prior() if re_prior is None else re_prior
    if not isinstance(re_p, Prior) or re_p.family != "half_normal":
        raise ValueError(
            f"re_prior must be 'half_normal' for hierarchical_discrim, got {re_p!r}"
        )

    if cores is not None and (isinstance(cores, bool) or cores < 1):
        raise ValueError("cores must be a positive integer")
    eff_sampler = None if sampler is None else sampler.strip().lower()
    if backend.strip().lower() == "pymc" and eff_sampler is None:
        eff_sampler = "nutpie"
    elif backend.strip().lower() == "numpyro" and eff_sampler is None:
        eff_sampler = "nuts"

    backend_mod = load_backend(backend, sampler=eff_sampler)
    result: BayesDiscrimResult = backend_mod.fit_hierarchical(
        k=k_int,
        n=n_int,
        protocol=canon,
        dim=dim,
        panelist_idx=pan_idx,
        panelist_labels=pan_labels,
        extra_effects=extra_effects,
        mu_prior=mu_p,
        sigma_prior=sig_p,
        re_prior=re_p,
        sampler=eff_sampler,
        chains=int(chains),
        tune=int(tune),
        draws=int(draws),
        target_accept=float(target_accept),
        random_seed=random_seed,
        cores=cores,
    )
    return result
