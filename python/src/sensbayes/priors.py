"""Prior specifications and sensory defaults for sensBayes."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

# Integer family codes shared with Numba kernels in grid.py.
PRIOR_HALF_NORMAL = 0
PRIOR_NORMAL = 1
PRIOR_TRUNCATED_NORMAL = 2
PRIOR_UNIFORM = 3

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)


@dataclass(frozen=True)
class Prior:
    """Prior distribution specification usable across Tier 1 quadrature and Tier 2 MCMC.

    Parameters
    ----------
    family : str
        One of ``"half_normal"``, ``"normal"``, ``"truncated_normal"``,
        ``"uniform"``.
    loc : float, default 0.0
        Location parameter (used by normal and truncated_normal).
    scale : float, default 1.5
        Scale parameter (must be > 0 for normal families).
    lower : float, default 0.0
        Lower support bound (used by truncated_normal and uniform).
    upper : float, default math.inf
        Upper support bound (used by truncated_normal and uniform).
    """

    family: str
    loc: float = 0.0
    scale: float = 1.5
    lower: float = 0.0
    upper: float = math.inf
    components: tuple[Prior, ...] = ()
    _log_weights: tuple[float, ...] = ()
    from_history: bool = field(default=False, compare=False, repr=False)

    history_dim: int | None = field(default=None, compare=False, repr=False)

    history_protocols: tuple[str, ...] = field(default=(), compare=False, repr=False)
    history_target_method: str | None = field(default=None, compare=False, repr=False)
    history_noise_calibrated: bool = field(default=False, compare=False, repr=False)

    @property
    def _provenance_dim(self) -> int | None:
        if self.history_dim is not None:
            return self.history_dim
        return 1 if self.from_history else None

    def _mark_historical(
        self,
        dim: int,
        protocols: tuple[str, ...] = (),
        target_method: str | None = None,
        noise_calibrated: bool = False,
    ) -> Prior:
        return replace(
            self,
            from_history=True,
            history_dim=dim,
            history_protocols=protocols,
            history_target_method=target_method,
            history_noise_calibrated=noise_calibrated,
            components=tuple(
                component._mark_historical(
                    dim, protocols, target_method, noise_calibrated
                )
                for component in self.components
            ),
        )

    def _check_history_dim(self, dim: int) -> None:
        history_dim = self._provenance_dim
        if history_dim is not None and history_dim != dim:
            raise ValueError(
                f"dim={dim} does not match the historical prior's dim={history_dim}"
            )

    def _check_prior_role(self, role: str) -> None:
        if self._provenance_dim is not None:
            raise ValueError(f"A historical d-prime prior cannot be used as {role}")

    def __post_init__(self) -> None:
        fam = self.family.lower()
        object.__setattr__(self, "family", fam)
        if fam == "mixture":
            if not self.components or len(self.components) != len(self._log_weights):
                raise ValueError("Use Prior.mixture(components, weights)")
            return
        if fam not in {"half_normal", "normal", "truncated_normal", "uniform"}:
            raise ValueError(f"Unknown prior family {fam!r}")
        if not isinstance(self.loc, Real) or not math.isfinite(self.loc):
            raise ValueError("Prior loc must be a finite number")
        if (
            not isinstance(self.scale, Real)
            or not math.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError("Prior scale must be a positive finite number")
        if fam in {"truncated_normal", "uniform"}:
            if not (
                isinstance(self.lower, Real)
                and isinstance(self.upper, Real)
                and self.lower < self.upper
            ):
                raise ValueError("Prior bounds require lower < upper")
            lower, upper = float(self.lower), float(self.upper)
            if not lower < upper:
                raise ValueError(
                    "Prior bounds require lower < upper after float conversion"
                )
            if fam == "uniform" and not (math.isfinite(lower) and math.isfinite(upper)):
                raise ValueError("Uniform prior requires finite lower and upper bounds")
            object.__setattr__(self, "lower", lower)
            object.__setattr__(self, "upper", upper)

        object.__setattr__(
            self, "loc", 0.0 if fam == "half_normal" else float(self.loc)
        )
        object.__setattr__(self, "scale", float(self.scale))

    @classmethod
    def half_normal(cls, scale: float = 1.5) -> Prior:
        """Create a HalfNormal(scale) prior on [0, inf)."""
        return cls(
            family="half_normal", loc=0.0, scale=scale, lower=0.0, upper=math.inf
        )

    @classmethod
    def normal(cls, loc: float = 0.0, scale: float = 2.0) -> Prior:
        """Create a Normal(loc, scale) prior on (-inf, inf)."""
        return cls(
            family="normal",
            loc=loc,
            scale=scale,
            lower=-math.inf,
            upper=math.inf,
        )

    @classmethod
    def truncated_normal(
        cls,
        loc: float = 0.0,
        scale: float = 1.5,
        lower: float = 0.0,
        upper: float = math.inf,
    ) -> Prior:
        """Create a TruncatedNormal(loc, scale, lower, upper) prior."""
        return cls(
            family="truncated_normal",
            loc=loc,
            scale=scale,
            lower=lower,
            upper=upper,
        )

    @classmethod
    def uniform(cls, lower: float = 0.0, upper: float = 8.0) -> Prior:
        """Create a Uniform(lower, upper) prior."""
        return cls(family="uniform", lower=lower, upper=upper)

    @classmethod
    def mixture(cls, components: Sequence[Prior], weights: Sequence[float]) -> Prior:
        """Create a mixture with one to sixteen atomic components."""
        if len(components) != len(weights) or len(components) == 0:
            raise ValueError(
                "Mixture components and weights must have equal nonzero length"
            )
        atomic: list[Prior] = []
        logs: list[float] = []
        history_dims: set[int] = set()
        for component, weight in zip(components, weights, strict=True):
            if not isinstance(component, Prior):
                raise ValueError("Every mixture component must be a Prior")
            if not isinstance(weight, Real) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("Mixture weights must be positive finite numbers")
            if (dim := component._provenance_dim) is not None:
                history_dims.add(dim)
            log_weight = math.log(weight)
            if component.family == "mixture":
                atomic.extend(component.components)
                logs.extend(log_weight + value for value in component._log_weights)
            else:
                atomic.append(component)
                logs.append(log_weight)
        if len(atomic) > 16:
            raise ValueError("A mixture can have at most 16 atomic components")
        history_dims.update(
            dim
            for component in atomic
            if (dim := component._provenance_dim) is not None
        )
        if len(history_dims) > 1:
            raise ValueError(
                "Cannot mix historical priors with conflicting history_dim values"
            )
        history_dim = next(iter(history_dims), None)
        normalization = float(special.logsumexp(logs))
        mixture = cls(
            "mixture",
            lower=min(c.support[0] for c in atomic),
            upper=max(c.support[1] for c in atomic),
            components=tuple(atomic),
            _log_weights=tuple(value - normalization for value in logs),
        )
        if history_dim is None:
            return mixture
        historical = [
            component
            for component in components
            if component._provenance_dim is not None
        ]
        targets = {
            component.history_target_method
            for component in historical
            if component.history_target_method is not None
        }
        if len(targets) > 1:
            raise ValueError(
                "Cannot mix historical priors with conflicting target_method values"
            )
        target = next(iter(targets), None)
        protocols = tuple(
            sorted(
                {
                    name
                    for component in historical
                    for name in component.history_protocols
                }
            )
        )
        calibrated = all(
            component.history_noise_calibrated
            or (target is not None and component.history_protocols == (target,))
            for component in historical
        )
        return mixture._mark_historical(history_dim, protocols, target, calibrated)

    @property
    def weights(self) -> tuple[float, ...]:
        """Normalized weights for the flattened atomic components."""
        return tuple(math.exp(value) for value in self._log_weights)

    def _atoms(self) -> tuple[tuple[Prior, float], ...]:
        if self.family == "mixture":
            return tuple(zip(self.components, self._log_weights, strict=True))
        return ((self, 0.0),)

    @property
    def is_nonnegative(self) -> bool:
        """Return True if the prior support is restricted to x >= 0."""
        if self.family == "half_normal":
            return True
        if self.family == "mixture":
            return all(c.is_nonnegative for c in self.components)
        if self.family in ("truncated_normal", "uniform"):
            return self.lower >= 0.0
        return False

    @property
    def support(self) -> tuple[float, float]:
        """Return the theoretical (lower, upper) support bounds."""
        if self.family == "half_normal":
            return (0.0, math.inf)
        if self.family == "normal":
            return (-math.inf, math.inf)
        return (self.lower, self.upper)

    def numba_spec(self) -> tuple[int, float, float, float, float]:
        """Return (family_code, p1, p2, p3, p4) for zero-overhead Numba logpdf calls."""
        if self.family == "half_normal":
            return (PRIOR_HALF_NORMAL, self.scale, 0.0, 0.0, 0.0)
        if self.family == "normal":
            return (PRIOR_NORMAL, self.loc, self.scale, 0.0, 0.0)
        if self.family == "truncated_normal":
            return (
                PRIOR_TRUNCATED_NORMAL,
                self.loc,
                self.scale,
                self.lower,
                self.upper,
            )
        if self.family == "uniform":
            return (PRIOR_UNIFORM, self.lower, self.upper, 0.0, 0.0)
        raise ValueError(f"Unknown prior family {self.family!r}")

    def _mass_outside(self, lo: float, hi: float) -> float:
        """Probability outside an interval already intersected with this support."""
        lower, upper = self.support
        if lo == lower and hi == upper:
            return 0.0
        if self.family == "mixture":
            return math.fsum(
                weight * (1.0 if a >= b else component._mass_outside(a, b))
                for component, weight in zip(self.components, self.weights, strict=True)
                for a, b in [component._clip(lo, hi)]
            )
        if self.family == "uniform":
            return ((lo - lower) + (upper - hi)) / (upper - lower)
        loc = 0.0 if self.family == "half_normal" else self.loc
        reference = min(max(loc, lower), upper)
        total = _normal_interval_log_kernel(lower, upper, loc, self.scale)
        inside = _normal_interval_log_kernel(lo, hi, loc, self.scale)
        closest = min(max(loc, lo), hi)
        shift = (closest - reference) / self.scale
        inside += shift * ((loc - reference) / self.scale - 0.5 * shift)
        return -math.expm1(min(0.0, inside - total))

    def _clip(self, lo: float, hi: float) -> tuple[float, float]:
        lower, upper = self.support
        return max(lo, lower), min(hi, upper)

    @lru_cache(maxsize=128)
    def _density_anchor(self, lo: float, hi: float) -> tuple[float, float]:
        """Return a quadratic baseline and the remainder at the kernel anchor."""
        lower, upper = self.support
        if self.family == "uniform":
            return 0.0, -math.log(upper - lower)
        loc = self.loc
        full = min(max(loc, lower), upper)
        reference = min(max(loc, lo), hi)
        if self.family == "half_normal":
            normalizer = math.log(self.scale) + _LOG_SQRT_2PI - _LOG_2
        elif self.family == "normal":
            normalizer = math.log(self.scale) + _LOG_SQRT_2PI
        else:
            normalizer = _normal_interval_log_kernel(lower, upper, loc, self.scale)
        if full == loc and abs(loc) > 1e4 * max(1.0, abs(lo), abs(hi)):
            z = loc / self.scale
            x = reference / self.scale
            return abs(z), (z - 0.5 * x) * x - normalizer
        if reference == full:
            return 0.0, -normalizer
        if lo > 1e4 * max(1.0, hi - lo):
            z = abs(reference - loc) / self.scale
            f = (full - loc) / self.scale
            return z, 0.5 * f * f - normalizer
        shift = (reference - full) / self.scale
        return 0.0, shift * ((loc - full) / self.scale - 0.5 * shift) - normalizer

    def _density_parts(
        self, x: NDArray[np.float64], lo: float, hi: float
    ) -> tuple[float, NDArray[np.float64]]:
        """Evaluate relative log density while retaining a common extreme offset."""
        parts = []
        for prior, weight in self._atoms():
            a, b = prior._clip(lo, hi)
            if a >= b:
                continue
            z, anchor = prior._density_anchor(a, b)
            mask = (x >= a) & (x <= b)
            density = np.full_like(x, -np.inf)
            density[mask] = (
                weight + anchor + prior._log_kernel_on_interval(x[mask], a, b)
            )
            parts.append((z, density))
        if not parts:
            return 0.0, np.full_like(x, -np.inf)
        reference = min(z for z, _ in parts)
        if len(parts) == 1:
            return parts[0]
        return reference, np.asarray(
            special.logsumexp(
                [value + _quadratic_difference(z, reference) for z, value in parts],
                axis=0,
            )
        )

    def _interval_mass_parts(self, lo: float, hi: float) -> tuple[float, float]:
        """Return the factored log mass before large offsets are rounded."""
        values = []
        for prior, log_weight in self._atoms():
            a, b = prior._clip(lo, hi)
            if a >= b:
                continue
            z, anchor = prior._density_anchor(a, b)
            mass = (
                math.log(b - a)
                if prior.family == "uniform"
                else (_normal_interval_log_kernel(a, b, prior.loc, prior.scale))
            )
            values.append((z, anchor + mass + log_weight))
        if not values:
            return 0.0, -math.inf
        reference = min(z for z, _ in values)
        relative = special.logsumexp(
            [val + _quadratic_difference(z, reference) for z, val in values]
        )
        return reference, float(relative)

    def _log_mass_inside(self, lo: float, hi: float) -> float:
        """Compute analytic interval log mass directly."""
        z, remainder = self._interval_mass_parts(lo, hi)
        return min(0.0, remainder + _quadratic_difference(z, 0.0))

    def _log_kernel_on_interval(
        self, x: NDArray[np.float64], lo: float, hi: float
    ) -> NDArray[np.float64]:
        """Unnormalized log density on an interval inside this prior's support."""
        if self.family == "mixture":
            return self._density_parts(x, lo, hi)[1]
        if self.family == "uniform":
            return np.zeros_like(x)
        loc = 0.0 if self.family == "half_normal" else self.loc
        reference = min(max(loc, lo), hi)
        shift = (x - reference) / self.scale
        return np.asarray(shift * ((loc - reference) / self.scale - 0.5 * shift))

    def logpdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate normalized log-density at x."""
        arr = np.asarray(x, dtype=np.float64)
        out = np.full_like(arr, -np.inf, dtype=np.float64)

        if self.family == "mixture":
            return np.asarray(
                special.logsumexp(
                    [
                        component.logpdf(arr) + weight
                        for component, weight in self._atoms()
                    ],
                    axis=0,
                )
            )
        elif self.family == "half_normal":
            mask = arr >= 0.0
            z = arr[mask] / self.scale
            out[mask] = _LOG_2 - math.log(self.scale) - _LOG_SQRT_2PI - 0.5 * z * z
        elif self.family == "normal":
            z = (arr - self.loc) / self.scale
            out = -math.log(self.scale) - _LOG_SQRT_2PI - 0.5 * z * z
        elif self.family == "truncated_normal":
            mask = (arr >= self.lower) & (arr <= self.upper)
            kernel = self._log_kernel_on_interval(arr[mask], self.lower, self.upper)
            norm_const = _normal_interval_log_kernel(
                self.lower, self.upper, self.loc, self.scale
            )
            out[mask] = kernel - norm_const
        elif self.family == "uniform":
            mask = (arr >= self.lower) & (arr <= self.upper)
            out[mask] = -math.log(self.upper - self.lower)
        return out

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of this prior."""
        spec: dict[str, object] = {"family": self.family}
        if self.family == "mixture":
            spec.update(
                components=[p.to_dict() for p in self.components], weights=self.weights
            )
        elif self.family == "half_normal":
            spec.update(scale=self.scale)
        elif self.family == "normal":
            spec.update(loc=self.loc, scale=self.scale)
        elif self.family == "truncated_normal":
            spec.update(
                loc=self.loc,
                scale=self.scale,
                lower=self.lower if math.isfinite(self.lower) else None,
                upper=self.upper if math.isfinite(self.upper) else None,
            )
        elif self.family == "uniform":
            spec.update(lower=self.lower, upper=self.upper)
        else:
            raise ValueError(f"Unknown prior family {self.family!r}")
        if (history_dim := self._provenance_dim) is not None:
            spec["from_history"] = True
            spec["history_dim"] = history_dim
            spec["history_protocols"] = self.history_protocols
            spec["history_target_method"] = self.history_target_method
            spec["history_noise_calibrated"] = self.history_noise_calibrated
        return spec


def _check_history_protocol(method: str, *priors: Prior, stacklevel: int = 3) -> None:
    """Check explicit targets and report a shared equal-noise assumption once."""
    sources: set[str] = set()
    for prior in priors:
        target = prior.history_target_method
        if target is not None and target != method:
            raise ValueError(
                f"method={method!r} does not match historical target_method={target!r}"
            )
        protocols = prior.history_protocols
        if protocols and protocols != (method,) and not prior.history_noise_calibrated:
            sources.update(protocols)
    if sources:
        guidance = 'Supply protocol_noise="equal" to confirm the assumption.'
        if method not in ("anota", "samediff", "twoac"):
            guidance = (
                'Supply target_method and protocol_noise, or protocol_noise="equal".'
            )
        warnings.warn(
            f"Historical protocols {', '.join(sorted(sources))} "
            f"transferred to {method} "
            f"assume equal perceptual noise (Ennis, 2012). {guidance}",
            UserWarning,
            stacklevel=stacklevel,
        )


def _quadratic_difference(z: float, ref: float) -> float:
    """Difference of negative half squares without separately rounding the squares."""
    if z == ref:
        return 0.0
    return -0.5 * (z - ref) * (z + ref)


def _prior_panel_edges(prior: Prior, lo: float, hi: float) -> list[float]:
    edges = [lo, hi]
    for component, _ in prior._atoms():
        a, b = component._clip(lo, hi)
        if a >= b:
            continue
        edges.extend((a, b))
        if component.family != "uniform":
            loc = 0.0 if component.family == "half_normal" else component.loc
            center = min(max(loc, a), b)
            dist = abs(loc - center)
            scale = (
                component.scale
                if dist <= component.scale
                else component.scale * (component.scale / dist)
            )
            edges.extend(
                min(max(center + mul * scale, a), b)
                for mul in (-40.0, -9.0, -2.5, 0.0, 2.5, 9.0, 40.0)
            )
    return edges


def _merge_edges(edges: Sequence[float]) -> NDArray[np.float64]:
    ordered = sorted(edges)
    unique = [ordered[0]]
    for point in ordered[1:]:
        if point - unique[-1] > 16 * np.finfo(float).eps * max(1.0, abs(point)):
            unique.append(point)
    unique[-1] = ordered[-1]
    return np.asarray(unique)


def _composite_nodes(
    edges: NDArray[np.float64], roots: NDArray[np.float64], weights: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    half = np.diff(edges)[:, None] * 0.5
    return (
        (edges[:-1, None] + half * (roots + 1.0)).ravel(),
        (half * weights).ravel(),
    )


MixturePrior = Prior.mixture


def _log_normal_tail_integral(z: float, width: float, scale: float) -> float:
    """Log integral of exp(-z*t - t*t/2) over the scaled interval."""
    if width == 0:
        return -math.inf
    if not math.isfinite(z):
        raise ValueError("Normal prior interval cannot be resolved in float64")
    span = width / scale
    loss = span * (z + 0.5 * span)
    if loss < 1e-6:
        # Integrate the first two terms of the exponential's correction
        # to 1 over the original width. The next term is at most loss**3/6.
        linear, quadratic = z * span, 0.5 * span * span
        mean = linear / 2 + quadratic / 3
        mean_squared = linear**2 / 3 + linear * quadratic / 2 + quadratic**2 / 5
        return math.log(width) + math.log1p(0.5 * mean_squared - mean)

    log_mills = math.log(float(special.erfcx(z / math.sqrt(2.0))))
    log_total = math.log(scale) + 0.5 * math.log(math.pi / 2) + log_mills
    if loss > 40:
        return log_total
    log_far = math.log(float(special.erfcx((z + span) / math.sqrt(2.0))))
    return log_total + math.log(-math.expm1(log_far - log_mills - loss))


def _normal_interval_log_kernel(
    lo: float, hi: float, loc: float, scale: float
) -> float:
    """Integrate a normal kernel centered at its mode within [lo, hi]."""
    if loc <= lo:
        return _log_normal_tail_integral((lo - loc) / scale, hi - lo, scale)
    if loc >= hi:
        return _log_normal_tail_integral((loc - hi) / scale, hi - lo, scale)
    left = _log_normal_tail_integral(0.0, loc - lo, scale)
    right = _log_normal_tail_integral(0.0, hi - loc, scale)
    return float(np.logaddexp(left, right))


# Convenient sensory-oriented factory aliases
def HalfNormal(scale: float = 1.5) -> Prior:  # noqa: N802
    """Create a HalfNormal(scale) prior."""
    return Prior.half_normal(scale=scale)


def Normal(loc: float = 0.0, scale: float = 2.0) -> Prior:  # noqa: N802
    """Create a Normal(loc, scale) prior."""
    return Prior.normal(loc=loc, scale=scale)


def TruncatedNormal(  # noqa: N802
    loc: float = 0.0,
    scale: float = 1.5,
    lower: float = 0.0,
    upper: float = math.inf,
) -> Prior:
    """Create a TruncatedNormal prior."""
    return Prior.truncated_normal(loc=loc, scale=scale, lower=lower, upper=upper)


def Uniform(lower: float = 0.0, upper: float = 8.0) -> Prior:  # noqa: N802
    """Create a Uniform(lower, upper) prior."""
    return Prior.uniform(lower=lower, upper=upper)


@lru_cache(maxsize=1)
def default_dprime_prior() -> Prior:
    """Tier 1 default prior for d-prime."""
    return Prior.half_normal(1.5)


def default_mu_prior() -> Prior:
    """Tier 2 default prior for the latent pre-softplus location."""
    return Prior.normal(0.0, 1.5)


def default_sigma_prior() -> Prior:
    """Sensory default prior for hierarchical SD parameters: HalfNormal(0.5)."""
    return Prior.half_normal(0.5)


@lru_cache(maxsize=12)
def default_tau_prior(protocol: str = "anota") -> Prior:
    """Sensory default prior for 2D criterion/threshold parameter tau.

    ``anota`` uses unconstrained ``Normal(0, 2)`` over ``[-5, 5]``.
    ``samediff`` and ``twoac`` require ``tau > 0`` for valid probabilities and
    use positive-truncated ``Normal(0, 2)`` (i.e. ``HalfNormal(2.0)``) over ``(0, 5]``.
    """
    key = "".join(protocol.lower().replace("-", "").replace("_", "").split())
    if key == "anota":
        return Prior.normal(0.0, 2.0)
    return Prior.half_normal(2.0)
