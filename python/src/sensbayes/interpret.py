"""Plain-English summaries of sensBayes results."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, cast

from scipy.stats import binom

from sensbayes.assurance import AssuranceResult
from sensbayes.historical import (
    HistoricalPriorResult,
    PriorConflictResult,
    PriorESSResult,
    ProtocolNoiseResult,
    _prior_ess,
)
from sensbayes.priors import Prior
from sensbayes.ranking import BayesRankingResult, FrequentistRankingResult
from sensbayes.ratings import BayesRatingsResult, FrequentistRatingsResult
from sensbayes.results import BayesDiscrimResult
from sensbayes.surrogates import _dimension_note, log1m_psi, psi

_Result = (
    BayesDiscrimResult
    | HistoricalPriorResult
    | PriorConflictResult
    | ProtocolNoiseResult
    | BayesRankingResult
    | FrequentistRankingResult
    | BayesRatingsResult
    | FrequentistRatingsResult
    | AssuranceResult
)

_PROTOCOL_NAMES = {
    "twoafc": "2-AFC",
    "threeafc": "3-AFC",
    "duotrio": "duo-trio",
    "triangle": "triangle",
    "tetrad": "tetrad",
    "hexad": "hexad",
    "anota": "A-not-A",
    "samediff": "same-different",
    "twoac": "2-AC",
}
_INTERNAL = "Use historical borrowing for internal R&D decisions only."


def _finite(value: float, name: str) -> float:
    message = f"{name} must be a finite number"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number):
        raise ValueError(message)
    return number


_DECISION_CUTOFFS = (0.80, 0.95)


def _percent(
    value: float,
    cutoffs: tuple[float, ...] = _DECISION_CUTOFFS,
    *,
    exact_endpoints: bool = True,
) -> str:
    if exact_endpoints and value == 0:
        return "0%"
    if exact_endpoints and value == 1:
        return "100%"
    scaled = 100 * value
    compact = f"{scaled:.3g}"
    tiny = value < 0.0005
    saturated = value >= 0.9995
    for cutoff in cutoffs:
        reached = value >= cutoff
        raw_limit = 100 * cutoff
        shown_limit = round(raw_limit, 12)
        limit = max(raw_limit, shown_limit) if reached else min(raw_limit, shown_limit)
        if tiny:
            preserves = not reached and limit >= 0.1
        elif saturated:
            preserves = reached and limit <= 99.9
        else:
            preserves = (float(compact) >= limit) == reached
        if preserves:
            continue
        precise = f"{scaled:.6g}"
        if not (tiny or saturated) and (float(precise) >= limit) == reached:
            return precise + "%"
        target = _interval_percent(cutoff)
        if target.startswith(("<", ">")):
            target = "the target"
        return f"{'at least' if reached else 'just below'} {target}"
    if tiny:
        return "<0.1%"
    if saturated:
        return ">99.9%"
    return compact + "%"


def _interval_percent(value: float) -> str:
    formatted = f"{100 * value:.12f}".rstrip("0").rstrip(".")
    if formatted == "0":
        return "<0.000000000001%"
    if formatted == "100":
        return ">99.999999999999%"
    return formatted + "%"


def _dprime(value: float) -> str:
    return "0" if abs(value) < 1e-12 else f"{value:.3g}"


def _sampling_note(
    diagnostics: dict[str, Any], fallback_chains: int | None = None
) -> str:
    problems = []
    rhat = diagnostics.get("max_rhat")
    if rhat is None or not math.isfinite(rhat):
        problems.append("R-hat is unavailable")
    elif rhat > 1.01:
        problems.append(f"R-hat reached {rhat:.4g}")
    divergences = diagnostics.get("divergences")
    if divergences is None or not math.isfinite(divergences):
        problems.append("the divergence count is unavailable")
    elif divergences > 0:
        noun = "transition" if divergences == 1 else "transitions"
        problems.append(f"the sampler reported {divergences} divergent {noun}")
    sizes = [diagnostics.get(key) for key in ("min_ess_bulk", "min_ess_tail")]
    finite_sizes = [size for size in sizes if size is not None and math.isfinite(size)]
    if len(finite_sizes) != len(sizes):
        problems.append("effective sample size is unavailable")
    chains = diagnostics.get("n_chains", fallback_chains)
    if chains is None or not math.isfinite(chains) or chains < 1:
        problems.append("the number of chains is unavailable")
    elif finite_sizes and min(finite_sizes) < 100 * chains:
        problems.append(f"the effective sample size is below {100 * chains:g}")
    if not problems:
        return ""
    return (
        " Check this fit before relying on it because "
        + " and ".join(problems)
        + ". Review R-hat, effective sample size, and divergences."
    )


def _prior_support(spec: dict[str, Any]) -> list[tuple[float, float]]:
    atoms = spec["components"] if spec.get("family") == "mixture" else [spec]
    intervals = []
    for atom in atoms:
        lower = atom.get("lower", 0.0 if atom.get("family") == "half_normal" else None)
        upper = atom.get("upper")
        intervals.append(
            (
                -math.inf if lower is None else lower,
                math.inf if upper is None else upper,
            )
        )
    return intervals


def _forced_difference(
    intervals: list[tuple[float, float]], cutoff: float
) -> float | None:
    if all(cutoff <= max(lo, -hi, 0.0) for lo, hi in intervals):
        return 1.0
    if all(cutoff >= max(abs(lo), abs(hi)) for lo, hi in intervals):
        return 0.0
    return None


def _one_sided_note(
    result: BayesDiscrimResult, signed: bool, prior_signed: bool
) -> str:
    if signed:
        return ""
    if result.protocol == "twoac":
        note = (
            "The integration bounds exclude preference for A."
            if prior_signed
            else "The nonnegative prior excludes preference for A."
        )
        if result.data["n_a"] > result.data["n_b"]:
            note += " More respondents chose A than B."
        return (
            note + " Refit with Normal(0, 1.5) to allow preference in either direction."
        )
    if result.protocol == "anota":
        data = result.data
        if data["hits"] * data["n_not_a"] < data["false_alarms"] * data["n_a"]:
            return (
                "The hit rate is lower than the false-alarm rate. Check the sample "
                "labels or refit with a signed Normal prior."
            )
    return ""


def _discrimination(
    result: BayesDiscrimResult, delta: float | None, prob: float | None
) -> str:
    cutoff = 1.0 if delta is None else _finite(delta, "delta")
    if cutoff <= 0:
        raise ValueError("delta must be greater than zero")
    level = result.default_hdi_prob if prob is None else prob
    low, high = result.hdi(prob=level)
    if result.is_hierarchical:
        lo, _ = result._probability_lower_bound("dprime_pop")
        forced_value = _forced_difference([(lo, math.inf)], cutoff)
        source = "The model support forces"
        signed = prior_signed = False
    else:
        assert result.d_grid is not None
        bounds = (result.integration_bounds or {}).get(
            "d_prime", (float(result.d_grid[0]), float(result.d_grid[-1]))
        )
        prior_intervals = _prior_support(result.priors.get("d_prime", {}))
        clipped = [
            (max(lo, bounds[0]), min(hi, bounds[1])) for lo, hi in prior_intervals
        ]
        intervals = [(lo, hi) for lo, hi in clipped if lo < hi]
        signed = any(lo < 0 for lo, _ in intervals)
        prior_signed = any(lo < 0 for lo, _ in prior_intervals)
        forced_value = _forced_difference(intervals, cutoff)
        if _forced_difference(prior_intervals, cutoff) == forced_value:
            source = "The prior support forces"
        elif _forced_difference([bounds], cutoff) == forced_value:
            source = "The integration bounds force"
        else:
            source = "The prior and integration bounds force"
    forced = forced_value is not None
    left_tail = right_tail = 0.0
    if forced_value is not None:
        different = forced_value
        similar = 1.0 - different
    else:
        if result.is_hierarchical:
            draws = result._get_draws_1d("dprime_pop")
            left_tail = float((draws < -cutoff).mean()) if signed else 0.0
            right_tail = float((draws > cutoff).mean())
            similar = float(((abs(draws) if signed else draws) < cutoff).mean())
        else:
            upper = result._grid_probability_below("d_prime", cutoff)
            left_tail = (
                result._grid_probability_below("d_prime", -cutoff) if signed else 0.0
            )
            right_tail, similar = 1.0 - upper, upper - left_tail
        different = left_tail + right_tail
    note = _one_sided_note(result, signed, prior_signed)
    largest = max(different, similar)
    if forced:
        takeaway = (
            f"{source} these probabilities to "
            f"{_percent(different)} above the threshold and "
            f"{_percent(similar)} below it."
        )
    elif note and similar >= different:
        takeaway = ""
    elif largest < 0.80:
        takeaway = "The result is inconclusive at this threshold."
    else:
        strength = "strongly supports" if largest >= 0.95 else "leans toward"
        conclusion = (
            "a difference large enough to matter"
            if different > similar
            else "a difference too small to matter"
        )
        takeaway = f"The result {strength} {conclusion}."
    direction = ""
    if not forced and signed and different >= 0.80:
        left, right = (
            ("favoring A", "favoring B")
            if result.protocol == "twoac"
            else ("a negative d-prime", "a positive d-prime")
        )
        left_text = _percent(left_tail, exact_endpoints=False)
        right_text = _percent(right_tail, exact_endpoints=False)
        direction = (
            f"Beyond this threshold, the chance of {left} is {left_text} "
            f"and the chance of {right} is {right_text}."
        )
    what = "population-median d-prime" if result.is_hierarchical else "d-prime"
    protocol = _PROTOCOL_NAMES[result.protocol]
    threshold = (
        "the default threshold of 1 d-prime"
        if delta is None
        else f"your threshold of {cutoff:.3g} d-prime"
    )
    target = "the magnitude of d-prime" if signed else "d-prime"
    above_text = _percent(different, exact_endpoints=forced)
    below_text = _percent(similar, exact_endpoints=forced)
    text = (
        f"For the {protocol} test, the mean estimate of {what} is "
        f"{_dprime(result.mean)}. The {_interval_percent(level)} highest-density "
        f"interval runs from {_dprime(low)} to {_dprime(high)}. At {threshold}, "
        f"the chance of {target} above it is {above_text} and the chance "
        f"below it is {below_text}."
    )
    for sentence in (takeaway, note, direction):
        if sentence:
            text += f" {sentence}"
    if result.is_hierarchical:
        pop_draws = (result.posterior_draws or {}).get("dprime_pop")
        chains = (
            pop_draws.shape[0]
            if pop_draws is not None and pop_draws.ndim == 2
            else None
        )
        text += _sampling_note(result.diagnostics, chains)
    if any(
        prior.get("family") == "mixture" or prior.get("from_history")
        for prior in result.priors.values()
    ):
        text += f" {_INTERNAL}"
    return text


def _history(result: HistoricalPriorResult) -> str:
    mean = _dprime(cast(float, result.map_summary["mean"]))
    sd = _dprime(cast(float, result.map_summary["sd"]))
    methods = {method for _, _, method in result.studies}
    method = result.target_method
    if method is None and len(methods) == 1:
        method = next(iter(methods))
    if method is not None:
        size = _prior_ess(
            result.prior, method, Prior.half_normal(), 500, result.dim, True
        )
        assert isinstance(size, PriorESSResult)
        qualifier = "at least " if size.capped else "about "
        size_text = f"Its prior effective size is {qualifier}{size.ess:.3g} trials."
    else:
        size_text = (
            "Use prior_ess() with the new test's protocol to estimate prior size."
        )
    safeguard = (
        f"The broad component starts at {_percent(result.robust_weight)} weight "
        "to reduce borrowing when the new data disagree."
        if result.robust_weight > 0
        else "The safeguard starts at zero weight and stays there."
    )
    count = len(result.studies)
    noun = "study" if count == 1 else "studies"
    return (
        f"The prior uses {count} past {noun}. Before applying "
        f"the safeguard, the predicted d-prime for a new comparable study "
        f"has a mean of {mean} and a standard deviation of {sd}. "
        f"{size_text} {safeguard} "
        f"{_INTERNAL}"
    ) + _dimension_note(result.dim, methods)


def _conflict(result: PriorConflictResult) -> str:
    verdict = {
        "none": "The conflict check did not flag the new study.",
        "mild": "The conflict check flagged mild disagreement.",
        "strong": "The conflict check flagged strong disagreement.",
    }[result.level]
    posterior = _percent(
        1 - result.posterior_robust_weight,
        exact_endpoints=result.prior_robust_weight == 0,
    )
    text = (
        f"Historical weight moves from {_percent(1 - result.prior_robust_weight)} "
        f"before the new study to {posterior} after it. {verdict} "
        f"The prior predictive p-value is {_percent(result.p_predictive)}. "
        f"The Bayes factor for the broad component against the historical one is "
        f"{result.bf_conflict:.3g}. {_INTERNAL}"
    )
    if result.dim > 1:
        text += (
            f" The new test uses {_PROTOCOL_NAMES.get(result.method, result.method)}."
        )
    return text + _dimension_note(result.dim, (result.method,))


def _connected_ranking(result: BayesRankingResult) -> str:
    table = result.product_summary.set_index("product").loc[list(result.products)]
    mean, best = table["mean"], table["prob_best"]
    close_means = mean[mean.max() - mean <= 0.01].index.tolist()
    top_chances = best[best.max() - best <= 1e-12].index.tolist()
    mean_leader = mean.idxmax()
    mean_text = (
        f"{', '.join(map(str, close_means))} are closely tied on estimated location."
        if len(close_means) > 1
        else f"{mean_leader} has the highest estimated location."
    )
    chance = _percent(float(best.max()), exact_endpoints=False)
    chance_text = (
        f"{', '.join(map(str, top_chances))} tie for the highest chance of being "
        f"best ({chance} each)."
        if len(top_chances) > 1
        else f"{top_chances[0]} has the highest chance of being best ({chance})."
    )
    is_centered = result.reference not in result.products
    reference = "the mean product location" if is_centered else str(result.reference)
    # The named reference is fixed at zero, so use the next product for an interval.
    interval_label = mean_leader
    if not is_centered and mean_leader == result.reference:
        interval_label = mean.drop(index=mean_leader).idxmax()
    row = table.loc[interval_label]
    return (
        f"{mean_text} {chance_text} Relative to {reference}, "
        f"{interval_label}'s estimated location is {_dprime(row['mean'])} d-prime "
        f"with a {_interval_percent(result.hdi_prob)} credible interval from "
        f"{_dprime(row['hdi_low'])} to {_dprime(row['hdi_high'])}."
    )


def _ranking(result: BayesRankingResult) -> str:
    if result.disconnected:
        text = (
            "The rankings leave some products in separate comparison groups. "
            "Cross-group comparisons rely on the prior. Collect rankings that "
            "compare products across groups before choosing an overall leader."
        )
    else:
        text = _connected_ranking(result)
    if result.is_hierarchical:
        text += " The model allows rankings to vary by subject."
    if result.has_soft_rankings:
        text += (
            " The fit includes weighted soft rankings. Compare with human data alone."
        )
    if result.has_soft_rankings or result.has_non_unit_weights:
        text += " The weights make this a weighted pseudo-likelihood fit."
    if result.engine != "quadrature":
        text += _sampling_note(result.diagnostics)
    return text


def _pvalue(value: float) -> str:
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3g}"


def _frequentist_ranking(result: FrequentistRankingResult) -> str:
    if not result.converged:
        text = {
            "boundary_threshold": (
                "The spacing between two fitted rank thresholds approached zero. "
                "The usual standard errors are unavailable."
            ),
            "unidentified_thresholds": (
                "The fitted product locations coincide, leaving the rank thresholds "
                "undetermined."
            ),
        }.get(result.status, f"{result.status_message.rstrip('.')}.")
        if result.status == "disconnected":
            text += " Collect rankings that compare products across groups."
        return text + " Use ranking_bayes() to inspect a fit with explicit priors."
    table = result.product_summary.set_index("product").loc[list(result.products)]
    estimates = table["estimate"]
    tied = estimates[estimates.max() - estimates <= 0.01].index.tolist()
    text = (
        f"{', '.join(map(str, tied))} are closely tied by maximum likelihood."
        if len(tied) > 1
        else f"{tied[0]} has the highest maximum likelihood estimate."
    )
    if (
        result.dependency == "equal"
        and not result.is_weighted_likelihood
        and result.lrt_p is not None
        and math.isfinite(result.lrt_p)
    ):
        text += f" The p-value for equal product locations is {_pvalue(result.lrt_p)}."
    return text


def _assurance(result: AssuranceResult) -> str:
    n = result.sample_size
    size = f"{n} trial" if n == 1 else f"{n} trials"
    if result.reached_target is True:
        if result.require_stable:
            start = f"The target holds from {size} through the end of the search."
        else:
            start = (
                "The first sample size that meets the target among sizes tried is "
                f"{size}."
            )
    elif result.reached_target is False:
        if result.require_stable:
            start = (
                "The target did not hold through the end of the search. "
                f"The best tried size was {size}."
            )
        else:
            start = (
                "No sample size met the target among sizes tried. "
                f"The best tried size was {size}."
            )
    else:
        start = f"The plan evaluates {size}."
    if result.n_min is not None and result.n_max is not None:
        start += f" The search range was {result.n_min} to {result.n_max} trials."
    target = result.target_assurance
    chance = _percent(result.assurance, (target,) if target is not None else ())
    if result.max_hdi_width is not None:
        outcome = (
            f"a {_interval_percent(result.hdi_prob)} interval no wider than "
            f"{result.max_hdi_width:.3g} d-prime"
        )
    else:
        outcome = f"meeting the {result.criterion} decision rule"
    text = f"{start} The planned chance of {outcome} is {chance}."
    if target is not None:
        text += f" The target was {_interval_percent(target)}."
    if result.delta is not None:
        error = 0.0
        if result.critical_k_range is not None:
            low, high = result.critical_k_range
            if result.dim > 1:
                q = math.exp(
                    log1m_psi(result.delta, result.protocol, result.dim).item()
                )
                error = (
                    binom.cdf(n - low, n, q)
                    if result.criterion == "difference"
                    else binom.sf(n - high - 1, n, q)
                )
            else:
                p_at_boundary = psi(result.delta, result.protocol).item()
                error = (
                    binom.sf(low - 1, n, p_at_boundary)
                    if result.criterion == "difference"
                    else binom.cdf(high, n, p_at_boundary)
                )
        text += (
            f" At the action standard, the chance of a false call is {_percent(error)} "
            "(boundary Type I error)."
        )
    return text + _dimension_note(result.dim, (result.protocol,))


def _ratings(result: BayesRatingsResult) -> str:
    table = result.product_summary.set_index("product").loc[list(result.products)]
    mean = table["mean"]
    best = table["prob_best"]
    is_jar = result.scale_type == "jar"
    is_relative = result.scale_type in ("jar", "relative")

    if is_jar:
        abs_mean = mean.abs()
        closest = abs_mean[abs_mean - abs_mean.min() <= 0.01].index.tolist()
        if len(result.products) == 1:
            p0 = result.products[0]
            row = table.loc[p0]
            text = (
                f"On the JAR scale, {p0}'s estimated deviation from ideal is "
                f"{_dprime(row['mean'])} d-prime with a "
                f"{_interval_percent(result.hdi_prob)} credible interval from "
                f"{_dprime(row['hdi_low'])} to {_dprime(row['hdi_high'])}."
            )
        else:
            leader_text = (
                f"{', '.join(map(str, closest))} are closely tied for closest to ideal."
                if len(closest) > 1
                else f"{closest[0]} is closest to ideal on estimated location."
            )
            top_chances = best[best.max() - best <= 1e-12].index.tolist()
            chance = _percent(float(best.max()), exact_endpoints=False)
            chance_text = (
                f"{', '.join(map(str, top_chances))} tie for the highest chance of "
                f"being closest to ideal ({chance} each)."
                if len(top_chances) > 1
                else f"{top_chances[0]} has the highest chance of being closest to "
                f"ideal ({chance})."
            )
            row = table.loc[closest[0]]
            text = (
                f"{leader_text} {chance_text} Relative to ideal, "
                f"{closest[0]}'s estimated deviation is {_dprime(row['mean'])} d-prime "
                f"with a {_interval_percent(result.hdi_prob)} credible interval from "
                f"{_dprime(row['hdi_low'])} to {_dprime(row['hdi_high'])}."
            )
    elif is_relative and len(result.products) == 1:
        p0 = result.products[0]
        row = table.loc[p0]
        text = (
            f"On the relative scale, {p0}'s estimated deviation from reference is "
            f"{_dprime(row['mean'])} d-prime with a "
            f"{_interval_percent(result.hdi_prob)} credible interval from "
            f"{_dprime(row['hdi_low'])} to {_dprime(row['hdi_high'])}."
        )
    else:
        close_means = mean[mean.max() - mean <= 0.01].index.tolist()
        top_chances = best[best.max() - best <= 1e-12].index.tolist()
        mean_leader = mean.idxmax()
        mean_text = (
            f"{', '.join(map(str, close_means))} are closely tied on "
            "estimated location."
            if len(close_means) > 1
            else f"{mean_leader} has the highest estimated location."
        )
        chance = _percent(float(best.max()), exact_endpoints=False)
        chance_text = (
            f"{', '.join(map(str, top_chances))} tie for the largest chance of "
            f"rating highest ({chance} each)."
            if len(top_chances) > 1
            else f"{top_chances[0]} has the largest chance of rating highest "
            f"({chance})."
        )
        if is_relative:
            reference_text = "the reference"
            interval_label = mean_leader
        else:
            is_centered = result.reference not in result.products
            reference_text = (
                "the mean product location" if is_centered else str(result.reference)
            )
            interval_label = mean_leader
            if not is_centered and mean_leader == result.reference:
                interval_label = mean.drop(index=mean_leader).idxmax()
        row = table.loc[interval_label]
        text = (
            f"{mean_text} {chance_text} Relative to {reference_text}, "
            f"{interval_label}'s estimated location is {_dprime(row['mean'])} d-prime "
            f"with a {_interval_percent(result.hdi_prob)} credible interval from "
            f"{_dprime(row['hdi_low'])} to {_dprime(row['hdi_high'])}."
        )

    if result.unobserved_products:
        unobs = ", ".join(map(str, result.unobserved_products))
        text += f" Product(s) {unobs} had no observations and rely on the prior."
    if result.is_hierarchical:
        text += " The model allows rating scale usage to vary by subject."
    if result.has_soft_ratings:
        text += (
            " The fit includes weighted soft ratings. Compare with human data alone."
        )
    if result.has_soft_ratings or result.has_non_unit_weights:
        text += " The weights make this a weighted pseudo-likelihood fit."
    text += _sampling_note(result.diagnostics)
    return text


def _frequentist_ratings(result: FrequentistRatingsResult) -> str:
    if not result.converged:
        msg = result.status_message.rstrip(".")
        return f"{msg}. Use ratings_bayes() to inspect a fit with explicit priors."
    table = result.product_summary.set_index("product").loc[list(result.products)]
    estimates = table["estimate"]
    is_jar = result.scale_type == "jar"
    is_relative = result.scale_type in ("jar", "relative")

    if is_jar and len(result.products) == 1:
        p0 = result.products[0]
        row = table.loc[p0]
        text = (
            f"On the JAR scale, {p0}'s maximum likelihood deviation from ideal is "
            f"{_dprime(row['estimate'])} d-prime."
        )
    elif is_jar:
        abs_est = estimates.abs()
        closest = abs_est[abs_est - abs_est.min() <= 0.01].index.tolist()
        text = (
            f"{', '.join(map(str, closest))} are closely tied for closest to ideal "
            "by maximum likelihood."
            if len(closest) > 1
            else f"{closest[0]} is closest to ideal by maximum likelihood."
        )
    elif is_relative and len(result.products) == 1:
        p0 = result.products[0]
        row = table.loc[p0]
        text = (
            f"On the relative scale, {p0}'s maximum likelihood deviation from "
            f"reference is {_dprime(row['estimate'])} d-prime."
        )
    else:
        tied = estimates[estimates.max() - estimates <= 0.01].index.tolist()
        text = (
            f"{', '.join(map(str, tied))} are closely tied by maximum likelihood."
            if len(tied) > 1
            else f"{tied[0]} has the highest maximum likelihood estimate."
        )

    if (
        not result.is_weighted_likelihood
        and result.lrt_p is not None
        and math.isfinite(result.lrt_p)
    ):
        null_desc = (
            "all products matching ideal"
            if is_jar
            else "all products matching reference"
            if is_relative
            else "equal product locations"
        )
        text += f" The p-value for {null_desc} is {_pvalue(result.lrt_p)}."
    if result.dropped_categories:
        dropped = ", ".join(map(str, result.dropped_categories))
        text += f" Empty rating categories ({dropped}) were dropped before fitting."
    if result.is_weighted_likelihood:
        text += " The weights make this a weighted pseudo-likelihood fit."
    return text


def interpret(
    result: _Result, delta: float | None = None, prob: float | None = None
) -> str:
    """Explain a fitted result or assurance plan in plain English.

    For discrimination, delta is a positive action standard on the d-prime
    scale. Omitting it uses a cutoff of 1 d-prime. The prob argument optionally
    changes the credible interval mass. Other
    results use the threshold and interval settings stored at fit time.
    """
    if prob is not None:
        prob = _finite(prob, "prob")
        if not 0 < prob < 1:
            raise ValueError("prob must be strictly between zero and one")
    if isinstance(result, BayesDiscrimResult):
        return _discrimination(result, delta, prob) + _dimension_note(
            result.dim, (result.protocol,)
        )
    if isinstance(result, HistoricalPriorResult):
        return _history(result)
    if isinstance(result, ProtocolNoiseResult):
        return _protocol_noise(result, 1.0 if delta is None else delta)
    if isinstance(result, PriorConflictResult):
        return _conflict(result)
    if isinstance(result, BayesRankingResult):
        return _ranking(result)
    if isinstance(result, FrequentistRankingResult):
        return _frequentist_ranking(result)
    if isinstance(result, BayesRatingsResult):
        return _ratings(result)
    if isinstance(result, FrequentistRatingsResult):
        return _frequentist_ratings(result)
    if isinstance(result, AssuranceResult):
        return _assurance(result)
    raise TypeError("interpret() needs a sensBayes fit, conflict result, or plan")


def _protocol_noise(result: ProtocolNoiseResult, dprime: float) -> str:
    low, high = result.hdi()
    target = _PROTOCOL_NAMES[result.target]
    reference = _PROTOCOL_NAMES[result.reference]
    probability = result.prob_target_more_powerful(dprime)
    message = (
        f"The estimated noise with {target} is {result.median:.3g} times the "
        f"noise with {reference}. The {_interval_percent(result.hdi_prob)} credible "
        f"interval is {low:.3g} to {high:.3g}."
    )
    if probability is not None:
        message += (
            f" At a reference d-prime of {dprime:g}, the estimated chance that "
            f"{target} has higher power at the same trial count is "
            f"{_percent(probability)}."
        )
    return message
