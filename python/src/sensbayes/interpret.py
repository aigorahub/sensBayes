"""Plain-English summaries of sensBayes results."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from scipy.stats import binom

from sensbayes.assurance import AssuranceResult
from sensbayes.historical import HistoricalPriorResult, PriorConflictResult, prior_ess
from sensbayes.ranking import BayesRankingResult, FrequentistRankingResult
from sensbayes.results import BayesDiscrimResult
from sensbayes.surrogates import psi

_Result = (
    BayesDiscrimResult
    | HistoricalPriorResult
    | PriorConflictResult
    | BayesRankingResult
    | FrequentistRankingResult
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


def _percent(value: float) -> str:
    return f"{100 * value:.3g}%"


def _sampling_note(diagnostics: dict[str, Any]) -> str:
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
    sizes = (diagnostics.get(key) for key in ("min_ess_bulk", "min_ess_tail"))
    if any(size is not None and math.isfinite(size) and size < 100 for size in sizes):
        problems.append("the effective sample size is below 100")
    if not problems:
        return ""
    return (
        " Check this fit before relying on it because "
        + " and ".join(problems)
        + ". Review R-hat, effective sample size, and divergences."
    )


def _discrimination(
    result: BayesDiscrimResult, delta: float, prob: float | None
) -> str:
    delta = _finite(delta, "delta")
    if delta <= 0:
        raise ValueError("delta must be greater than zero")
    level = result.default_hdi_prob if prob is None else prob
    low, high = result.hdi(prob=level)
    different, similar = result.prob_different(delta), result.prob_similar(delta)
    bounds = (result.integration_bounds or {}).get("d_prime")
    signed = bounds is not None and bounds[0] < 0
    smaller = (
        "a d-prime below the directional cutoff"
        if signed
        else "a difference too small to matter"
    )
    if max(different, similar) < 0.80:
        takeaway = "The result is inconclusive at this threshold."
    else:
        strength = "strongly" if max(different, similar) >= 0.95 else "moderately"
        conclusion = (
            "a difference large enough to matter" if different > similar else smaller
        )
        takeaway = f"The result {strength} supports {conclusion}."
    what = "population-median d-prime" if result.is_hierarchical else "d-prime"
    protocol = _PROTOCOL_NAMES[result.protocol]
    text = (
        f"For the {protocol} test, the mean estimate of {what} is {result.mean:.3g}. "
        f"The {_percent(level)} highest-density interval runs from {low:.3g} "
        f"to {high:.3g}. At your threshold of {delta:.3g} d-prime, "
        f"the chance of d-prime above it is {_percent(different)} and the chance "
        f"below it is {_percent(similar)}. {takeaway}"
    )
    if result.is_hierarchical:
        text += _sampling_note(result.diagnostics)
    return text


def _history(result: HistoricalPriorResult) -> str:
    mu, sigma = (result.hyper_summary[key]["mean"] for key in ("mu", "sigma"))
    methods = {method for _, _, method in result.studies}
    if len(methods) == 1:
        size = prior_ess(result.prior, next(iter(methods)), return_details=True)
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
    return (
        f"The prior uses {len(result.studies)} past studies. The estimated "
        f"category mean is {mu:.3g} d-prime and the variation between studies "
        f"is {sigma:.3g} d-prime (standard deviation). {size_text} {safeguard} "
        f"{_INTERNAL}"
    )


def _conflict(result: PriorConflictResult) -> str:
    verdict = {
        "none": "The conflict check did not flag the new study.",
        "mild": "The conflict check flagged mild disagreement.",
        "strong": "The conflict check flagged strong disagreement.",
    }[result.level]
    return (
        f"Historical weight moves from {_percent(1 - result.prior_robust_weight)} "
        f"before the new study to {_percent(1 - result.posterior_robust_weight)} "
        f"after it. {verdict} The Bayes factor for the broad component against "
        f"the historical one is {result.bf_conflict:.3g}. {_INTERNAL}"
    )


def _ranking(result: BayesRankingResult) -> str:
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
    chance = _percent(float(best.max()))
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
    text = (
        f"{mean_text} {chance_text} Relative to {reference}, "
        f"{interval_label}'s estimated location is {row['mean']:.3g} d-prime "
        f"with a {_percent(result.hdi_prob)} credible interval from "
        f"{row['hdi_low']:.3g} to {row['hdi_high']:.3g}."
    )
    if result.is_hierarchical:
        text += " The model allows rankings to vary by subject."
    if result.has_soft_rankings:
        text += (
            " The fit includes weighted soft rankings. Compare with human data alone."
        )
    if result.engine != "quadrature":
        text += _sampling_note(result.diagnostics)
    return text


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
        text += f" The p-value for equal product locations is {result.lrt_p:.3g}."
    return text


def _assurance(result: AssuranceResult) -> str:
    n = result.sample_size
    if result.reached_target is True:
        start = f"The first sample size that meets the target is {n} trials."
    elif result.reached_target is False:
        start = f"No sample size met the target. The best tried size was {n} trials."
    else:
        start = f"The plan evaluates {n} trials."
    chance = _percent(result.assurance)
    if result.max_hdi_width is not None:
        outcome = (
            f"a {_percent(result.hdi_prob)} interval no wider than "
            f"{result.max_hdi_width:.3g} d-prime"
        )
    else:
        outcome = f"meeting the {result.criterion} decision rule"
    text = f"{start} The planned chance of {outcome} is {chance}."
    if result.target_assurance is not None:
        text += f" The target was {_percent(result.target_assurance)}."
    if result.delta is not None and result.critical_k_range is not None:
        low, high = result.critical_k_range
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
    return text


def interpret(result: _Result, delta: float = 1.0, prob: float | None = None) -> str:
    """Explain a fitted result or assurance plan in plain English.

    For discrimination, delta is a positive action standard on the d-prime
    scale and prob optionally changes the credible interval mass. Other
    results use the threshold and interval settings stored at fit time.
    """
    if prob is not None:
        prob = _finite(prob, "prob")
        if not 0 < prob < 1:
            raise ValueError("prob must be strictly between zero and one")
    if isinstance(result, BayesDiscrimResult):
        return _discrimination(result, delta, prob)
    if isinstance(result, HistoricalPriorResult):
        return _history(result)
    if isinstance(result, PriorConflictResult):
        return _conflict(result)
    if isinstance(result, BayesRankingResult):
        return _ranking(result)
    if isinstance(result, FrequentistRankingResult):
        return _frequentist_ranking(result)
    if isinstance(result, AssuranceResult):
        return _assurance(result)
    raise TypeError("interpret() needs a sensBayes fit, conflict result, or plan")
