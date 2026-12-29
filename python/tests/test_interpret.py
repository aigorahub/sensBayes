import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import sensbayes
from sensbayes import (
    Normal,
    Prior,
    PriorConflictResult,
    Uniform,
    assurance,
    discrim_bayes,
    interpret,
    prior_from_history,
    ranking_bayes,
    ranking_mle,
)
from sensbayes.backends import load_backend

ROOT = Path(__file__).resolve().parents[2]


def test_discrimination_includes_both_chances_and_fitted_interval():
    fit = discrim_bayes(18, 30, method="triangle", hdi_prob=0.8)
    text = interpret(fit, delta=1)
    assert text == fit.interpret(delta=1)
    assert "your threshold of 1 d-prime" in text
    assert "the default threshold of 1 d-prime" in fit.interpret()
    assert "triangle" in text and "80% highest-density interval" in text
    assert f"{100 * fit.prob_different(1):.3g}%" in text
    assert f"{100 * fit.prob_similar(1):.3g}%" in text
    assert "95% highest-density interval" in fit.interpret(prob=0.95)
    assert "strongly supports a difference too small to matter" in fit.interpret(7)
    assert "strongly supports a difference large enough to matter" in fit.interpret(0.1)
    midpoint = fit.median
    assert "inconclusive" in fit.interpret(midpoint)


def test_criterion_and_hierarchical_interpretation():
    fit = discrim_bayes(method="anota", hits=16, n_a=20, false_alarms=5, n_not_a=20)
    assert "A-not-A" in fit.interpret()
    sampled = replace(
        fit,
        engine="numpyro",
        posterior_draws={"dprime_pop": np.array([[0.6, 0.8, 1.2, 1.4]])},
        diagnostics={"max_rhat": 1.02, "divergences": 2},
    )
    text = sampled.interpret()
    assert "population-median" in text
    assert "R-hat reached 1.02" in text and "2 divergent transitions" in text
    signed = discrim_bayes(
        method="anota",
        hits=3,
        n_a=20,
        false_alarms=17,
        n_not_a=20,
        dprime_prior=Normal(),
    )
    assert "the magnitude of d-prime" in signed.interpret()


@pytest.mark.parametrize("counts, favored", [([90, 0, 10], "A"), ([10, 0, 90], "B")])
def test_signed_twoac_uses_both_tails(counts, favored):
    fit = discrim_bayes(method="twoac", data=counts, dprime_prior=Normal(0, 1.5))
    if favored == "A":
        assert fit.prob_similar(1) > 0.9995
    text = fit.interpret()
    assert "the magnitude of d-prime above it is >99.9%" in text
    assert "the chance below it is <0.1%" in text
    assert f"favoring {favored} is >99.9%" in text
    assert "strongly supports a difference large enough to matter" in text
    assert "too small to matter" not in text


def test_probability_format_and_decision_cutoffs():
    fit = discrim_bayes(12, 24)
    assert "99.99% highest-density interval" in fit.interpret(prob=0.9999)
    assert "mean estimate of d-prime is 0." in replace(fit, mean=3.85e-17).interpret()
    sampled = replace(
        fit,
        engine="numpyro",
        mu_prior_is_nonnegative=True,
        posterior_draws={"dprime_pop": np.array([[0.7] + [1.5] * 9999])},
    )
    assert "above it is >99.9%" in sampled.interpret()
    assert "below it is <0.1%" in sampled.interpret()
    assert "above it is 100%" in sampled.interpret(delta=0.1)
    assert "below it is 0%" in sampled.interpret(delta=0.1)
    for n_high, display, wording in [
        (9499, "94.99%", "leans toward"),
        (7999, "79.99%", "inconclusive"),
    ]:
        draws = np.array([[0.7] * (10000 - n_high) + [1.5] * n_high])
        text = replace(sampled, posterior_draws={"dprime_pop": draws}).interpret()
        assert wording in text
        assert f"above it is {display}" in text


def test_discrimination_sampling_uses_chain_count_and_checks_missing_diagnostics():
    sampled = replace(
        discrim_bayes(12, 24),
        engine="numpyro",
        posterior_draws={"dprime_pop": np.tile([0.6, 0.8, 1.2, 1.4], (4, 1))},
        diagnostics={
            "n_chains": 4,
            "max_rhat": 1.0,
            "divergences": 0,
            "min_ess_bulk": 200.0,
            "min_ess_tail": 400.0,
        },
    )
    assert "effective sample size is below 400" in sampled.interpret()
    missing = replace(
        sampled,
        diagnostics={
            "n_chains": 4,
            "max_rhat": float("nan"),
            "divergences": 0,
            "min_ess_bulk": float("nan"),
        },
    )
    assert "R-hat is unavailable" in missing.interpret()
    assert "effective sample size is unavailable" in missing.interpret()


def test_history_and_conflict_interpretation():
    history = prior_from_history([(10, 25), (11, 28), (12, 30)], "tetrad", l1_tol=0.2)
    text = history.interpret()
    assert "3 past studies" in text and "prior effective size" in text
    assert "20% weight" in text and "internal R&D" in text
    assert (
        "starts at zero weight and stays there"
        in replace(history, robust_weight=0).interpret()
    )
    compatible = PriorConflictResult(0.8, -0.2, 0.5, 0.2, 0.15, -0.05, "none")
    conflict = history.evaluate_conflict(28, 30)
    assert "80% before" in compatible.interpret()
    assert "85% after" in compatible.interpret()
    assert "did not flag" in compatible.interpret()
    assert "strong disagreement" in conflict.interpret()
    assert "Bayes factor" in conflict.interpret()
    mild = replace(compatible, level="mild", p_predictive=0.08)
    assert "85% after" in mild.interpret()
    assert "prior predictive p-value is 8%" in mild.interpret()


def test_near_guessing_history_reports_predictive_mean_and_spread():
    history = prior_from_history(
        [(k, 30) for k in (10, 9, 11, 8, 10, 9)], "tetrad", l1_tol=0.2
    )
    assert history.hyper_summary["mu"]["mean"] < 0
    text = history.interpret()
    assert "Before applying the safeguard" in text
    assert "predicted d-prime for a new comparable study" in text
    assert f"mean of {history.map_summary['mean']:.3g}" in text
    assert f"standard deviation of {history.map_summary['sd']:.3g}" in text
    borrowed = discrim_bayes(16, 31, method="tetrad", dprime_prior=history.prior)
    assert "internal R&D decisions only" in borrowed.interpret()


def test_ranking_interpretation_keeps_probability_ties_in_product_order():
    fit = ranking_bayes(
        [("C", "A", "B"), ("B", "A", "C")],
        counts=[10, 10],
        products=["A", "C", "B"],
        hdi_prob=0.8,
    )
    table = fit.product_summary.set_index("product")
    table.loc[["A", "B", "C"], "mean"] = [1, 0, 0]
    table.loc[["A", "B", "C"], "prob_best"] = [0, 0.5, 0.5]
    changed = replace(
        fit,
        product_summary=table.reset_index(),
        has_soft_rankings=True,
        is_hierarchical=True,
        engine="numpyro",
        diagnostics={"max_rhat": 1.005, "divergences": 1},
    )
    text = changed.interpret()
    assert "A has the highest estimated location" in text
    assert "C, B tie for the highest chance of being best (50% each)" in text
    assert "Relative to A" in text and "80% credible interval" in text
    assert "vary by subject" in text and "weighted soft rankings" in text
    assert "1 divergent transition" in text
    assert "99.99% credible interval" in replace(changed, hdi_prob=0.9999).interpret()
    sampled = replace(
        changed,
        diagnostics={
            "n_chains": 4,
            "max_rhat": 1.0,
            "divergences": 0,
            "min_ess_bulk": 200.0,
            "min_ess_tail": float("nan"),
        },
    )
    assert "effective sample size is below 400" in sampled.interpret()
    assert "effective sample size is unavailable" in sampled.interpret()


def test_disconnected_ranking_has_no_overall_leader():
    with pytest.warns(UserWarning, match="Disconnected comparison graph"):
        fit = ranking_bayes(
            [("A", "B"), ("B", "A")], counts=[12, 8], products=["A", "B", "C"]
        )
    assert fit.disconnected
    text = fit.interpret()
    assert "Cross-group comparisons rely on the prior" in text
    assert "best" not in text and "highest estimated location" not in text
    assert "Relative to" not in text


def test_positive_soft_weight_changes_the_interpretation():
    soft = {"items": ("A", "B"), "probs": {("A", "B"): 1.0}, "weight": 0}
    kwargs = {"rankings": [("A", "B"), ("B", "A")], "counts": [12, 8]}
    human = ranking_bayes(**kwargs, soft_pmfs=[soft])
    mixed = ranking_bayes(**kwargs, soft_pmfs=[{**soft, "weight": 0.5}])
    assert "soft rankings" not in human.interpret()
    assert "soft rankings" in mixed.interpret()
    assert "weighted pseudo-likelihood" in mixed.interpret()
    weighted = ranking_bayes(**kwargs, weights=[0.5, 1.0])
    assert weighted.has_non_unit_weights and not weighted.has_soft_rankings
    assert "weighted pseudo-likelihood" in weighted.interpret()
    assert "weighted pseudo-likelihood" not in human.interpret()


def test_ranking_mle_never_invents_an_omnibus_pvalue():
    separated = ranking_mle([("A", "B")], counts=[12])
    assert (
        "separated" in separated.interpret()
        and "ranking_bayes()" in separated.interpret()
    )
    disconnected = ranking_mle(
        [("A", "B"), ("B", "A")], counts=[12, 8], products=["A", "B", "C"]
    )
    assert "compare products across groups" in disconnected.interpret()
    ordinary = ranking_mle([("A", "B"), ("B", "A")], counts=[12, 8])
    assert "p-value for equal product locations" in ordinary.interpret()
    assert "is < 0.001." in replace(ordinary, lrt_p=1.72e-15).interpret()
    assert "1.72e-15" not in replace(ordinary, lrt_p=1.72e-15).interpret()
    assert "p-value" not in replace(ordinary, dependency="free").interpret()
    boundary = replace(ordinary, converged=False, status="boundary_threshold")
    unidentified = replace(ordinary, converged=False, status="unidentified_thresholds")
    assert "approached zero" in boundary.interpret()
    assert "rank thresholds undetermined" in unidentified.interpret()


def test_assurance_uses_the_plan_settings():
    plan = assurance(
        method="tetrad", target_assurance=0.8, delta=0.5, n_min=10, n_max=100
    )
    msg = plan.interpret()
    assert (
        plan.reached_target and f"among sizes tried is {plan.sample_size} trials" in msg
    )
    assert "range was 10 to 100 trials" in msg
    assert "target was 80%" in msg and "boundary Type I error" in msg
    assert plan.interpret(delta=1.5) == msg
    missed = assurance(
        method="tetrad", target_assurance=0.8, delta=0.5, n_min=1, n_max=2
    )
    assert missed.reached_target is False
    assert "No sample size met the target among sizes tried" in missed.interpret()
    assert "range was 1 to 2 trials" in missed.interpret()
    width = assurance(
        method="twoafc", sample_size=12, criterion="hdi_width", max_hdi_width=2
    )
    assert "95% interval no wider than 2 d-prime" in width.interpret()


@pytest.mark.parametrize("criterion", ["difference", "similarity"])
def test_empty_assurance_rejection_set_has_zero_boundary_risk(criterion):
    plan = assurance(method="tetrad", sample_size=1, criterion=criterion, delta=1)
    assert plan.critical_k_range is None
    assert "chance of a false call is 0% (boundary Type I error)" in plan.interpret()


@pytest.mark.parametrize("delta", [0, -1, float("inf"), float("nan"), True])
def test_invalid_delta(delta):
    with pytest.raises(ValueError, match="delta"):
        discrim_bayes(12, 24).interpret(delta=delta)


@pytest.mark.parametrize("prob", [0, 1, float("nan"), float("inf"), True])
def test_invalid_prob(prob):
    with pytest.raises(ValueError, match="prob"):
        interpret(discrim_bayes(12, 24), prob=prob)


def test_invalid_result_and_lazy_imports():
    with pytest.raises(TypeError, match="sensBayes"):
        interpret(None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sensbayes,sys; assert not "
            "{'pymc','jax','numpyro','streamlit','arviz','nutpie','pytensor'} "
            "& sys.modules.keys()",
        ],
        check=True,
    )


def test_backend_secondary_import_error_has_github_fallback(monkeypatch):
    import sensbayes.backends as backends

    def unavailable(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(backends.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(backends.importlib, "import_module", unavailable)
    with pytest.raises(ImportError, match=r"sensbayes\[bayes\] @ git\+https://"):
        load_backend("pymc", sampler="numpyro")


def test_agent_entrypoints_match_and_name_real_exports():
    for name in ("llms.txt", "llms-full.txt"):
        assert (ROOT / name).read_bytes() == (ROOT / "docs" / name).read_bytes()
    assert len((ROOT / "llms.txt").read_text().splitlines()) < 150
    assert 350 <= len((ROOT / "llms-full.txt").read_text().splitlines()) <= 450
    skill = (ROOT / "skills/sensbayes/SKILL.md").read_text()
    assert re.match(r"---\nname: sensbayes\ndescription: [^\n]+\n---\n", skill)
    for match in re.finditer(r"^from sensbayes import (.+)$", skill, re.MULTILINE):
        for symbol in match[1].split(", "):
            assert symbol in sensbayes.__all__ and hasattr(sensbayes, symbol)
    r_exports = set(
        re.findall(r"^export\((\w+)\)", (ROOT / "r/NAMESPACE").read_text(), re.M)
    )
    for symbol in re.findall(r"sensBayes::(\w+)", skill):
        assert symbol in r_exports


@pytest.mark.parametrize(
    ("delta", "above", "below"), [(1, 100, 0), (2, 100, 0), (3, 0, 100), (4, 0, 100)]
)
def test_interpret_explains_prior_support_forced_probabilities(delta, above, below):
    fit = discrim_bayes(0, 30, method="triangle", dprime_prior=Uniform(2, 3))
    text = fit.interpret(delta)
    assert f"support forces these probabilities to {above}% above" in text
    assert f"and {below}% below it" in text
    assert "strongly supports" not in text and "leans toward" not in text


def test_interpret_explains_hierarchical_model_support():
    sampled = replace(
        discrim_bayes(12, 24),
        engine="numpyro",
        mu_prior_is_nonnegative=True,
        posterior_draws={"dprime_pop": np.array([[0.7, 0.8, 1.2, 1.4]])},
    )
    text = sampled.interpret(0.5)
    assert "support forces these probabilities to 100% above" in text
    assert "strongly supports" not in text and "leans toward" not in text
    assert "support forces" not in replace(
        sampled, mu_prior_is_nonnegative=False
    ).interpret(0.5)


def test_interpret_flags_nonnegative_preference_and_reversed_anota():
    fit = discrim_bayes(method="twoac", data=[90, 0, 10])
    text = fit.interpret()
    assert "The nonnegative prior excludes preference for A." in text
    assert "More respondents chose A than B." in text
    assert "Refit with Normal(0, 1.5)" in text
    assert "too small to matter" not in text
    fit = discrim_bayes(method="anota", hits=5, n_a=40, false_alarms=30, n_not_a=40)
    text = fit.interpret()
    assert "The hit rate is lower than the false-alarm rate." in text
    assert "Check the sample labels or refit with a signed Normal prior." in text
    assert "too small to matter" not in text


def test_ranking_chance_does_not_round_up_to_decision_cutoffs():
    fit = ranking_bayes([("A", "B"), ("B", "A")], counts=[12, 8])
    for chance, display in [(0.7999, "79.99%"), (0.9499, "94.99%")]:
        table = fit.product_summary.assign(prob_best=[1 - chance, chance])
        assert f"best ({display})" in replace(fit, product_summary=table).interpret()


def test_assurance_near_miss_displays_below_target():
    plan = assurance(
        method="twoafc",
        design_prior=1.19,
        delta=1,
        prob_threshold=0.5,
        target_assurance=0.8,
        n_min=1,
        n_max=1,
    )
    assert plan.reached_target is False
    assert plan.assurance == pytest.approx(0.79995403716732, abs=1e-12)
    text = plan.interpret()
    assert "is 79.9954%. The target was 80%." in text


def test_atomic_historical_prior_carries_internal_use_note():
    history = prior_from_history(
        [(k, 30) for k in (17, 19, 18, 20, 18)],
        "tetrad",
        max_components=1,
        robust_weight=0,
        l1_tol=0.5,
    )
    assert history.prior.family == "truncated_normal"
    assert history.prior is history.map_prior
    for prior in (history.prior, history.map_prior):
        fit = discrim_bayes(16, 31, method="tetrad", dprime_prior=prior)
        assert fit.priors["d_prime"]["from_history"] is True
        assert "internal R&D decisions only" in fit.interpret()


def test_disjoint_prior_support_forces_magnitude_above_threshold():
    prior = Prior.mixture([Uniform(-3, -2), Uniform(2, 3)], [0.5, 0.5])
    fit = discrim_bayes(method="twoac", data=[5, 0, 5], dprime_prior=prior)
    text = fit.interpret(delta=1)
    assert "The prior support forces these probabilities to 100% above" in text
    assert "the magnitude of d-prime above it is 100%" in text
    assert "strongly supports" not in text and "leans toward" not in text


def test_integration_bounds_can_force_an_outcome_with_an_unbounded_prior():
    with pytest.warns(UserWarning, match="mass outside integration bounds"):
        fit = discrim_bayes(2, 30, dprime_bounds=(0, 0.5))
    text = fit.interpret(delta=1)
    assert "The integration bounds force these probabilities to 0% above" in text
    assert "and 100% below it" in text
    assert "strongly supports" not in text and "leans toward" not in text


def test_assurance_near_success_displays_above_target():
    plan = assurance(
        method="twoafc",
        design_prior=1.192,
        delta=1,
        prob_threshold=0.5,
        target_assurance=0.8002,
        n_min=1,
        n_max=1,
    )
    assert plan.reached_target is True
    assert plan.assurance == pytest.approx(0.8003497821662815, abs=1e-12)
    assert "is 80.035%. The target was 80.02%." in plan.interpret()


def test_numerical_saturation_does_not_imply_exact_posterior_endpoints():
    fit = discrim_bayes(method="twoac", data=[900, 5, 3], dprime_prior=Normal(0, 1.5))
    text = fit.interpret()
    assert "above it is >99.9%" in text
    assert "below it is <0.1%" in text
    assert "favoring A is >99.9%" in text and "favoring B is <0.1%" in text
    assert "100%" not in text and " 0%" not in text
    assert "forces" not in text


def test_single_past_study_uses_singular_wording():
    with pytest.warns(UserWarning, match="fewer than three"):
        history = prior_from_history([(17, 30)], "tetrad", max_components=1, l1_tol=0.5)
    assert "1 past study." in interpret(history)


def test_hierarchical_guide_uses_python_diagnostic_keys(capsys):
    from types import SimpleNamespace

    guide = (ROOT / "docs" / "guide" / "hierarchical.md").read_text()
    line = next(
        line.strip() for line in guide.splitlines() if "print(hfit.diagnostics[" in line
    )
    fit = SimpleNamespace(diagnostics={"divergences": 2, "max_rhat": 1.01})
    exec(line, {"hfit": fit})
    assert capsys.readouterr().out == "2 1.01\n"
