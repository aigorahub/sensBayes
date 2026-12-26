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
    PriorConflictResult,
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
    assert text == fit.interpret()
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
    assert "below the directional cutoff" in signed.interpret()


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


def test_positive_soft_weight_changes_the_interpretation():
    soft = {"items": ("A", "B"), "probs": {("A", "B"): 1.0}, "weight": 0}
    kwargs = {"rankings": [("A", "B"), ("B", "A")], "counts": [12, 8]}
    human = ranking_bayes(**kwargs, soft_pmfs=[soft])
    mixed = ranking_bayes(**kwargs, soft_pmfs=[{**soft, "weight": 0.5}])
    assert "soft rankings" not in human.interpret()
    assert "soft rankings" in mixed.interpret()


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
    assert "p-value" not in replace(ordinary, dependency="free").interpret()
    boundary = replace(ordinary, converged=False, status="boundary_threshold")
    unidentified = replace(ordinary, converged=False, status="unidentified_thresholds")
    assert "approached zero" in boundary.interpret()
    assert "rank thresholds undetermined" in unidentified.interpret()


def test_assurance_uses_the_plan_settings():
    plan = assurance(method="tetrad", target_assurance=0.8, delta=0.5)
    msg = plan.interpret()
    assert f"{plan.sample_size} trials" in msg
    assert "target was 80%" in msg and "boundary Type I error" in msg
    assert plan.interpret(delta=1.5) == msg
    assert (
        "No sample size met the target"
        in replace(plan, reached_target=False).interpret()
    )
    width = assurance(
        method="twoafc", sample_size=12, criterion="hdi_width", max_hdi_width=2
    )
    assert "95% interval no wider than 2 d-prime" in width.interpret()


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
