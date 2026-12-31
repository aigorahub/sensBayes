"""Tests for Thurstonian ordered-category ratings (MLE, Bayesian, hierarchical)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

from sensbayes import (
    BayesRatingsResult,
    FrequentistRatingsResult,
    Prior,
    discrim_bayes,
    hierarchical_ratings_bayes,
    interpret,
    ratings_bayes,
    ratings_mle,
)
from sensbayes.ratings import _helmert, _RatingsMLEObjective

# Lazy-import isolation (zero MCMC dependencies for MLE)


def test_lazy_ratings_import() -> None:
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            """
import sys
from sensbayes import ratings_mle
fit = ratings_mle([[15, 5], [4, 16]], products=["Not-A", "A"])
assert fit.converged
heavy = {"pymc", "pytensor", "nutpie", "numpyro", "jax", "arviz", "streamlit"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_lazy_ratings_import_with_bayes() -> None:
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            """
import sys
from importlib.util import find_spec
optional = {"pymc", "pytensor", "nutpie", "numpyro", "jax", "arviz"}
assert all(find_spec(name) is not None for name in optional)
from sensbayes import ratings_mle
fit = ratings_mle([[15, 5], [4, 16]], products=["Not-A", "A"])
assert fit.converged
assert not optional.intersection(sys.modules)
""",
        ],
        check=True,
    )


# Exact analytical gradient & observed Fisher information Hessian


@pytest.mark.parametrize(
    "is_relative,counts",
    [
        (False, np.array([[15.0, 5.0], [4.0, 16.0]])),
        (
            False,
            np.array(
                [
                    [2.0, 4.0, 3.0, 5.0, 8.0, 5.0, 7.0],
                    [4.0, 5.0, 3.0, 2.0, 3.0, 1.0, 3.0],
                    [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0],
                ]
            ),
        ),
        (True, np.array([[12.0, 18.0, 30.0]])),
        (
            True,
            np.array(
                [
                    [10.0, 15.0, 20.0, 25.0, 18.0],
                    [22.0, 18.0, 15.0, 12.0, 8.0],
                ]
            ),
        ),
        (
            True,
            np.array(
                [
                    [3.0, 8.0, 14.0, 22.0, 19.0, 11.0, 5.0],
                    [7.0, 12.0, 16.0, 18.0, 13.0, 6.0, 3.0],
                ]
            ),
        ),
    ],
)
def test_analytical_gradient_and_hessian_match_finite_diff(
    is_relative: bool, counts: np.ndarray
) -> None:
    q = np.empty((0, 0), dtype=np.float64) if is_relative else _helmert(counts.shape[0])
    obj = _RatingsMLEObjective(counts, q, is_relative)
    z0 = np.linspace(-0.45, 0.55, obj.nz)
    t0 = (
        np.linspace(0.35, 1.6, obj.nt)
        if is_relative
        else np.linspace(-1.3, 1.4, obj.nt)
    )
    _, grad_exact, hess_exact = obj.evaluate_constrained(z0, t0, hessian=True)

    p0 = np.concatenate([z0, t0])
    eps = 1e-6
    grad_fd = np.zeros_like(grad_exact)
    hess_fd = np.zeros_like(hess_exact)
    for k in range(len(p0)):
        dp = np.zeros_like(p0)
        dp[k] = eps
        lp, gp, _ = obj.evaluate_constrained((p0 + dp)[: obj.nz], (p0 + dp)[obj.nz :])
        lm, gm, _ = obj.evaluate_constrained((p0 - dp)[: obj.nz], (p0 - dp)[obj.nz :])
        grad_fd[k] = (lp - lm) / (2.0 * eps)
        hess_fd[:, k] = (gp - gm) / (2.0 * eps)

    assert np.max(np.abs(grad_exact - grad_fd)) < 1e-9
    assert np.max(np.abs(hess_exact - hess_fd)) < 1e-8

    # Also verify unconstrained gradient vs finite differences
    eta0 = obj.pack_constrained(z0, t0)
    _, g_u = obj.evaluate_unconstrained(eta0)
    g_u_fd = np.zeros_like(g_u)
    for k in range(len(eta0)):
        dp = np.zeros_like(eta0)
        dp[k] = eps
        lp, _ = obj.evaluate_unconstrained(eta0 + dp)
        lm, _ = obj.evaluate_unconstrained(eta0 - dp)
        g_u_fd[k] = (lp - lm) / (2.0 * eps)
    assert np.max(np.abs(g_u - g_u_fd)) < 1e-9


# Standard & JAR/Relative MLE + exact A-not-A and 2-AC equivalence


def test_standard_mle_reference_and_format_invariance() -> None:
    counts = np.array(
        [
            [2, 4, 3, 5, 8, 5, 7],
            [4, 5, 3, 2, 3, 1, 3],
            [6, 5, 4, 3, 2, 2, 1],
        ]
    )
    fit_a = ratings_mle(counts, products=["A", "B", "C"], reference="A", delta=0.5)
    fit_b = ratings_mle(counts, products=["A", "B", "C"], reference="B", delta=0.5)
    fit_mean = ratings_mle(
        counts, products=["A", "B", "C"], reference="mean", delta=0.5
    )

    assert isinstance(fit_a, FrequentistRatingsResult)
    assert fit_a.converged and fit_b.converged and fit_mean.converged
    assert fit_a.status == "ok" and fit_a.status_message == ""
    assert fit_a.ideal_proportions is None
    assert fit_a.n_params == (3 - 1) + (7 - 1)

    # Contrasts, LRT, Wald, LL, AIC, BIC, predicted probs are invariant to reference
    for other in (fit_b, fit_mean):
        np.testing.assert_allclose(
            fit_a.pairwise_summary["estimate"],
            other.pairwise_summary["estimate"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fit_a.pairwise_summary["se"],
            other.pairwise_summary["se"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fit_a.pairwise_summary["p_similar"],
            other.pairwise_summary["p_similar"],
            atol=1e-12,
        )
        assert fit_a.log_likelihood == pytest.approx(other.log_likelihood, abs=1e-12)
        assert fit_a.lrt_stat == pytest.approx(other.lrt_stat, abs=1e-12)
        assert fit_a.wald_stat == pytest.approx(other.wald_stat, abs=1e-12)
        assert fit_a.aic == pytest.approx(other.aic, abs=1e-12)
        assert fit_a.bic == pytest.approx(other.bic, abs=1e-12)
        np.testing.assert_allclose(
            fit_a.predicted_probs["predicted_prob"],
            other.predicted_probs["predicted_prob"],
            atol=1e-12,
        )

    # Zero-sum under reference="mean"
    assert abs(float(fit_mean.product_summary["estimate"].sum())) < 1e-12
    # Reference product fixed at 0 with SE 0
    assert fit_a.product_summary.loc[0, "estimate"] == 0.0
    assert fit_a.product_summary.loc[0, "se"] == 0.0
    assert math.isnan(fit_a.product_summary.loc[0, "p_value"])
    # Boundaries shift by the exact reference location difference
    shift_b = float(fit_a.product_summary.loc[1, "estimate"])
    np.testing.assert_allclose(
        fit_b.boundary_summary["estimate"],
        fit_a.boundary_summary["estimate"] - shift_b,
        atol=1e-12,
    )

    # Format invariance: DataFrame counts vs long data DataFrame vs product/rating
    df_counts = pd.DataFrame(
        counts,
        index=["A", "B", "C"],
        columns=[f"Cat{k}" for k in range(1, 8)],
    )
    fit_df = ratings_mle(df_counts, reference="A", delta=0.5)
    assert fit_df.categories == tuple(f"Cat{k}" for k in range(1, 8))

    long_rows = [
        {"product": prod, "rating": c + 1}
        for i, prod in enumerate(["A", "B", "C"])
        for c in range(7)
        for _ in range(int(counts[i, c]))
    ]
    df_long = pd.DataFrame(long_rows)
    fit_long = ratings_mle(data=df_long, reference="A", delta=0.5)
    fit_vecs = ratings_mle(
        product=df_long["product"], rating=df_long["rating"], reference="A", delta=0.5
    )

    for alt in (fit_df, fit_long, fit_vecs):
        np.testing.assert_allclose(
            fit_a.product_summary["estimate"],
            alt.product_summary["estimate"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fit_a.product_summary["se"], alt.product_summary["se"], atol=1e-12
        )
        assert fit_a.log_likelihood == pytest.approx(alt.log_likelihood, abs=1e-12)
        assert fit_a.lrt_stat == pytest.approx(alt.lrt_stat, abs=1e-12)


def test_exact_anota_and_twoac_mle_equivalence() -> None:
    # 1. P=2, K=2 standard ratings === classical A-not-A MLE
    hits, n_a, fa, n_na = 16, 20, 5, 20
    fit = ratings_mle([[n_na - fa, fa], [n_a - hits, hits]], products=["Not-A", "A"])
    assert fit.converged
    p_a = hits / n_a
    p_na = fa / n_na
    d_exact = float(norm.ppf(p_a) - norm.ppf(p_na))
    tau_exact = float(-norm.ppf(p_na))
    se_exact = math.sqrt(
        p_a * (1.0 - p_a) / (n_a * float(norm.pdf(norm.ppf(p_a))) ** 2)
        + p_na * (1.0 - p_na) / (n_na * float(norm.pdf(norm.ppf(p_na))) ** 2)
    )
    p_pool = (hits + fa) / (n_a + n_na)
    ll_alt = (
        hits * math.log(p_a)
        + (n_a - hits) * math.log(1.0 - p_a)
        + fa * math.log(p_na)
        + (n_na - fa) * math.log(1.0 - p_na)
    )
    ll_null = (hits + fa) * math.log(p_pool) + (n_a + n_na - hits - fa) * math.log(
        1.0 - p_pool
    )
    lrt_exact = 2.0 * (ll_alt - ll_null)

    assert fit.product_summary.loc[1, "estimate"] == pytest.approx(d_exact, abs=1e-12)
    assert fit.product_summary.loc[1, "se"] == pytest.approx(se_exact, abs=1e-12)
    assert fit.boundary_summary.loc[0, "estimate"] == pytest.approx(
        tau_exact, abs=1e-12
    )
    assert fit.log_likelihood == pytest.approx(ll_alt, abs=1e-12)
    assert fit.lrt_stat == pytest.approx(lrt_exact, abs=1e-12)
    assert fit.lrt_p == pytest.approx(float(chi2.sf(lrt_exact, 1)), abs=1e-12)

    # 2. P=1, K=3 JAR ratings === classical 2-AC MLE
    n_left, n_mid, n_right = 12, 18, 30
    n_tot = n_left + n_mid + n_right
    fit_2ac = ratings_mle([n_left, n_mid, n_right], scale_type="jar", delta=0.5)
    assert fit_2ac.converged
    z_a = float(norm.ppf(n_left / n_tot))
    z_b = float(norm.ppf(n_right / n_tot))
    d_2ac = (z_b - z_a) / math.sqrt(2.0)
    tau_2ac = -(z_a + z_b) / math.sqrt(2.0)
    assert fit_2ac.product_summary.loc[0, "estimate"] == pytest.approx(d_2ac, abs=1e-12)
    assert fit_2ac.boundary_summary.loc[0, "estimate"] == pytest.approx(
        -tau_2ac, abs=1e-12
    )
    assert fit_2ac.boundary_summary.loc[1, "estimate"] == pytest.approx(
        tau_2ac, abs=1e-12
    )
    assert fit_2ac.ideal_proportions is not None
    assert float(fit_2ac.ideal_proportions["probability"].sum()) == pytest.approx(
        1.0, abs=1e-13
    )
    assert fit_2ac.ideal_proportions.loc[0, "probability"] == pytest.approx(
        fit_2ac.ideal_proportions.loc[2, "probability"], abs=1e-13
    )


def test_jar_and_relative_scales_mle() -> None:
    # Single-product 5-point JAR
    fit1 = ratings_mle([10, 15, 20, 25, 18], scale_type="jar", delta=0.5)
    assert fit1.converged
    assert fit1.reference == "ideal"
    assert fit1.n_params == 1 + 2
    assert list(fit1.pairwise_summary["product_b"]) == ["Ideal"]
    b_est = fit1.boundary_summary["estimate"].to_numpy()
    np.testing.assert_allclose(b_est, -b_est[::-1], atol=1e-13)
    np.testing.assert_allclose(
        fit1.boundary_summary["se"].to_numpy(),
        fit1.boundary_summary["se"].to_numpy()[::-1],
        atol=1e-13,
    )
    assert fit1.ideal_proportions is not None
    id_p = fit1.ideal_proportions["probability"].to_numpy()
    np.testing.assert_allclose(id_p, id_p[::-1], atol=1e-13)
    assert float(id_p.sum()) == pytest.approx(1.0, abs=1e-13)

    # Multi-product relative scale with a blind product named "Reference"
    counts_rel = np.array(
        [
            [8, 14, 30, 15, 7],
            [4, 10, 22, 26, 18],
        ]
    )
    fit_rel = ratings_mle(
        counts_rel,
        products=["Reference", "Variant"],
        scale_type="relative",
        delta=0.5,
    )
    assert fit_rel.converged
    assert fit_rel.reference == "reference"
    assert len(fit_rel.pairwise_summary) == 3  # 2 vs baseline + 1 pair
    assert "Reference (0)" in set(fit_rel.pairwise_summary["product_b"])

    # JAR with ONE empty extreme tail still converges (symmetric pair identified!)
    fit_one_tail = ratings_mle([0, 15, 20, 25, 18], scale_type="jar")
    assert fit_one_tail.converged
    assert len(fit_one_tail.active_categories) == 5
    assert fit_one_tail.dropped_categories == ()


# Edge cases, separation, empty categories, zero-variance, soft PMFs


def test_mle_edge_cases_and_status_diagnostics() -> None:
    # 1. Empty category dropped with warning on standard scale; rating_mean preserved
    counts_empty = np.array([[0, 10, 0, 20, 10], [0, 20, 0, 10, 5]])
    with pytest.warns(UserWarning, match="Dropped empty rating categories"):
        fit_emp = ratings_mle(counts_empty, products=["A", "B"])
    assert fit_emp.converged
    assert fit_emp.dropped_categories == (1, 3)
    assert fit_emp.active_categories == (2, 4, 5)
    assert len(fit_emp.boundary_summary) == 2
    expected_mean_a = (10 * 2 + 20 * 4 + 10 * 5) / 40.0
    assert fit_emp.product_summary.loc[0, "rating_mean"] == pytest.approx(
        expected_mean_a, abs=1e-12
    )

    # 2. Fewer than 2 active categories after dropping -> insufficient_data
    with pytest.warns(UserWarning, match="Dropped empty"):
        fit_one_cat = ratings_mle([[0, 20, 0], [0, 15, 0]], products=["A", "B"])
    assert not fit_one_cat.converged
    assert fit_one_cat.status == "insufficient_data"

    # 3. Zero-variance INTERIOR product converges cleanly on standard scale
    fit_zv_int = ratings_mle([[10, 10, 10], [0, 20, 0]], products=["Spread", "MidOnly"])
    assert fit_zv_int.converged
    assert fit_zv_int.status == "ok"
    assert abs(float(fit_zv_int.product_summary.loc[1, "estimate"])) < 1e-10

    # 4. Zero-variance EXTREME product -> separated
    fit_zv_ext = ratings_mle([[15, 5], [0, 20]], products=["Not-A", "A"])
    assert not fit_zv_ext.converged
    assert fit_zv_ext.status == "separated"

    # 5. Complete separation across disjoint categories -> separated
    fit_sep = ratings_mle([[10, 10, 0, 0], [0, 0, 10, 10]], products=["Low", "High"])
    assert not fit_sep.converged
    assert fit_sep.status == "separated"

    # 6. Quasi-complete separation (shared middle category only) -> separated
    fit_qsep = ratings_mle([[10, 10, 0], [0, 10, 10]], products=["Low", "High"])
    assert not fit_qsep.converged
    assert fit_qsep.status == "separated"

    # 7. JAR empty middle category -> boundary (categories NOT dropped!)
    fit_jar_mid = ratings_mle([10, 15, 0, 25, 18], scale_type="jar")
    assert not fit_jar_mid.converged
    assert fit_jar_mid.status == "boundary"
    assert len(fit_jar_mid.active_categories) == 5

    # 8. JAR empty symmetric outer pair -> boundary
    fit_jar_pair = ratings_mle([0, 15, 20, 25, 0], scale_type="jar")
    assert not fit_jar_pair.converged
    assert fit_jar_pair.status == "boundary"

    # 9. JAR one-sided ratings (no ratings below middle) -> separated
    fit_jar_one = ratings_mle([0, 0, 20, 25, 18], scale_type="jar")
    assert not fit_jar_one.converged
    assert fit_jar_one.status == "separated"

    # 10. Unobserved product row -> insufficient_data
    fit_unobs = ratings_mle([[10, 10], [0, 0]], products=["A", "B"])
    assert not fit_unobs.converged
    assert fit_unobs.status == "insufficient_data"


def test_mle_soft_pmfs_weight_sweep_and_validation() -> None:
    hard = np.array([[15, 10, 5], [10, 10, 10]])
    base = ratings_mle(hard, products=["A", "B"])
    soft_zero = [
        {"product": "B", "probs": [0.05, 0.15, 0.80], "weight": 0.0},
    ]
    fit_w0 = ratings_mle(hard, products=["A", "B"], soft_pmfs=soft_zero)
    assert not fit_w0.is_weighted_likelihood
    assert fit_w0.product_summary.loc[1, "estimate"] == pytest.approx(
        base.product_summary.loc[1, "estimate"], abs=1e-13
    )

    ests = [float(fit_w0.product_summary.loc[1, "estimate"])]
    for w in (5.0, 20.0):
        with pytest.warns(UserWarning, match="pseudo-likelihood"):
            fw = ratings_mle(
                hard,
                products=["A", "B"],
                soft_pmfs=[{"product": "B", "probs": [0.05, 0.15, 0.80], "weight": w}],
                delta=0.5,
            )
        assert fw.converged
        assert fw.is_weighted_likelihood
        assert fw.has_soft_ratings
        assert fw.aic is None and fw.bic is None and fw.lrt_p is None
        assert math.isnan(fw.product_summary.loc[1, "p_value"])
        assert math.isnan(fw.pairwise_summary.loc[0, "p_similar"])
        ests.append(float(fw.product_summary.loc[1, "estimate"]))
    assert ests[0] < ests[1] < ests[2]

    # Validation checks
    with pytest.raises(ValueError, match="odd number"):
        ratings_mle([[10, 10, 10, 10]], scale_type="jar")
    with pytest.raises(ValueError, match="reference cannot be set"):
        ratings_mle([10, 20, 10], scale_type="jar", reference="P1")
    with pytest.raises(ValueError, match="at least 2 products"):
        ratings_mle([[10, 20, 10]], scale_type="standard")
    with pytest.raises(ValueError, match="sum to 1"):
        ratings_mle(soft_pmfs=[{"product": "A", "probs": [0.2, 0.2]}])
    with pytest.raises(ValueError, match="at least two active subjects"):
        hierarchical_ratings_bayes(
            product=["A", "B", "A", "B"],
            rating=[1, 2, 2, 3],
            subject_id=["S1", "S1", "S1", "S1"],
        )
    # JAR/relative long data MUST specify n_categories or categories so K (and ideal)
    # cannot silently shift when extreme categories are unobserved.
    with pytest.raises(ValueError, match="n_categories or categories"):
        ratings_mle(
            product=["P1"] * 5,
            rating=[2, 3, 4, 5, 7],
            scale_type="jar",
        )
    fit_jar9 = ratings_mle(
        product=["P1"] * 12,
        rating=[2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0, 6.0, 6.0, 7.0, 7.0],
        n_categories=9,
        scale_type="jar",
    )
    assert fit_jar9.categories == tuple(range(1, 10))
    # Whole-number floats accepted in long data; fractional floats & scalar weights fail
    fit_flt = ratings_mle(
        product=["A", "A", "A", "B", "B", "B"],
        rating=[1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
    )
    assert fit_flt.converged
    with pytest.raises(ValueError, match="positive integers"):
        ratings_mle(product=["A", "B"], rating=[1.5, 2.0])
    with pytest.raises(ValueError, match="ordered sequence"):
        ratings_mle(product=["A", "B"], rating=[1, 2], weights=1.0)
    with pytest.raises(ValueError, match="ordered sequence"):
        ratings_mle(product=["A", "B"], rating=[1, 2], weights=np.array(1.0))
    with pytest.raises(ValueError, match="positive integers"):
        ratings_mle(product=["A", "B"], rating=[1, 10**400])
    with pytest.raises(ValueError, match="exceeds K=3"):
        ratings_mle(
            product=["A", "B"],
            rating=[1, 5],
            soft_pmfs=[{"product": "A", "probs": [0.2, 0.5, 0.3]}],
        )
    # Extreme narrow interior category with huge counts converges (not falsely boundary)
    fit_narrow = ratings_mle([[5_000_000, 1, 5_000_000], [4_000_000, 1, 6_000_000]])
    assert fit_narrow.converged and fit_narrow.status == "ok"
    # Boundary interpret() mentions ratings_bayes() once, not twice
    bnd = ratings_mle([10, 15, 0, 25, 18], scale_type="jar")
    assert interpret(bnd).count("ratings_bayes()") == 1


def test_mle_methods_plot_json_interpret() -> None:
    fit = ratings_mle([[15, 10, 5], [5, 10, 15]], products=["A", "B"], delta=0.5)
    assert list(fit.summary().columns) == [
        "product",
        "rating_mean",
        "estimate",
        "se",
        "ci_low",
        "ci_high",
        "z_stat",
        "p_value",
    ]
    payload = json.loads(fit.to_json())
    assert payload["converged"] is True
    assert payload["status"] == "ok"
    fig = fit.plot()
    assert fig is not None
    text = interpret(fit)
    assert text == fit.interpret()
    assert "B has the highest maximum likelihood estimate" in text
    assert "p-value for equal product locations" in text

    sep = ratings_mle([[15, 5], [0, 20]], products=["Not-A", "A"])
    sep_text = interpret(sep)
    assert "separated" in sep_text and "ratings_bayes()" in sep_text
    assert json.loads(sep.to_json())["converged"] is False


# Bayesian Smoke & Equivalence Tests (PyMC nutpie + native NumPyro)


def _suppress_smoke_diag_warnings() -> list[str]:
    return ["ignore:MCMC diagnostics:UserWarning"]


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_pymc_and_numpyro_standard_and_jar_smoke() -> None:
    counts_std = np.array([[18, 12, 8, 5, 2], [8, 14, 15, 10, 5], [3, 6, 11, 16, 19]])
    fit_pm = ratings_bayes(
        counts_std,
        products=["A", "B", "C"],
        reference="A",
        delta=0.5,
        backend="pymc",
        sampler="nutpie",
        chains=2,
        tune=400,
        draws=600,
        random_seed=701,
    )
    fit_np = ratings_bayes(
        counts_std,
        products=["A", "B", "C"],
        reference="A",
        delta=0.5,
        backend="numpyro",
        chains=2,
        tune=400,
        draws=600,
        random_seed=702,
    )
    assert isinstance(fit_pm, BayesRatingsResult)
    assert fit_pm.engine == "pymc" and fit_pm.sampler == "nutpie"
    assert fit_np.engine == "numpyro" and fit_np.sampler == "nuts"
    assert fit_pm.diagnostics["divergences"] == 0
    assert fit_np.diagnostics["divergences"] == 0
    np.testing.assert_allclose(
        fit_pm.product_summary["mean"], fit_np.product_summary["mean"], atol=0.12
    )
    np.testing.assert_allclose(
        fit_pm.boundary_summary["mean"], fit_np.boundary_summary["mean"], atol=0.12
    )
    assert np.allclose(
        fit_pm.pairwise_summary["prob_similar"]
        + fit_pm.pairwise_summary["prob_different"],
        1.0,
    )
    assert fit_pm.plot() is not None
    assert json.loads(fit_pm.to_json())["engine"] == "pymc"
    assert "C has the highest estimated location" in interpret(fit_pm)
    assert "largest chance of rating highest" in interpret(fit_pm)
    assert "chance of being highest" not in interpret(fit_pm)

    # JAR multi-product smoke on PyMC & NumPyro
    counts_jar = np.array([[10, 15, 25, 14, 8], [3, 8, 14, 24, 21]])
    jar_pm = ratings_bayes(
        counts_jar,
        products=["Balanced", "TooMuch"],
        scale_type="jar",
        delta=0.5,
        backend="pymc",
        sampler="nutpie",
        chains=2,
        tune=400,
        draws=600,
        random_seed=703,
    )
    jar_np = ratings_bayes(
        counts_jar,
        products=["Balanced", "TooMuch"],
        scale_type="jar",
        delta=0.5,
        backend="numpyro",
        chains=2,
        tune=400,
        draws=600,
        random_seed=704,
    )
    assert jar_pm.diagnostics["divergences"] == 0
    assert jar_np.diagnostics["divergences"] == 0
    assert jar_pm.ideal_proportions is not None
    assert float(jar_pm.ideal_proportions["mean"].sum()) == pytest.approx(1.0, abs=1e-6)
    assert jar_pm.product_summary.loc[0, "prob_best"] > 0.8
    assert "Balanced is closest to ideal" in interpret(jar_pm)
    np.testing.assert_allclose(
        jar_pm.product_summary["mean"], jar_np.product_summary["mean"], atol=0.12
    )


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_bayes_handles_separated_zero_variance_and_empty_categories() -> None:
    # Completely separated products + empty interior category
    counts = np.array([[12, 8, 0, 0, 0], [0, 0, 0, 10, 10]])
    with pytest.warns(UserWarning, match="Dropped empty rating categories"):
        mle = ratings_mle(counts, products=["Low", "High"])
    assert not mle.converged and mle.status == "separated"

    for backend in ("pymc", "numpyro"):
        fit = ratings_bayes(
            counts,
            products=["Low", "High"],
            backend=backend,
            chains=2,
            tune=500,
            draws=600,
            random_seed=710,
            cores=1,  # Keep this seeded fit independent of earlier JAX device setup.
        )
        assert fit.diagnostics["divergences"] == 0
        assert np.all(np.isfinite(fit.product_summary["mean"]))
        assert np.all(np.isfinite(fit.product_summary["hdi_low"]))
        assert np.all(np.isfinite(fit.product_summary["hdi_high"]))
        assert len(fit.boundary_summary) == 4  # All 5 categories preserved
        assert fit.product_summary.loc[1, "mean"] > 1.0

    # One-sided 9-point JAR table samples cleanly on NumPyro with cumsum(exp)
    onesided_jar = [0, 0, 0, 0, 0, 0, 3, 9, 40]
    jar_np = ratings_bayes(
        onesided_jar,
        scale_type="jar",
        backend="numpyro",
        chains=4,
        tune=600,
        draws=800,
        target_accept=0.98,
        random_seed=712,
    )
    jar_pm = ratings_bayes(
        onesided_jar,
        scale_type="jar",
        backend="pymc",
        sampler="nutpie",
        chains=4,
        tune=600,
        draws=800,
        target_accept=0.98,
        random_seed=713,
    )
    assert jar_np.diagnostics["divergences"] <= 2
    assert jar_pm.diagnostics["divergences"] <= 2
    assert np.isfinite(jar_np.product_summary.loc[0, "mean"])
    assert jar_np.product_summary.loc[0, "mean"] == pytest.approx(
        jar_pm.product_summary.loc[0, "mean"], abs=0.15
    )


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_bayes_soft_pmfs_weight_sweep() -> None:
    hard = np.array([[15, 10, 5], [12, 10, 8]])
    soft = [{"product": "B", "probs": [0.05, 0.15, 0.80], "weight": 0.0}]
    f0 = ratings_bayes(
        hard,
        products=["A", "B"],
        soft_pmfs=soft,
        backend="numpyro",
        chains=2,
        tune=400,
        draws=600,
        random_seed=720,
    )
    assert not f0.is_weighted_likelihood
    assert "soft ratings" not in interpret(f0)

    with pytest.warns(UserWarning, match="tempered cross-entropy pseudo-posterior"):
        f1 = ratings_bayes(
            hard,
            products=["A", "B"],
            soft_pmfs=[{**soft[0], "weight": 15.0}],
            backend="numpyro",
            chains=2,
            tune=400,
            draws=600,
            random_seed=721,
        )
    assert f1.is_weighted_likelihood and f1.has_soft_ratings
    assert "weighted soft ratings" in interpret(f1)
    assert f1.product_summary.loc[1, "mean"] > f0.product_summary.loc[1, "mean"] + 0.2


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_bayes_exact_twoac_and_anota_equivalence() -> None:
    # 1. Exact joint prior + likelihood equivalence: P=1, K=3 JAR === 2-AC
    twoac_ref = discrim_bayes(
        method="twoac",
        data=(12, 18, 30),
        dprime_prior=Prior.normal(0.0, 2.5),
        tau_prior=Prior.half_normal(2.0),
        dprime_bounds=(-12.0, 12.0),
        tau_bounds=(1e-6, 12.0),
    )
    jar_fit = ratings_bayes(
        [12, 18, 30],
        scale_type="jar",
        dprime_prior=Prior.normal(0.0, 2.5),
        tau_prior=Prior.half_normal(2.0),
        backend="pymc",
        sampler="nutpie",
        chains=4,
        tune=600,
        draws=1200,
        random_seed=730,
    )
    assert jar_fit.diagnostics["divergences"] == 0
    assert jar_fit.diagnostics["max_rhat"] < 1.01
    assert jar_fit.product_summary.loc[0, "mean"] == pytest.approx(
        twoac_ref.mean, abs=0.025
    )
    assert jar_fit.product_summary.loc[0, "sd"] == pytest.approx(twoac_ref.sd, abs=0.02)
    assert twoac_ref.tau_summary is not None
    assert jar_fit.boundary_summary.loc[1, "mean"] == pytest.approx(
        twoac_ref.tau_summary["mean"], abs=0.02
    )

    # 2. P=2, K=2 Standard === A-not-A (moderate-large n where centered vs ref-anchored
    # tau priors agree closely)
    anota_ref = discrim_bayes(
        method="anota",
        hits=80,
        n_a=100,
        false_alarms=25,
        n_not_a=100,
        dprime_prior=Prior.normal(0.0, 2.5),
        tau_prior=Prior.normal(0.0, 2.0),
        dprime_bounds=(-12.0, 12.0),
        tau_bounds=(-10.0, 10.0),
    )
    ord_fit = ratings_bayes(
        [[75, 25], [20, 80]],
        products=["Not-A", "A"],
        dprime_prior=Prior.normal(0.0, 2.5),
        tau_prior=Prior.normal(0.0, 2.0),
        backend="numpyro",
        chains=4,
        tune=600,
        draws=1200,
        random_seed=731,
    )
    assert ord_fit.diagnostics["divergences"] == 0
    assert ord_fit.diagnostics["max_rhat"] < 1.01
    assert ord_fit.product_summary.loc[1, "mean"] == pytest.approx(
        anota_ref.mean, abs=0.03
    )
    assert ord_fit.product_summary.loc[1, "sd"] == pytest.approx(anota_ref.sd, abs=0.02)
    assert anota_ref.tau_summary is not None
    assert ord_fit.boundary_summary.loc[0, "mean"] == pytest.approx(
        anota_ref.tau_summary["mean"], abs=0.025
    )


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_hierarchical_ratings_bayes_pymc_and_numpyro() -> None:
    rng = np.random.default_rng(2026)
    n_subj = 12
    true_deltas = np.array([0.0, 0.7, 1.6])
    true_bounds = np.array([-1.2, -0.3, 0.5, 1.4])
    true_u = rng.normal(0.0, 0.75, size=n_subj)
    rows = []
    for s in range(n_subj):
        for p_idx, pname in enumerate(["A", "B", "C"]):
            for _ in range(3):
                x = rng.normal(true_deltas[p_idx] + true_u[s], 1.0)
                cat = int(np.searchsorted(true_bounds, x)) + 1
                rows.append(
                    {"subject_id": f"S{s + 1}", "product": pname, "rating": cat}
                )
    df = pd.DataFrame(rows)

    fit_pm = hierarchical_ratings_bayes(
        data=df,
        products=["A", "B", "C"],
        n_categories=5,
        delta=0.5,
        backend="pymc",
        sampler="nutpie",
        chains=4,
        tune=600,
        draws=800,
        random_seed=740,
    )
    fit_np = hierarchical_ratings_bayes(
        data=df,
        products=["A", "B", "C"],
        n_categories=5,
        delta=0.5,
        backend="numpyro",
        chains=4,
        tune=600,
        draws=800,
        random_seed=741,
    )
    assert fit_pm.is_hierarchical and fit_np.is_hierarchical
    assert fit_pm.diagnostics["divergences"] == 0
    assert fit_np.diagnostics["divergences"] == 0
    assert fit_pm.tau_subject_summary is not None
    assert fit_pm.subject_summary is not None
    assert len(fit_pm.subject_summary) == n_subj
    assert fit_pm.tau_subject_summary.loc[0, "mean"] > 0.2
    assert "vary by subject" in interpret(fit_pm)
    np.testing.assert_allclose(
        fit_pm.product_summary["mean"], fit_np.product_summary["mean"], atol=0.15
    )
    np.testing.assert_allclose(
        fit_pm.tau_subject_summary["mean"],
        fit_np.tau_subject_summary["mean"],
        atol=0.12,
    )


# Full 4x2000 Slow Parity Test (PyMC nutpie vs native NumPyro)


@pytest.mark.slow
@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_ratings_full_backend_parity() -> None:
    counts_std = np.array([[18, 12, 8, 5, 2], [8, 14, 15, 10, 5], [3, 6, 11, 16, 19]])
    pm_std = ratings_bayes(
        counts_std,
        products=["A", "B", "C"],
        delta=0.5,
        backend="pymc",
        sampler="nutpie",
        chains=4,
        tune=1000,
        draws=2000,
        random_seed=801,
    )
    np_std = ratings_bayes(
        counts_std,
        products=["A", "B", "C"],
        delta=0.5,
        backend="numpyro",
        chains=4,
        tune=1000,
        draws=2000,
        random_seed=802,
    )
    for fit in (pm_std, np_std):
        assert fit.diagnostics["divergences"] == 0
        assert fit.diagnostics["max_rhat"] < 1.01
        assert fit.diagnostics["min_ess_bulk"] >= 400
        assert fit.diagnostics["min_ess_tail"] >= 400
    np.testing.assert_allclose(
        pm_std.product_summary["mean"], np_std.product_summary["mean"], atol=0.03
    )
    np.testing.assert_allclose(
        pm_std.boundary_summary["mean"], np_std.boundary_summary["mean"], atol=0.03
    )

    counts_jar = np.array([[10, 15, 20, 25, 18], [22, 18, 15, 12, 8]])
    pm_jar = ratings_bayes(
        counts_jar,
        products=["Sweet", "Tart"],
        scale_type="jar",
        delta=0.5,
        backend="pymc",
        sampler="nutpie",
        chains=4,
        tune=1000,
        draws=2000,
        random_seed=803,
    )
    np_jar = ratings_bayes(
        counts_jar,
        products=["Sweet", "Tart"],
        scale_type="jar",
        delta=0.5,
        backend="numpyro",
        chains=4,
        tune=1000,
        draws=2000,
        random_seed=804,
    )
    for fit in (pm_jar, np_jar):
        assert fit.diagnostics["divergences"] == 0
        assert fit.diagnostics["max_rhat"] < 1.01
        assert fit.diagnostics["min_ess_bulk"] >= 400
        assert fit.diagnostics["min_ess_tail"] >= 400
    np.testing.assert_allclose(
        pm_jar.product_summary["mean"], np_jar.product_summary["mean"], atol=0.03
    )
    np.testing.assert_allclose(
        pm_jar.boundary_summary["mean"], np_jar.boundary_summary["mean"], atol=0.03
    )


def test_ratings_astra_regressions() -> None:
    from scipy.stats import norm

    from sensbayes.ratings import _prepare_ratings, _report_ratings_bayes

    with pytest.raises(ValueError, match="ordered sequence"):
        ratings_mle(
            soft_pmfs=[{"product": "A", "probs": {0.2, 0.3, 0.5}}],
            scale_type="jar",
        )

    df_dup_w = pd.DataFrame(
        {
            "product": ["A", "B"],
            "rating": [1, 2],
            "weight": [1.0, 1.0],
            "weights": [2.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="both 'weight' and 'weights'"):
        ratings_mle(data=df_dup_w)

    df_dup_c = pd.DataFrame(
        {"product": ["A", "B"], "rating": [1, 2], "count": [1, 1], "counts": [2, 2]}
    )
    with pytest.raises(ValueError, match="both 'count' and 'counts'"):
        ratings_mle(data=df_dup_c)

    jar_collide = ratings_mle(
        [[4, 10, 6], [8, 9, 3]],
        products=["Ideal", "Ideal (0)"],
        scale_type="jar",
    )
    assert jar_collide.converged
    pairs = list(
        zip(
            jar_collide.pairwise_summary["product_a"],
            jar_collide.pairwise_summary["product_b"],
            strict=True,
        )
    )
    assert len(set(pairs)) == len(pairs)
    assert ("Ideal", "Ideal (0, 2)") in pairs
    assert ("Ideal (0)", "Ideal (0, 2)") in pairs
    assert ("Ideal", "Ideal (0)") in pairs

    ref_collide = ratings_mle(
        [[4, 10, 6], [8, 9, 3]],
        products=["Reference", "Reference (0)"],
        scale_type="relative",
    )
    assert ref_collide.converged
    ref_pairs = list(
        zip(
            ref_collide.pairwise_summary["product_a"],
            ref_collide.pairwise_summary["product_b"],
            strict=True,
        )
    )
    assert ("Reference", "Reference (0, 2)") in ref_pairs

    huge = ratings_mle([[1_000_000_000, 1_000_000_000], [1_000_000_001, 999_999_999]])
    assert huge.converged
    assert huge.lrt_stat == pytest.approx(1e-9, rel=1e-4)

    prep = _prepare_ratings(
        product=["A", "B", "A", "B"],
        rating=[1, 2, 2, 1],
        subject_id=["S1", "S1", "S2", "S2"],
        n_categories=2,
        hierarchical=True,
    )
    deltas = np.zeros((10, 2), dtype=np.float64)
    bounds = np.ones((10, 1), dtype=np.float64)
    tau_subj = np.full(10, 2.0, dtype=np.float64)
    subj_shifts = np.zeros((10, 2), dtype=np.float64)
    rep = _report_ratings_bayes(
        prep,
        deltas,
        bounds,
        delta=0.5,
        prob=0.95,
        engine="pymc",
        sampler="nutpie",
        diagnostics={},
        tau_subject=tau_subj,
        subject_shifts=subj_shifts,
    )
    p_cat1 = float(
        rep.predicted_probs.loc[
            (rep.predicted_probs["product"] == "A")
            & (rep.predicted_probs["category"] == 1),
            "predicted_prob",
        ].iloc[0]
    )
    assert p_cat1 == pytest.approx(float(norm.cdf(1.0 / np.sqrt(5.0))), abs=1e-12)


@pytest.mark.parametrize("hierarchical", [False, True])
def test_bayes_nonunit_human_weights_warn(monkeypatch, hierarchical) -> None:
    from types import SimpleNamespace

    import sensbayes.ratings as module

    def run(**options):
        return options["data"]

    monkeypatch.setattr(
        module,
        "load_backend",
        lambda *_args, **_kwargs: SimpleNamespace(
            fit_ratings=run, fit_hierarchical_ratings=run
        ),
    )
    options = dict(product=["A", "B", "A", "B"], rating=[1, 2, 2, 1], backend="numpyro")
    if hierarchical:
        api = hierarchical_ratings_bayes
        options["subject_id"] = ["S1", "S1", "S2", "S2"]
    else:
        api = ratings_bayes
    with pytest.warns(
        UserWarning, match="tempered cross-entropy pseudo-posterior"
    ) as caught:
        prepared = api(**options, weights=[2, 1, 1, 1])
    assert len(caught) == 1
    assert prepared.weighted and not prepared.has_soft_ratings
