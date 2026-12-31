import importlib.util
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from sensbayes import (
    Prior,
    assurance,
    discrim_bayes,
    evaluate_conflict,
    get_surrogate_spec,
    hierarchical_discrim,
    log1m_psi,
    prior_ess,
    prior_from_history,
    psi,
)
from sensbayes._samediff import _response_logs

METHODS = ("tetrad", "triangle", "duotrio")


def test_reference_curves_and_legacy_links():
    path = Path(__file__).resolve().parents[2] / "shared" / "generate_surrogates.py"
    spec = importlib.util.spec_from_file_location("generate_surrogates", path)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    d = np.linspace(0.0, 8.0, 651)
    for method in METHODS:
        for dim in (1, 2, 3):
            reference = generator.multidimensional_log_failure(
                d, dim, method, 128 if dim == 1 else 192
            )
            assert np.max(np.abs(psi(d, method, dim) + np.expm1(reference))) < (
                1e-13 if dim == 1 else 1e-12
            )
            if dim > 1:
                curve = get_surrogate_spec(method, dim)
                assert curve.coeffs.size >= 33
                assert np.max(np.abs(log1m_psi(d, method, dim) - reference)) < 1e-12
                assert np.all(np.diff(psi(d, method, dim)) >= 0)
                h = 1e-5
                at_join = np.asarray(log1m_psi([8 - h, 8, 8 + h], method, dim))
                np.testing.assert_allclose(
                    np.diff(at_join) / h, -curve.tail_rate, atol=4e-6
                )
                assert np.isfinite(log1m_psi(1000, method, dim))
    exact = 1 - np.exp(-(d**2) / 4) + np.exp(-(d**2) / 3) / 3
    np.testing.assert_allclose(psi(d, "tetrad", 2), exact, rtol=0, atol=1e-13)


@pytest.mark.parametrize("dim", [2, 3])
def test_against_independent_sample_coordinates(dim):
    rng = np.random.default_rng(1704 + dim)
    draws = 450_000
    for effect in (0.7, 2.1):
        a, b, c, e = np.moveaxis(rng.normal(size=(draws, 4, dim)), 1, 0)
        c[:, 0] += effect
        e[:, 0] += effect

        def distance(x, y):
            return np.sum((x - y) ** 2, axis=1)

        ab, ac, ae = distance(a, b), distance(a, c), distance(a, e)
        bc, be, ce = distance(b, c), distance(b, e), distance(c, e)
        # a,b from product A. c,e from product B. For duo-trio a is the reference.
        comparisons = {
            "tetrad": (ab + ce < ac + be) & (ab + ce < ae + bc),
            "triangle": (ab < ac) & (ab < bc),
            "duotrio": ab < ac,
        }
        for method, verdict in comparisons.items():
            reference = float(psi(effect, method, dim))
            assert abs(verdict.mean() - reference) < (
                5 * np.sqrt(reference * (1 - reference) / draws)
            )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_samediff_response_probabilities_and_extreme_tails(dim):
    d, tau = np.array([0.0, 2.5, 5.0]), np.array([0.02, 2.0, 20.0])
    ss, ds, sd, dd = _response_logs(d, tau, dim)
    if dim == 1:
        np.testing.assert_allclose(
            np.exp(ss), 2 * stats.norm.cdf(tau / np.sqrt(2)) - 1, atol=2e-16
        )
        np.testing.assert_allclose(
            np.exp(sd),
            stats.norm.cdf((tau - d) / np.sqrt(2))
            - stats.norm.cdf((-tau - d) / np.sqrt(2)),
            atol=2e-16,
        )
    np.testing.assert_allclose(np.logaddexp(ss, ds), 0, atol=5e-15)
    np.testing.assert_allclose(np.logaddexp(sd, dd), 0, atol=5e-15)
    tails = _response_logs(np.array([90.0, 3.0]), np.array([1.0, 80.0]), dim)
    assert tails[2][0] < -1900 and np.isfinite(tails[2][0])
    assert tails[3][1] < -1400 and np.isfinite(tails[3][1])


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_fits_and_plans(dim):
    for method in (*METHODS, "samediff"):
        fit = (
            discrim_bayes(method=method, dim=dim, data=(32, 8, 14, 26))
            if method == "samediff"
            else discrim_bayes(20, 30, method=method, dim=dim)
        )
        assert fit.dim == dim
        assert ("dim" in fit.summary()) == (dim > 1)
        assert (f"{dim} sensory dimensions" in fit.interpret()) == (dim > 1)
        assert (f"dim={dim}" in str(fit)) == (dim > 1)
        assert fit.hdi()[0] < fit.mean < fit.hdi()[1]
    plan = assurance(method="tetrad", sample_size=25, dim=dim)
    assert plan.dim == dim and plan.critical_k_range is not None
    k, _ = plan.critical_k_range
    np.testing.assert_allclose(
        plan.assurance, stats.binom.sf(k - 1, 25, psi(1.5, "tetrad", dim))
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_historical_conflict_dimension(dim):
    history = prior_from_history(
        [(17, 30), (19, 30), (18, 30)], "tetrad", dim=dim, l1_tol=0.03
    )
    assert history.dim == dim
    assert prior_ess(history.prior, dim=dim, n_max=12) > 0
    conflict = evaluate_conflict(history, 20, 30)
    assert conflict == history.evaluate_conflict(20, 30, dim=dim)
    assert conflict.method == "tetrad" and conflict.dim == dim
    for result in (
        history,
        conflict,
        assurance(method="tetrad", sample_size=25, dim=dim),
    ):
        assert ("dim" in result.summary()) == (dim > 1)
        assert ("squared distances" in repr(result)) == (dim > 1)
        assert ("pair centroids" in result.interpret()) == (dim > 1)
    other_dim = 2 if dim == 1 else 1
    with pytest.raises(ValueError, match="history.dim"):
        evaluate_conflict(history, 20, 30, dim=other_dim)
    with pytest.raises(ValueError, match="historical prior"):
        discrim_bayes(
            20, 30, method="tetrad", dim=other_dim, dprime_prior=history.prior
        )


@pytest.mark.parametrize(
    "dim", [True, np.bool_(False), 0, 4, 2.0, "2", np.array(2), np.array([2])]
)
def test_dim_validation(dim):
    with pytest.raises(ValueError, match="integer"):
        psi(1, "tetrad", dim)


@pytest.mark.parametrize("method", ["twoafc", "threeafc", "anota", "twoac", "hexad"])
def test_directional_and_hexad_rejected(method):
    message = "hexad is not yet supported" if method == "hexad" else "requires dim=1"
    with pytest.raises(ValueError, match=message):
        discrim_bayes(20, 30, method=method, dim=2)
    with pytest.raises(ValueError, match=message):
        hierarchical_discrim([20, 21], [30, 30], method=method, dim=2)


@pytest.mark.parametrize(
    ("backend", "sampler"),
    [
        pytest.param("numpyro", "nuts", marks=pytest.mark.bayes_numpyro),
        pytest.param("pymc", "numpyro", marks=pytest.mark.bayes_pymc),
        pytest.param("pymc", "nutpie", marks=pytest.mark.bayes_pymc),
    ],
)
def test_dim_two_real_hierarchical_sampling(backend, sampler):
    pytest.importorskip(backend)
    pytest.importorskip("numpyro" if sampler != "nutpie" else "nutpie")
    with pytest.warns(UserWarning, match="MCMC diagnostics"):
        fit = hierarchical_discrim(
            [17, 20, 18, 22, 24, 21],
            [30] * 6,
            method="duotrio",
            dim=2,
            backend=backend,
            sampler=sampler,
            chains=2,
            cores=1,
            tune=120,
            draws=80,
            random_seed=163,
        )
    assert fit.is_hierarchical and fit.dim == 2
    assert np.isfinite(fit.mean) and fit.mean > 0
    assert fit.posterior_draws is not None
    assert fit.posterior_draws["dprime_pop"].shape == (2, 80)


def test_same_different_sparse_sharp_ridge():
    # Independent integral in the different-pair probability coordinate,
    # centered on p=0.5 with the inverse noncentral chi-square Jacobian.
    fit = discrim_bayes(method="samediff", dim=2, data=(0, 0, 500_000, 500_000))
    expected = [
        1.0515604410463,
        0.7593401119115,
        0.0,
        2.4876211795197,
        -14.2830622303674,
    ]
    actual = [fit.mean, fit.sd, *fit.hdi(), fit.log_marginal_likelihood]
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)
    assert "distance < tau" in fit.interpret()


def test_samediff_subnormal_and_overflowing_squares():
    d = np.array([0.1, 1e200, 1e200, 0.1])
    tau = np.array([54.6, 1e200, 0.1, 1e200])
    ss, ds, sd, dd = _response_logs(d, tau, 2)
    assert dd[0] == pytest.approx(-743.921559777351, abs=1e-10)
    np.testing.assert_allclose(np.logaddexp(ss, ds), 0, atol=1e-12)
    np.testing.assert_allclose(np.logaddexp(sd, dd), 0, atol=1e-12)
    assert sd[1] == pytest.approx(-np.log(2), abs=1e-12)
    assert dd[1] == pytest.approx(-np.log(2), abs=1e-12)
    assert np.isneginf(sd[2]) and np.isneginf(dd[3])


@pytest.mark.parametrize("dim", [True, 1.0, np.array(2), 4])
def test_samediff_internal_dimension_validation(dim):
    with pytest.raises(ValueError, match="integer"):
        _response_logs(np.array([1.0]), np.array([1.0]), dim)


def test_nested_historical_prior_dimension_survives_serialization():
    studies = [(17, 30), (19, 30), (18, 30)]
    history = prior_from_history(studies, "tetrad", dim=2, max_components=1, l1_tol=0.5)
    other = prior_from_history(studies, "tetrad", dim=3, max_components=1, l1_tol=0.5)
    wrapped = Prior.mixture([history.prior, Prior.half_normal()], [1, 1])
    nested = Prior.mixture([wrapped, Prior.half_normal()], [1, 1])
    assert nested.from_history and nested.history_dim == 2
    assert json.loads(json.dumps(nested.to_dict()))["history_dim"] == 2
    restored = pickle.loads(pickle.dumps(nested))
    assert restored.from_history and restored.history_dim == 2
    with pytest.raises(ValueError, match="conflicting history_dim"):
        Prior.mixture([restored, other.prior], [1, 1])
    for mismatched in (1, 3):
        with pytest.raises(ValueError, match="historical prior"):
            discrim_bayes(
                20, 30, method="tetrad", dprime_prior=restored, dim=mismatched
            )
        for params in ({"analysis_prior": restored}, {"design_prior": restored}):
            with pytest.raises(ValueError, match="historical prior"):
                assurance(method="tetrad", sample_size=20, dim=mismatched, **params)
        with pytest.raises(ValueError, match="historical prior"):
            prior_ess(restored, dim=mismatched)
    with pytest.raises(ValueError, match="historical prior"):
        evaluate_conflict(replace(other, prior=restored), 20, 30)
    with pytest.raises(ValueError, match="historical prior"):
        evaluate_conflict(replace(other, robust_component=history.map_prior), 20, 30)
    with pytest.raises(ValueError, match="historical prior"):
        prior_ess(other.prior, reference_prior=history.map_prior, dim=3)
    with pytest.raises(ValueError, match="historical prior"):
        prior_from_history(studies, "tetrad", robust_prior=history.map_prior, dim=3)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("numpyro", marks=pytest.mark.bayes_numpyro),
        pytest.param("pymc", marks=pytest.mark.bayes_pymc),
    ],
)
def test_direct_backend_links_validate_dimensions(backend):
    pytest.importorskip(backend)
    if backend == "numpyro":
        from sensbayes.backends.numpyro_backend import jax_psi_and_log1m_psi as link
    else:
        from sensbayes.backends.pymc_backend import pt_psi_and_log1m_psi as link
    with pytest.raises(ValueError, match="requires dim=1"):
        link(1.0, "twoafc", 2)
    for bad in (True, 1.0, np.array(1)):
        with pytest.raises(ValueError, match="integer"):
            link(1.0, "twoafc", bad)


@pytest.mark.slow
@pytest.mark.bayes_pymc
def test_multidimensional_backend_parity():
    jax = pytest.importorskip("jax")
    pt = pytest.importorskip("pytensor.tensor")
    pytensor = pytest.importorskip("pytensor")
    pytest.importorskip("numpyro")
    pytest.importorskip("pymc")
    from sensbayes.backends.numpyro_backend import _jax_x64, jax_psi_and_log1m_psi
    from sensbayes.backends.pymc_backend import pt_psi_and_log1m_psi

    d = np.array([0.0, 0.001, 1.0, 3.0, 7.9, 8.0, 8.000001, 40.0, 100.0])
    x = pt.vector(dtype="float64")
    with _jax_x64():
        for method in METHODS:
            for dim in (2, 3):
                p, q = pt_psi_and_log1m_psi(x, method, dim)
                p_pt, q_pt, dq_pt = pytensor.function([x], [p, q, pt.grad(q.sum(), x)])(
                    d
                )

                def log_failure(value):
                    return jax_psi_and_log1m_psi(value, method, dim)[1].sum()

                p_jax, q_jax = jax_psi_and_log1m_psi(d, method, dim)
                dq_jax = jax.grad(log_failure)(d)
                np.testing.assert_allclose(
                    p_pt, psi(d, method, dim), atol=1e-13, rtol=0
                )
                np.testing.assert_allclose(
                    q_pt, log1m_psi(d, method, dim), atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(p_jax, p_pt, atol=1e-13, rtol=0)
                np.testing.assert_allclose(q_jax, q_pt, atol=1e-12, rtol=0)
                np.testing.assert_allclose(dq_jax, dq_pt, atol=1e-12, rtol=0)
                slope = -get_surrogate_spec(method, dim).tail_rate
                np.testing.assert_allclose(dq_pt[5:], slope, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("counts", "bounds", "tau_mean", "tau_sd", "log_evidence"),
    [
        (
            (999_900, 100, 0, 0),
            None,
            4.999782069375223,
            0.00021781488245974534,
            -1551.7946429781822,
        ),
        (
            (900_000, 100_000, 0, 0),
            (1e-6, 1.0),
            0.9999993482657244,
            6.517337089696412e-7,
            -1057761.331398502,
        ),
    ],
)
def test_samediff_nonunanimous_tau_boundary(
    counts, bounds, tau_mean, tau_sd, log_evidence
):
    # Independent 70-digit integration in the endpoint-scaled tau coordinate
    # using log likelihood ss*log1p(-exp(-tau**2/4)) - ds*tau**2/4.
    if bounds is None:
        fit = discrim_bayes(method="samediff", dim=2, data=counts)
    else:
        with pytest.warns(UserWarning, match="tau prior has"):
            fit = discrim_bayes(
                method="samediff", dim=2, data=counts, tau_bounds=bounds
            )
    assert fit.tau_summary is not None
    assert fit.tau_summary["mean"] == pytest.approx(tau_mean, abs=2e-11)
    assert fit.tau_summary["sd"] == pytest.approx(tau_sd, rel=2e-7, abs=0)
    assert fit.mean == pytest.approx(1.1968261597189653, abs=2e-11)
    assert fit.log_marginal_likelihood == pytest.approx(log_evidence, abs=1e-8)


def test_samediff_centered_tau_variance_for_narrow_prior():
    fit = discrim_bayes(
        method="samediff",
        dim=2,
        data=(1, 0, 0, 0),
        tau_prior=Prior.uniform(2, 2 + 1e-9),
    )
    assert fit.tau_summary is not None
    assert fit.tau_summary["sd"] == pytest.approx(1e-9 / np.sqrt(12), rel=5e-7, abs=0)


def test_samediff_central_overflow_and_far_noncentral_tail():
    ss, ds, sd, dd = _response_logs(np.array([0.0, 12.7]), np.array([2e154, 60.0]), 2)
    assert ss[0] == sd[0]
    assert np.isfinite(ds[0]) and ds[0] == dd[0]
    assert ds[0] / -1e308 == pytest.approx(1.0, rel=1e-15)
    # Independent integral of the radial Bessel density.
    assert abs(dd[1] - (-562.9752160707046)) < 1e-12


def test_samediff_large_noncentrality_tails_and_evidence():
    _, _, log_cdf, log_sf = _response_logs(
        np.array([55.0, 28.75]), np.array([97.0, 3.0]), 2
    )
    # Independent high-precision integration of the radial Bessel density.
    assert abs(log_sf[0] - (-445.027184593668)) < 1e-12
    assert abs(log_cdf[1] - (-170.729544321741)) < 1e-12
    d_bounds = (28.75, 28.750001)
    tau_bounds = (3.0, 3.000001)
    fit = discrim_bayes(
        method="samediff",
        dim=2,
        data=(0, 0, 1, 0),
        dprime_bounds=d_bounds,
        tau_bounds=tau_bounds,
        dprime_prior=Prior.uniform(*d_bounds),
        tau_prior=Prior.uniform(*tau_bounds),
    )
    assert abs(fit.log_marginal_likelihood - (-170.729544245)) < 1e-9


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_samediff_batched_radial_tails_match_scalar_calls(dim):
    d = np.array([55.0, 28.75, 12.7, 0.1, 448.0, 0.0, 1e200, 30.0, 3.0])
    tau = np.array([97.0, 3.0, 60.0, 54.6, 449.0, 2e154, 1e200, 8.0, 0.0])
    scalars = np.asarray(
        [_response_logs(np.asarray(x), np.asarray(t), dim) for x, t in zip(d, tau)]
    ).T
    repeats = 400
    tails = _response_logs(np.tile(d, repeats), np.tile(tau, repeats), dim)
    np.testing.assert_allclose(tails, np.tile(scalars, repeats), atol=1e-14, rtol=0)


def test_samediff_large_scaled_bessel_argument():
    _, _, log_cdf, log_sf = _response_logs(np.array([448.0]), np.array([449.0]), 2)
    # Independent high-precision integral and its complement.
    np.testing.assert_allclose(
        [log_cdf[0], log_sf[0]],
        [-0.27475292251145206, -1.4261161043265067],
        atol=1e-12,
        rtol=0,
    )


def test_history_components_keep_provenance_and_cannot_be_used_for_other_roles():
    studies = [(17, 30), (19, 30), (18, 30)]
    history = prior_from_history(studies, "tetrad", dim=2, max_components=1, l1_tol=0.5)
    for method, dim in [("samediff", 3), ("anota", 1), ("twoac", 1)]:
        with pytest.raises(ValueError, match="historical d-prime prior.*tau_prior"):
            discrim_bayes(method=method, dim=dim, tau_prior=history.map_prior)
    for role in ("mu_prior", "sigma_prior"):
        with pytest.raises(ValueError, match=f"historical d-prime prior.*{role}"):
            prior_from_history(studies, "tetrad", dim=3, **{role: history.map_prior})
        with pytest.raises(ValueError, match=f"historical d-prime prior.*{role}"):
            hierarchical_discrim(
                [5, 6], [10, 10], method="tetrad", dim=3, **{role: history.map_prior}
            )

    multi = prior_from_history(studies, "tetrad", dim=2, l1_tol=0.03)
    for prior in (multi.prior, multi.map_prior):
        components = prior.components
        assert components is not None and len(components) > 1
        assert all(c.from_history and c.history_dim == 2 for c in components)
        reweighted = Prior.mixture(components, list(range(1, len(components) + 1)))
        assert reweighted.from_history and reweighted.history_dim == 2
        with pytest.raises(ValueError, match="historical prior"):
            discrim_bayes(20, 30, method="tetrad", dim=3, dprime_prior=reweighted)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_samediff_historical_mixture_and_quadrature_weights(dim):
    history = prior_from_history(
        [(17, 30), (19, 30), (18, 30)],
        "tetrad",
        dim=dim,
        max_components=1,
        l1_tol=0.5,
    )
    options = dict(method="samediff", data=(16, 4, 7, 13), dim=dim)
    with pytest.warns(UserWarning, match="equal perceptual noise") as captured:
        mixture = discrim_bayes(**options, dprime_prior=history.prior)
    assert len(captured) == 1
    components = []
    for prior in history.prior.components:
        with pytest.warns(UserWarning, match="equal perceptual noise"):
            components.append(discrim_bayes(**options, dprime_prior=prior))
    joint = np.log(history.prior.weights) + [
        fit.log_marginal_likelihood for fit in components
    ]
    evidence = np.logaddexp.reduce(joint)
    weights = np.exp(joint - evidence)
    expected_mean = weights @ [fit.mean for fit in components]
    assert mixture.log_marginal_likelihood == pytest.approx(evidence, abs=1e-10)
    assert mixture.mean == pytest.approx(expected_mean, abs=1e-10)
    for fit in [mixture, *components]:
        assert fit.d_weights.sum() == pytest.approx(np.ptp(fit.d_grid), abs=1e-12)
        assert fit.d_weights @ fit.d_pdf == pytest.approx(1.0, abs=1e-12)
