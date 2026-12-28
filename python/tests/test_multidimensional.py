import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from sensbayes import (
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
    assert evaluate_conflict(history, 20, 30) == history.evaluate_conflict(
        20, 30, dim=dim
    )
    other_dim = 2 if dim == 1 else 1
    with pytest.raises(ValueError, match="history.dim"):
        evaluate_conflict(history, 20, 30, dim=other_dim)
    with pytest.raises(ValueError, match="historical prior"):
        discrim_bayes(
            20, 30, method="tetrad", dim=other_dim, dprime_prior=history.prior
        )


@pytest.mark.parametrize("dim", [True, np.bool_(False), 0, 4, 2.0, "2"])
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
