"""Exact and sampling checks for rank-induced Thurstonian likelihoods."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from scipy import integrate, optimize, special

import sensbayes.ranking as ranking_module
from sensbayes import (
    Prior,
    discrim_bayes,
    ennis2013_table3,
    hierarchical_ranking_bayes,
    mckeon_gifts,
    ranking_bayes,
    ranking_log_z,
    ranking_mle,
    ranking_probs,
)
from sensbayes.ranking import (
    _axis_marginal,
    _core_log_likelihood,
    _fit_quadrature,
    _helmert,
    _m2_marginal,
    _mode_cov,
    _prepare,
)


def test_lazy_ranking_import() -> None:
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            """
import sys
from sensbayes import ranking_bayes, ranking_log_z
ranking_log_z([0., 1.], [1.])
ranking_bayes([('a', 'b')], counts=[10])
heavy = {'pymc', 'pytensor', 'nutpie', 'numpyro', 'jax', 'arviz', 'streamlit'}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_lazy_ranking_import_with_bayes() -> None:
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            """
import sys
from importlib.util import find_spec
optional = {'pymc', 'pytensor', 'nutpie', 'numpyro', 'jax', 'arviz'}
assert all(find_spec(name) is not None for name in optional)
from sensbayes import ranking_bayes, ranking_log_z
ranking_log_z([0., 1.], [1.])
ranking_bayes([('a', 'b')], counts=[10])
assert not optional.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("size", range(2, 7))
def test_normalizer_against_factorial(size: int) -> None:
    rng = np.random.default_rng(187 + size)
    mu = rng.normal(size=size)
    steps = rng.dirichlet(np.ones(size - 1))
    paths = np.array(list(itertools.permutations(range(size))))
    diffs = np.diff(mu[paths], axis=1)
    expected = special.logsumexp(
        special.log_ndtr(diffs / np.sqrt(2 * steps + 1e-30)).sum(axis=1)
    )
    assert ranking_log_z(mu, steps) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("t", [10, 12])
def test_larger_blocks_and_single_path(t: int) -> None:
    mu = np.zeros(t)
    z = ranking_log_z(mu, np.full(t - 1, 1 / (t - 1)))
    assert z == pytest.approx(math.lgamma(t + 1) - (t - 1) * math.log(2), abs=1e-13)
    with pytest.raises(ValueError, match="permutation="):
        ranking_probs(mu)
    r = ranking_probs(mu, permutation=list(range(1, t + 1)))
    assert r["probs"][0] == pytest.approx(1 / math.factorial(t), rel=1e-13)
    extreme = ranking_probs(
        np.linspace(-1000, 1000, t), permutation=list(range(t, 0, -1))
    )
    assert np.isfinite(extreme["log_probs"][0])
    assert extreme["log_probs"][0] < -10_000


def test_helmert_and_exact_twoafc_probability() -> None:
    for m in (2, 3, 7):
        q = _helmert(m)
        np.testing.assert_allclose(q.T @ q, np.eye(m - 1), atol=1e-14)
        np.testing.assert_allclose(q @ q.T, np.eye(m) - 1 / m, atol=1e-14)
        np.testing.assert_allclose(q.sum(axis=0), 0.0, atol=1e-14)
    for d in (-8.0, -1.0, 0.0, 0.5, 1.0, 8.0):
        p = ranking_probs([0.0, d], products=["a", "b"])
        assert p["probs"][0] == pytest.approx(special.ndtr(d / math.sqrt(2)), abs=1e-14)
        backwards = ranking_probs([0.0, d], products=["a", "b"], order="high_to_low")
        assert backwards["probs"][1] == pytest.approx(p["probs"][0], abs=1e-14)


def test_validation_compression_and_weighted_evidence() -> None:
    p = ("a", "b", "c")
    soft = {"items": p[::-1], "probs": {p: 0.2, p[::-1]: 0.8}, "weight": 2.5}
    fit_data = _prepare(
        [p, p[::-1]], [3, 2], [1.3, 1.0], [soft], p, None, "equal", "low_to_high"
    )
    g = fit_data.groups[0]
    assert len(g.items) == 1
    mu = np.asarray([0.3, 0.25, 0.7])
    individual = ranking_probs(mu, products=p)
    by_perm = dict(
        zip(individual["permutations"], individual["log_probs"], strict=True)
    )
    expected = (3 * 1.3 + 0.2 * 2.5) * by_perm[p] + (2 + 0.8 * 2.5) * by_perm[p[::-1]]
    assert _core_log_likelihood(mu[None, :], fit_data)[0] == pytest.approx(
        expected, rel=1e-13, abs=1e-13
    )

    with pytest.raises(ValueError, match="Duplicate"):
        ranking_bayes([("a", "a")])
    with pytest.raises(ValueError, match="sum to 1"):
        ranking_bayes(soft_pmfs=[dict(soft, probs={p: 0.99})])
    with pytest.raises(ValueError, match="full presented block"):
        ranking_bayes(soft_pmfs=[dict(soft, probs={p[:2]: 1})])
    with pytest.raises(ValueError, match="positive effective"):
        ranking_bayes([("a", "b")], weights=[0])
    with pytest.raises(ValueError, match="overflows"):
        ranking_bayes([("a", "b")], weights=[1e308], counts=[100])
    with pytest.raises(ValueError, match="uniform active block"):
        ranking_bayes([p, p[:2]], dependency="free")
    with pytest.raises(ValueError, match="ambiguous"):
        ranking_bayes([("mean", "b")], reference="mean")
    with pytest.raises(ValueError, match="at least two active"):
        hierarchical_ranking_bayes([p, p], subject_id=["S1", "S2"], counts=[1, 0])
    with pytest.raises(ValueError, match="2 through 12"):
        ranking_probs(np.zeros(13))
    with pytest.raises(ValueError, match="order"):
        ranking_bayes([p], order="desc")

    base = ranking_bayes([("a", "b")], counts=[10])
    zero = ranking_bayes(
        [("z", "b", "a"), ("a", "b")], counts=[0, 10], soft_pmfs=[dict(soft, weight=0)]
    )
    assert zero.to_dict() == base.to_dict()
    active = ranking_bayes(
        soft_pmfs=[{"items": ("a", "b"), "probs": {("a", "b"): 0.9, ("b", "a"): 0.1}}]
    )
    assert active.is_weighted_likelihood
    assert json.loads(active.to_json())["products"] == ["a", "b"]
    assert len(active.plot().data) == 1


def test_published_ranking_tables() -> None:
    table = ennis2013_table3()
    assert sum(table["counts"]) == 1000 and len(set(table["rankings"])) == 24
    assert table["rankings"][0] == ("4", "3", "2", "1")
    gift = mckeon_gifts()
    assert sum(gift["counts"]) == 178 and len(set(gift["rankings"])) == 24
    assert gift["rankings"][1] == ("3", "4", "2", "1")
    for mu, r, z in [
        ([0, 0.2, 0.5, 0.75], [0, 0.4, 0.7, 1], 2.461756180450),
        ([0, 0.199, 0.498, 0.749], [0, 0.399, 0.7, 1], 2.463607810519),
        ([0, 0.309, 0.247, -0.09], [0, 0.16, 0.339, 1], 2.718976850108),
    ]:
        assert math.exp(ranking_log_z(mu, np.diff(r))) == pytest.approx(z, abs=1e-12)


@pytest.mark.parametrize("gift", [False, True])
def test_numerical_likelihood_reference(gift: bool) -> None:
    table = mckeon_gifts() if gift else ennis2013_table3()
    permutations = np.asarray(
        [[int(value) - 1 for value in row] for row in table["rankings"]]
    )
    counts = np.asarray(table["counts"])

    def terms(theta):
        mu = np.r_[0.0, theta[:3]]
        increments = special.softmax(np.r_[theta[3:], 0.0])
        log_mass = special.log_ndtr(
            np.diff(mu[permutations], axis=1) / np.sqrt(2 * increments)
        ).sum(axis=1)
        normalizer = special.logsumexp(log_mass)
        return -float(counts @ (log_mass - normalizer)), normalizer

    fitted = optimize.minimize(
        lambda theta: terms(theta)[0], np.zeros(5), method="BFGS"
    )
    expected = 2.718380 if gift else 2.462409
    assert math.exp(terms(fitted.x)[1]) == pytest.approx(expected, abs=1e-5)
    if gift:
        np.testing.assert_allclose(
            fitted.x[:3], [0.309, 0.247, -0.09], atol=1e-3, rtol=0
        )
        threshold = np.cumsum(special.softmax(np.r_[fitted.x[3:], 0.0]))
        np.testing.assert_allclose(threshold, [0.160, 0.339, 1.0], atol=1e-3, rtol=0)


@pytest.mark.parametrize("k,n", [(20, 30), (30, 30), (100, 100)])
def test_conditioned_m2_and_independent_quantiles(k: int, n: int) -> None:
    scale = 2.5
    with pytest.warns(UserWarning, match="excluded|outside"):
        legacy = discrim_bayes(
            k,
            n,
            method="twoafc",
            dprime_prior=Prior.half_normal(scale),
            dprime_bounds=(0.0, 8.0),
        )
    bounded = _m2_marginal(k, n - k, scale, None, bounds=(0.0, 8.0))
    signed = _m2_marginal(k, n - k, scale, None)
    refined = _m2_marginal(k, n - k, scale, None, refinement=2, expansion=1.5)
    stats = bounded.summary(0.95)
    assert stats["mean"] == pytest.approx(legacy.mean, abs=1e-12)
    assert stats["sd"] == pytest.approx(legacy.sd, abs=1e-12)
    assert stats["median"] == pytest.approx(legacy.median, abs=1e-5)
    np.testing.assert_allclose(
        [stats["hdi_low"], stats["hdi_high"]],
        legacy.hdi_95,
        atol=1e-5,
        rtol=0,
    )
    assert bounded.log_evidence + math.log(math.comb(n, k)) + math.log(
        2
    ) == pytest.approx(legacy.log_marginal_likelihood, abs=1e-12)
    assert signed.log_evidence == pytest.approx(refined.log_evidence, abs=1e-12)

    def density(d: float) -> float:
        z = d / math.sqrt(2)
        return math.exp(
            -((d / scale) ** 2) / 2
            + k * special.log_ndtr(z)
            + (n - k) * special.log_ndtr(-z)
        )

    total = integrate.quad(density, 0, 8, epsabs=1e-14, epsrel=1e-13)[0]

    def quantile(prob: float) -> float:
        if prob <= 0:
            return 0.0
        if prob >= 1:
            return 8.0
        return optimize.brentq(
            lambda x: (
                integrate.quad(density, 0, x, epsabs=1e-14, epsrel=1e-13)[0] / total
                - prob
            ),
            0.0,
            8.0,
            xtol=1e-14,
        )

    def equality(mass: float) -> float:
        return density(quantile(mass)) - density(quantile(mass + 0.95))

    mass = (
        0.0
        if equality(0.0) >= 0.0
        else optimize.brentq(equality, 0.0, 0.05, xtol=1e-14)
    )
    np.testing.assert_allclose(
        [stats["median"], stats["hdi_low"], stats["hdi_high"]],
        [quantile(0.5), quantile(mass), quantile(mass + 0.95)],
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.parametrize(
    "case", ["symmetry", "interior", "sep50", "sep1000", "isolated", "bridge"]
)
def test_m3_cones_and_marginal_refinement(case: str) -> None:
    products = ("a", "b", "c")
    soft = None
    scale = 2.5
    if case in ("isolated", "bridge"):
        rows, counts = [products[:2]], [1000]
        if case == "bridge":
            soft = [{"items": ("b", "c"), "probs": {("b", "c"): 1.0}, "weight": 1e-12}]
    elif case.startswith("sep"):
        rows, counts, scale = [products], [int(case[3:])], 5.0
    else:
        rows = list(itertools.permutations(products))
        counts = [1] * 6 if case == "symmetry" else [17, 29, 9, 2, 7, 22]
    if case == "isolated":
        with pytest.warns(UserWarning, match="Disconnected"):
            data = _prepare(
                rows, counts, None, soft, products, None, "equal", "low_to_high"
            )
    else:
        data = _prepare(
            rows, counts, None, soft, products, None, "equal", "low_to_high"
        )
    ordinary = _fit_quadrature(data, scale, 0.3, 0.95)
    refined = _fit_quadrature(data, scale, 0.3, 0.95, refinement=2, expansion=1.5)
    if case == "symmetry":
        np.testing.assert_allclose(
            ordinary.rank_probabilities, 1 / 3, atol=1e-12, rtol=0
        )
    np.testing.assert_allclose(
        ordinary.rank_probabilities, refined.rank_probabilities, atol=1e-6
    )
    assert ordinary.log_marginal_likelihood == pytest.approx(
        refined.log_marginal_likelihood, abs=1e-6
    )
    for t, s in [
        (ordinary.product_summary, refined.product_summary),
        (ordinary.pairwise_summary, refined.pairwise_summary),
    ]:
        for col in set(t.columns).intersection(
            {
                "mean",
                "sd",
                "prob_best",
                "prob_greater",
                "prob_similar",
                "prob_different",
            }
        ):
            np.testing.assert_allclose(t[col], s[col], atol=1e-6, rtol=0)
        for col in ("median", "hdi_low", "hdi_high"):
            np.testing.assert_allclose(t[col], s[col], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        ordinary.predicted_probs.groupby("block")["probability"].sum(), 1.0
    )

    np.testing.assert_allclose(
        ordinary.predicted_probs["probability"],
        refined.predicted_probs["probability"],
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.bayes_pymc
def test_pymc_ranking_likelihood_and_fit() -> None:
    import pytensor
    import pytensor.tensor as pt

    from sensbayes.backends.pymc_backend import pt_ranking_log_likelihood

    rows = list(itertools.permutations(("a", "b", "c")))
    counts = [8, 7, 5, 12, 1, 4]
    data = _prepare(
        rows, counts, None, None, ("a", "b", "c"), None, "free", "low_to_high"
    )
    x = pt.dvector()
    grad = pt_ranking_log_likelihood(x, pt.constant([0.3, 0.7]), data)
    fn = pytensor.function([x], [grad, pt.grad(grad, x)])
    _check_gradient(lambda v: fn(v), counts, rows)
    deep_step = pt.dvector()
    deep_value = pt_ranking_log_likelihood(x, deep_step, data)
    _check_deep_tail(
        pytensor.function([x, deep_step], [deep_value, pt.grad(deep_value, x)]),
        counts,
        rows,
    )
    step_derivative = pytensor.function([x, deep_step], pt.grad(deep_value, deep_step))
    _check_step_gradient(step_derivative, counts, rows)
    with pytest.warns(UserWarning, match="MCMC diagnostics"):
        result = ranking_bayes(
            rows,
            counts=counts,
            dependency="free",
            backend="pymc",
            chains=2,
            tune=50,
            draws=40,
            cores=1,
            random_seed=298,
        )
    assert result.engine == "pymc" and result.sampler == "nutpie"
    assert result.diagnostics["divergences"] is not None
    assert len(result.diagnostics["rhat"]["mu"]) == 2
    assert result.r_summary is not None and len(result.r_summary) == 5


@pytest.mark.bayes_numpyro
def test_numpyro_mixed_size_hierarchical_ranking() -> None:
    import jax
    import jax.numpy as jnp

    from sensbayes.backends.numpyro_backend import _jax_x64, jax_ranking_log_likelihood

    rows = list(itertools.permutations(("a", "b", "c")))
    counts = [8, 7, 5, 12, 1, 4]
    data = _prepare(
        rows, counts, None, None, ("a", "b", "c"), None, "free", "low_to_high"
    )
    before = jax.config.jax_enable_x64
    with _jax_x64():
        fn = jax.value_and_grad(
            lambda v: jax_ranking_log_likelihood(v, jnp.array([0.3, 0.7]), data)
        )
        _check_gradient(fn, counts, rows)
        fn_deep = jax.value_and_grad(
            lambda v, steps: jax_ranking_log_likelihood(v, steps, data)
        )
        _check_deep_tail(fn_deep, counts, rows)
        step_derivative = jax.grad(
            lambda v, steps: jax_ranking_log_likelihood(v, steps, data), argnums=1
        )
        _check_step_gradient(step_derivative, counts, rows)
    soft = [
        {
            "items": ("b", "c"),
            "probs": {("b", "c"): 0.8, ("c", "b"): 0.2},
            "subject_id": "S2",
        }
    ]
    with pytest.warns(UserWarning, match="MCMC diagnostics"):
        result = hierarchical_ranking_bayes(
            rows[:3],
            subject_id=["S1", "S2", "S1"],
            counts=[8, 12, 4],
            soft_pmfs=soft,
            backend="numpyro",
            chains=2,
            tune=50,
            draws=40,
            cores=1,
            random_seed=319,
        )
    assert result.engine == "numpyro" and result.is_hierarchical
    assert result.diagnostics["divergences"] is not None
    assert result.subject_summary is not None and len(result.subject_summary) == 6
    assert result.r_summary is None
    assert jax.config.jax_enable_x64 == before


def _check_gradient(fn, counts, rows) -> None:
    def independent(mu):
        result = ranking_probs(mu, [0.0, 0.3, 1.0], products=("a", "b", "c"))
        assert result["permutations"] == rows
        return np.dot(result["log_probs"], counts)

    mu = np.array([-0.3, 0.42, 0.5])
    value, gradient = fn(mu)
    assert float(value) == pytest.approx(independent(mu), abs=1e-12)
    bump = np.eye(3) * 1e-5
    numerical = np.array(
        [(independent(mu + dx) - independent(mu - dx)) / 2e-5 for dx in bump]
    )
    np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-7)


def _check_deep_tail(fn, counts, rows) -> None:
    x = np.array([1.0, 0.0, 0.25])
    steps = np.array([1e-6, 1 - 1e-6])
    result = ranking_probs(x, [0.0, steps[0], 1.0], products=("a", "b", "c"))
    assert result["permutations"] == rows
    value, gradient = fn(x, steps)
    assert np.isfinite(gradient).all()
    assert float(value) == pytest.approx(np.dot(result["log_probs"], counts), rel=2e-12)


def _check_step_gradient(fn, counts, rows) -> None:
    mu = np.array([1.0, 0.0, 0.25])

    def likelihood(first):
        out = ranking_probs(mu, [0.0, first, 1.0], products=("a", "b", "c"))
        assert out["permutations"] == rows
        return float(out["log_probs"] @ counts)

    for step in (0.3, 1e-6):
        h = min(1e-5, step * 1e-4)
        finite = (likelihood(step + h) - likelihood(step - h)) / (2 * h)
        g = fn(mu, np.array([step, 1 - step]))
        assert float(g[0] - g[1]) == pytest.approx(finite, abs=2e-7, rel=1e-7)


@pytest.mark.bayes_pymc
@pytest.mark.parametrize("sampler", ["nutpie", "numpyro"])
def test_pymc_hierarchical_ranking_samplers(sampler) -> None:
    rows = list(itertools.permutations("abc"))
    with pytest.warns(UserWarning, match="R-hat is undefined"):
        result = hierarchical_ranking_bayes(
            rows,
            subject_id=["S1", "S1", "S1", "S2", "S2", "S2"],
            counts=[9, 7, 3, 5, 8, 6],
            backend="pymc",
            sampler=sampler,
            dependency="free",
            chains=1,
            tune=60,
            draws=50,
            cores=1,
            random_seed=314,
        )
    assert result.sampler == sampler and result.subject_summary is not None
    assert result.diagnostics["sample_sec"] > 0
    if sampler == "nutpie":
        assert result.diagnostics["compile_sec"] > 0


@pytest.mark.bayes_numpyro
def test_numpyro_auto_nuts_and_free_dependency() -> None:
    with pytest.warns(UserWarning, match="R-hat is undefined"):
        fit = ranking_bayes(
            list(itertools.permutations("abc")),
            counts=[8, 7, 6, 5, 4, 3],
            dependency="free",
            backend="auto",
            sampler=" NUTS ",
            chains=1,
            tune=60,
            draws=50,
            cores=1,
            random_seed=317,
        )
    assert fit.engine == "numpyro" and fit.sampler == "nuts"
    assert fit.diagnostics["sample_sec"] > 0
    assert fit.r_summary is not None
    assert abs(sum(fit.r_summary["mean"].iloc[-2:]) - 1) < 1e-14


@pytest.mark.bayes_numpyro
@pytest.mark.parametrize(("chains", "stuck"), [(1, False), (2, True)])
def test_ranking_diagnostics_keep_stuck_draws_and_missing_stats(chains, stuck) -> None:
    import arviz as az

    from sensbayes.backends._diagnostics import build_ranking_result

    raw = np.random.default_rng(116).normal(size=(chains, 160, 1))
    if stuck:
        raw[:] = 0
    data = _prepare([("a", "b")], [1], None, None, None, None, "equal", "low_to_high")
    idata = az.from_dict({"posterior": {"z": raw}})
    with pytest.warns(UserWarning, match="MCMC diagnostics: .*R-hat is undefined"):
        result = build_ranking_result(idata, data, "numpyro", "nuts", None, 0.95)
    diag = result.diagnostics
    assert diag["divergences"] is None and math.isnan(diag["max_rhat_all"])
    assert "z" in diag["mcse_sd"]
    if stuck:
        assert math.isnan(float(np.atleast_1d(diag["rhat"]["z"])[0]))


_FIG2 = [
    10,
    11,
    7,
    20,
    13,
    16,
    12,
    17,
    12,
    24,
    10,
    27,
    14,
    19,
    15,
    33,
    27,
    46,
    20,
    24,
    20,
    41,
    30,
    44,
]


def _simulation_rows():
    """Generate exactly the pre-specified fixtures shared with the R suite."""
    products = tuple(str(i) for i in range(1, 9))
    tetrad_truth = np.linspace(-1.05, 1.05, 8)
    rng = np.random.default_rng(2027)
    tetrads, tetrad_choices = [], []
    for items in itertools.combinations(range(8), 4):
        block = ranking_probs(
            tetrad_truth[list(items)], products=tuple(products[i] for i in items)
        )
        choices = rng.choice(24, size=4, p=block["probs"])
        tetrad_choices.extend(choices.tolist())
        tetrads.extend(block["permutations"][j] for j in choices)

    pop_truth = np.array([0.0, 0.4, 0.9, 1.5])
    rng = np.random.default_rng(2028)
    z = rng.normal(size=(20, 3))
    subject_draws = pop_truth + (0.5 / math.sqrt(2)) * z @ _helmert(4).T
    rows, panel_choices = [], []
    for mu in subject_draws:
        block = ranking_probs(mu, products=products[:4])
        choices = rng.choice(24, size=15, p=block["probs"])
        panel_choices.extend(choices.tolist())
        rows.extend(block["permutations"][j] for j in choices)

    return tetrads, rows, tetrad_choices, panel_choices


def _benchmark_cases():
    products = tuple(str(i) for i in range(1, 9))
    table = {k: v for k, v in ennis2013_table3().items() if k != "source"}
    gifts = {k: v for k, v in mckeon_gifts().items() if k != "source"}
    tetrads, panel, tetrad_choices, panel_choices = _simulation_rows()
    rng = np.random.default_rng(2029)
    wide = ranking_probs(np.linspace(-0.65, 0.65, 8), products=products)
    wide_choices = rng.choice(len(wide["probs"]), size=80, p=wide["probs"])
    for values, size, expected in (
        (
            tetrad_choices,
            280,
            "2f4a39100de4957ef65fa000601434734e180076d439b18c90fd70985e00f449",
        ),
        (
            panel_choices,
            300,
            "978237484f0711edafd08f837597c4e1e2c4d74dd974d5d75b12ddb6a0e47f46",
        ),
        (
            wide_choices,
            80,
            "8e4139fa29dc4674bc179cd904463e493b01accf89f62433ad80eb06f2cc4bc4",
        ),
    ):
        assert len(values) == size
        assert (
            hashlib.sha256(np.asarray(values, dtype="<u2").tobytes()).hexdigest()
            == expected
        )
    wide_rows = [wide["permutations"][j] for j in wide_choices]
    return {
        "table3": dict(table, reference="1", dependency="free"),
        "fig2": dict(table, counts=_FIG2, reference="1", dependency="free"),
        "gifts": dict(gifts, reference="1", dependency="free"),
        "separation": dict(rankings=[products[:4]], counts=[30], products=products[:4]),
        "tetrads": dict(rankings=tetrads, products=products, reference="mean"),
        "panel": dict(
            rankings=panel,
            products=products[:4],
            reference="1",
            subject_id=[f"S{i + 1}" for i in range(20) for _ in range(15)],
        ),
        "wide": dict(rankings=wide_rows, products=products, reference="mean"),
    }


def _assert_published_posterior(case, fit, probability):
    mu = fit.product_summary
    thresholds = fit.r_summary.iloc[:4]
    if case in ("table3", "fig2"):
        truth_mu, truth_r = [0.0, 0.2, 0.5, 0.75], [0.0, 0.4, 0.7, 1.0]
        max_mu, max_r = (0.06, 0.08) if case == "table3" else (0.20, 0.20)
        for summary, target, tolerance in [
            (mu, truth_mu, max_mu),
            (thresholds, truth_r, max_r),
        ]:
            assert np.max(np.abs(summary["mean"] - target)) <= tolerance
            assert np.all(summary["hdi_low"] <= target)
            assert np.all(summary["hdi_high"] >= target)
        if case == "fig2":
            table = ennis2013_table3()
            by_path = dict(
                zip(
                    fit.predicted_probs["permutation"],
                    fit.predicted_probs["probability"],
                    strict=True,
                )
            )
            predicted = np.array([by_path[p] for p in table["rankings"]]) * 1000
            assert np.corrcoef(predicted, table["counts"])[0, 1] >= 0.95
            assert np.sqrt(np.mean((predicted - table["counts"]) ** 2)) <= 6.0
    else:
        np.testing.assert_allclose(
            mu["mean"], [0.0, 0.313, 0.220, -0.122], atol=0.03, rtol=0
        )
        np.testing.assert_allclose(
            thresholds["mean"], [0.0, 0.264, 0.514, 1.0], atol=0.03, rtol=0
        )
        assert probability > 0.80 and abs(probability - 0.868) <= 0.03
        assert fit.correlation_matrix[0, 1] > fit.correlation_matrix[2, 3]


def _benchmark_projection(fit):
    mean = list(fit.product_summary["mean"])
    mcse = fit.diagnostics["mcse_mean"]
    mu_se = list(mcse["mu"])
    if fit.reference != "mean":
        mu_se.insert(fit.products.index(fit.reference), 0.0)
    if fit.dependency == "free":
        t = (len(fit.r_summary) + 1) // 2
        mean.extend(fit.r_summary["mean"].iloc[t:])
        mu_se.extend(mcse["delta"])
    if fit.is_hierarchical:
        mean.extend(fit.tau_mu_summary["mean"])
        mu_se.extend(np.atleast_1d(mcse["tau_mu"]).tolist())
    return {"mean": [float(x) for x in mean], "se": [float(x) for x in mu_se]}


@pytest.mark.slow
@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_ranking_benchmarks_three_engine_contract(monkeypatch) -> None:
    import os
    from pathlib import Path

    from sensbayes.backends import numpyro_backend, pymc_backend
    from sensbayes.backends._diagnostics import build_ranking_result

    collected = {"pymc": {}, "numpyro": {}}
    scenarios = _benchmark_cases()
    draws = []

    def capture(idata, *args, **kwargs):
        draws.append(idata)
        return build_ranking_result(idata, *args, **kwargs)

    monkeypatch.setattr(pymc_backend, "build_ranking_result", capture)
    monkeypatch.setattr(numpyro_backend, "build_ranking_result", capture)
    for i, (case, inputs) in enumerate(scenarios.items()):
        for engine in collected:
            estimator = hierarchical_ranking_bayes if case == "panel" else ranking_bayes
            fit = estimator(
                **inputs,
                backend=engine,
                chains=4,
                tune=1000,
                draws=1200,
                cores=4,
                random_seed=5500 + i,
            )
            diagnostics = fit.diagnostics
            print(
                engine,
                case,
                diagnostics["max_rhat"],
                diagnostics["min_ess_bulk"],
                diagnostics["divergences"],
                flush=True,
            )
            assert diagnostics["divergences"] == 0
            assert diagnostics["max_rhat"] < 1.01
            if case in ("table3", "fig2", "gifts"):
                assert diagnostics["min_ess_bulk"] >= 400
                increments = draws[-1]["posterior"].to_dataset()["delta"].values
                heavy = float(np.mean(increments[..., 0] < increments[..., -1]))
                _assert_published_posterior(case, fit, heavy)
            elif case == "tetrads":
                truth = np.linspace(-1.05, 1.05, 8)
                actual = fit.product_summary["mean"]
                assert np.corrcoef(truth, actual)[0, 1] >= 0.95
                assert np.sqrt(np.mean((truth - actual) ** 2)) <= 0.25
            elif case == "panel":
                assert (
                    np.sqrt(
                        np.mean(
                            (fit.product_summary["mean"] - [0.0, 0.4, 0.9, 1.5]) ** 2
                        )
                    )
                    <= 0.30
                )
                assert (
                    fit.tau_mu_summary["hdi_low"].iloc[0]
                    <= 0.5
                    <= fit.tau_mu_summary["hdi_high"].iloc[0]
                )
            assert (
                np.isfinite(fit.product_summary[["mean", "hdi_low", "hdi_high"]])
                .all()
                .all()
            )
            collected[engine][case] = _benchmark_projection(fit)
            draws.clear()
        _assert_mcse_parity(collected["pymc"][case], collected["numpyro"][case], case)

    exchange_py = os.getenv("SENSBAYES_RANKING_PYTHON_PARITY")
    if exchange_py:
        Path(exchange_py).write_text(json.dumps(collected, allow_nan=False))
    exchange_r = os.getenv("SENSBAYES_RANKING_PARITY")
    if exchange_r:
        reference = json.loads(Path(exchange_r).read_text())
        for engine, runs in collected.items():
            for case, evidence in runs.items():
                _assert_mcse_parity(
                    evidence, reference[case], f"{case}, {engine} vs CmdStan"
                )


def _assert_mcse_parity(a, b, case):
    error = np.abs(np.asarray(a["mean"]) - b["mean"])
    threshold = 4 * np.hypot(a["se"], b["se"]) + 0.01
    assert np.all(error <= threshold), (case, error, threshold)


def test_dp_scaling() -> None:
    from time import perf_counter

    for t in (2, 4, 6, 8, 10, 12):
        mu = np.linspace(-1.0, 1.0, t)
        step = np.full(t - 1, 1 / (t - 1))
        reference = ranking_log_z(mu, step)
        start = perf_counter()
        for _ in range(40):
            assert ranking_log_z(mu, step) == reference
        print(f"Python Held–Karp t={t}: {(perf_counter() - start) / 40 * 1000:.6f} ms")


def test_public_soft_ranking_tilt() -> None:
    ab, ba = ("a", "b"), ("b", "a")
    base = ranking_bayes([ab, ba], counts=[12, 8])

    def weighted(weight):
        return ranking_bayes(
            [ab, ba],
            counts=[12, 8],
            soft_pmfs=[
                {"items": ab, "probs": {ab: 0.1, ba: 0.9}, "weight": weight},
            ],
        )

    scores = []
    for weight in (0.0, 0.25, 1.0):
        fit = weighted(weight)
        if weight == 0:
            assert fit.to_dict() == base.to_dict()
        oracle = _m2_marginal(
            12 + 0.1 * weight, 8 + 0.9 * weight, 2.5, None, refinement=4
        )
        stats = oracle.summary(0.95)
        assert fit.product_summary["mean"].iloc[1] == pytest.approx(
            stats["mean"], abs=1e-11
        )
        assert fit.product_summary["sd"].iloc[1] == pytest.approx(
            stats["sd"], abs=1e-11
        )
        assert fit.log_marginal_likelihood == pytest.approx(
            oracle.log_evidence, abs=1e-11
        )
        # Score under the same masses compressed by the public likelihood.
        z = oracle.nodes / math.sqrt(2)
        scores.append(
            float(
                oracle.weights
                @ (0.1 * special.log_ndtr(z) + 0.9 * special.log_ndtr(-z))
            )
        )
        # The derivative of public log evidence is the expected soft log score.
        h = 1e-4
        up = weighted(weight + h).log_marginal_likelihood
        if weight:
            down = weighted(weight - h).log_marginal_likelihood
            slope = (up - down) / (2 * h)
        else:
            up2 = weighted(2 * h).log_marginal_likelihood
            slope = (-3 * fit.log_marginal_likelihood + 4 * up - up2) / (2 * h)
        assert slope == pytest.approx(scores[-1], abs=1e-8)
    assert scores[0] < scores[1] < scores[2]
    np.testing.assert_allclose(
        scores, [-0.90083180535, -0.88773191458, -0.85150295265], atol=1e-10, rtol=0
    )


def test_batched_core_normalizer_handles_four_items() -> None:
    path = tuple("abcd")
    data = _prepare([path], [7], None, None, path, None, "equal", "low_to_high")
    values = np.array([[0.0, 0.4, 0.3, 0.8], [1.0, 0.2, 0.7, -0.2]])
    actual = _core_log_likelihood(values, data)
    expected = [7 * ranking_probs(mu)["log_probs"][0] for mu in values]
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


def test_review_validation() -> None:
    ab = ("a", "b")
    with pytest.raises(ValueError, match="ordered"):
        ranking_bayes({ab, ab[::-1]})
    with pytest.raises(ValueError, match="ordered"):
        ranking_bayes([frozenset(ab)])
    with pytest.raises(ValueError, match="tuple"):
        ranking_bayes(soft_pmfs=[{"items": ab, "probs": {frozenset(ab): 1}}])
    with pytest.raises(ValueError, match="Unknown soft"):
        ranking_bayes(soft_pmfs=[{"items": ab, "probs": {ab: 1}, "weights": 0.5}])
    for ids in ("AB", b"AB"):
        with pytest.raises(ValueError, match="subject_id"):
            hierarchical_ranking_bayes([ab, ab], subject_id=ids)
    with pytest.raises(ValueError, match="blank"):
        ranking_bayes([("a", " \t")])
    with pytest.raises(ValueError, match="blank"):
        hierarchical_ranking_bayes([ab, ab], subject_id=["one", " "])
    for name in ("delta", "r_concentration", "cores"):
        with pytest.raises(ValueError, match=name):
            ranking_bayes([ab], **{name: True})


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("counts", {12, 8}),
        ("counts", frozenset({12, 8})),
        ("counts", "12"),
        ("counts", b"12"),
        ("weights", {1.0, 2.0}),
        ("weights", frozenset({1.0, 2.0})),
        ("weights", "12"),
        ("weights", b"12"),
        ("subject_id", {"S1", "S2"}),
        ("subject_id", frozenset({"S1", "S2"})),
    ],
)
def test_parallel_ranking_vectors_require_order(name, values) -> None:
    ab = ("a", "b")
    if name == "subject_id":
        with pytest.raises(ValueError, match=name):
            hierarchical_ranking_bayes([ab, ab[::-1]], subject_id=values)
    else:
        with pytest.raises(ValueError, match=name):
            ranking_bayes([ab, ab[::-1]], **{name: values})


@pytest.mark.parametrize("case", ["full60", "full300", "mixed300", "unanimous300"])
def test_wide_prior_ordinary_quadrature_geometry(case, monkeypatch) -> None:
    paths = list(itertools.permutations("abc"))
    pairs = [tuple(pair) for pair in ("ab", "ba", "ac", "ca", "bc", "cb")]
    rows, counts = {
        "full60": (paths, [20, 14, 9, 7, 6, 4]),
        "full300": (paths, [112, 65, 43, 40, 23, 17]),
        "mixed300": (paths + pairs, [58, 42, 26, 21, 19, 14, 35, 15, 26, 14, 19, 11]),
        "unanimous300": (paths[:1], [300]),
    }[case]

    def unexpected_doubling(*args):
        pytest.fail("The ordinary base geometry already agrees")

    original = ranking_module._transition_cuts

    def ordinary_cuts(*args):
        cuts, centers = original(*args)
        assert not cuts.size
        return cuts, centers

    monkeypatch.setattr(ranking_module, "_transition_cuts", ordinary_cuts)
    if case != "unanimous300":
        monkeypatch.setattr(ranking_module, "_outer_converged", unexpected_doubling)
    original_axis = ranking_module._axis_marginal
    integrations = []

    def tracked_axis(*args, **kwargs):
        integrations.append(args[3])
        return original_axis(*args, **kwargs)

    monkeypatch.setattr(ranking_module, "_axis_marginal", tracked_axis)
    data = _prepare(rows, counts, None, None, None, None, "equal", "low_to_high")
    fit = _fit_quadrature(data, 2.5, 0.3, 0.95)
    assert len(integrations) == 3
    integrations.clear()
    fine = _fit_quadrature(data, 2.5, 0.3, 0.95, refinement=4)
    assert len(integrations) == 3
    assert abs(fit.log_marginal_likelihood - fine.log_marginal_likelihood) <= 1e-7
    for name in (
        "product_summary",
        "pairwise_summary",
        "rank_probabilities",
        "predicted_probs",
    ):
        actual = getattr(fit, name).select_dtypes(include=[np.number])
        reference = getattr(fine, name).select_dtypes(include=[np.number])
        np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([10_000, 0], [51.39237686273, 35.19578642104, -0.768230110524]),
        ([1_000_000, 0], [52.33444387684, 34.94290419066, -0.788834382892]),
        ([2**31 - 1] * 2, [0.0, 2.70454994e-5, None]),
    ],
)
def test_isolated_pair_matches_signed_m2_at_high_counts(counts, expected) -> None:
    ab = ("a", "b")
    options = {"counts": counts, "dprime_prior": Prior.normal(0, 60), "delta": 0.3}
    pair = ranking_bayes([ab, ab[::-1]], **options)
    with pytest.warns(UserWarning, match="Disconnected"):
        triple = ranking_bayes([ab, ab[::-1]], products=("a", "b", "c"), **options)

    for column, target in zip(("mean", "sd"), expected[:2], strict=True):
        actual = triple.product_summary[column].iloc[1]
        assert actual == pytest.approx(target, abs=1e-6)
        assert actual == pytest.approx(pair.product_summary[column].iloc[1], abs=1e-6)
    assert triple.log_marginal_likelihood == pytest.approx(
        pair.log_marginal_likelihood, abs=1e-6
    )
    if expected[2] is not None:
        assert triple.log_marginal_likelihood == pytest.approx(expected[2], abs=1e-6)


def test_int32_max_balanced_three_item_orderings() -> None:
    abc = tuple("abc")
    fit = ranking_bayes([abc, abc[::-1]], counts=[2**31 - 1] * 2, delta=0.3)
    np.testing.assert_allclose(fit.product_summary["mean"], 0, atol=1e-8, rtol=0)
    assert fit.product_summary["sd"].iloc[2] == pytest.approx(0.00562722, abs=1e-7)
    assert 0.001 < fit.rank_probabilities.loc["b", 1] < 0.002


def test_cone_diagonal_ridge_and_marginal_evidence() -> None:
    products = tuple("abc")
    with pytest.warns(UserWarning, match="Disconnected"):
        data = _prepare(
            [products[:2], products[:2][::-1]],
            [8000, 2000],
            None,
            None,
            products,
            None,
            "equal",
            "low_to_high",
        )
    fit = _fit_quadrature(data, 2.5, None, 0.95)
    assert fit.rank_probabilities.loc["c", 2] == pytest.approx(0.2165804781, abs=1e-6)
    assert fit.log_marginal_likelihood == pytest.approx(-5008.955670869, abs=1e-6)

    def posterior(z):
        return (
            _core_log_likelihood(z @ data.q.T, data)
            - math.log(math.pi * 2.5**2)
            - (z * z).sum(axis=1) / 2.5**2
        )

    prior_sd = 2.5 / math.sqrt(2)
    mode, cov = _mode_cov(posterior, prior_sd)
    for contrast in (data.q[1] - data.q[0], data.q[2] - data.q[0]):
        dist = _axis_marginal(
            posterior, mode, cov, contrast, prior_sd, None, 1, 1.0, data.q
        )
        assert dist.log_evidence == pytest.approx(fit.log_marginal_likelihood, abs=1e-6)


@pytest.mark.parametrize(("scale", "count"), [(60.0, 1), (100.0, 1), (10.0, 500)])
def test_diffuse_prior_and_slice_ordering_lines(scale, count) -> None:
    data = _prepare(
        [tuple("abc")], [count], None, None, None, None, "equal", "low_to_high"
    )
    fit = _fit_quadrature(data, scale, 0.3, 0.95)
    fine = _fit_quadrature(data, scale, 0.3, 0.95, refinement=4)
    for a, b in [
        (fit.product_summary, fine.product_summary),
        (fit.pairwise_summary, fine.pairwise_summary),
    ]:
        moments = [
            name
            for name in ("mean", "sd", "prob_greater", "prob_similar", "prob_different")
            if name in a
        ]
        np.testing.assert_allclose(a[moments], b[moments], atol=1e-6, rtol=0)
        intervals = ["median", "hdi_low", "hdi_high"]
        np.testing.assert_allclose(a[intervals], b[intervals], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        fit.predicted_probs["probability"],
        fine.predicted_probs["probability"],
        atol=1e-6,
        rtol=0,
    )


def test_m2_diffuse_and_int32_max_centering() -> None:
    ab, ba = ("a", "b"), ("b", "a")
    fit = ranking_bayes([ab], dprime_prior=Prior.normal(0.0, 1000.0))
    assert fit.log_marginal_likelihood == pytest.approx(-math.log(2), abs=1e-12)
    assert fit.product_summary["mean"].iloc[1] == pytest.approx(797.88376292, abs=1e-6)
    heavy = ranking_bayes([ab, ba], counts=[2**31 - 1] * 2, delta=0.3)
    row = heavy.pairwise_summary.iloc[0]
    assert row["prob_greater"] == pytest.approx(0.5, abs=1e-12)
    assert row["prob_similar"] == pytest.approx(1.0, abs=1e-12)
    assert row["prob_different"] == 0.0
    assert row["sd"] == pytest.approx(2.70454994e-5, abs=1e-12)
    tail = ranking_bayes([ab, ba], counts=[1000, 1000], delta=0.3)
    assert 0 < tail.pairwise_summary["prob_different"].iloc[0] < 1e-12
    with pytest.raises(ValueError, match="resolved"):
        ranking_bayes([ab], dprime_prior=Prior.normal(0, 1e40))


def test_m2_signed_quantiles_against_cdf_oracle() -> None:
    a, b, scale = 12, 8, 2.5
    fit = _m2_marginal(a, b, scale, None)

    def density(x):
        z = x / math.sqrt(2)
        return math.exp(
            -0.5 * (x / scale) ** 2 + a * special.log_ndtr(z) + b * special.log_ndtr(-z)
        )

    total = integrate.quad(density, -np.inf, np.inf, epsabs=1e-14)[0]

    def q(p):
        return optimize.brentq(
            lambda x: integrate.quad(density, -np.inf, x, epsabs=1e-14)[0] / total - p,
            -6,
            6,
            xtol=1e-13,
        )

    lower = optimize.brentq(
        lambda p: density(q(p)) - density(q(p + 0.95)), 1e-7, 0.05 - 1e-7
    )
    vals = fit.summary(0.95)
    np.testing.assert_allclose(
        [vals["median"], vals["hdi_low"], vals["hdi_high"]],
        [q(0.5), q(lower), q(lower + 0.95)],
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.parametrize("n", [150, 499, 501])
@pytest.mark.parametrize("scale", [20.0, 60.0, 200.0])
def test_wide_prior_one_sided_rankings(n, scale) -> None:
    def density(y):
        return math.exp(-(y**2) / 2 + n * special.log_ndtr(y * scale / math.sqrt(2)))

    def mass(a, b):
        return integrate.quad(density, a, b, epsabs=1e-13, epsrel=1e-13)[0]

    normalizer = mass(0, 12) + mass(-12, 0)

    def quantile(probability):
        return optimize.brentq(
            lambda y: mass(-1, y) / normalizer - probability, 0, 10, xtol=1e-14
        )

    low = optimize.brentq(
        lambda p: density(quantile(p)) - density(quantile(p + 0.95)),
        1e-10,
        0.05 - 1e-10,
        xtol=1e-14,
    )
    expected = scale * np.array([quantile(0.5), quantile(low), quantile(low + 0.95)])
    interval = ["median", "hdi_low", "hdi_high"]
    positive = _m2_marginal(n, 0, scale, None).summary(0.95)
    for a, b, oracle in ((n, 0, expected), (0, n, -expected[[0, 2, 1]])):
        atomic = _m2_marginal(a, b, scale, None).summary(0.95)
        refined = _m2_marginal(a, b, scale, None, refinement=8).summary(0.95)
        np.testing.assert_allclose(
            list(atomic.values()), list(refined.values()), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            [atomic[k] for k in interval], oracle, atol=1e-6, rtol=0
        )

    with pytest.warns(UserWarning, match="Disconnected"):
        data = _prepare(
            [("a", "b")], [n], None, None, tuple("abc"), "a", "equal", "low_to_high"
        )
    fit = _fit_quadrature(data, scale, None, 0.95)
    fine = _fit_quadrature(data, scale, None, 0.95, refinement=4)
    keys = list(positive)
    np.testing.assert_allclose(
        fit.product_summary.loc[1, keys].to_numpy(dtype=float),
        list(positive.values()),
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        fit.product_summary.loc[1, keys].to_numpy(dtype=float),
        fine.product_summary.loc[1, keys].to_numpy(dtype=float),
        atol=1e-6,
        rtol=0,
    )
    _check_wide_prior_moments(fit, fine)


def _check_wide_prior_moments(fit, reference) -> None:
    keys = ["mean", "sd", "median", "hdi_low", "hdi_high"]
    for name in ("product_summary", "pairwise_summary"):
        actual = getattr(fit, name)
        expected = getattr(reference, name)
        assert (
            np.max(
                np.abs(
                    (actual[keys].to_numpy() - expected[keys].to_numpy())
                    / np.maximum(1, expected["sd"].to_numpy())[:, None]
                )
            )
            <= 1e-6
        )


@pytest.mark.parametrize(
    ("rows", "counts", "scale"),
    [
        (["abc", "bac"], [2147483647, 715827882], 1000),
        (["ab", "ba"], [1, 1], 1e8),
        (["ab", "ba", "bc"], [10, 5, 2], 1e8),
    ],
)
def test_wide_prior_extreme_three_product_refinement(
    rows, counts, scale, monkeypatch
) -> None:
    arguments = (
        [tuple(path) for path in rows],
        counts,
        None,
        None,
        tuple("abc"),
        "a",
        "equal",
        "low_to_high",
    )
    if rows == ["ab", "ba"]:
        with pytest.warns(UserWarning, match="Disconnected"):
            data = _prepare(*arguments)
    else:
        data = _prepare(*arguments)
    original = ranking_module._cones
    integrals = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        integrals.append(result[-1])
        return result

    monkeypatch.setattr(ranking_module, "_cones", capture)
    fit = _fit_quadrature(data, scale, None, 0.95)
    fine = _fit_quadrature(data, scale, None, 0.95, refinement=2)
    _check_wide_prior_moments(fit, fine)
    assert abs(integrals[-1] - integrals[-2]) <= 1e-6
    if scale == 1e8:
        assert abs(fit.log_marginal_likelihood - fine.log_marginal_likelihood) <= 1e-6
    if rows == ["ab", "ba"]:
        assert fit.product_summary.loc[1, "sd"] == pytest.approx(
            math.sqrt(5 / 3), abs=1e-6
        )
        assert fit.log_marginal_likelihood == pytest.approx(
            -math.log(math.pi * scale), abs=1e-6
        )
        assert (
            abs(fit.product_summary["mean"]) <= 1e-6 * fit.product_summary["sd"]
        ).all()


@pytest.mark.parametrize("t", [2, 3, 4, 8, 12])
def test_mle_normalizer_gradient(t):
    mu = np.linspace(-0.3, 0.5, t) ** 3
    delta = np.arange(1, t, dtype=float)
    delta /= delta.sum()
    value, dmu, dd = ranking_module._dp_logz_and_grad(mu, delta)
    assert value == pytest.approx(ranking_log_z(mu, delta), abs=1e-12)

    def fd_mu(direction):
        eps = 1e-5
        return (
            ranking_log_z(mu + eps * direction, delta)
            - ranking_log_z(mu - eps * direction, delta)
        ) / (2 * eps)

    np.testing.assert_allclose(dmu, [fd_mu(e) for e in np.eye(t)], atol=1e-8, rtol=0)
    # Public ranking_log_z requires the increments to sum to one.
    for j in range(1, t - 1):
        eps = 1e-6
        direction = np.eye(t - 1)[j] - np.eye(t - 1)[0]
        score = (
            ranking_log_z(mu, delta + eps * direction)
            - ranking_log_z(mu, delta - eps * direction)
        ) / (2 * eps)
        assert dd[j] - dd[0] == pytest.approx(score, abs=1e-8)


def test_mle_mills_and_full_free_hessian():
    a = np.array([-100.001, -100.0, -99.999, -8.001, -8.0, -7.999, 8.0, 39.0])
    m, h = ranking_module._mills(a)
    np.testing.assert_allclose(
        m[:7], np.sqrt(2 / np.pi) / special.erfcx(-a[:7] / np.sqrt(2)), rtol=2e-14
    )
    assert np.all(h[:7] > 0) and m[-1] == h[-1] == 0
    paths = list(itertools.permutations("ABC"))
    data = _prepare(
        paths, [12, 5, 3, 2, 3, 1], None, None, None, None, "free", "low_to_high"
    )
    obj = ranking_module._MLEObjective(data, ranking_module._mle_blocks(data), True)
    theta = np.array([0.3, 0.7, -0.25])
    _, gradient, hessian = obj.evaluate(theta, hessian=True)
    columns = 1e-5 * np.eye(len(theta))
    estimates = [
        (obj.evaluate(theta + e)[0] - obj.evaluate(theta - e)[0]) / 2e-5
        for e in columns
    ]
    np.testing.assert_allclose(gradient, estimates, atol=1e-8, rtol=0)
    estimated_h = [
        (obj.evaluate(theta + e)[1] - obj.evaluate(theta - e)[1]) / 2e-5
        for e in columns
    ]
    np.testing.assert_allclose(hessian, np.column_stack(estimated_h), atol=1e-8, rtol=0)


def test_mle_signed_2afc_weighted_and_order():
    paths = [("A", "B"), ("B", "A")]
    fit = ranking_mle(paths, counts=[12, 8], delta=0.5, conf_level=0.8)
    x = special.ndtri(0.6)
    exact = math.sqrt(2) * x
    m = np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) / np.array([0.6, 0.4])
    h = m * (np.array([x, -x]) + m)
    se = 1 / np.sqrt(np.array([12, 8]) @ h / 2)
    assert fit.converged
    assert fit.product_summary.estimate[1] == pytest.approx(exact, abs=1e-12)
    assert fit.pairwise_summary.se[0] == pytest.approx(se, abs=1e-10)
    assert fit.lrt_stat == pytest.approx(
        2 * (12 * math.log(1.2) + 8 * math.log(0.8)), abs=1e-12
    )
    assert fit.pairwise_summary.p_similar[0] == pytest.approx(
        special.ndtr((exact - 0.5) / se)
    )
    assert fit.summary().equals(fit.product_summary)
    assert json.loads(fit.to_json())["product_summary"][0]["z_stat"] is None
    high = ranking_mle(
        [p[::-1] for p in paths],
        counts=[12, 8],
        products=["A", "B"],
        order="high_to_low",
        reference="mean",
    )
    np.testing.assert_allclose(
        high.product_summary.estimate, [-exact / 2, exact / 2], atol=1e-12
    )
    literal = ranking_mle([("mean", "B"), ("B", "mean")], counts=[12, 8])
    assert literal.reference == "mean" and literal.product_summary.estimate[0] == 0
    soft = [
        {
            "items": paths[0],
            "probs": dict(zip(paths, [0.6, 0.4], strict=True)),
            "weight": 20,
        }
    ]
    with pytest.warns(UserWarning, match="model-based"):
        weighted = ranking_mle(soft_pmfs=soft, delta=0.5)
    assert weighted.lrt_stat is weighted.aic is weighted.wald_p is None
    assert (
        np.isnan(weighted.pairwise_summary[["z_stat", "p_value", "p_similar"]])
        .all()
        .all()
    )
    assert weighted.product_summary.estimate[1] == pytest.approx(exact, abs=1e-12)
    with pytest.warns(UserWarning, match="model-based"):
        tiny = ranking_mle(paths, weights=[1e-12, 1e-12])
    assert tiny.converged and abs(tiny.product_summary.estimate[1]) < 1e-12


def test_mle_imbalanced_chain_and_cyclic_counts():
    paths = [tuple(x) for x in ["AB", "BA", "BC", "CB"]]
    for products in ("ABC", "CBA"):
        fit = ranking_mle(paths, products=list(products), counts=[10**9, 10**9, 3, 1])
        contrast = fit.pairwise_summary.query(
            "(product_a == 'B' and product_b == 'C') or "
            "(product_a == 'C' and product_b == 'B')"
        ).iloc[0]
        assert fit.converged
        assert abs(contrast.estimate) == pytest.approx(0.95387255, abs=1e-7)
        assert contrast.se == pytest.approx(0.96352672, rel=1e-6)
    chain = [(i, i + 1) for i in range(20 - 1)]
    fit = ranking_mle(
        chain + [p[::-1] for p in chain], counts=[99] * 19 + [1] * 19, reference="mean"
    )
    assert fit.converged
    assert max(abs(fit.product_summary.estimate)) == pytest.approx(
        9.5 * math.sqrt(2) * special.ndtri(0.99), abs=1e-8
    )
    cyclic = ranking_mle(
        [tuple(x) for x in ["ABC", "BCA", "CAB"]], counts=[2**31 - 1] * 3
    )
    assert cyclic.converged and cyclic.lrt_stat == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize(
    ("paths", "counts", "dependency", "status"),
    [
        (["AB", "CD"], [1, 1], "equal", "disconnected"),
        (["ABC"], [5], "equal", "separated"),
        (["ABCD", "BADC"], [1, 1], "equal", "separated"),
        (["ACB", "BAC", "BCA"], [2, 11, 17], "free", "boundary_threshold"),
        (["ABC", "CBA"], [5, 5], "equal", "non_pd_hessian"),
        (["ABC", "CBA"], [5, 5], "free", "boundary_threshold"),
    ],
)
def test_mle_nonregular_statuses(paths, counts, dependency, status):
    fit = ranking_mle(list(map(tuple, paths)), counts=counts, dependency=dependency)
    assert fit.status == status and not fit.converged
    assert fit.log_likelihood is fit.lrt_p is fit.dependency_lrt_p is None
    assert fit.product_summary.estimate.isna().all() and fit.predicted_probs.empty
    prefix = (
        "The frequentist MLE does not exist for these data because the rankings "
        "are separated: "
    )
    if paths == ["ABC"]:
        assert fit.status_message == prefix + (
            "C was never ranked below another product; "
            "A was never ranked above another product."
        )
    if paths == ["ABCD", "BADC"]:
        assert fit.status_message == prefix + (
            "no product in {C, D} was ever ranked below a product outside that group; "
            "no product in {A, B} was ever ranked above a product outside that group."
        )


def test_mle_published_likelihoods_and_optional_r_parity():
    import os

    exchange_path = os.environ.get("SENSBAYES_RANKING_MLE_PARITY")
    results = []
    for factory, expected in (
        (ennis2013_table3, [-3061.872970913505, -3060.327601849644]),
        (mckeon_gifts, [-558.018495928039, -555.914686854243]),
    ):
        data = {k: v for k, v in factory().items() if k != "source"}
        for d, oracle in zip(("equal", "free"), expected, strict=True):
            fit = ranking_mle(**data, dependency=d)
            assert fit.converged
            assert fit.log_likelihood == pytest.approx(oracle, abs=1e-8)
            assert fit.predicted_probs.probability.sum() == pytest.approx(1)
            if d == "free":
                mu, r = (
                    (
                        [0, 0.19535877, 0.49756263, 0.74879177],
                        [0, 0.39881861, 0.70023945, 1],
                    )
                    if factory is ennis2013_table3
                    else (
                        [0, 0.30876973, 0.24727195, -0.09040917],
                        [0, 0.16040135, 0.33873337, 1],
                    )
                )
                np.testing.assert_allclose(
                    fit.product_summary.estimate, mu, atol=1e-7, rtol=0
                )
                np.testing.assert_allclose(
                    fit.r_summary.estimate[:4], r, atol=1e-7, rtol=0
                )
                assert fit.wald_p is fit.lrt_p is None
                assert fit.dependency_lrt_df == 2
            results.append(fit.to_dict())
    coincident = ranking_mle(list(itertools.permutations("ABC")), dependency="free")
    assert coincident.status == "unidentified_thresholds"
    assert not coincident.converged and coincident.dependency_lrt_p is None
    if not exchange_path:
        return
    with open(exchange_path, encoding="utf-8") as file:
        refs = json.load(file)

    def compare(actual, expected):
        if isinstance(actual, dict):
            assert actual.keys() == expected.keys()
            for key, value in actual.items():
                compare(value, expected[key])
        elif isinstance(actual, list):
            assert len(actual) == len(expected)
            for left, right in zip(actual, expected, strict=True):
                compare(left, right)
        elif isinstance(actual, float):
            assert abs(actual - expected) <= 1e-8 * max(1, abs(expected))
        else:
            assert actual == expected

    compare(results, refs)


def test_mle_balanced_full_and_near_null_lr():
    big = 2**31 - 1
    for rows in (
        list(itertools.permutations("ABCD")),
        list(map(tuple, ("ABC", "BCA", "CAB"))),
    ):
        fit = ranking_mle(rows, counts=[big] * len(rows))
        assert fit.converged
        assert fit.lrt_stat == pytest.approx(0, abs=1e-10)
    fit = ranking_mle([("A", "B"), ("B", "A")], counts=[big, big - 100])
    assert fit.converged
    assert fit.lrt_stat == pytest.approx(2.328306491833009e-6, abs=1e-10)


@pytest.mark.parametrize(
    ("rows", "counts"),
    [
        (["ADB", "EDB", "BDC", "BCA", "BDA", "CDE", "BEC"], [22, 1, 29, 2, 51, 5, 3]),
        (
            ["BDC", "DCB", "ACD", "ACB", "BCD", "CDA", "CAB"],
            [163, 222, 3, 546, 1991, 19, 614],
        ),
    ],
)
def test_mle_free_boundary_outscores_interior(rows, counts):
    fit = ranking_mle(list(map(tuple, rows)), counts=counts, dependency="free")
    assert fit.status == "boundary_threshold" and not fit.converged


def test_mle_dependency_lrt_requires_regular_restricted_fit():
    rows = list(itertools.permutations("ABC"))
    counts = [5, 22, 13, 28, 24, 18]
    equal = ranking_mle(rows, counts=counts)
    free = ranking_mle(rows, counts=counts, dependency="free")
    assert equal.converged and free.converged
    assert np.ptp(equal.product_summary.estimate) > 0.3
    assert free.dependency_lrt_p is None


def test_mle_extreme_mills_values_and_unsafe_newton_steps():
    a = np.array([-1000.0, -100.0, -8.001, -8.0, -7.999, 8.0, 39.0, 1e160, np.inf])
    m, h = ranking_module._mills(a)
    expected_m = [
        1000.000999998,
        100.00999800099926,
        8.1223537889984225,
        8.1213681122361123,
        8.1203824387656773,
        5.052271083536886e-15,
        0,
        0,
        0,
    ]
    expected_h = [
        0.99999900000600006,
        0.99990005995005171,
        0.98567840788065975,
        0.98567511655665918,
        0.9856718241273662,
        4.041816866829511e-14,
        0,
        0,
        0,
    ]
    np.testing.assert_allclose(m, expected_m, rtol=2e-14, atol=0)
    np.testing.assert_allclose(h, expected_h, rtol=1e-12, atol=0)
    assert ranking_module._mle_step(np.diag([1.0, 1e-14]), np.ones(2)) is None
    assert ranking_module._mle_step(np.eye(2), np.array([np.inf, 0])) is None


def test_mle_rejects_unrepresentable_positive_soft_mass():
    paths = [("A", "B"), ("B", "A")]
    soft = [
        {"items": paths[0], "probs": dict.fromkeys(paths, 0.5), "weight": 2.0**-1074}
    ]
    with pytest.raises(ValueError, match="Positive soft PMF mass underflows"):
        ranking_mle(soft_pmfs=soft)


@pytest.mark.parametrize(
    "rows,counts,expected,extremes",
    [
        (
            [(0, 1, 3, 2, 4), (4, 2, 3, 1, 0), (2, 4, 0, 3)],
            [12, 11, 3],
            -104.049721970282,
            (0, 4),
        ),
        (
            [(3, 4, 1, 2, 0), (0, 2, 1, 4, 3), (0, 3, 4, 2, 1)],
            [40, 40, 39],
            -501.303870745732,
            (3, 0),
        ),
    ],
)
def test_equal_ranking_mle_restarts_escape_irregular_local_modes(
    rows, counts, expected, extremes
):
    fit = ranking_mle(rows, counts=counts, products=list(range(5)), reference="mean")
    assert fit.status == "ok" and fit.converged
    assert fit.log_likelihood == pytest.approx(expected, abs=1e-8)
    table = fit.product_summary.set_index("product")["estimate"]
    assert (table.idxmax(), table.idxmin()) == extremes


def test_equal_ranking_mle_still_refuses_an_unidentified_symmetric_fit():
    fit = ranking_mle([tuple("ABC"), tuple("CBA")], counts=[5, 5])
    assert fit.status != "ok" and not fit.converged


def test_prob_different_excludes_draws_on_the_threshold() -> None:
    data = _prepare([("a", "b")], [1], None, None, None, None, "equal", "low_to_high")
    samples = np.array([-2.0, -1.0, 1.0, 2.0])
    values = np.column_stack((samples / 2, -samples / 2))
    weights = np.full(4, 0.25)
    ranks = np.argsort(np.argsort(-values, axis=1), axis=1)

    def marginal(contrast):
        axis = values @ contrast
        grid = np.linspace(axis.min(), axis.max(), 20)
        return ranking_module._Marginal(
            axis,
            weights,
            0.0,
            grid,
            np.full(20, 1 / np.ptp(grid)),
            np.linspace(0, 1, 20),
        )

    for path in (None, marginal):
        fit = ranking_module._report(
            data, values, weights, ranks, 1.0, 0.95, engine="test", marginal=path
        )
        assert fit.pairwise_summary.iloc[0]["prob_different"] == 0.5
        assert fit.pairwise_summary.iloc[0]["prob_similar"] == 0.5
