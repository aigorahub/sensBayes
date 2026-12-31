import json
import math
import subprocess
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from sensbayes import (
    Prior,
    assurance,
    asymptotic_isopower_limit,
    compare_protocols,
    discrim_bayes,
    hierarchical_discrim,
    isopower_threshold,
    prior_ess,
    prior_from_history,
)
from sensbayes.historical import (
    _BASE_MU,
    _BASE_SIG,
    PriorESSResult,
    _calibration_rule,
    _chance_gain,
    _conditional_evidence,
    _conflict_quadrature,
    _em_fit,
    _fit_hyperposterior,
    _map_summary,
    _small_gain_coeffs,
    _study_edges,
    _uncertain_transfer,
)
from sensbayes.results import _hdi_from_grid

CONSISTENT = [
    (11, 29),
    (10, 26),
    (20, 27),
    (16, 30),
    (18, 26),
    (17, 34),
    (14, 26),
    (18, 35),
    (17, 32),
    (7, 25),
    (5, 26),
    (21, 35),
    (12, 30),
    (15, 34),
    (20, 31),
    (15, 29),
    (10, 26),
    (17, 29),
    (10, 26),
    (9, 25),
    (15, 33),
    (15, 29),
    (13, 32),
    (15, 30),
    (14, 35),
]
CONFLICT = [
    (21, 27),
    (22, 27),
    (25, 29),
    (21, 27),
    (22, 31),
    (26, 35),
    (23, 31),
    (21, 29),
    (24, 27),
    (25, 29),
    (16, 25),
    (21, 29),
    (29, 33),
    (19, 26),
    (27, 32),
    (20, 27),
    (22, 29),
    (25, 28),
    (20, 31),
    (24, 30),
]


def test_mixture_flattens_weights_and_masks_gaps():
    a = Prior.uniform(0, 1)
    b = Prior.uniform(2, 2.1)
    inner = Prior.mixture([a, b], [0.3, 0.7])
    mix = Prior.mixture([inner, a], [0.4, 0.6])
    assert mix.components == (a, b, a)
    assert mix.weights == pytest.approx((0.12, 0.28, 0.6), abs=1e-15)
    assert np.isneginf(mix.logpdf([-0.1, 1.5, 4])).all()
    assert np.exp(mix.logpdf([0.4, 2.05])) == pytest.approx([0.72, 2.8])
    assert mix._mass_outside(0.0, 1.0) == pytest.approx(0.28)
    assert mix._log_mass_inside(0.0, 1.0) == pytest.approx(math.log(0.72))
    with pytest.raises(ValueError, match="positive"):
        Prior.mixture([a], [0])
    with pytest.raises(ValueError, match="16"):
        Prior.mixture([a] * 17, [1.0] * 17)


def test_atomic_identity_and_mixture_linearity_off_grid():
    left, right = Prior.uniform(0, 1), Prior.uniform(2, 4)
    a = discrim_bayes(16, 31, method="tetrad", dprime_prior=left)
    single = discrim_bayes(
        16, 31, method="tetrad", dprime_prior=Prior.mixture([left], [1])
    )
    for attribute in ("mean", "sd", "median", "hdi_95", "log_marginal_likelihood"):
        assert getattr(a, attribute) == pytest.approx(
            getattr(single, attribute), abs=1e-12
        )
    mix = Prior.mixture([left, right], [0.6, 0.4])
    fit = discrim_bayes(16, 31, method="tetrad", dprime_prior=mix)
    b = discrim_bayes(16, 31, method="tetrad", dprime_prior=right)
    assert fit.posterior_component_weights is not None
    wa, wb = fit.posterior_component_weights
    assert fit.mean == pytest.approx(wa * a.mean + wb * b.mean, abs=1e-10)
    for delta in (0.37231, 1.5, 2.0531, 3.9513):
        pa = 1 - a._grid_probability_below("d_prime", delta)
        pb = 1 - b._grid_probability_below("d_prime", delta)
        assert fit.prob_different(delta) == pytest.approx(wa * pa + wb * pb, abs=1e-10)
    assert fit.prob_similar(1.2) == fit.prob_similar(1.8)
    assert fit.d_weights @ fit.d_pdf == pytest.approx(1, abs=1e-13)
    with pytest.warns(UserWarning, match="outside integration bounds"):
        clipped = discrim_bayes(
            16, 31, method="tetrad", dprime_prior=mix, dprime_bounds=(0, 1)
        )
    assert clipped.posterior_component_weights == (1.0, 0.0)


def test_extreme_anchor_cancellation_preserves_actual_weights():
    a, b = Prior.normal(-1e20, 1e10), Prior.normal(1e20, 1e10)
    values = np.array([8.0])
    mixed = Prior.mixture([a, b], [0.5, 0.5])
    assigned = mixed._log_kernel_on_interval(values, 0.0, 8.0)[0]
    z, relative_a = a._density_parts(values, 0.0, 8.0)
    z2, relative_b = b._density_parts(values, 0.0, 8.0)
    assert z == z2
    assert np.exp(relative_b - relative_a)[0] == pytest.approx(math.exp(16), rel=1e-12)
    assert assigned == pytest.approx(
        np.logaddexp(relative_a, relative_b)[0] - math.log(2)
    )
    for components, weights in [
        ([b, b], [0.2, 0.8]),
        ([b, Prior.truncated_normal(1e20, 1e10)], [0.5, 0.5]),
    ]:
        with pytest.warns(UserWarning, match="outside integration bounds"):
            fit = discrim_bayes(5, 10, dprime_prior=Prior.mixture(components, weights))
        assert fit.posterior_component_weights == pytest.approx(weights, abs=1e-12)


@pytest.mark.parametrize(
    "method,counts",
    [
        ("anota", {"hits": 4, "n_a": 6, "false_alarms": 1, "n_not_a": 5}),
        ("samediff", {"data": [4, 2, 3, 5]}),
        ("twoac", {"data": [3, 1, 6]}),
    ],
)
def test_2d_mixture_metadata(method, counts):
    d = Prior.mixture([Prior.uniform(0, 2), Prior.uniform(2, 4)], [0.25, 0.75])
    tau = Prior.mixture([Prior.uniform(0.1, 1), Prior.uniform(1, 3)], [0.6, 0.4])
    fit = discrim_bayes(method=method, dprime_prior=d, tau_prior=tau, **counts)
    weights = fit.joint_posterior_component_weights
    assert weights is not None
    assert weights.shape == (2, 2)
    assert weights.sum() == pytest.approx(1.0, abs=1e-13)
    assert tuple(weights.sum(axis=1)) == fit.posterior_component_weights
    assert tuple(weights.sum(axis=0)) == fit.tau_posterior_component_weights
    assert np.isfinite(fit.log_marginal_likelihood)
    fit = discrim_bayes(method=method, tau_prior=tau, **counts)
    assert (
        fit.posterior_component_weights is None
        and fit.joint_posterior_component_weights is None
    )
    assert sum(fit.tau_posterior_component_weights) == pytest.approx(1)


def test_full_evidence_sums_over_counts():
    prior = Prior.uniform(0, 8)
    values = [
        discrim_bayes(k, 5, dprime_prior=prior).log_marginal_likelihood
        for k in range(6)
    ]
    assert sum(map(math.exp, values)) == pytest.approx(1, abs=1e-12)
    joint = [
        discrim_bayes(
            method="anota",
            hits=j,
            n_a=2,
            false_alarms=k,
            n_not_a=2,
            dprime_prior=prior,
            tau_prior=Prior.uniform(0, 3),
        ).log_marginal_likelihood
        for j in range(3)
        for k in range(3)
    ]
    assert sum(map(math.exp, joint)) == pytest.approx(1, abs=1e-10)


def test_shortest_interval_handles_bimodality_and_plateaus():
    grid = np.array([0.0, 1.0, 2.0, 2.1, 5.0, 6.0])
    cdf = np.array([0.0, 0.25, 0.25, 0.75, 0.75, 1.0])
    pdf = np.array([0.25, 0.25, 5.0, 5.0, 0.25, 0.25])
    assert _hdi_from_grid(grid, pdf, cdf, 0.5) == pytest.approx((2.0, 2.1), abs=1e-9)
    x = np.linspace(0, 8, 4097)
    fixtures = [
        (
            0.45,
            stats.truncnorm(-0.4 / 0.15, (8 - 0.4) / 0.15, loc=0.4, scale=0.15),
            stats.truncnorm(-3 / 0.35, (8 - 3) / 0.35, loc=3, scale=0.35),
            (2.408282429645, 3.591717570355),
        ),
        (
            0.3,
            stats.halfnorm(scale=0.1),
            stats.truncnorm(-3 / 0.25, (8 - 3) / 0.25, loc=3, scale=0.25),
            (2.7331084, 3.2668916),
        ),
    ]
    for w, a, b, oracle in fixtures:
        cdf = w * a.cdf(x) + (1 - w) * b.cdf(x)
        pdf = w * a.pdf(x) + (1 - w) * b.pdf(x)
        lo, hi = _hdi_from_grid(x, pdf, cdf, 0.5)
        mass = w * (a.cdf(hi) - a.cdf(lo)) + (1 - w) * (b.cdf(hi) - b.cdf(lo))
        assert mass == pytest.approx(0.5, abs=1e-8)
        assert (lo, hi) == pytest.approx(oracle, abs=5e-5)


def test_mixture_assurance_and_tier2_rejection():
    a, b = Prior.uniform(0.5, 0.50000000001), Prior.uniform(1, 2)
    mix = Prior.mixture([a, b], [0.4, 0.6])
    result = assurance(
        method="tetrad", design_prior=mix, analysis_prior=mix, sample_size=30, delta=0.8
    )
    assert 0 < result.assurance < 1
    with pytest.raises(ValueError, match="Tier 1"):
        hierarchical_discrim([5, 5], [8, 8], mu_prior=mix)


@pytest.fixture(scope="module")
def consistent():
    with pytest.warns(UserWarning, match="l1_error"):
        return prior_from_history(CONSISTENT, "tetrad")


def test_history_map_fixtures(consistent):
    assert consistent.max_mass_error < 1e-6
    assert consistent.map_summary["mean"] == pytest.approx(0.8809677043632074, abs=1e-8)
    assert consistent.l1_error < 0.016
    assert consistent.prior.weights[-1] == pytest.approx(0.2)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Historical mixture l1_error.*")
        conflict = prior_from_history(CONFLICT, "tetrad", robust_weight=0)
        with pytest.warns(UserWarning, match="mixes unspecified") as caught:
            mixed = prior_from_history(
                [(8, 20, "triangle"), (10, 20, "tetrad"), (15, 20, "2-AFC")],
                l1_tol=0.5,
            )
        assert len(caught) == 1
    assert conflict.prior is conflict.map_prior
    assert conflict.evaluate_conflict(16, 31).level == "strong"
    cons_diag = consistent.evaluate_conflict(16, 31)
    assert cons_diag.level == "none"
    assert 1.0 - cons_diag.posterior_robust_weight == pytest.approx(0.8742, abs=5e-4)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Historical mixture l1_error.*")
        conflict_robust = prior_from_history(CONFLICT, "tetrad", robust_weight=0.2)
    conf_diag = conflict_robust.evaluate_conflict(16, 31)
    assert conf_diag.level == "strong"
    assert conf_diag.bf_conflict == pytest.approx(14.7537333891, rel=1e-5)
    assert conf_diag.p_predictive > 0.01
    mild = consistent.evaluate_conflict(24, 31)
    assert mild.level == "mild"
    assert mild.bf_conflict == pytest.approx(3.2742297043, rel=1e-5)
    assert mild.p_predictive > 0.05
    assert 1.0 - conf_diag.posterior_robust_weight == pytest.approx(0.2133, abs=5e-4)
    assert consistent.evaluate_conflict(27, 31).level == "mild"
    assert consistent.evaluate_conflict(28, 31).level == "strong"
    assert len({row[2] for row in mixed.studies}) == 3
    with pytest.raises(ValueError, match="must agree"):
        prior_from_history([(7, 10, "hexad")], "tetrad")
    with pytest.warns(UserWarning) as captured:
        one = prior_from_history([(9, 20)], "hexad", l1_tol=0.2)
    assert len(captured) == 1 and "fewer than three" in str(captured[0].message)
    assert one.max_mass_error < 1e-6


def test_adaptive_boundary_and_analytic_quadrature():
    rows = ((0, 2147483647, "twoafc"),)
    edges, _ = _study_edges(rows)
    assert edges[1] == pytest.approx(8.253633e-10, rel=1e-5)


@pytest.mark.parametrize(
    "rows",
    (
        tuple((k, n, "tetrad") for k, n in CONSISTENT),
        tuple((k, n, "tetrad") for k, n in CONFLICT),
        ((80, 100, "twoafc"),) * 500,
        ((800, 1000, "twoafc"),),
        ((800, 1000, "twoafc"),) * 2,
    ),
    ids=["consistent", "conflict", "pooled-moderate", "one-study", "two-studies"],
)
def test_historical_panel_doubling_converges(rows):
    summaries = []
    for order, d_order in ((10, 32), (20, 64)):
        fit = _fit_hyperposterior(
            rows, _BASE_MU, _BASE_SIG, order=order, d_order=d_order
        )
        assert fit.error < 1e-6
        if order == 10:
            assert len(fit.mu) <= 16000
        summary = _map_summary(*fit[:3], d_order=d_order)
        summaries.append([summary["mean"], summary["sd"], summary["median"]])
    assert summaries[0] == pytest.approx(summaries[1], abs=1e-4)


def test_constrained_em_does_not_decrease_objective():
    for data, probs in [
        ([0.001, 0.01, 2.0], [0.8, 0.15, 0.05]),
        ([0.009, 0.01, 0.011], [0.2, 0.6, 0.2]),
    ]:
        prior, history = _em_fit(
            np.array(data),
            np.array(probs),
            np.array([-0.6, 0.1]),
            np.array([0.01, 0.1]),
        )
        assert all(
            c.scale >= 0.02 and -c.loc / c.scale <= 20.0 + 1e-12
            for c in prior.components
        )
        assert np.min(np.diff(history)) >= -1e-12


def test_sequential_ess_and_conditional_conflict(consistent):
    assert prior_ess(Prior.half_normal()) == 0.0
    assert prior_ess(Prior.uniform()) == 0.0
    p = Prior.mixture(
        [Prior.truncated_normal(d, 0.001) for d in (1.0, 2.75)], [0.7, 0.3]
    )
    r = Prior.mixture(
        [Prior.truncated_normal(d, 0.001) for d in (0.25, 4.0)], [0.15, 0.85]
    )
    value = prior_ess(p, "twoafc", r, 4, return_details=True)
    assert isinstance(value, PriorESSResult)
    assert value.ess == pytest.approx(2.495522, abs=2e-5) and not value.capped
    narrow = prior_ess(Prior.uniform(0.500001, 0.500002), n_max=4, return_details=True)
    assert narrow.capped and narrow.ess == 4.0
    a, b = Prior.uniform(0, 8), Prior.uniform(0, 1e20)
    prior = Prior.mixture([a, b], [0.8, 0.2])
    custom = replace(consistent, map_prior=a, robust_component=b, prior=prior)
    diagnostic = custom.evaluate_conflict(16, 31)
    assert diagnostic.bf_conflict == pytest.approx(1.0, abs=1e-12)
    with pytest.warns(UserWarning, match="outside integration bounds"):
        fit = discrim_bayes(16, 31, method="tetrad", dprime_prior=prior)
    assert diagnostic.posterior_robust_weight == pytest.approx(
        fit.posterior_component_weights[-1], rel=1e-10, abs=0
    )
    assert json.loads(fit.to_json())["posterior_component_weights"][-1] > 0


def test_historical_lazy_imports():
    cmd = (
        "import sys; import sensbayes; "
        "assert not set(sys.modules) & "
        "{'streamlit','pymc','pytensor','nutpie','numpyro','jax','arviz'}"
    )
    subprocess.run([sys.executable, "-c", cmd], check=True)


def test_mixture_endpoints_are_independent_of_other_evaluation_points():
    prior = Prior.mixture([Prior.uniform(0, 1), Prior.uniform(2, 3)], [0.5, 0.5])
    assert prior.logpdf([1, 2]) == pytest.approx([math.log(0.5)] * 2)
    assert prior.logpdf([1, 2]) == pytest.approx(
        [float(prior.logpdf(1)), float(prior.logpdf(2))]
    )


def test_mixture_narrow_components_are_resolved_or_explicitly_rejected():
    narrow = Prior.half_normal(1e-9)
    wide = Prior.uniform(0, 8)
    prior = Prior.mixture([narrow, wide], [0.5, 0.5])
    fit = discrim_bayes(1, 1, method="twoafc", dprime_prior=prior)
    wide_evidence = math.exp(
        discrim_bayes(1, 1, method="twoafc", dprime_prior=wide).log_marginal_likelihood
    )
    assert fit.posterior_component_weights == pytest.approx(
        [0.5 / (0.5 + wide_evidence), wide_evidence / (0.5 + wide_evidence)],
        abs=1e-8,
    )
    tiny = Prior.mixture(
        [Prior.uniform(1000, 1000 + 2e-12), Prior.uniform(1002, 1004)], [0.2, 0.8]
    )
    with pytest.raises(ValueError, match="unresolved positive-width component"):
        discrim_bayes(
            1, 1, method="twoafc", dprime_prior=tiny, dprime_bounds=(1000, 1008)
        )
    empty = Prior.mixture(
        [Prior.uniform(992, 1000), Prior.uniform(1002, 1004)], [0.2, 0.8]
    )
    with pytest.warns(UserWarning, match="outside integration bounds"):
        fit = discrim_bayes(
            1, 1, method="twoafc", dprime_prior=empty, dprime_bounds=(1000, 1008)
        )
    assert fit.posterior_component_weights == (0.0, 1.0)
    bad = Prior.mixture([Prior.normal(1e50, 1), wide], [0.5, 0.5])
    with pytest.raises(ValueError, match="zero probability mass"):
        discrim_bayes(1, 1, method="twoafc", dprime_prior=bad)


def test_zero_weight_collapsed_component_keeps_the_uniform_posterior():
    lo = 1e10
    prior = Prior.mixture([Prior.half_normal(), Prior.uniform(lo, lo + 8)], [0.2, 0.8])
    with pytest.warns(UserWarning, match="outside integration bounds"):
        fit = discrim_bayes(
            1, 1, method="twoafc", dprime_prior=prior, dprime_bounds=(lo, lo + 8)
        )
    assert fit.posterior_component_weights == (0.0, 1.0)
    assert fit.mean == lo + 4
    assert fit.prob_different(lo + 4) == pytest.approx(0.5, abs=1e-6)


def test_2d_narrow_dprime_and_tau_components_retain_their_evidence():
    d = Prior.mixture([Prior.half_normal(1e-11), Prior.uniform(0, 8)], [0.5, 0.5])
    t_lo, t_hi, center = 1e-6, 5.0, 0.2
    tau = Prior.mixture(
        [Prior.truncated_normal(center, 1e-11, t_lo, t_hi), Prior.uniform(t_lo, t_hi)],
        [0.5, 0.5],
    )
    fit = discrim_bayes(
        method="samediff", data=(1, 0, 0, 0), dprime_prior=d, tau_prior=tau
    )
    narrow = math.erf(center / 2)

    def integrated(t):
        return t * math.erf(t / 2) + 2 / math.sqrt(math.pi) * math.exp(-(t**2) / 4)

    wide = (integrated(t_hi) - integrated(t_lo)) / (t_hi - t_lo)
    assert fit.posterior_component_weights == pytest.approx([0.5, 0.5], abs=1e-9)
    assert fit.tau_posterior_component_weights == pytest.approx(
        [narrow / (narrow + wide), wide / (narrow + wide)], abs=2e-6
    )


@pytest.mark.parametrize("k", [0, 1])
def test_distant_lower_bounds_preserve_component_evidence(k):
    half = Prior.half_normal()
    normal = Prior.normal(0, 1.5)
    trunc = Prior.truncated_normal(0, 1.5)
    for components, expected in [
        ((half, half), (0.2, 0.8)),
        ((normal, normal), (0.2, 0.8)),
        ((trunc, half), (0.2, 0.8)),
        ((half, normal), (1 / 3, 2 / 3)),
    ]:
        prior = Prior.mixture(components, [0.2, 0.8])
        with pytest.warns(UserWarning, match="outside integration bounds"):
            fit = discrim_bayes(
                k,
                1,
                method="twoafc",
                dprime_prior=prior,
                dprime_bounds=(1e10, 1e10 + 8),
            )
        assert fit.posterior_component_weights == pytest.approx(expected, abs=1e-12)
        assert 1e10 <= fit.mean <= 1e10 + 8


def test_conflict_quadrature_resolves_likelihood_and_prior_peaks(consistent):
    prior = Prior.truncated_normal(1, 0.02)
    n, k = 1_000_000, 990_000
    fit = discrim_bayes(k, n, method="twoafc", dprime_prior=prior)
    d, log_mass = _conflict_quadrature(fit, prior, k, n, "twoafc")
    mass = np.exp(log_mass)
    assert mass.sum() == pytest.approx(1.0, abs=1e-12)
    assert d @ mass == pytest.approx(1.0, abs=1e-12)
    custom = replace(consistent, map_prior=prior, robust_component=Prior.half_normal())
    with pytest.warns(UserWarning, match="equal perceptual noise"):
        conflict = custom.evaluate_conflict(k, n, "twoafc")
    assert conflict.level == "strong"
    assert conflict.p_predictive < 1e-20
    assert conflict.log_bf_conflict > 700
    probs = []
    for j in range(12):
        fit = discrim_bayes(j, 11, method="twoafc", dprime_prior=prior)
        log_evidence, _ = _conditional_evidence(fit, prior, j, 11, "twoafc")
        probs.append(math.exp(log_evidence))
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)


def test_uniform_hyperprior_equal_tailed_intervals_use_panel_integrals():
    with pytest.warns(UserWarning, match="fewer than three"):
        fit = prior_from_history(
            [(1, 1)],
            "twoafc",
            mu_prior=Prior.uniform(6, 8),
            sigma_prior=Prior.uniform(0.02, 0.03),
            l1_tol=2.0,
        )
    assert fit.hyper_summary["mu"]["ci_95"] == pytest.approx([6.05, 7.95], abs=1e-3)
    assert fit.hyper_summary["sigma"]["ci_95"] == pytest.approx(
        [0.02025, 0.02975], abs=2e-6
    )


def test_distinct_sharp_cluster_resolves_without_dense_cartesian_allocation():
    rows = tuple((k, 1_000_000, "twoafc") for k in range(700_000, 700_500))
    edges, _ = _study_edges(rows)
    assert len(edges) < 400
    fit = _fit_hyperposterior(rows, _BASE_MU, _BASE_SIG)
    assert fit.error < 1e-6
    assert fit.w @ fit.density == pytest.approx(1.0, abs=1e-12)


def test_hdi_width_agrees_with_independent_quantile_oracle():
    rng = np.random.default_rng(197)
    grid = np.linspace(-8, 8, 6001)
    dense = np.linspace(-8, 8, 100001)
    for _ in range(6):
        weights = rng.dirichlet([1, 1, 1])
        means = rng.uniform(-3, 3, 3)
        scales = rng.uniform(0.15, 1, 3)
        laws = [stats.norm(m, s) for m, s in zip(means, scales, strict=True)]
        pdf = sum(w * law.pdf(grid) for w, law in zip(weights, laws, strict=True))
        cdf = sum(w * law.cdf(grid) for w, law in zip(weights, laws, strict=True))
        ref = sum(w * law.cdf(dense) for w, law in zip(weights, laws, strict=True))
        for prob in (0.5, 0.8, 0.95):
            starts = np.linspace(0, 1 - prob, 35001)
            widths = np.interp(starts + prob, ref, dense) - np.interp(
                starts, ref, dense
            )
            lo, hi = _hdi_from_grid(grid, pdf, cdf, prob)
            assert hi - lo == pytest.approx(min(widths), abs=2e-5)


# Ennis (2012), Tables 1 and 2. Each row gives Triangle, then Tetrad.
_SAUCES = [
    (59, 124, 65, 124),
    (37, 100, 38, 96),
    (50, 104, 59, 108),
    (58, 128, 78, 124),
    (54, 124, 57, 120),
    (79, 132, 92, 132),
]
_SALSAS = [
    (61, 136, 73, 136),
    (60, 140, 65, 144),
    (50, 124, 51, 128),
    (62, 132, 59, 132),
]


@pytest.mark.parametrize(
    ("rows", "mean", "power"),
    [
        (_SAUCES, 1.0868, 0.9991),
        ([_SAUCES[5]], 1.1486, 0.9506),
        ([_SAUCES[1]], 1.1235, 0.7767),
        (_SALSAS[2:], 1.4566, 0.5049),
        *[
            ([row], mean, p)
            for row, mean, p in zip(
                _SALSAS,
                (1.0082, 1.1857, 1.2386, 1.4457),
                (0.9478, 0.7703, 0.6998, 0.5240),
                strict=True,
            )
        ],
    ],
)
def test_paired_protocol_calibration_ennis_examples(rows, mean, power):
    fit = compare_protocols(rows)
    assert fit.mean == pytest.approx(mean, abs=0.002)
    assert fit.prob_target_more_powerful() == pytest.approx(power, abs=0.002)
    swapped = compare_protocols(
        [(j, m, k, n) for k, n, j, m in rows], "tetrad", "triangle"
    )
    assert swapped.mean == pytest.approx(fit.effect_ratio_mean, abs=1e-12)
    assert swapped.median == pytest.approx(fit.effect_ratio_median, abs=1e-12)
    assert swapped.hdi() == pytest.approx(fit.effect_ratio_hdi(), abs=1e-12)
    assert swapped.log_marginal_likelihood == pytest.approx(
        fit.log_marginal_likelihood, abs=1e-12
    )


def test_calibration_sharp_likelihood_and_narrow_prior():
    n = 2147483647
    fit = compare_protocols([(897748398, n, 1060445523, n)])
    assert fit.mean == pytest.approx(1, abs=1e-7)
    assert 7.7e-5 < fit.sd < 8e-5
    assert np.isfinite(fit.log_marginal_likelihood)
    narrow = compare_protocols(
        [(16, 31, 19, 31)], dprime_prior=Prior.uniform(1, 1 + 1e-8)
    )
    assert narrow.sd > 0
    assert np.isfinite(narrow.log_marginal_likelihood)
    with pytest.raises(ValueError, match="representable"):
        compare_protocols([(16, 31, 19, 31)], ratio_bounds=(1e-320, 1e-319))


def _cross_family_isopower(reference, target, dprime):
    with pytest.warns(UserWarning, match="noise ratio diverges") as caught:
        threshold = isopower_threshold(reference, target, dprime)
    assert len(caught) == 1
    return threshold


def test_isopower_thresholds_and_local_limits():
    assert isopower_threshold("triangle", "tetrad") == pytest.approx(
        1.4238620452, abs=1e-10
    )
    assert isopower_threshold("triangle", "tetrad", 1e-8) == pytest.approx(math.sqrt(2))
    assert isopower_threshold("triangle", "hexad") is None
    assert _cross_family_isopower("triangle", "threeafc", 1e-8) == pytest.approx(
        math.sqrt(3 * math.pi) / 1e-8
    )
    assert _cross_family_isopower("threeafc", "triangle", 1e-8) == pytest.approx(
        math.sqrt(1e-8 / math.sqrt(3 * math.pi))
    )
    assert asymptotic_isopower_limit("triangle", "twoafc") is None
    for ref, tgt, value in (
        ("triangle", "hexad", 1.722441150),
        ("tetrad", "hexad", 1.217949817),
        ("duotrio", "triangle", 1.029883572),
        ("duotrio", "tetrad", 1.456475315),
        ("twoafc", "threeafc", 1.060660172),
    ):
        assert asymptotic_isopower_limit(ref, tgt) == pytest.approx(value, abs=1e-6)
    with pytest.raises(ValueError, match="exceeds"):
        isopower_threshold("tetrad", "triangle", 8)


def test_protocol_warning_once_for_public_entrypoints(consistent):
    atomic = (
        consistent.map_prior.components[0]
        if consistent.map_prior.components
        else consistent.map_prior
    )
    mixed = Prior.mixture([atomic] * 4, [1] * 4)
    for prior in (atomic, mixed):
        checks = [
            lambda: discrim_bayes(13, 24, method="triangle", dprime_prior=prior),
            lambda: discrim_bayes(
                method="samediff", data=(8, 2, 5, 10), dprime_prior=prior
            ),
            lambda: assurance(method="triangle", sample_size=4, analysis_prior=prior),
            lambda: assurance(
                method="triangle",
                sample_size=4,
                design_prior=prior,
                analysis_prior=prior,
            ),
            lambda: prior_ess(prior, "triangle", reference_prior=prior, n_max=3),
            lambda: consistent.evaluate_conflict(13, 24, "triangle"),
        ]
        for i, fn in enumerate(checks):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fn()
            messages = [
                str(w.message)
                for w in caught
                if "equal perceptual noise" in str(w.message)
            ]
            assert len(messages) == 1
            if i == 1:
                assert "target_method" not in messages[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            discrim_bayes(13, 24, method="tetrad", dprime_prior=prior)
        assert not caught


def test_fixed_calibration_direction_provenance_and_scale():
    archive = [(16, 31), (17, 31), (18, 31)]
    source = prior_from_history(archive, "triangle", l1_tol=0.1)
    settings = dict(target_method="tetrad", l1_tol=0.1)
    transfer = prior_from_history(
        archive, "triangle", protocol_noise={"triangle": 1.0, "tetrad": 1.2}, **settings
    )
    rescaled = prior_from_history(
        archive, "triangle", protocol_noise={"triangle": 5.0, "tetrad": 6.0}, **settings
    )
    opposite = prior_from_history(
        archive,
        "tetrad",
        target_method="triangle",
        protocol_noise={"triangle": 1.0, "tetrad": 1.2},
        l1_tol=0.1,
    )
    tetrad_source = prior_from_history(archive, "tetrad", l1_tol=0.1)
    assert opposite.map_summary["mean"] > tetrad_source.map_summary["mean"]
    assert transfer.map_summary["mean"] < source.map_summary["mean"]
    assert transfer.map_summary == rescaled.map_summary
    assert transfer.protocol_noise == {"tetrad": 1.0, "triangle": 1 / 1.2}
    assert transfer.source_protocols == {"triangle": 3}
    assert transfer.evaluate_conflict(15, 31).method == "tetrad"
    assert "prior effective size" in transfer.interpret()
    with pytest.raises(ValueError, match="target_method"):
        discrim_bayes(16, 31, dprime_prior=transfer.prior)
    with pytest.raises(ValueError, match="target_method"):
        Prior.mixture(
            [
                transfer.prior,
                source.map_prior._mark_historical(1, ("triangle",), "triangle"),
            ],
            [1, 1],
        )
    match = source.map_prior._mark_historical(1, ("tetrad",))
    provenance = Prior.mixture([transfer.prior, match], [1, 1]).to_dict()
    assert provenance["history_noise_calibrated"] is True
    assert provenance["history_target_method"] == "tetrad"
    assert provenance["history_protocols"] == ("tetrad", "triangle")


def test_equal_noise_acknowledgement_and_robust_prior_protocol_check():
    rows = [(16, 31), (17, 31), (18, 31)]
    source = prior_from_history(rows, "triangle", l1_tol=0.5, max_components=1)
    with pytest.warns(UserWarning, match="equal perceptual noise") as caught:
        prior_from_history(
            rows,
            "tetrad",
            target_method="tetrad",
            robust_prior=source.map_prior,
            l1_tol=0.1,
        )
    assert len(caught) == 1
    equal = prior_from_history(rows, "triangle", protocol_noise="equal", l1_tol=0.1)
    assert equal.map_summary == source.map_summary
    assert equal.noise_calibrated and not equal.noise_uncertainty
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        discrim_bayes(12, 24, method="tetrad", dprime_prior=equal.prior)
    assert not caught
    with pytest.raises(ValueError, match="unrepresentable"):
        prior_from_history(
            rows,
            "triangle",
            target_method="tetrad",
            protocol_noise={"triangle": 1e308, "tetrad": 1e-308},
        )


@pytest.mark.parametrize("scale", [1 / 16, 16])
def test_scaled_archive_analytic_truncation_mass(scale):
    fit = _fit_hyperposterior(
        ((0, 100, "triangle"), (25, 30, "triangle"), (30, 30, "triangle")),
        _BASE_MU,
        _BASE_SIG,
        scales={"triangle": scale},
    )
    assert fit.error < 1e-6


@pytest.fixture(
    scope="module", params=["sauces", "hot-and-spicy", "narrow-1.2", "narrow-1.4"]
)
def transfer_calibration(request):
    if request.param == "sauces":
        return compare_protocols(_SAUCES), False
    if request.param == "hot-and-spicy":
        return compare_protocols(_SALSAS[2:]), False
    ratio = float(request.param.split("-")[-1])
    n = 2_000_000
    from sensbayes import psi

    return compare_protocols(
        [
            (
                round(n * float(psi(1.6, "triangle"))),
                n,
                round(n * float(psi(1.6 / ratio, "tetrad"))),
                n,
            )
        ]
    ), True


@pytest.mark.parametrize(("k", "repetitions"), [(25, 10), (18, 5)])
def test_uncertain_calibration_full_support_refinement(
    transfer_calibration, k, repetitions
):
    calibration, narrow = transfer_calibration
    rows = ((k, 30, "triangle"),) * repetitions
    u, mass = _calibration_rule(calibration)
    fine_u, fine_mass = _calibration_rule(calibration, order=30, tail_order=16)
    assert mass @ np.exp(u) == pytest.approx(fine_mass @ np.exp(fine_u), abs=1e-4)

    def conditional(grid):
        means, variances = [], []
        for value in grid:
            fit = _fit_hyperposterior(
                rows,
                _BASE_MU,
                _BASE_SIG,
                scales={"triangle": math.exp(value)},
            )
            weight = fit.w * fit.density
            mean = weight @ fit.d / weight.sum()
            means.append(mean)
            variances.append(weight @ (fit.d - mean) ** 2 / weight.sum())
        return np.asarray(means), np.asarray(variances)

    mean, var = conditional(u)
    fine_mean, fine_var = conditional(fine_u)
    marginal_mean = mass @ mean
    marginal_variance = mass @ (var + (mean - marginal_mean) ** 2)
    fine_marginal = fine_mass @ fine_mean
    fine_variance = fine_mass @ (fine_var + (fine_mean - fine_marginal) ** 2)
    assert marginal_mean == pytest.approx(fine_marginal, abs=1e-4)
    assert math.sqrt(marginal_variance) == pytest.approx(
        math.sqrt(fine_variance), abs=1e-4
    )

    x, w, pdf, (map_prior, _), _, _ = _uncertain_transfer(
        rows, _BASE_MU, _BASE_SIG, 1, calibration, "tetrad", 3, 0.1
    )
    assert w @ pdf == pytest.approx(1, abs=1e-12)
    assert (w * pdf) @ x == pytest.approx(marginal_mean, abs=1e-8)
    assert (w * pdf) @ (x - marginal_mean) ** 2 == pytest.approx(
        marginal_variance, abs=1e-8
    )
    fixed = prior_from_history(
        rows,
        target_method="tetrad",
        protocol_noise={"triangle": 1, "tetrad": calibration.median},
        l1_tol=0.1,
    )
    fixed_sd = fixed.map_summary["sd"]
    assert isinstance(fixed_sd, float)
    if narrow:
        assert math.sqrt(marginal_variance) == pytest.approx(fixed_sd, abs=0.002)
    else:
        assert math.sqrt(marginal_variance) > fixed_sd
        nodes = np.linspace(0, 8, 10001)
        var_map = []
        for prior in (map_prior, fixed.map_prior):
            pdf_ = np.exp(prior.logpdf(nodes))
            weight = pdf_ / pdf_.sum()
            var_map.append(weight @ (nodes - weight @ nodes) ** 2)
        assert var_map[0] > var_map[1]
        sizes = []
        for prior in (map_prior, fixed.map_prior):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                details = prior_ess(prior, "tetrad", return_details=True)
            assert len(caught) == int(details.non_monotone)
            if details.non_monotone:
                assert "reference posterior variance rose" in str(caught[0].message)
            sizes.append(details.ess)
        assert sizes[0] <= sizes[1]


def test_target_only_archive_keeps_the_fixed_predictive_fit():
    calibration = compare_protocols([_SAUCES[5]])
    rows = [(16, 31), (17, 31), (18, 31)]
    uncertain = prior_from_history(
        rows, "tetrad", protocol_noise=calibration, l1_tol=0.1
    )
    fixed = prior_from_history(rows, "tetrad", protocol_noise="equal", l1_tol=0.1)
    assert uncertain.map_summary == fixed.map_summary
    assert uncertain.protocol_noise == {"tetrad": 1.0}
    assert uncertain.noise_calibrated and not uncertain.noise_uncertainty
    assert prior_ess(uncertain.prior, "tetrad") == prior_ess(fixed.prior, "tetrad")


def test_calibration_extreme_priors_boundaries_gaps_and_isopower_switch():
    probe = [(59, 124, 65, 124)]
    shifted = compare_protocols(probe, dprime_prior=Prior.truncated_normal(1e20, 1e10))
    assert shifted.log_marginal_likelihood == pytest.approx(-14.03347288, abs=1e-6)

    boundary = compare_protocols(
        [(1_000_000, 1_000_000, 1_000_000, 1_000_000)],
        dprime_prior=Prior.uniform(0.0, 0.4),
        log_ratio_prior=Prior.uniform(-0.5, 0.5),
    )
    assert boundary.log_marginal_likelihood == pytest.approx(-2039820.49854, abs=1e-4)

    partial = compare_protocols(probe, log_ratio_prior=Prior.uniform(-1.0, 0.0))
    assert math.isfinite(partial.log_marginal_likelihood)
    assert partial.hdi()[1] <= 1.0 + 1e-12

    gapped = compare_protocols(
        probe,
        log_ratio_prior=Prior.mixture(
            [Prior.uniform(-1.0, -0.5), Prior.uniform(0.5, 1.0)], [0.5, 0.5]
        ),
    )
    assert math.isfinite(gapped.log_marginal_likelihood)
    lo_g, hi_g = gapped.hdi()
    assert 0.36 <= lo_g < hi_g <= 2.72

    with pytest.raises(ValueError, match="unresolved"):
        compare_protocols(probe, ratio_bounds=(1.0, math.nextafter(1.0, 2.0)))

    iso_small = _cross_family_isopower("tetrad", "threeafc", 1e-4)
    assert iso_small == pytest.approx(15349.900657, rel=1e-7)
    r_below = _cross_family_isopower("tetrad", "threeafc", 9.99e-4)
    r_at = _cross_family_isopower("tetrad", "threeafc", 1e-3)
    r_above = _cross_family_isopower("tetrad", "threeafc", 1.001e-3)
    assert r_below is not None and r_at is not None and r_above is not None
    assert r_below > r_at > r_above
    assert abs((r_above - r_at) / r_at - (-0.001)) < 1e-5

    for proto in ("twoafc", "triangle"):
        with pytest.raises(ValueError, match="unresolved"):
            prior_from_history(
                [(1, 4), (1, 4), (1, 4)],
                proto,
                target_method="tetrad",
                protocol_noise={"tetrad": 1e160, proto: 1.0},
            )

    tet_atomic = prior_from_history(
        [(16, 30), (17, 30), (18, 30)],
        "triangle",
        target_method="tetrad",
        protocol_noise={"triangle": 1.0, "tetrad": 1.2},
        max_components=1,
        l1_tol=0.5,
    )
    assert tet_atomic.map_prior.family != "mixture"
    with pytest.raises(ValueError, match="target_method"):
        prior_from_history(
            [(16, 30), (17, 30), (18, 30)],
            "triangle",
            robust_prior=tet_atomic.map_prior,
            l1_tol=0.5,
        )

    # Narrow panel transfer, unresolved narrow atoms, tiny-dprime factoring,
    # one-sided continuity, and pickling.
    import copy
    import pickle

    from sensbayes.historical import _calibration_rule

    narrow_lp = Prior.mixture(
        [Prior.uniform(-1.0, 1.0), Prior.uniform(0.0, 1e-13)], [0.5, 0.5]
    )
    narrow_fit = compare_protocols(probe, log_ratio_prior=narrow_lp)
    u_rule, w_rule = _calibration_rule(narrow_fit)
    assert float(w_rule @ np.exp(u_rule)) == pytest.approx(narrow_fit.mean, abs=1e-6)
    roundtrip = pickle.loads(pickle.dumps(narrow_fit))
    assert roundtrip.mean == pytest.approx(narrow_fit.mean, abs=1e-15)
    assert float(roundtrip._log_posterior(0.0)) == pytest.approx(
        float(narrow_fit._log_posterior(0.0)), abs=1e-15
    )
    assert copy.deepcopy(narrow_fit).mean == pytest.approx(narrow_fit.mean, abs=1e-15)

    for bad_lp in (
        Prior.mixture(
            [Prior.uniform(-1.0, 1.0), Prior.uniform(0.0, 1e-16)], [0.5, 0.5]
        ),
        Prior.normal(0.0, 1e-17),
        Prior.mixture([Prior.uniform(-1.0, 1.0), Prior.normal(0.0, 1e-17)], [0.5, 0.5]),
    ):
        with pytest.raises(ValueError, match="unresolved"):
            compare_protocols(probe, log_ratio_prior=bad_lp)
    for bad_dp in (
        Prior.mixture(
            [Prior.uniform(0.0, 3.0), Prior.uniform(1.0, 1.0 + 1e-15)], [0.5, 0.5]
        ),
        Prior.mixture(
            [Prior.uniform(0.0, 3.0), Prior.truncated_normal(1.0, 1e-17, lower=0.0)],
            [0.5, 0.5],
        ),
        Prior.half_normal(1e-17),
    ):
        with pytest.raises(ValueError, match="unresolved"):
            compare_protocols(probe, dprime_prior=bad_dp)

    assert isopower_threshold("triangle", "tetrad", 1e-180) == pytest.approx(
        math.sqrt(2.0), rel=1e-14
    )
    assert _cross_family_isopower("tetrad", "threeafc", 1e-180) == pytest.approx(
        (math.sqrt(3.0 * math.pi) / 2.0) / 1e-180, rel=1e-14
    )
    for center in (1e-3, 2e-3, 5e-3):
        v_lo = _cross_family_isopower("tetrad", "threeafc", center - 1e-11)
        v_mid = _cross_family_isopower("tetrad", "threeafc", center)
        v_hi = _cross_family_isopower("tetrad", "threeafc", center + 1e-11)
        assert v_lo is not None and v_mid is not None and v_hi is not None
        assert v_lo > v_mid > v_hi


def test_cross_family_calibration_and_historical_target_warn_once():
    with pytest.warns(UserWarning, match="mixes unspecified") as caught:
        calibration = compare_protocols([(16, 31, 22, 31)], "Triangle", "3-AFC")
    assert len(caught) == 1
    assert calibration.target == "threeafc"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "higher power" in calibration.interpret()
    with pytest.warns(UserWarning, match="mixes unspecified") as caught:
        history = prior_from_history(
            [(16, 31), (17, 31), (18, 31)],
            "triangle",
            target_method="threeafc",
            protocol_noise="equal",
            l1_tol=0.1,
        )
    assert len(caught) == 1
    assert history.target_method == "threeafc"
    assert _cross_family_isopower("triangle", "twoafc", 1.0) is None


def test_prior_ess_warns_when_reference_variance_rises():
    prior = Prior.truncated_normal(4.0, 0.6, 0.0, 8.0)
    with pytest.warns(UserWarning, match="reference posterior variance rose") as caught:
        details = prior_ess(prior, "triangle", n_max=30, return_details=True)
    assert len(caught) == 1
    assert details.non_monotone and not details.capped
    assert details.ess == pytest.approx(24.756793676, abs=1e-8)
    with pytest.warns(UserWarning, match="reference posterior variance rose"):
        capped = prior_ess(prior, "triangle", n_max=10, return_details=True)
    assert capped.non_monotone and capped.capped and capped.ess == 10.0
    assert not prior_ess(Prior.half_normal(), return_details=True).non_monotone


def test_multidimensional_taylor_coefficients_and_splice():
    from sensbayes import psi

    root = math.sqrt(3)
    coefficients = {
        "triangle": (-(1 - 1 / math.pi) / (96 * root), -1 / (72 * math.pi * root)),
        "tetrad": (-11 / 864, -67 / (1620 * math.pi * root)),
        "duotrio": (-1 / (96 * root), -1 / (45 * math.pi * root)),
    }
    points = [
        1e-4,
        2e-3 - 1e-9,
        2e-3,
        2e-3 + 1e-9,
        5e-3 - 1e-9,
        5e-3,
        5e-3 + 1e-9,
        1e-2,
    ]
    for dim in (2, 3):
        for method, expected in coefficients.items():
            assert _small_gain_coeffs(method, dim)[2] == expected[dim - 2]
            gain = [_chance_gain(d, method, dim) for d in points]
            assert np.all(np.diff(gain) > 0)
            assert gain == pytest.approx(
                psi(np.array(points), method, dim) - psi(0, method, dim), abs=2e-14
            )
        for edge in (2e-3, 5e-3):
            ratios = [
                isopower_threshold("triangle", "tetrad", d, dim)
                for d in (edge - 1e-9, edge, edge + 1e-9)
            ]
            assert ratios == pytest.approx([ratios[1]] * 3, abs=1e-8)
    for d in points:
        assert isopower_threshold("triangle", "hexad", d) is None
