"""Local dashboard contracts in both core and dashboard environments."""

import ast
import math
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sensbayes import BayesDiscrimResult, Prior, assurance, discrim_bayes
from sensbayes.dashboard import cli
from sensbayes.dashboard import helpers as h

APP = Path(__file__).parents[1] / "src/sensbayes/dashboard/app.py"


def test_fresh_imports_do_not_load_ui_or_inference_packages():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import warnings
import sensbayes.dashboard
import sensbayes.dashboard.cli
import sensbayes.dashboard.helpers
for name in ('streamlit', 'pymc', 'pytensor', 'nutpie', 'numpyro', 'jax', 'arviz'):
    assert not any(k == name or k.startswith(name + '.') for k in sys.modules), name
""",
        ],
        check=True,
        timeout=30,
    )


def test_bundled_datasets_have_matching_protocol_and_shape():
    datasets = h.bundled_datasets()
    assert [(m, len(d)) for m, d in datasets.values()] == [
        ("triangle", 15),
        ("twoafc", 12),
        ("tetrad", 32),
    ]
    for _, frame in datasets.values():
        groups = ("session_id",) if "session_id" in frame else ()
        pd.testing.assert_frame_equal(
            h.parse_hierarchical_csv(frame.to_csv(index=False), groups),
            frame,
        )


@pytest.mark.parametrize(
    "prior",
    [
        Prior.half_normal(),
        Prior.normal(1e20, 1e10),
        Prior.truncated_normal(1.5, 0.75, 0),
        Prior.uniform(0, 8),
    ],
)
def test_overlay_normalizes_on_effective_support(prior):
    x = np.linspace(0, 8, 4001)
    density = h.prior_density_on_bounds(x, prior, (0, 8))
    assert np.trapezoid(density, x=x) == pytest.approx(1, abs=1e-6)
    if prior.loc == 1e20:
        assert density[-1] / density[0] == pytest.approx(math.exp(8))


@pytest.mark.parametrize(
    "method,counts,tau_prior",
    [
        (
            "anota",
            dict(hits=31, n_a=100, false_alarms=64, n_not_a=110),
            Prior.normal(0, 1.5),
        ),
        ("samediff", dict(data=[0, 250, 1, 310]), Prior.half_normal()),
        ("twoac", dict(data=[110, 9, 160]), Prior.half_normal()),
    ],
)
def test_joint_marginals_match_tier1_fit(method, counts, tau_prior):
    d_prior = Prior.half_normal() if method == "samediff" else Prior.normal()
    fit = discrim_bayes(
        method=method, dprime_prior=d_prior, tau_prior=tau_prior, **counts
    )
    d, tau, pdf = h.compute_2d_joint_surface(
        fit, d_prior, tau_prior, zoom=False, points=401
    )
    marginal = np.trapezoid(pdf, x=tau, axis=0)
    np.testing.assert_allclose(np.trapezoid(marginal, x=d), 1, atol=1e-12)
    # Compare at the fit's quadrature nodes, without interpolation error.
    np.testing.assert_allclose(
        marginal[np.searchsorted(d, fit.d_grid)], fit.d_pdf, atol=5e-4
    )
    assert len(h.make_joint_contour_figure((d, tau, pdf)).data) == 1


def assay_options(**updates):
    return {
        "method": "triangle",
        "criterion": "difference",
        "design_prior": Prior.uniform(0, 8),
        "analysis_prior": Prior.half_normal(),
        "n_min": 10,
        "n_max": 15,
        "target_assurance": 0.6,
        "delta": 0.5,
        "prob_threshold": 0.8,
        "max_hdi_width": 1.2,
        "hdi_prob": 0.95,
        **updates,
    }


@pytest.mark.parametrize("criterion", ["difference", "similarity", "hdi_width"])
def test_assurance_scan_matches_public_result(criterion):
    options = assay_options(criterion=criterion)
    actual = h.compute_assurance_curve(**options)
    expected = assurance(**options)
    assert actual.assurance == pytest.approx(expected.assurance, abs=1e-12)
    assert actual.sample_size == expected.sample_size
    assert actual.reached_target == expected.reached_target
    assert actual.critical_k_range == expected.critical_k_range
    assert len(h.make_assurance_figure(actual, options["target_assurance"]).data) == 1


def test_hd_width_empty_disconnected_and_unreachable():
    options = assay_options(
        criterion="hdi_width", n_min=100, n_max=100, design_prior=1.5
    )
    with pytest.warns(UserWarning, match="disconnected"):
        curve = h.compute_assurance_curve(**options)
    assert (
        curve.critical_k_range is None and curve.qualifying_counts == "Not contiguous"
    )
    options["max_hdi_width"] = 0.001
    curve = h.compute_assurance_curve(**options)
    assert not curve.reached_target and curve.qualifying_counts == "None"


def test_csv_preserves_labels_and_neutralizes_formulas():
    text = "\ufeffcorrect,total,panelist_id,session_id\n1,2,01,NA\n2,2,1,NA\n1,2,NA,NA"
    frame = h.parse_hierarchical_csv(text)
    assert frame["panelist_id"].tolist() == ["01", "1", "NA"]
    with pytest.raises(ValueError, match="session_id"):
        h.parse_hierarchical_csv(text, ("session_id",))
    raw = h.sanitize_csv_for_download(
        pd.DataFrame({"=header": ["=1", " +2", "\t@3", 1, -2]})
    )
    assert all(x in raw for x in ("'=header", "'=1", "' +2", "'\t@3", "-2"))


@pytest.mark.parametrize(
    "text,match",
    [
        ("correct,total,total\n1,2,3", "unique"),
        ("correct,total\n1,2147483648\n0,2", "2147483647"),
        ("correct,total,panelist_id\n1,2, \n0,2,B", "nonblank"),
        ("correct,total\n" + "1,2\n" * 2001, "2000"),
        ("correct,total\n" + "1" * 1_000_001, "1 MB"),
        ("correct,total\n1e0,2\n0,2", "integers"),
        ("correct,total\n2,1\n0,2", "correct"),
    ],
)
def test_invalid_csv(text, match):
    with pytest.raises(ValueError, match=match):
        h.parse_hierarchical_csv(text)


def _execute(code: str) -> dict:
    ast.parse(code)
    scope = {}
    with redirect_stdout(StringIO()):
        exec(code, scope)
    return scope


def test_executes_tab_one_two_and_four_snippets():
    prior = Prior.half_normal()
    options = dict(correct=18, total=30, method="triangle", dprime_prior=prior)
    assert (
        _execute(h.generate_tier1_1d_code(options))["fit"].mean
        == discrim_bayes(**options).mean
    )
    options = dict(method="twoac", data=[2, 2, 6], dprime_prior=prior)
    assert (
        _execute(h.generate_tier1_2d_code(options))["fit"].mean
        == discrim_bayes(**options).mean
    )
    assay = assay_options()
    result = _execute(h.generate_assurance_code(assay))["curve"]
    np.testing.assert_array_equal(
        result.table, h.compute_assurance_curve(**assay).table
    )


def test_executes_both_comparison_modes_and_quotes_tier2_ids():
    prior = Prior.half_normal()
    options = dict(
        methods=["triangle", "twoafc"], true_d=1.5, n=20, prior=prior, hdi_prob=0.95
    )
    generated = _execute(h.generate_compare_code("Protocol efficiency", options))[
        "fits"
    ]
    expected = h.compute_protocol_comparison(**options)
    assert [f.mean for f in generated.values()] == [f.mean for f in expected.values()]
    common = dict(correct=9, total=20, method="triangle")
    code = h.generate_compare_code(
        "Prior sensitivity", {**common, "presets": {"Prior": prior}}
    )
    assert (
        _execute(code)["fits"]["Prior"].mean
        == discrim_bayes(**common, dprime_prior=prior).mean
    )

    csv = 'correct,total,panelist_id\n1,2,"a,b"\n1,3,=NA\n'
    code = h.generate_hierarchical_code(csv, (), {"mu_prior": Prior.normal(0, 1.5)})
    tree = ast.parse(code)
    assert any(
        isinstance(node, ast.Constant) and node.value == csv for node in ast.walk(tree)
    )


def test_cli_routes_flags_without_loading_streamlit(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "_launch", lambda cmd: seen.extend(cmd) or 0)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda _: None)
    assert cli.main([]) == 1
    assert "sensbayes[dashboard]" in capsys.readouterr().err
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda _: object())
    assert cli.main(["--port", "8519", "--no-browser"]) == 0
    assert set(seen) >= {
        "--server.port=8519",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.maxUploadSize=1",
        "--server.showEmailPrompt=false",
        "--client.toolbarMode=minimal",
        "--theme.base=light",
        "--theme.primaryColor=#A34A38",
        "--theme.backgroundColor=#F7F6F2",
        "--theme.secondaryBackgroundColor=#EFECE4",
        "--theme.textColor=#1A2721",
    }
    assert cli.main(["--host", "::1"]) == 0
    assert "--server.address=::1" in seen


def _sample_fit():
    draws = np.linspace(0.75, 1.25, 40).reshape(2, 20)
    return BayesDiscrimResult(
        protocol="triangle",
        engine="numpyro",
        mean=1,
        median=1,
        sd=0.15,
        hdi_95=(0.75, 1.25),
        data={},
        priors={},
        panelist_labels=["01", "NA"],
        diagnostics={
            "divergences": 0,
            "max_rhat": 1.01,
            "min_ess_bulk": 18,
            "min_ess_tail": 19,
        },
        posterior_draws={
            "dprime_pop": draws,
            "dprime_panelist": np.stack([draws, draws + 1], axis=-1),
        },
    )


def test_plot_builders_return_figures():
    prior = Prior.half_normal()
    fit = discrim_bayes(8, 12, dprime_prior=prior)
    assert h.make_posterior_figure(fit, rope=0.5, hdi_prob=0.95, prior=prior).data
    assert h.make_psychometric_figure("triangle").data
    comparison = h.make_comparison_figure({"First": fit, "Second": fit})
    assert len({trace.line.dash for trace in comparison.data}) == 2
    assert len({trace.line.color for trace in comparison.data}) == 2
    summary = _sample_fit().summary(include_panelists=True)
    forest = h.make_forest_figure(summary)
    assert list(forest.data[-1].y) == ["01", "NA"]
    assert forest.layout.xaxis.range[0] == 0
    assert forest.layout.xaxis.range[1] > summary.hdi_high.max()
    assert forest.data[-1].showlegend is False
    empty = h.make_forest_figure(summary.iloc[:0])
    assert tuple(empty.layout.xaxis.range) == (0, 0.1)


def test_apptest_six_tabs_compute_and_inline_errors(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    assert not app.exception and not app.error and not app.warning
    assert [tab.label for tab in app.tabs] == list(h.TAB_TITLES)
    app.number_input(key="one-n").set_value(8).run()
    assert app.number_input(key="one-k").value == 8
    app.number_input(key="assurance-max").set_value(12)
    app.button(key="assurance-compute").click().run()
    assert not app.exception and not app.error and not app.warning
    assert app.session_state["assurance-result"][1].sample_size in (10, 11, 12)
    app.number_input(key="assurance-max").set_value(5)
    app.button(key="assurance-compute").click().run()
    assert not app.exception and app.error


def test_apptest_fit_metadata_and_snippet_stay_frozen(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    import sensbayes

    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )
    calls = []

    def fit(*args, **kwargs):
        calls.append(kwargs)
        return _sample_fit()

    monkeypatch.setattr(sensbayes, "hierarchical_discrim", fit)
    app = app_test.from_file(str(APP), default_timeout=60).run()
    app.button(key="tier2-run").click().run()
    assert not app.exception and not app.error and not app.warning
    snippet = next(
        code.value for code in app.code if "hierarchical_discrim" in code.value
    )
    assert app.session_state["tier2-fit"].options["mu_prior"] == Prior.normal(0, 1.5)
    app.selectbox(key="tier2-dataset").set_value("chance_level").run()
    assert len(calls) == 1 and not app.exception and not app.error and app.warning
    assert app.selectbox(key="tier2-method").value == "twoafc"
    assert snippet == next(
        code.value for code in app.code if "hierarchical_discrim" in code.value
    )


@pytest.mark.parametrize("n_max", [10, 15])
@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("delta", 0, "delta"),
        ("delta", -1, "delta"),
        ("delta", math.inf, "delta"),
        ("prob_threshold", 1, "prob_threshold"),
        ("max_hdi_width", -0.001, "max_hdi_width"),
        ("hdi_prob", math.nan, "hdi_prob"),
        ("target_assurance", 0, "assurance target"),
        ("design_prior", -1, "nonnegative"),
        ("design_prior", math.inf, "nonnegative"),
        ("design_prior", Prior.uniform(9, 10), "empty intersection"),
    ],
)
def test_assurance_validates_before_evaluating_any_sample_size(
    n_max, key, value, match
):
    options = assay_options(criterion="hdi_width", n_max=n_max, max_hdi_width=0.001)
    options[key] = value
    with pytest.raises(ValueError, match=match):
        h.compute_assurance_curve(**options)


def test_narrow_prior_overlay_and_large_count_zoom_grid():
    prior = Prior.normal(1.01, 0.001)
    fit = discrim_bayes(18, 30, dprime_prior=prior)
    trace = h.make_posterior_figure(fit, rope=0.5, hdi_prob=0.95, prior=prior).data[-1]
    assert trace.x[np.argmax(trace.y)] == pytest.approx(1.01)
    assert max(trace.y) == pytest.approx(1 / (0.001 * math.sqrt(2 * math.pi)))
    assert np.trapezoid(trace.y, x=trace.x) == pytest.approx(1, abs=5e-5)

    fit = discrim_bayes(method="twoac", data=[4000, 1, 9000])
    d, tau, joint = h.compute_2d_joint_surface(
        fit, Prior.half_normal(), Prior.half_normal(2), zoom=True
    )
    assert fit.tau_summary is not None
    tau_sd = fit.tau_summary["sd"]
    assert np.ptp(tau) < 9 * tau_sd
    assert max(np.diff(tau)) < tau_sd / 10
    marginal = np.trapezoid(joint, x=tau, axis=0)
    expected = np.interp(d, fit.d_grid, fit.d_pdf)
    expected /= np.trapezoid(expected, x=d)
    assert np.trapezoid(marginal, x=d) == pytest.approx(1, abs=1e-12)
    assert np.trapezoid(abs(marginal - expected), x=d) < 0.015


@pytest.mark.parametrize("location", [-100, 108])
def test_steep_boundary_prior_plot_preserves_area(location):
    prior = Prior.truncated_normal(location, 0.01, 0, 8)
    fit = discrim_bayes(18, 30, dprime_prior=prior)
    trace = h.make_posterior_figure(fit, rope=0.5, hdi_prob=0.95, prior=prior).data[-1]
    assert trace.x[np.argmax(trace.y)] == (0 if location < 0 else 8)
    assert np.trapezoid(trace.y, x=trace.x) == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("linebreak", ["\r", "\n", "\r\n"])
@pytest.mark.parametrize(
    "group", ["panelist_id", "session_id", "batch_id", "product_pair"]
)
def test_csv_rejects_line_breaks_even_in_disabled_ids(linebreak, group):
    text = f'correct,total,{group}\r\n1,2,"P{linebreak}1"\r\n1,3,P2\r\n'
    with pytest.raises(ValueError, match=f"{group} cannot contain line breaks"):
        h.parse_hierarchical_csv(text)


def test_download_round_trip_neutralizes_formulas_and_controls():
    cells = ["=1", "+1", "-1", "@1", "\t1", "\r1", "\n1", "  =1", "safe"]
    frame = pd.DataFrame({"correct": 1, "total": 2, "comment": cells})
    downloaded = h.sanitize_csv_for_download(frame)
    restored = h.parse_hierarchical_csv(downloaded)
    assert restored["comment"].tolist() == ["'" + cell for cell in cells[:-1]] + [
        "safe"
    ]


def test_snippets_reproduce_selected_rope_probabilities():
    delta = 0.83
    for args, generate in (
        (dict(correct=18, total=30), h.generate_tier1_1d_code),
        (
            dict(method="anota", hits=10, n_a=20, false_alarms=4, n_not_a=20),
            h.generate_tier1_2d_code,
        ),
    ):
        values = _execute(generate(args, delta=delta))
        estimate = discrim_bayes(**args)
        assert values["delta"] == delta
        assert list(values["probabilities"].values()) == [
            estimate.prob_different(delta),
            estimate.prob_similar(delta),
        ]

    for mode, options in (
        (
            "Prior sensitivity",
            dict(
                correct=18,
                total=30,
                hdi_prob=0.91,
                presets={"Default": Prior.half_normal()},
            ),
        ),
        (
            "Protocol efficiency",
            dict(
                methods=["triangle"],
                true_d=1.5,
                n=20,
                prior=Prior.half_normal(),
                hdi_prob=0.91,
            ),
        ),
    ):
        values = _execute(h.generate_compare_code(mode, options, delta=delta))
        pd.testing.assert_frame_equal(
            values["summary"], h.comparison_table(values["fits"], delta, 0.91)
        )


@pytest.mark.parametrize("draws", [[1.0], [1.0, 1.0], [math.inf, math.nan]])
def test_apptest_degenerate_density_preserves_results_and_sampling_warnings(
    monkeypatch, draws
):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    import sensbayes

    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )

    def fit(*args, **kwargs):
        warnings.warn("Mock convergence warning", UserWarning, stacklevel=2)
        result = _sample_fit()
        result.posterior_draws = {
            "dprime_pop": np.array([draws]),
            "dprime_panelist": np.ones((1, len(draws), 2)),
        }
        result.diagnostics["max_rhat"] = 1.014
        return result

    monkeypatch.setattr(sensbayes, "hierarchical_discrim", fit)
    app = app_test.from_file(str(APP), default_timeout=60).run()
    app.button(key="tier2-run").click().run()
    for _ in range(2):
        assert not app.exception and not app.error
        assert any("finite, varying draws" in item.value for item in app.info)
        assert [item.value for item in app.warning] == ["Mock convergence warning"]
        assert any(item.value == "1.0140" for item in app.metric)
        assert any("hierarchical_discrim" in item.value for item in app.code)
        assert any("dprime_pop" in frame.value.index for frame in app.table)
        assert app.get("download_button")
        app.run()


def test_apptest_numeric_table_and_random_effect_defaults(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from sensbayes.dashboard.app import _display_table

    frame = pd.DataFrame(
        {
            "count": [2, 3],
            "mean": [1.7255916435323302, 2.718281828],
            "median": pd.Series([1.7255916435323302, pd.NA], dtype="Float64"),
        }
    )
    display = _display_table(frame)
    assert display["count"].tolist() == [2, 3]
    assert display["mean"].tolist() == [1.7256, 2.7183]
    assert display["median"].tolist() == ["1.7256", "—"]
    assert frame.loc[0, "median"] == 1.7255916435323302

    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )
    app = app_test.from_file(str(APP), default_timeout=60).run()
    groups = "tier2-groups"
    assert not any(w.key == groups for w in app.multiselect)
    app.selectbox(key="tier2-dataset").set_value("high_heterogeneity").run()
    assert app.multiselect(key=groups).value == ["session_id"]
    app.multiselect(key=groups).set_value([]).run()
    assert app.multiselect(key=groups).value == []
    app.selectbox(key="tier2-dataset").set_value("Upload or paste CSV").run()
    assert not any(w.key == groups for w in app.multiselect)
    csv = "correct,total,panelist_id,session_id,batch_id\n1,2,A,S1,B1\n1,2,B,S2,B2"
    app.text_area(key="tier2-paste").set_value(csv).run()
    assert app.multiselect(key=groups).value == ["session_id"]
    app.multiselect(key=groups).set_value(["batch_id"]).run()
    app.run()
    assert app.multiselect(key=groups).value == ["batch_id"]
    app.text_area(key="tier2-paste").set_value(csv.replace("1,2,A", "2,2,A")).run()
    assert app.multiselect(key=groups).value == ["session_id"]
    app.selectbox(key="tier2-dataset").set_value("chance_level").run()
    assert not any(w.key == groups for w in app.multiselect)
    assert not app.exception and not app.error and not app.warning


# sensR 1.5-5, 24/30, delta=1, 95% two-sided exact interval.
FREQUENTIST_FIXTURES = [
    (
        "triangle",
        3.12858498149695,
        2.04854674880186,
        4.32892994725789,
        2.09016058934568e-7,
        0.999996275120532,
    ),
    (
        "tetrad",
        2.09459007386623,
        1.4105239339364,
        2.80822990029956,
        2.09016058934568e-7,
        0.999874128544528,
    ),
    (
        "twoafc",
        1.19023216289999,
        0.411015275147244,
        2.01469761847789,
        0.000715453177690508,
        0.759411364289969,
    ),
    (
        "threeafc",
        1.65241292197652,
        0.933629222898761,
        2.41886413736109,
        2.09016058934568e-7,
        0.984961074242926,
    ),
    (
        "duotrio",
        2.3548600648215,
        1.20539758451901,
        3.57482511138046,
        0.000715453177690508,
        0.996734378074633,
    ),
    (
        "hexad",
        2.5720109728584,
        1.97380376059348,
        3.22480545750442,
        3.24154016020001e-19,
        0.999999999886941,
    ),
]


@pytest.mark.parametrize(
    ("method", "estimate", "low", "high", "diff", "sim"), FREQUENTIST_FIXTURES
)
def test_frequentist_oracle_fixture(method, estimate, low, high, diff, sim):
    result = h.compute_frequentist_1d(24, 30, method)
    assert (result.d_prime, result.lower, result.upper) == pytest.approx(
        (estimate, low, high),
        abs=1e-6,
    )
    assert (result.p_diff, result.p_sim) == pytest.approx((diff, sim), abs=1e-10)


@pytest.mark.parametrize(
    (
        "label",
        "diff",
        "estimate",
        "interval",
        "sim",
        "bayes",
        "mean",
        "credible",
        "similar",
        "other",
    ),
    [
        (
            "Small panel",
            "p = 0.28",
            "0.88",
            "0.00 to 1.94",
            "p = 0.50",
            "30%",
            "0.75",
            "0.00 to 1.55",
            "70%",
            "15% to 35%",
        ),
        (
            "Clear difference",
            "p < 0.001",
            "3.13",
            "2.05 to 4.33",
            "p ≈ 1",
            ">99.9%",
            "2.84",
            "1.91 to 3.78",
            "<0.1%",
            "99.7% to >99.9%",
        ),
        (
            "Large panel",
            "p = 0.0031",
            "0.69",
            "0.36 to 0.92",
            "p = 0.0031",
            "0.2%",
            "0.64",
            "0.31 to 0.93",
            "99.8%",
            "0.1% to 0.2%",
        ),
        (
            "All correct",
            "p < 0.001",
            "∞",
            "2.46 to ∞",
            "p ≈ 1",
            "99.8%",
            "3.47",
            "1.82 to 5.21",
            "0.2%",
            "89% to >99.9% (d′ 1.81 to 4.59)",
        ),
        (
            "Below chance",
            "p ≈ 1",
            "0.00",
            "0.00 to 0.00",
            "p = 0.0023",
            "3%",
            "0.38",
            "0.00 to 0.93",
            "97%",
            "2% to 4%",
        ),
    ],
)
def test_compare_exact_preset_display(
    label, diff, estimate, interval, sim, bayes, mean, credible, similar, other
):
    k, n = h.COMPARE_PRESETS[label]
    freq = h.compute_frequentist_1d(k, n)
    fit = discrim_bayes(k, n)
    assert h.format_pvalue(freq.p_diff) == diff
    assert h.format_dprime(freq.d_prime) == estimate
    assert h.format_interval(freq.lower, freq.upper) == interval
    assert h.format_pvalue(freq.p_sim) == sim
    assert h.format_percent(fit.prob_different(1)) == bayes
    assert h.format_dprime(fit.mean) == mean
    assert h.format_interval(*fit.hdi()) == credible
    assert h.format_percent(fit.prob_similar(1)) == similar
    assert h.compute_prior_sensitivity_range(k, n, "triangle", 1) == other


def test_frequentist_boundaries_and_rounding():
    from scipy.stats import binom

    from sensbayes.surrogates import log1m_psi, psi

    result = h.compute_frequentist_1d(9999, 10_000, delta=15)
    assert 8 < result.d_prime < result.upper < math.inf
    assert result.p_sim == pytest.approx(binom.cdf(9999, 10_000, psi(15, "triangle")))
    for method in h.PROTOCOLS_1D_LABELS:
        p = math.nextafter(1, 0)
        x = h.psi_inv(p, method)
        assert 8 < x < math.inf
        assert float(log1m_psi(x, method)) == pytest.approx(math.log1p(-p), abs=1e-9)
    unsigned = h.compute_frequentist_1d(np.uint8(0), np.uint8(5))
    assert unsigned == h.compute_frequentist_1d(0, 5)
    assert unsigned.p_diff == 1
    assert h.compute_frequentist_1d(0, 5, "twoafc", delta=100).p_sim == 0
    assert h.compute_frequentist_1d(5, 5, "twoafc", delta=100).p_sim == 1
    for delta in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite"):
            h.compute_frequentist_1d(1, 3, delta=delta)
    assert h.format_percent(0.0005) == "0.1%"
    assert h.format_pvalue(0.125) == "p = 0.13"
    assert h.format_pvalue(0.00996) == "p = 0.010"
    assert h.format_pvalue(0.996) == "p ≈ 1"
    assert h.format_dprime(1.005) == "1.01"
    assert [h.format_interval_level(x) for x in (0.95, 0.995, 0.999)] == [
        "95%",
        "99.5%",
        "99.9%",
    ]


@pytest.mark.parametrize(
    ("k", "pval", "lower", "upper", "prob", "expected"),
    [
        (
            30,
            0.01,
            2.0,
            math.inf,
            0.99,
            "Every answer was correct, so the standard estimate is infinite. "
            "The Bayesian one is finite, but the prior largely sets its size.",
        ),
        (
            12,
            0.5,
            0.0,
            0.0,
            0.03,
            "This result is worse than guessing. The standard interval collapses "
            "to zero, which looks like certainty. "
            "The Bayesian 99.5% interval still reaches 0.93.",
        ),
        (
            12,
            0.02,
            0.1,
            2.0,
            0.97,
            "Both point to a difference, and it is very likely big enough to matter.",
        ),
        (
            12,
            0.02,
            0.1,
            2.0,
            0.02,
            "Significant, but the chance it is too small to matter is 98%.",
        ),
        (
            12,
            0.02,
            0.1,
            2.0,
            0.42,
            "There is a difference. The chance it is big enough to matter is 42%.",
        ),
        (
            12,
            0.2,
            0.1,
            2.0,
            0.02,
            "Not significant, and the chance any difference is too small "
            "to matter is 98%.",
        ),
        (
            12,
            0.2,
            0.1,
            2.0,
            0.97,
            "Not significant, but the prior and data together favour a difference. "
            "Check the prior.",
        ),
        (
            12,
            0.2,
            0.1,
            2.0,
            0.08,
            "Not significant does not mean the products are the same. "
            "The chance of a difference that matters is still 8%.",
        ),
    ],
)
def test_verbatim_compare_takeaways(k, pval, lower, upper, prob, expected):
    freq = h.FrequentistResult(0, lower, upper, pval, 0.1)
    line = h.compare_takeaway(k, 30, freq, prob, 0.93, 0.995)
    assert line == expected
    assert len(line.split()) <= 30


def test_other_verbatim_takeaways():
    assert h.two_dimensional_takeaway("anota", 0.5, 0.08) == (
        "The chance d′ exceeds 0.50 is 8%."
    )
    assert h.two_dimensional_takeaway("samediff", 0.5, 0.08) == (
        "The chance the difference is big enough to matter is 8%."
    )
    assert h.prior_takeaway([0.16, 0.16]) == (
        "Across these priors, the chance of a difference that matters is 16%."
    )
    assert h.prior_takeaway([0.15, 0.35]) == (
        "Across these priors, the chance of a difference that matters "
        "runs from 15% to 35%."
    )
    assert h.protocol_takeaway("Triangle", 1) == (
        "At a true d′ of 1.00, Triangle gives the narrowest interval."
    )
    opts = assay_options(
        method="twoafc",
        n_min=1,
        n_max=1,
        design_prior=1.19,
        target_assurance=0.8,
        prob_threshold=0.8,
    )
    curve = h.compute_assurance_curve(**opts)
    assert curve.assurance == pytest.approx(0.799954, abs=1e-6)
    assert h.sample_size_takeaway(1, curve.assurance, 0.8, False) == (
        "At 1 trials, the chance of success is just below the 80% target."
    )
    assert h.sample_size_takeaway(40, 0.796, 0.8, False) == (
        "At 40 trials, the chance of success is 79.6%, short of the 80.0% target."
    )
    assert h.sample_size_takeaway(50, 0.8, 0.8, True) == (
        "Use 50 trials. The chance of success is 80%, meeting the 80% target."
    )
    assert h.panel_takeaway(_sample_fit()) == (
        "Estimated population median d′ is 1.00 (95% interval 0.75 to 1.24)."
    )


def _wcag_contrast(fg: str, bg: str) -> float:
    def lum(hex_color: str) -> float:
        rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_compare_plot_and_executed_snippet():
    options = dict(
        correct=10, total=10, method="triangle", dprime_prior=Prior.uniform(0, 1)
    )
    fit = discrim_bayes(**options)
    freq = h.compute_frequentist_1d(10, 10)
    figure = h.make_compare_figure(freq, fit, 1, 0.95)
    assert figure.layout.xaxis.range[0] == 0
    assert figure.layout.xaxis.range[1] > freq.lower > 2
    assert any(item.text == "→" for item in figure.layout.annotations)
    below = h.make_compare_figure(
        h.compute_frequentist_1d(2, 20), discrim_bayes(2, 20), 0.01, 0.95
    )
    marker = next(trace for trace in below.data if trace.name == "Frequentist estimate")
    assert marker.x[0] == below.layout.xaxis.range[0] == 0
    assert marker.cliponaxis is False
    assert (
        next(a for a in below.layout.annotations if a.text == "matters").xanchor
        == "left"
    )
    right = h.make_posterior_figure(fit, rope=1, hdi_prob=0.95)
    assert right.layout.xaxis.range[1] == 1
    assert (
        next(a for a in right.layout.annotations if a.text == "matters").xanchor
        == "right"
    )
    peak = max(
        next(trace.y for trace in below.data if trace.name == "Bayesian density")
    )
    label = next(a for a in below.layout.annotations if a.text == "Bayesian density")
    lane = next(
        trace.y[0] for trace in below.data if trace.name == "Frequentist interval"
    )
    freq_label = next(
        a for a in below.layout.annotations if a.text == "Frequentist interval"
    )
    assert freq_label.font.color == h.MUTED
    assert _wcag_contrast(freq_label.font.color, h.PAGE) >= 4.5
    assert _wcag_contrast(label.font.color, h.PAGE) >= 4.5
    assert peak < label.y < lane
    assert figure.layout.font.size >= 12
    payload = figure.to_json()
    for banned in ("ROPE", "HDI", "d_prime", "Prior on fit bounds"):
        assert banned not in payload
    result = _execute(h.generate_compare_tab_code(options, delta=1, hdi_prob=0.95))
    pd.testing.assert_frame_equal(
        result["comparison"], h.compare_table(freq, fit, 1, 0.95)
    )
    assert result["other_priors"] == h.compute_prior_sensitivity_range(
        10, 10, "triangle", 1
    )


def test_apptest_compare_presets_and_goal_conditional_controls(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    assert not app.exception and not app.error and not app.warning
    assert app.session_state["one-preset"] == "Small panel"
    assert any(metric.value == "p = 0.28" for metric in app.metric)
    assert not app.session_state["assurance-result"][1].table.empty
    assert not any(button.key == "tier2-run" for button in app.button)
    assert not any(widget.key == "tier2-method" for widget in app.selectbox)
    assert not any(widget.key == "tier2-groups" for widget in app.multiselect)
    assert any(
        "Install a sampler to fit this model." == item.value for item in app.markdown
    )
    assert any('pip install "sensbayes[bayes]"' in code.value for code in app.code)
    app.button(key="preset-All correct").click().run()
    assert app.number_input(key="one-k").value == 10
    assert any(metric.value == "99.8%" for metric in app.metric)
    app.number_input(key="one-k").set_value(8).run()
    assert app.session_state["one-preset"] is None
    app.selectbox(key="assurance-criterion").set_value("hdi_width").run()
    assert not any(w.key == "assurance-rope" for w in app.number_input)
    assert app.number_input(key="assurance-width").value == 1.2
    app.checkbox(key="assurance-design").check().run()
    assert not any(w.key == "assurance-d" for w in app.number_input)
    assert not app.exception and not app.error


def test_sample_size_reports_where_to_change_the_minimum():
    with pytest.raises(ValueError) as error:
        h.compute_assurance_curve(**assay_options(n_min=12, n_max=8))
    assert str(error.value) == (
        "Maximum n must be at least the minimum n (12), which is set in Details."
    )


def test_apptest_default_analysis_and_support_warning(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    assert app.selectbox(key="two-method").value == "anota"
    for key, expected in (
        ("na", 20),
        ("hits", 16),
        ("nb", 20),
        ("fa", 3),
        ("rope", 1.0),
    ):
        assert app.number_input(key=f"two-{key}").value == expected
    fit = discrim_bayes(method="anota", hits=16, n_a=20, false_alarms=3, n_not_a=20)
    expected_two = h.two_dimensional_takeaway("anota", 1.0, fit.prob_different(1.0))
    assert any(item.value == f"**{expected_two}**" for item in app.markdown)
    assert app.selectbox(key="compare-method").value == "triangle"
    for key, expected in (("n", 30), ("k", 12), ("rope", 1.0)):
        assert app.number_input(key=f"compare-{key}").value == expected
    expected_priors = (
        "Across these priors, the chance of a difference that matters "
        "runs from 15% to 35%."
    )
    assert any(item.value == f"**{expected_priors}**" for item in app.markdown)
    app.selectbox(key="one-prior").select("Uniform").run()
    app.number_input(key="one-prior-lo").set_value(2.0)
    app.number_input(key="one-prior-hi").set_value(4.0).run()
    assert not app.exception and not app.error
    warnings = [item.value for item in app.warning]
    assert len(warnings) == 1
    assert "d′" in warnings[0] and "d_prime" not in warnings[0]


@pytest.mark.parametrize(
    "protocol, criterion, delta, expected, oracle",
    [
        (
            "triangle",
            "difference",
            0.5,
            1.5,
            (
                0.33392892575924815,
                0.45590674872370834,
                0.82003512204852558,
                0.9549556843928606,
            ),
        ),
        (
            "triangle",
            "similarity",
            1.5,
            0.25,
            (
                0.2648682479623537,
                0.55843956468618683,
                0.87357111613352256,
                0.98016213540518593,
            ),
        ),
        (
            "tetrad",
            "difference",
            0.5,
            1.5,
            (
                0.58803259771170158,
                0.85026921661990607,
                0.99789835860970599,
                0.99998459343145596,
            ),
        ),
        (
            "tetrad",
            "similarity",
            1.5,
            0.25,
            (
                0.80069611297546273,
                0.94240417509716101,
                0.99983654090185681,
                0.99999945071120544,
            ),
        ),
        (
            "twoafc",
            "difference",
            0.5,
            1.5,
            (
                0.54628525471660194,
                0.86817913958207638,
                0.99792839730709215,
                0.99997459975792724,
            ),
        ),
        (
            "twoafc",
            "similarity",
            1.5,
            0.25,
            (
                0.81097058619613549,
                0.9498963041296733,
                0.99994935118968908,
                0.99999990469484934,
            ),
        ),
        (
            "threeafc",
            "difference",
            0.5,
            1.5,
            (
                0.6342013816055585,
                0.92820238201570615,
                0.99976210207855354,
                0.99999954508429745,
            ),
        ),
        (
            "threeafc",
            "similarity",
            1.5,
            0.25,
            (
                0.89874218042068232,
                0.98991333721927366,
                0.99999908900266776,
                0.99999999992510802,
            ),
        ),
        (
            "duotrio",
            "difference",
            0.5,
            1.5,
            (
                0.27205452874684721,
                0.4171079620815098,
                0.76296775324104416,
                0.9141224717353198,
            ),
        ),
        (
            "duotrio",
            "similarity",
            1.5,
            0.25,
            (
                0.29780197895128874,
                0.54738850820526364,
                0.87758620288106604,
                0.96373219444006974,
            ),
        ),
        (
            "hexad",
            "difference",
            0.5,
            1.5,
            (
                0.828476111389291,
                0.95828840052991415,
                0.99997131563655972,
                0.99999996237284006,
            ),
        ),
        (
            "hexad",
            "similarity",
            1.5,
            0.25,
            (
                0.88904704968172599,
                0.99591548762654358,
                0.99999991920229936,
                0.99999999999979483,
            ),
        ),
    ],
)
def test_power_matches_pinned_sensr_exact(protocol, criterion, delta, expected, oracle):
    # sensR 1.5-5, discrimPwr(statistic="exact"), using shipped Psi on [0, 8].
    table = h.compute_frequentist_power_curve(
        method=protocol,
        criterion=criterion,
        design_prior=expected,
        n_min=10,
        n_max=120,
        delta=delta,
        prob_threshold=0.95,
    )
    assert table.loc[[17, 30, 76, 120], "Frequentist"].tolist() == pytest.approx(
        oracle, abs=1e-10
    )
    assert (table["Frequentist boundary"] <= 1 - 0.95).all()


def _size_fixture(**kwargs):
    return assay_options(
        **{
            "n_min": 10,
            "n_max": 120,
            "target_assurance": 0.8,
            "delta": 0.5,
            "design_prior": 1.5,
            "prob_threshold": 0.95,
            **kwargs,
        }
    )


def test_comparison_default_boundary_risks_and_executable_snippet():
    options = _size_fixture()
    result = h.compute_sample_size_comparison(**options)
    assert result.bayesian.n == 99
    assert result.frequentist is not None and result.frequentist.n == 76
    assert h.comparison_takeaway(result, **options) == (
        "Bayesian needs 99 trials vs. 76 Frequentist (23 more) to hold 80% through 120."
    )
    table = h.sample_size_table(result, 10, 120, 0.8)
    assert table["Wrong call if d′ = δ"].tolist() == ["2%", "4%"]
    assert result.table.loc[76, "Frequentist"] == pytest.approx(0.82003512204852558)
    assert [trace.name for trace in h.make_sample_size_figure(result, 0.8).data] == [
        "Bayesian",
        "Frequentist",
        "Target",
    ]
    actual = _execute(h.generate_sample_size_code(options))["comparison"]
    pd.testing.assert_frame_equal(actual.table, result.table)


def test_stable_scan_final_dip_and_tie_safe_table():
    scan = h.stable_scan
    assert scan([2, 3, 4, 5], [0.8, 0.79, 0.8, 0.81], 0.8).n == 4
    assert scan([2, 3, 4, 5], [0.8, 0.79, 0.8, 0.79999], 0.8) == h.ScanEndpoint(
        5, 0.79999, False, True
    )
    assert scan([2, 3, 4, 5], [0.1, 0.3, 0.3, 0.2], 0.8).n == 3
    opts = _size_fixture(n_min=2, n_max=5)
    b = scan([2, 3, 4, 5], [0.71, 0.8, 0.79, 0.79999], 0.8)
    f = scan([2, 3, 4, 5], [0.68, 0.70, 0.75, 0.746], 0.8)
    table = pd.DataFrame(
        {"Bayesian boundary": [0.04, 0.05], "Frequentist boundary": [0.04, 0.0]},
        index=[4, 5],
    )
    result = h.SampleSizeComparison(table, b, f, 1.5, 1, 0.2)
    assert h.comparison_takeaway(result, **opts) == (
        "Bayesian dips to just below 80% at 5 and Frequentist reaches only 75% "
        "by 5, short of 80%."
    )
    rows = h.sample_size_table(result, 2, 5, 0.8)
    assert rows["Chance at n"].tolist() == ["just below 80% (n = 5)", "75% (n = 4)"]
    assert rows["Trials needed"].tolist() == ["Dips below 80% at 5", "Not reached by 5"]


def test_sample_size_empty_rejection_wrong_side_saturation_and_uncertain_design():
    for goal, sentinel in (("difference", 2), ("similarity", -1)):
        freq = h.compute_frequentist_power_curve(
            method="twoafc",
            criterion=goal,
            design_prior=0.5,
            n_min=1,
            n_max=1,
            delta=0.5,
            prob_threshold=0.999,
        )
        assert freq.iloc[0].tolist() == [0, 0, sentinel]
    opts = _size_fixture(n_max=20, design_prior=0.5)
    result = h.compute_sample_size_comparison(**opts)
    assert "equal to the 0.50 limit" in h.comparison_takeaway(result, **opts)
    opts["analysis_prior"] = Prior.uniform(1, 2)
    result = h.compute_sample_size_comparison(**opts)
    assert h.comparison_takeaway(result, **opts).startswith(
        "The analysis prior is already"
    )
    opts = _size_fixture(n_max=20, design_prior=Prior.uniform(0, 1e20))
    result = h.compute_sample_size_comparison(**opts)
    assert result.design_mean == pytest.approx(4)
    assert result.design_side == pytest.approx(0.9375)
    saturated = h.compute_frequentist_power_curve(
        method="hexad",
        criterion="difference",
        design_prior=1000.0,
        n_min=50,
        n_max=50,
        delta=0.5,
        prob_threshold=0.95,
    )
    assert saturated.iloc[0]["Frequentist"] == 1


def test_history_csv_strict_sample_and_limits():
    rows = h.parse_historical_csv(h.HISTORY_SAMPLE_CSV)
    assert len(rows) == 6 and {row[2] for row in rows} == {
        "triangle",
        "tetrad",
        "twoafc",
    }
    assert h.parse_historical_csv(
        '\ufeff"correct",total,"protocol"\r\n0,2147483647,"2-AFC"\r\n'.encode()
    ) == ((0, 2147483647, "twoafc"),)
    for invalid in (
        b"\xff",
        "total,correct,protocol\n12,1,Tetrad",
        "correct,total,protocol,protocol\n0,1,Tetrad,Tetrad",
        "correct,total,protocol\n0,1,Tetrad,",
        "correct,total,protocol\n0,1,Tetrad\r",
        'correct,total,protocol\n0,1,"Tet\nrad"',
        "correct,total,protocol\n=1,2,triangle",
        "correct,total,protocol\n0,2,+triangle",
        "correct,total,protocol\n0,2147483648,triangle",
        "correct,total,protocol\n0,1,samediff",
        "correct,total,protocol\n" + "0,2,hexad\n" * 501,
        "a" * 1_000_001,
    ):
        with pytest.raises(ValueError):
            h.parse_historical_csv(invalid)


def test_history_copy_styles_cache_and_reproducibility():
    studies = h.HISTORY_PRESETS["Consistent category"]
    history, messages = h.fit_dashboard_history(studies, 0.2)
    revised, revised_messages = h.fit_dashboard_history(studies, 0.35)
    base, _ = h.fit_dashboard_history(studies, 0)
    assert history.map_prior is revised.map_prior is base.prior
    assert revised.robust_weight == 0.35 and revised_messages == messages
    conflict_studies = h.HISTORY_PRESETS["Prior conflict"]
    with ThreadPoolExecutor(max_workers=2) as sessions:
        futures = (
            sessions.submit(h.fit_dashboard_history, studies, 0.4),
            sessions.submit(h.fit_dashboard_history, conflict_studies, 0.35),
        )
        assert futures[0].result()[1] == messages
        assert futures[1].result()[1] == ()
    assert messages and "l1_error" in messages[0]
    priors = dict(
        zip(
            h.HISTORY_MODELS,
            (Prior.half_normal(), history.prior, history.map_prior),
            strict=True,
        )
    )
    fits = {
        name: discrim_bayes(16, 31, method="tetrad", dprime_prior=prior)
        for name, prior in priors.items()
    }
    conflict = history.evaluate_conflict(16, 31)
    take = h.history_takeaway(fits, conflict, 1.5, 0.95)
    assert take.startswith("No conflict with past tests.")
    table = h.history_table(fits, conflict, 1.5, 0.95)
    assert table.index.tolist() == list(h.HISTORY_MODELS)
    assert table["Weight on history"].tolist() == ["—", "87%", "100%"]
    assert [trace.line.dash for trace in h.make_history_figure(fits, 1.5).data] == [
        "solid",
        "dash",
        "dot",
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Historical mixture l1_error")
        replay = _execute(
            h.generate_history_code(studies, 0.2, 16, 31, "tetrad", 1.5, 0.95)
        )
    assert replay["history"].prior == history.prior
    assert replay["conflict"] == conflict


def test_apptest_history_csv_conflict_and_cross_tab_selection(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    assert app.number_input(key="assurance-max").value == 120
    app.radio(key="compare-mode").set_value("Use past tests").run()
    assert not app.exception and not app.error and not app.warning
    assert any("No conflict with past tests." in item.value for item in app.markdown)
    app.number_input(key="hist_k").set_value(27).run()
    assert any("Mild tension" in item.value for item in app.caption)
    app.number_input(key="hist_k").set_value(28).run()
    assert any("Strong conflict" in item.value for item in app.caption)
    app.slider(key="hist_safeguard").set_value(0.0).run()
    assert any("safeguard is off" in item.value for item in app.markdown)
    app.selectbox(key="hist_preset").set_value("Prior conflict").run()
    assert not app.warning
    assert app.number_input(key="hist_k").value == 16
    app.selectbox(key="hist_preset").set_value("Your data").run()
    assert any(item.label == "Edit past tests (6)" for item in app.expander)
    prior_key = "assurance-analysis-prior"
    assert "Your past tests" in app.selectbox(key=prior_key).options
    app.selectbox(key=prior_key).set_value("Your past tests").run()
    assert any(
        item.value == "Sample past tests. Replace them with your own CSV."
        for item in app.caption
    )
    app.number_input(key="assurance-max").set_value(15).run()
    app.button(key="assurance-compute").click().run()
    original = app.session_state["assurance-result"][0]["analysis_prior"]
    assert original.from_history
    app.text_area(key="hist_paste").set_value("bad,csv").run()
    assert app.error and not any("Weight on history" in str(t.value) for t in app.table)
    csv = h.HISTORY_SAMPLE_CSV.replace("12,30,Triangle", "13,30,Triangle")
    app.text_area(key="hist_paste").set_value(csv).run()
    assert not app.error and not app.exception
    assert app.selectbox(key=prior_key).value == "Your past tests"
    app.button(key="assurance-compute").click().run()
    assert app.selectbox(key=prior_key).value == "Your past tests"
    updated = app.session_state["assurance-result"][0]["analysis_prior"]
    assert updated.from_history and updated != original
    assert not any(
        item.value == "Sample past tests. Replace them with your own CSV."
        for item in app.caption
    )
    app.number_input(key="hist_k").set_value(17).run()
    app.selectbox(key="hist_preset").set_value("Consistent category").run()
    app.selectbox(key="hist_preset").set_value("Your data").run()
    assert app.text_area(key="hist_paste").value == csv
    assert app.number_input(key="hist_k").value == 17


@pytest.mark.parametrize(
    "b, f, design, side, expected",
    (
        (
            (12, 0.81, True, False),
            (12, 0.82, True, False),
            1.5,
            1,
            "Both approaches need 12 trials to stay at or above 80% through 20.",
        ),
        (
            (10, 0.81, True, False),
            (12, 0.82, True, False),
            1.5,
            1,
            "Bayesian needs 10 or fewer trials vs. 12 Frequentist "
            "to hold 80% through 20.",
        ),
        (
            (12, 0.81, True, False),
            (15, 0.82, True, False),
            1.5,
            1,
            "Bayesian needs 12 trials vs. 15 Frequentist (3 fewer) "
            "to hold 80% through 20.",
        ),
        (
            (12, 0.81, True, False),
            (19, 0.72, False, False),
            1.5,
            1,
            "Bayesian holds 80% from 12 through 20 trials; "
            "Frequentist reaches only 72% by 20.",
        ),
        (
            (20, 0.78, False, True),
            (12, 0.82, True, False),
            1.5,
            1,
            "Frequentist holds 80% from 12 through 20 trials; "
            "Bayesian dips to 78% at 20.",
        ),
        (
            (19, 0.69, False, False),
            (20, 0.72, False, False),
            1.5,
            1,
            "By 20 trials, Bayesian reaches only 69% and Frequentist 72%, "
            "short of 80%.",
        ),
        (
            (19, 0.69, False, False),
            (20, 0.72, False, False),
            Prior.uniform(0, 1),
            0.5,
            "By 20 trials, Bayesian reaches only 69% and Frequentist 72%; "
            "the design prior puts only 50% on this goal.",
        ),
    ),
)
def test_sample_size_takeaways_report_the_scanned_result(b, f, design, side, expected):
    options = _size_fixture(n_max=20, design_prior=design)
    result = h.SampleSizeComparison(
        pd.DataFrame(), h.ScanEndpoint(*b), h.ScanEndpoint(*f), 1.5, side, 0.25
    )
    assert h.comparison_takeaway(result, **options) == expected


def test_history_takeaway_explains_smaller_and_larger_weight_changes():
    rows = h.HISTORY_PRESETS["Consistent category"]
    history, _ = h.fit_dashboard_history(rows, 0.2)
    priors = (Prior.half_normal(), history.prior, history.map_prior)
    fits = {
        name: discrim_bayes(16, 31, method="tetrad", dprime_prior=prior)
        for name, prior in zip(h.HISTORY_MODELS, priors, strict=True)
    }
    mild = h.PriorConflictResult(2.0, math.log(2), 0.1, 0.2, 0.35, 0.15, "mild")
    assert h.history_takeaway(fits, mild, 1.5, 0.95) == (
        "This result is at the edge of past tests. The safeguard lowers history’s "
        "weight from 80% to 65%, so the chance of a difference that matters is 2%."
    )
    small = h.PriorConflictResult(2.0, math.log(2), 0.1, 0.2, 0.25, 0.05, "mild")
    assert h.history_takeaway(fits, small, 1.5, 0.95) == (
        "This result is unusual given past tests, but history still carries 75% of "
        "the weight. Check that the past tests are comparable."
    )
    fits.pop(h.HISTORY_MODELS[1])
    consistent = history.evaluate_conflict(16, 31)
    assert h.history_takeaway(fits, consistent, 1.5, 0.95) == (
        "No conflict with past tests. With them, the 95% interval is 0.41 to 1.47; "
        "without them, it is 0.16 to 1.59."
    )


def test_frequentist_alpha_tie_accepts_exact_boundary():
    curve = h.compute_frequentist_power_curve(
        method="twoafc",
        criterion="similarity",
        design_prior=0.0,
        n_min=2,
        n_max=2,
        delta=0.74161431718711579,
        prob_threshold=0.91,
    )
    assert curve.iloc[0]["Frequentist cutoff"] == 0
    assert curve.iloc[0]["Frequentist"] == 0.25
    assert curve.iloc[0]["Frequentist boundary"] == pytest.approx(0.09)


def test_conditioned_mean_resolves_a_remote_normal_tail():
    mean, side = h._window_design(Prior.normal(-10000.0, 1.0), 0.0001, "difference")
    assert mean == pytest.approx(9.9999998e-5, abs=1e-12)
    assert side == pytest.approx(math.exp(-1), abs=2e-8)


def test_missed_target_uses_one_precision_in_takeaway_and_rows():
    b = h.ScanEndpoint(120, 0.803, False, True)
    f = h.ScanEndpoint(100, 0.802, False, False)
    observations = pd.DataFrame(
        {"Bayesian boundary": [0.05, 0.05], "Frequentist boundary": [0.04, 0.04]},
        index=[100, 120],
    )
    result = h.SampleSizeComparison(observations, b, f, 1.5, 1.0, 0.2)
    options = _size_fixture(target_assurance=0.804)
    assert h.comparison_takeaway(result, **options) == (
        "Bayesian dips to 80.3% at 120 and Frequentist reaches only 80.2% "
        "by 120, short of 80.4%."
    )
    table = h.sample_size_table(result, 10, 120, 0.804)
    assert table.loc["Bayesian", "Trials needed"] == "Dips below 80.4% at 120"
    assert table.loc["Bayesian", "Chance at n"] == "80.3% (n = 120)"
    assert table.loc["Frequentist", "Chance at n"] == "80.2% (n = 100)"


def test_single_sample_size_has_points_and_target_span():
    result = h.compute_sample_size_comparison(**_size_fixture(n_min=10, n_max=10))
    traces = h.make_sample_size_figure(result, 0.8).data
    assert [trace.mode for trace in traces] == ["markers", "markers", "lines"]
    assert list(traces[-1].x) == [9.5, 10.5]


def test_prior_overlay_includes_remote_density():
    fit = discrim_bayes(0, 51, method="tetrad")
    models = {name: fit for name in h.HISTORY_MODELS}
    figure = h.make_history_figure(
        models, 0.5, {h.HISTORY_MODELS[2]: Prior.truncated_normal(6, 0.2)}
    )
    assert figure.layout.xaxis.range[-1] > 6.0
    assert "No safeguard (before data)" in [trace.name for trace in figure.data]


def test_apptest_default_width_has_no_warning_and_tables_escape_only_display(
    monkeypatch,
):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    app.selectbox(key="assurance-criterion").set_value("hdi_width").run()
    app.button(key="assurance-compute").click().run()
    assert not app.warning and not app.error and not app.exception
    assert any(
        "only Bayesian assurance is shown." in elem.value for elem in app.caption
    )
    app.selectbox(key="assurance-criterion").set_value("difference").run()
    app.selectbox(key="assurance-analysis-prior").set_value("Uniform").run()
    app.number_input(key="assurance-analysis-prior-lo").set_value(1.0).run()
    app.number_input(key="assurance-analysis-prior-hi").set_value(3.0).run()
    app.button(key="assurance-compute").click().run()
    assert not app.warning and not app.error and not app.exception
    table = next(
        t.value for t in app.table if "Wrong call if d′ = δ" in t.value.columns
    )
    assert table.loc["Bayesian", "Chance at n"] == r"\>99.9%"
    options, result = app.session_state["assurance-result"]
    raw = h.sample_size_table(result, 10, 120, options["target_assurance"])
    assert raw.loc["Bayesian", "Chance at n"] == ">99.9%"


def test_ranking_presets_reference_options_and_lossless_csv():
    presets = h.ranking_presets()
    assert list(presets) == [
        "Three-product test",
        "Unanimous ranking",
        "Ennis & Ennis (2013) Table 3",
        "McKeon single gifts",
        "Subject panel (hierarchical)",
    ]
    assert [study.effective_trials for study in presets.values()] == [
        32,
        30,
        1000,
        178,
        72,
    ]
    for name, study in presets.items():
        restored = h.parse_ranking_csv(h.ranking_csv(study))
        assert restored.rankings == study.rankings, name
        assert restored.counts == study.counts, name
        assert restored.subjects == study.subjects, name
    panel = presets["Subject panel (hierarchical)"]
    assert len(panel.rankings) == 23
    assert set(panel.subjects) == {f"P{i:02d}" for i in range(1, 13)}
    fallback = "Zero-sum centering (average = 0)"
    products = ("Mean (zero-sum)", fallback, fallback + " [centering]", "__mean__")
    choices = h.ranking_reference_choices(products)
    assert len(set(choices.values())) == 5
    assert "center:mean" not in h.ranking_reference_choices(("a", "mean"))
    study = h.parse_ranking_csv("ranking,count\na;mean,4\n")
    options = h.RankingOptions(reference_key="item:1")
    assert options.arguments(study)["products"] == ("mean", "a")
    assert options.arguments(study)["reference"] is None


@pytest.mark.parametrize(
    "source",
    [
        b"ranking\nA;B\xff",
        b"ranking\nA;B\x00",
        b"x" * 1_000_001,
        "ranking,count,count\nA;B,1,1",
        "ranking,extra\nA;B,x",
        "ranking,count\nA;B,1,2",
        "ranking,count\nA;B",
        "ranking\n",
        "ranking\n" + "A;B\n" * 2001,
        "ranking\nA;B|C",
        "ranking\nA;;B",
        "ranking\nA;B;",
        "ranking\nA|B|",
        "ranking\n;A;B",
        "ranking\nA;A",
        'ranking\n"A;B\nC"',
        "ranking,count\nA;B,1e0",
        "ranking,count\nA;B,1.0",
        "ranking,count\nA;B,2147483648",
        "ranking,count\nA;B,",
        "ranking,weight\nA;B,NaN",
        "ranking,weight\nA;B,",
        "ranking,weight\nA;B,-1",
        "ranking,weight\nA;B,1e16",
        "ranking,count\nA;B,0",
        "ranking,count,subject_id\nA;B,1,01\nX;Y,0,",
    ],
)
def test_ranking_csv_rejects_invalid_inputs(source):
    with pytest.raises(ValueError):
        h.parse_ranking_csv(source)


def test_ranking_csv_active_mass_and_preflight_limits():
    data = h.parse_ranking_csv(
        "\ufeffranking,count,weight,subject_id\nA|B|C,2,.5,01\nC;B;A,3,1,1\n"
        "A;B;C,1,1,NA\nZ;Y,0,1,Z\n"
    )
    assert data.effective_trials == 5
    assert data.products == ("A", "B", "C")
    assert data.subjects == ("01", "1", "NA")
    assert h.ranking_tier(data, "free", False) == 2
    assert h.ranking_tier(data, "equal", True) == 2
    with pytest.raises(ValueError, match="Draws"):
        h.ranking_tier(data, "free", False, draws=1)
    with pytest.raises(ValueError, match="block size"):
        h.ranking_tier(h.parse_ranking_csv("ranking\nA;B\nA;B;C"), "free", False)
    with pytest.raises(ValueError, match="20"):
        h.parse_ranking_csv("ranking\n" + "\n".join(f"A{i};B{i}" for i in range(11)))
    a = ";".join(f"P{i:02d}" for i in range(12))
    b = ";".join(f"P{i:02d}" for i in range(1, 13))
    with pytest.raises(ValueError, match="DP transitions"):
        h.ranking_tier(h.parse_ranking_csv(f"ranking\n{a}\n{b}"), "equal", False)
    repeated = h.parse_ranking_csv(f"ranking,subject_id\n{a},01\n{a},1")
    assert h.ranking_tier(repeated, "equal", False) == 2
    with pytest.raises(ValueError, match="DP transitions"):
        h.ranking_tier(repeated, "equal", True)
    a, b = ";".join("abcdefgh"), ";".join("abcdefgi")
    with pytest.raises(ValueError, match="50,000"):
        h.parse_ranking_csv(f"ranking\n{a}\n{b}")


def test_ranking_figures_tables_and_executable_hostile_label_snippet(capsys):
    data = h.parse_ranking_csv('ranking,count\n"=1+1;O\'Neil <script>",12\n')
    opts = h.RankingOptions()
    fit, warnings_ = h.cached_ranking_quadrature(data, opts)
    assert not warnings_
    namespace = {}
    code = h.generate_ranking_code(data, opts, {"backend": "quadrature"}, "Your data")
    exec(code, namespace)
    capsys.readouterr()
    pd.testing.assert_frame_equal(namespace["fit"].product_summary, fit.product_summary)
    assert "'=1+1" in h.sanitize_csv_for_download(fit.product_summary)
    assert "&lt;script&gt;" in str(
        h.make_ranking_forest_figure(fit).layout.yaxis.ticktext
    )
    heatmap = h.make_ranking_heatmap_figure(fit)
    for annotation in heatmap.layout.annotations:
        p = fit.rank_probabilities.iloc[annotation.y, annotation.x - 1]
        assert annotation.font.color == h.ranking_heatmap_color(p)[1]
    assert (
        min(h.ranking_heatmap_color(value)[2] for value in np.linspace(0, 1, 101))
        >= 4.58
    )
    assert list(h.ranking_pairwise_table(fit, 0.95).columns)[-2:] == [
        "Chance |d′| > δ",
        "Chance |d′| ≤ δ",
    ]
    assert "All observed rankings agree." in h.ranking_takeaway(fit, data)


def test_apptest_ranking_tier1_preflight_and_upload_provenance(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest

    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=45).run()
    assert not app.exception
    assert app.tabs[-1].label == "Ranking"
    before = app.code[-1].value
    app.number_input(key="rank-prior-sd").set_value(3.0).run()
    assert "Prior.normal" in app.code[-1].value and app.code[-1].value != before
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    assert any(
        "Install a sampler to fit this ranking model." in el.value
        for el in app.markdown
    )
    app.selectbox(key="rank-preset").set_value("Your data").run()
    assert any("Sample data. Replace it" in el.value for el in app.caption)
    app.radio(key="rank-source").set_value("Upload file").run()
    payload = b"ranking,count\nA;B,12\n"
    if hasattr(app, "file_uploader"):
        app.file_uploader(key="rank-upload").set_value(
            ("r.csv", payload, "text/csv")
        ).run()
    else:
        import streamlit as st

        uploader = st.file_uploader
        monkeypatch.setattr(
            st,
            "file_uploader",
            lambda *args, **kw: (
                BytesIO(payload)
                if kw.get("key") == "rank-upload"
                else uploader(*args, **kw)
            ),
        )
        app.run()
    assert not any("Sample data. Replace it" in el.value for el in app.caption)
    app.selectbox(key="rank-dependency").set_value("free").run()
    assert any("block size" in el.value for el in app.error)
    app.selectbox(key="rank-dependency").set_value("equal").run()
    app.radio(key="rank-source").set_value("Paste CSV").run()
    assert any("Sample data. Replace it" in el.value for el in app.caption)
    assert not app.exception


def test_apptest_ranking_snapshot_keeps_results_and_snippet_bound(monkeypatch):
    from dataclasses import replace

    app_test = pytest.importorskip("streamlit.testing.v1").AppTest

    real_path = h.fit_ranking
    runs = []
    fixture = h.ranking_presets()["Three-product test"]
    fitted, _ = h.cached_ranking_quadrature(fixture, h.RankingOptions())

    def fake_path(data, opts, sampling):
        if sampling["backend"] == "quadrature":
            return real_path(data, opts, sampling)
        runs.append(data)
        return replace(fitted, diagnostics={"divergences": 0, "max_rhat": 1.0}), (
            "fit warning",
        )

    monkeypatch.setattr(h, "fit_ranking", fake_path)
    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    assert runs == []
    app.button(key="rank-run").click().run()
    assert len(runs) == 1
    assert any("fit warning" in item.value for item in app.warning)
    before = app.code[-1].value
    assert "mckeon_gifts" in before
    app.number_input(key="rank-draws").set_value(10).run()
    assert len(runs) == 1
    assert app.code[-1].value == before
    assert any("Inputs changed" in item.value for item in app.warning)
    app.selectbox(key="rank-preset").set_value("Unanimous ranking").run()
    assert not any("Inputs changed" in item.value for item in app.warning)
    assert not app.exception


@pytest.mark.parametrize(
    "text",
    [
        'ranking,count\nA;B,"1"0\n',
        'ranking\n"A;B"C\n',
        'ranking\nA"B;C\n',
        "\nranking\nA;B\n",
        "\ufeff\ufeffranking\nA;B\n",
        "ranking,weight\nA;B,1\nA;B,1e-999\n",
        "ranking,weight\nA;B,1\nA;B,-1e-999\n",
        "ranking\n" + "x" * 131_071 + ";B\n",
    ],
)
def test_ranking_csv_strict_quotes_encoding_and_weight_underflow(text):
    with pytest.raises(ValueError):
        h.parse_ranking_csv(text)


def test_ranking_csv_escaped_quotes_control_trim_and_field_boundary():
    data = h.parse_ranking_csv(
        '\ufeffranking,count,weight,subject_id\r\n"A""s;B",1,.004,"\x1c01\x1f"\r\n'
        "\r\nC;D,1,-0e-999,02\r\n"
    )
    assert data.rankings == (('A"s', "B"),)
    assert data.subjects == ("01",)
    assert data.weights == (0.004,)
    assert h.parse_ranking_csv("ranking\n" + "x" * 131_070 + ";B").weights == (1,)


def test_ranking_takeaway_probability_ties_use_product_order():
    from types import SimpleNamespace

    data = h.parse_ranking_csv("ranking,count\nA;B;C;D,5\nD;C;B;A,5\n")
    table = pd.DataFrame(
        dict(product=list("ABCD"), mean=[1, 0, 0, -1], prob_best=[0, 0.5, 0.5, 0])
    )
    fit = SimpleNamespace(
        products=data.products,
        product_summary=table.iloc[::-1],
        reference="A",
        tau_mu_summary=None,
    )
    assert h.ranking_takeaway(fit, data) == "Top products are closely tied (B, C)."
    symmetric = h.parse_ranking_csv("ranking,count\nA;B;C,5\nC;B;A,5\n")
    actual, warnings_ = h.cached_ranking_quadrature(symmetric, h.RankingOptions())
    assert not warnings_
    assert (
        h.ranking_takeaway(actual, symmetric) == "Top products are closely tied (A, C)."
    )


def test_ranking_tau_columns_and_long_plot_labels():
    from types import SimpleNamespace

    label = "A long product name " * 4 + "finish"
    study = h.parse_ranking_csv(f"ranking,count\n{label};B,4\nB;{label},2\n")
    fit, _ = h.cached_ranking_quadrature(study, h.RankingOptions())
    for figure in (
        h.make_ranking_forest_figure(fit),
        h.make_ranking_heatmap_figure(fit),
    ):
        assert any(text.endswith("…") for text in figure.layout.yaxis.ticktext)
        assert max(map(len, figure.layout.yaxis.ticktext)) <= 29
    products = [f"Product {i:02} {label}" for i in range(20)]
    wide = SimpleNamespace(
        products=products,
        rank_probabilities=pd.DataFrame(np.full((20, 20), 0.05), index=products),
    )
    chart = h.make_ranking_heatmap_figure(wide)
    assert list(chart.layout.xaxis.tickvals) == [1, 4, 8, 12, 16, 20]
    assert len(chart.layout.yaxis.ticktext) == 20
    assert label in h.ranking_summary_table(fit, 0.95)["Product"].tolist()
    table = h.ranking_tau_table(
        pd.DataFrame(
            dict(mean=[0.74], sd=[0.20], median=[0.70], hdi_low=[0.42], hdi_high=[1.15])
        ),
        0.95,
    )
    assert table.to_dict("records") == [
        {"Mean": "0.74", "SD": "0.20", "Median": "0.70", "95% interval": "0.42 to 1.15"}
    ]


def test_apptest_ranking_literal_tables_are_not_csv_export_widgets():
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from sensbayes.dashboard.app import _markdown_literal

    escaped = _markdown_literal("O'Neil <script> [label](https://example.com) & *bold*")
    assert "O'Neil" in escaped and "&#x27;" not in escaped
    assert r"\<script\>" in escaped and r"\*bold\*" in escaped
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("Your data").run()
    app.text_area(key="rank-paste").set_value(
        'ranking,count\n"=1+1;O\'Neil <script>",12\n'
    ).run()
    ranking = app.tabs[-1]
    assert not ranking.dataframe
    html = [el.proto.body for el in ranking.get("html")]
    literal = [table for table in html if "sb-ranking-table" in table]
    assert len(literal) >= 3
    assert any("<td>=1+1</td>" in table for table in literal)
    assert any("O'Neil &lt;script&gt;" in table for table in literal)
    assert not any("<script>" in table or "'=1+1" in table for table in literal)
    assert len(ranking.get("download_button")) == 2


@pytest.fixture
def ranking_mock_sampler(monkeypatch):
    from dataclasses import replace

    source = h.ranking_presets()["Three-product test"]
    fit, _ = h.cached_ranking_quadrature(source, h.RankingOptions())
    real_fit = h.fit_ranking
    state = {"error": None}

    def fake_fit(data, opts, sampling):
        if sampling["backend"] == "quadrature":
            return real_fit(data, opts, sampling)
        if state["error"] is not None:
            raise state["error"]
        return replace(fit, diagnostics={"divergences": 0, "max_rhat": 1.0}), ()

    monkeypatch.setattr(h, "fit_ranking", fake_fit)
    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )
    return state


def test_apptest_ranking_custom_settings_survive_invalid_and_hidden_widgets(
    ranking_mock_sampler, caplog
):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    csv_text = "ranking,count,subject_id\nA;B;C,12,01\nB;A;C,7,02\n"
    app.selectbox(key="rank-preset").set_value("Your data").run()
    app.text_area(key="rank-paste").set_value(csv_text).run()
    assert app.checkbox(key="rank-hierarchical").value
    app.number_input(key="rank-sigma").set_value(0.84).run()
    app.checkbox(key="rank-hierarchical").uncheck().run()
    app.selectbox(key="rank-dependency").set_value("free").run()
    app.selectbox(key="rank-reference").set_value("item:2").run()
    numbers = {
        "rank-prior-sd": 3.25,
        "rank-level": 0.91,
        "rank-delta": 0.61,
        "rank-concentration": 3.5,
        "rank-chains": 2,
        "rank-tune": 90,
        "rank-draws": 80,
        "rank-seed": 19,
    }
    for key, value in numbers.items():
        app.number_input(key=key).set_value(value)
    app.run()
    app.button(key="rank-run").click().run()
    snapshot = app.tabs[-1].code[-1].value

    def assert_restored():
        assert not app.exception
        assert not any("Session State API" in item.value for item in app.warning)
        assert not any("Inputs changed" in item.value for item in app.warning)
        assert not app.checkbox(key="rank-hierarchical").value
        assert app.selectbox(key="rank-reference").value == "item:2"
        for key, expected in numbers.items():
            assert app.number_input(key=key).value == expected, key
        assert app.selectbox(key="rank-backend").value == "NumPyro"
        assert app.tabs[-1].code[-1].value == snapshot

    app.text_area(key="rank-paste").set_value("ranking,count\nA;B,nope").run()
    assert app.tabs[-1].error and not app.tabs[-1].code
    assert not app.tabs[-1].get("download_button")
    app.text_area(key="rank-paste").set_value(csv_text).run()
    assert_restored()
    app.radio(key="rank-source").set_value("Upload file").run()
    assert not app.tabs[-1].code
    app.radio(key="rank-source").set_value("Paste CSV").run()
    assert_restored()
    app.selectbox(key="rank-dependency").set_value("equal").run()
    app.selectbox(key="rank-dependency").set_value("free").run()
    assert_restored()
    app.selectbox(key="rank-preset").set_value("Unanimous ranking").run()
    app.selectbox(key="rank-preset").set_value("Your data").run()
    assert_restored()
    app.checkbox(key="rank-hierarchical").check().run()
    assert app.number_input(key="rank-sigma").value == 0.84
    assert "Session State API" not in caplog.text


@pytest.mark.parametrize("failure", [OSError, FloatingPointError])
def test_apptest_ranking_backend_failure_keeps_snapshot(ranking_mock_sampler, failure):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    app.button(key="rank-run").click().run()
    snapshot = app.tabs[-1].code[-1].value
    ranking_mock_sampler["error"] = failure("Sampler O'Neil <script> failed")
    app.button(key="rank-run").click().run()
    assert not app.exception
    assert app.tabs[-1].code[-1].value == snapshot
    assert any(
        "O'Neil" in message.value and r"\<script\>" in message.value
        for message in app.tabs[-1].error
    )


def test_ranking_plot_labels_disambiguate_and_heatmap_hover_keeps_full_names():
    from types import SimpleNamespace

    a, b = (f"Strawberry yogurt low sugar recipe {letter}" for letter in "AB")
    labels = h._ranking_axis_labels([a, b])
    assert labels == ["Strawberry yog…sugar recipe A", "Strawberry yog…sugar recipe B"]

    prefix = "Vanilla yogurt long shared prefix "
    suffix = " and the same long ingredient suffix"
    c, d = (prefix + middle + suffix for middle in ("CONTROL", "VARIANT"))
    reserved = c[:12] + "…" + c[-12:] + " (1)"
    products = [a, b, c, d, reserved, "O'Neil <script> & cream"]
    labels = h._ranking_axis_labels(products)
    assert labels[2:5] == [reserved[:-2] + "2)", reserved[:-2] + "3)", reserved]
    assert len(set(labels)) == len(products)
    assert max(len(label) for label in labels[:-1]) <= 29
    values = np.full((len(products), len(products)), 1.0 / len(products))
    fit = SimpleNamespace(
        products=products,
        reference=a,
        product_summary=pd.DataFrame(
            {
                "product": products,
                "mean": list(range(len(products))),
                "hdi_low": list(range(len(products))),
                "hdi_high": list(range(len(products))),
            }
        ),
        rank_probabilities=pd.DataFrame(values, index=products),
    )
    forest = h.make_ranking_forest_figure(fit)
    heatmap = h.make_ranking_heatmap_figure(fit)
    assert list(forest.layout.yaxis.ticktext) == labels[::-1]
    assert list(heatmap.layout.yaxis.ticktext) == labels
    hover = heatmap.data[0]
    assert hover.text[0][0] == a
    assert hover.text[-1][-1] == "O&#x27;Neil &lt;script&gt; &amp; cream"
    assert "%{text}<br>Rank %{x}: %{customdata:.1%}" in hover.hovertemplate
    np.testing.assert_array_equal(hover.customdata, values)


def test_ranking_mle_helpers_cache_tables_and_executable_comparison(capsys):
    from dataclasses import replace

    data = h.ranking_presets()["Three-product test"]
    options = h.RankingOptions(level=0.8)
    mle = h.cached_ranking_mle(data, options)
    assert mle is h.cached_ranking_mle(data, replace(options, prior_sd=-2.0))
    assert mle is not h.cached_ranking_mle(data, replace(options, delta=0.6))
    assert mle is not h.cached_ranking_mle(
        data, replace(options, reference_key="item:2")
    )
    bayes, _ = h.cached_ranking_quadrature(data, options)
    paired = h.ranking_mle_product_table(bayes, mle, options.level)
    assert list(paired) == [
        "Product",
        "Bayes d′",
        "Bayes 80% HDI",
        "MLE d′",
        "MLE 80% CI",
        "Chance best",
    ]
    pairs = h.ranking_mle_pairwise_table(bayes, mle, options.level)
    assert {"MLE diff", "MLE 80% CI", "MLE p", "MLE p (similar)"} <= set(pairs)
    assert h.ranking_mle_caption(mle).startswith("Omnibus LRT")
    forest = h.make_ranking_comparison_figure(bayes, mle, options.level)
    assert [t.name for t in forest.data if t.showlegend is not False] == [
        "Bayesian (80% HDI)",
        "Frequentist MLE (80% CI)",
    ]
    lone = h.make_ranking_comparison_figure(None, mle, options.level)
    assert lone.data[-1].marker.symbol == "diamond-open"
    assert "80% CI" in h.ranking_mle_takeaway(mle)
    scope = {}
    exec(
        h.generate_ranking_code(
            data, options, {"backend": "quadrature"}, "Your data", comparison=True
        ),
        scope,
    )
    assert scope["mle"].to_dict() == mle.to_dict()
    assert "fit" in scope
    scope = {}
    standalone = h.generate_ranking_code(
        data, replace(options, prior_sd=-2), {}, "Your data", mle_only=True
    )
    assert "Prior" not in standalone and "ranking_bayes" not in standalone
    exec(standalone, scope)
    assert scope["mle"].to_dict() == mle.to_dict()
    assert capsys.readouterr().out


def test_ranking_mle_literal_labels_and_sanitized_comparison_csv():
    data = h.parse_ranking_csv("ranking,count\n=1+1;B,12\nB;=1+1,8\n")
    opts = h.RankingOptions()
    fit, _ = h.cached_ranking_quadrature(data, opts)
    mle = h.cached_ranking_mle(data, opts)
    raw = h.ranking_mle_export(fit, mle, opts.level)
    assert "=1+1" in raw["product"].tolist()
    payload = h.sanitize_csv_for_download(raw)
    assert "'=1+1" in payload and "mle_ci_low" in payload
    invalid = h.parse_ranking_csv("ranking,count\nA;B;C;<script>,5\n")
    status = h.cached_ranking_mle(invalid, h.RankingOptions(dependency="free"))
    assert "<script>" in status.status_message and not status.converged


def test_ranking_mle_formats_wide_intervals_from_tiny_csv_weights():
    data = h.parse_ranking_csv("ranking,weight\nA;B,1e-60\nB;A,1e-60")
    opts = h.RankingOptions()
    mle = h.cached_ranking_mle(data, opts)
    assert mle.converged
    pairs = h.ranking_mle_pairwise_table(None, mle, opts.level)
    assert pairs.loc[0, "SE"] == "1.25e+30"
    interval = "-2.46e+30 to 2.46e+30"
    assert pairs.loc[0, "MLE 95% CI"] == interval
    products = h.ranking_mle_product_table(None, mle, opts.level)
    assert products.set_index("Product").loc["B", "MLE 95% CI"] == interval


def test_apptest_ranking_mle_preview_modes_and_validation(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", dict)
    app = app_test.from_file(str(APP), default_timeout=45).run()
    tab = app.tabs[-1]

    def tables():
        return " ".join(item.proto.body for item in app.tabs[-1].get("html"))

    assert "Bayes 95% HDI" in tables()
    assert "MLE 95% CI" in tables()
    app.checkbox(key="rank-compare").uncheck().run()
    assert "MLE 95% CI" not in tables()
    app.checkbox(key="rank-compare").check().run()
    app.number_input(key="rank-level").set_value(0.8).run()
    assert "MLE 80% CI" in tables()
    app.selectbox(key="rank-preset").set_value("Unanimous ranking").run()
    assert any("was never ranked below" in item.value for item in app.tabs[-1].warning)
    for preset in ("Ennis & Ennis (2013) Table 3", "McKeon single gifts"):
        app.selectbox(key="rank-preset").set_value(preset).run()
        tab = app.tabs[-1]
        assert "MLE 95% CI" in tables() and "Bayes 95% HDI" not in tables()
        assert any("ranking_mle(" in item.value for item in tab.code)
        assert not any("ranking_bayes(" in item.value for item in tab.code)
        assert any("Adjacent rank correlations" in item.value for item in tab.text)
        for heading in ("Top predicted rankings", "Active data"):
            assert any(heading in item.value for item in tab.markdown)
    app.number_input(key="rank-prior-sd").set_value(0.0).run()
    assert "MLE 95% CI" in tables() and app.tabs[-1].error
    app.selectbox(key="rank-preset").set_value("Your data").run()
    app.text_area(key="rank-paste").set_value("ranking,count\nA;B;C;<script>,5\n").run()
    tab = app.tabs[-1]
    assert any(r"\<script\>" in msg.value for msg in tab.warning)
    assert not tab.get("plotly_chart") and not tab.get("download_button")
    assert not app.exception


def test_apptest_ranking_mle_locked_to_aggregate_snapshot(ranking_mock_sampler):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    app.number_input(key="rank-level").set_value(0.8).run()
    app.number_input(key="rank-draws").set_value(1).run()
    assert any("integer from 2 to 5000" in msg.value for msg in app.tabs[-1].error)
    assert any("ranking_mle(" in item.value for item in app.tabs[-1].code)
    app.number_input(key="rank-draws").set_value(25).run()
    app.button(key="rank-run").click().run()
    paired = app.tabs[-1].code[-1].value
    assert "ranking_mle(" in paired and "ranking_bayes(" in paired
    app.checkbox(key="rank-compare").uncheck().run()
    assert "ranking_mle(" not in app.tabs[-1].code[-1].value
    assert not any("Inputs changed" in msg.value for msg in app.tabs[-1].warning)
    app.checkbox(key="rank-compare").check().run()
    app.number_input(key="rank-level").set_value(0.91).run()
    app.selectbox(key="rank-reference").set_value("item:2").run()
    assert app.tabs[-1].code[-1].value == paired
    assert any("Inputs changed" in msg.value for msg in app.tabs[-1].warning)
    assert not app.exception


def test_apptest_hierarchical_tier2_snapshot_never_pools(ranking_mock_sampler):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("Subject panel (hierarchical)").run()
    assert any(
        "fits aggregate rankings only" in el.value for el in app.tabs[-1].caption
    )
    app.selectbox(key="rank-dependency").set_value("free").run()
    app.button(key="rank-run").click().run()
    code = app.tabs[-1].code[-1].value
    assert "hierarchical_ranking_bayes(" in code and "ranking_mle(" not in code
    app.checkbox(key="rank-hierarchical").uncheck().run()
    assert app.tabs[-1].code[-1].value == code
    assert any("Inputs changed" in msg.value for msg in app.tabs[-1].warning)
    app.selectbox(key="rank-dependency").set_value("equal").run()
    assert any("repeated rankings" in el.value for el in app.tabs[-1].caption)
    assert "ranking_mle(" in app.tabs[-1].code[-1].value
    assert not app.exception


def test_ranking_comparison_keeps_suffixes_in_input_order():
    from types import SimpleNamespace

    names = ("A" * 40 + "first" + "Z" * 40, "A" * 40 + "second" + "Z" * 40)
    expected = h._ranking_axis_labels(names)
    assert "(1)" in expected[0] and "(2)" in expected[1]
    table = pd.DataFrame(
        {
            "product": names,
            "estimate": [0.0, 1.0],
            "ci_low": [-0.1, 0.9],
            "ci_high": [0.1, 1.1],
        }
    )
    mle = SimpleNamespace(products=names, product_summary=table, converged=True)
    assert list(
        h.make_ranking_comparison_figure(None, mle, 0.8).layout.yaxis.ticktext
    ) == list(reversed(expected))
    bayes = SimpleNamespace(
        products=names,
        product_summary=table.rename(
            columns={
                "estimate": "mean",
                "ci_low": "hdi_low",
                "ci_high": "hdi_high",
            }
        ),
    )
    assert list(
        h.make_ranking_comparison_figure(bayes, mle, 0.8).layout.yaxis.ticktext
    ) == list(reversed(expected))


@pytest.mark.parametrize(
    ("key", "label"),
    [("rank-chains", "Chains"), ("rank-tune", "Warmup draws"), ("rank-seed", "Seed")],
)
def test_apptest_ranking_blank_sampler_fields_keep_results(
    ranking_mock_sampler, key, label
):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    control = app.number_input(key=key).value

    def blank():
        app.number_input(key=key).set_value(None).run()
        assert not app.exception
        assert any(
            f"Enter a value for {label}" in msg.value for msg in app.tabs[-1].error
        )
        assert not any(button.key == "rank-run" for button in app.tabs[-1].button)
        assert app.tabs[-1].get("download_button")

    blank()
    assert "ranking_mle(" in app.tabs[-1].code[-1].value
    assert "ranking_bayes(" not in app.tabs[-1].code[-1].value
    app.number_input(key=key).set_value(control).run()
    app.button(key="rank-run").click().run()
    saved = app.tabs[-1].code[-1].value
    assert "ranking_mle(" in saved and "ranking_bayes(" in saved
    blank()
    assert app.tabs[-1].code[-1].value == saved


def test_apptest_ranking_comparison_switches_with_successful_snapshot(
    ranking_mock_sampler,
):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("Subject panel (hierarchical)").run()
    app.selectbox(key="rank-dependency").set_value("free").run()
    app.button(key="rank-run").click().run()
    assert not any(box.key == "rank-compare" for box in app.checkbox)
    app.checkbox(key="rank-hierarchical").uncheck().run()
    app.button(key="rank-run").click().run()
    assert app.checkbox(key="rank-compare").value
    assert "ranking_mle(" in app.tabs[-1].code[-1].value
    app.checkbox(key="rank-hierarchical").check().run()
    app.button(key="rank-run").click().run()
    assert not any(box.key == "rank-compare" for box in app.checkbox)
    assert "ranking_mle(" not in app.tabs[-1].code[-1].value
    assert not app.exception


def test_apptest_ranking_failed_rerun_preserves_matched_mle(ranking_mock_sampler):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(APP), default_timeout=45).run()
    app.selectbox(key="rank-preset").set_value("McKeon single gifts").run()
    app.number_input(key="rank-level").set_value(0.8).run()
    app.button(key="rank-run").click().run()
    saved = app.tabs[-1].code[-1].value
    assert "ranking_mle(" in saved and "ranking_bayes(" in saved
    ranking_mock_sampler["error"] = ValueError("Mock rerun failed")
    app.number_input(key="rank-level").set_value(0.91).run()
    app.button(key="rank-run").click().run()
    tab = app.tabs[-1]
    assert "Mock rerun failed" in tab.error[-1].value
    assert tab.code[-1].value == saved
    assert any("MLE 80% CI" in item.proto.body for item in tab.get("html"))
    app.checkbox(key="rank-compare").uncheck().run()
    assert any("80% HDI" in item.proto.body for item in app.tabs[-1].get("html"))
    assert "ranking_mle(" not in app.tabs[-1].code[-1].value
    assert not app.exception


def test_ranking_bayes_only_exports_use_saved_level():
    data = h.ranking_presets()["Three-product test"]
    opts = h.RankingOptions(level=0.8)
    fit = h.cached_ranking_quadrature(data, opts)[0]
    for pairwise in (False, True):
        frame = h.ranking_mle_export(fit, None, 0.8, pairwise=pairwise)
        assert (frame.hdi_level == 0.8).all()


@pytest.mark.parametrize(
    "csv",
    [
        'correct,total,panelist_id,note\n7,12,P1,5" cup\n1,12,P2,6" cup\n8,12,P3,ok',
        'correct,total,panelist_id\n7,12,a"b"c\n1,12,abc\n8,12,P3',
        'correct,total,panelist_id\n7,12,"A"x\n1,12,B',
    ],
)
def test_panel_csv_rejects_stray_quotes(csv):
    for text in (csv, csv.encode()):
        with pytest.raises(ValueError, match="unescaped or misplaced quote"):
            h.parse_hierarchical_csv(text)


def test_panel_csv_preserves_escaped_quotes():
    csv = 'correct,total,panelist_id,note\r\n7,12,"a""b""c","5"" cup"\r\n1,12,abc,ok'
    frame = h.parse_hierarchical_csv(csv)
    assert frame["panelist_id"].tolist() == ['a"b"c', "abc"]
    assert frame["note"].tolist() == ['5" cup', "ok"]


def test_dashboard_labels_suppress_rounded_negative_zero():
    assert h.format_dprime(-0.0) == "0.00"
    assert h.format_dprime(-0.004) == "0.00"
    assert h.format_dprime(-0.005) == "-0.01"


def test_apptest_panel_ids_are_literal_and_display_has_no_negative_zero(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from sensbayes.dashboard.app import _display_table

    display = _display_table(
        pd.DataFrame({"mean": [-0.0, -0.00001], "rhat": [-0.0, -0.00001]})
    )
    assert not np.signbit(display["mean"]).any()
    assert display["rhat"].tolist() == ["0.0000", "0.0000"]

    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=60).run()
    app.selectbox(key="tier2-dataset").set_value("Upload or paste CSV").run()
    csv = "correct,total,panelist_id\n3,10,*p_one*\n7,10,`p2`"
    app.text_area(key="tier2-paste").set_value(csv).run()
    assert not app.error and not app.exception
    header = "Panelist"
    shown = next(t.value for t in app.table if header in t.value.columns)
    assert shown[header].tolist() == [
        r"\*p\_one\*",
        r"\`p2\`",
    ]
    assert h.parse_hierarchical_csv(csv)["panelist_id"].tolist() == ["*p_one*", "`p2`"]


def _mock_ratings_bayes_fit(
    products=("Ref", "Test"),
    categories=("1", "2", "3", "4", "5"),
    scale_type="standard",
    reference="Ref",
    hierarchical=False,
    include_ideal=False,
):
    from sensbayes import BayesRatingsResult

    n_prod = len(products)
    n_cat = len(categories)
    prod_df = pd.DataFrame(
        {
            "product": list(products),
            "rating_mean": [3.0 + 0.5 * i for i in range(n_prod)],
            "mean": [
                0.0 if (scale_type == "standard" and i == 0) else 0.4 * (i + 1)
                for i in range(n_prod)
            ],
            "sd": [
                0.0 if (scale_type == "standard" and i == 0) else 0.25
                for i in range(n_prod)
            ],
            "median": [
                0.0 if (scale_type == "standard" and i == 0) else 0.4 * (i + 1)
                for i in range(n_prod)
            ],
            "hdi_low": [
                0.0 if (scale_type == "standard" and i == 0) else 0.4 * (i + 1) - 0.5
                for i in range(n_prod)
            ],
            "hdi_high": [
                0.0 if (scale_type == "standard" and i == 0) else 0.4 * (i + 1) + 0.5
                for i in range(n_prod)
            ],
            "prob_best": [1.0 / n_prod] * n_prod,
        }
    )
    bound_df = pd.DataFrame(
        {
            "boundary": [f"tau_{k + 1}" for k in range(n_cat - 1)],
            "mean": [-1.2 + 0.8 * k for k in range(n_cat - 1)],
            "sd": [0.15] * (n_cat - 1),
            "median": [-1.2 + 0.8 * k for k in range(n_cat - 1)],
            "hdi_low": [-1.5 + 0.8 * k for k in range(n_cat - 1)],
            "hdi_high": [-0.9 + 0.8 * k for k in range(n_cat - 1)],
        }
    )
    pair_rows = []
    if scale_type in ("jar", "relative"):
        root = "Ideal" if scale_type == "jar" else "Reference"
        base = root
        if base in products:
            base = f"{root} (0)"
        suffix = 2
        while base in products:
            base = f"{root} (0, {suffix})"
            suffix += 1
        for i, p in enumerate(products):
            pair_rows.append(
                {
                    "product_a": p,
                    "product_b": base,
                    "mean": 0.2 * (i + 1),
                    "sd": 0.2,
                    "median": 0.2 * (i + 1),
                    "hdi_low": -0.2 + 0.2 * i,
                    "hdi_high": 0.6 + 0.2 * i,
                    "prob_greater": 0.91 if i == 0 else 0.12,
                    "prob_similar": 0.45,
                    "prob_different": 0.55,
                }
            )
    for i in range(n_prod):
        for j in range(i + 1, n_prod):
            pair_rows.append(
                {
                    "product_a": products[i],
                    "product_b": products[j],
                    "mean": -0.35,
                    "sd": 0.2,
                    "median": -0.35,
                    "hdi_low": -0.75,
                    "hdi_high": 0.05,
                    "prob_greater": 0.22,
                    "prob_similar": 0.65,
                    "prob_different": 0.35,
                }
            )
    pred_rows = [
        {
            "product": p,
            "category": c,
            "observed_prob": 1.0 / n_cat,
            "predicted_prob": 1.0 / n_cat,
        }
        for p in products
        for c in categories
    ]
    ideal_df = (
        pd.DataFrame(
            {
                "category": list(categories),
                "mean": [1.0 / n_cat] * n_cat,
                "sd": [0.02] * n_cat,
                "median": [1.0 / n_cat] * n_cat,
                "hdi_low": [max(0.0, 1.0 / n_cat - 0.05)] * n_cat,
                "hdi_high": [min(1.0, 1.0 / n_cat + 0.05)] * n_cat,
            }
        )
        if include_ideal or scale_type in ("jar", "relative")
        else None
    )
    tau_subj_df = (
        pd.DataFrame(
            {
                "mean": [0.62],
                "sd": [0.14],
                "median": [0.60],
                "hdi_low": [0.36],
                "hdi_high": [0.91],
            }
        )
        if hierarchical
        else None
    )
    subj_df = (
        pd.DataFrame(
            {
                "subject_id": ["01", "NA"],
                "mean": [-0.3, 0.3],
                "sd": [0.2, 0.2],
                "median": [-0.3, 0.3],
                "hdi_low": [-0.7, -0.1],
                "hdi_high": [0.1, 0.7],
            }
        )
        if hierarchical
        else None
    )
    return BayesRatingsResult(
        products=tuple(products),
        categories=tuple(categories),
        scale_type=scale_type,
        reference=reference,
        engine="numpyro",
        sampler=None,
        is_hierarchical=hierarchical,
        is_weighted_likelihood=False,
        product_summary=prod_df,
        boundary_summary=bound_df,
        pairwise_summary=pd.DataFrame(pair_rows),
        predicted_probs=pd.DataFrame(pred_rows),
        ideal_proportions=ideal_df,
        tau_subject_summary=tau_subj_df,
        subject_summary=subj_df,
        diagnostics={
            "divergences": 0,
            "max_rhat": 1.003,
            "min_ess_bulk": 850,
            "min_ess_tail": 780,
            "n_chains": 4,
        },
        hdi_prob=0.95,
    )


def test_ratings_presets_and_cross_language_hierarchy_fixture():
    presets = h.ratings_presets()
    assert list(presets) == [
        "7-point hedonic (2 products)",
        "9-point hedonic (4 products)",
        "9-point sweetness intensity (3 products)",
        "5-point JAR sweetness (single product)",
        "5-point JAR sweetness (3 formulations)",
        "5-point relative saltiness (3 products)",
        "Panelist scale usage (hierarchical)",
    ]
    assert list(h.RATINGS_PRESET_SCALES) == list(presets)
    assert h.RATINGS_SCALE_LABELS == {
        "standard": "Hedonic or intensity",
        "jar": "Just-About-Right (JAR)",
        "relative": "Relative to reference",
    }
    sweet = presets["9-point sweetness intensity (3 products)"]
    assert h.RATINGS_PRESET_SCALES["9-point sweetness intensity (3 products)"] == (
        "standard"
    )
    assert sweet.products == ("2% sucrose", "5% sucrose", "8% sucrose")
    assert sweet.categories == tuple(str(i) for i in range(1, 10))
    assert sweet.counts == (
        (6, 10, 9, 7, 4, 2, 1, 1, 0),
        (1, 2, 5, 8, 10, 7, 4, 2, 1),
        (0, 0, 1, 2, 4, 8, 11, 9, 5),
    )
    salt = presets["5-point relative saltiness (3 products)"]
    assert h.RATINGS_PRESET_SCALES["5-point relative saltiness (3 products)"] == (
        "relative"
    )
    assert salt.products == ("30% less salt", "15% less salt", "Sea salt blend")
    assert salt.categories == (
        "Much less salty",
        "Slightly less salty",
        "Same as reference",
        "Slightly more salty",
        "Much more salty",
    )
    assert salt.counts == (
        (14, 19, 12, 4, 1),
        (4, 12, 24, 8, 2),
        (2, 6, 22, 14, 6),
    )
    h.validate_ratings_scale(salt, "relative")
    assert presets["7-point hedonic (2 products)"].products == ("Ref", "Test")
    assert presets["7-point hedonic (2 products)"].effective_trials == 55
    assert presets["9-point hedonic (4 products)"].n_categories == 9
    assert presets["5-point JAR sweetness (single product)"].products == ("Product 1",)
    assert presets["5-point JAR sweetness (single product)"].categories == (
        "Much too low",
        "Slightly too low",
        "Just about right",
        "Slightly too high",
        "Much too high",
    )
    assert presets["5-point JAR sweetness (3 formulations)"].products == (
        "Low Sugar",
        "Target",
        "High Sugar",
    )
    hier = presets["Panelist scale usage (hierarchical)"]
    assert hier.format == "long"
    assert hier.products == ("A", "B", "C")
    assert hier.n_categories == 5
    assert hier.subjects == tuple(f"S{i:02d}" for i in range(1, 13))
    assert len(hier.rows) == 108
    # Pin exact floor-division rows shared with R.
    assert hier.rows[:6] == (
        ("A", 1, 1, 1.0, "S01"),
        ("A", 1, 1, 1.0, "S01"),
        ("A", 1, 1, 1.0, "S01"),
        ("B", 2, 1, 1.0, "S01"),
        ("B", 2, 1, 1.0, "S01"),
        ("B", 2, 1, 1.0, "S01"),
    )
    assert hier.rows[-3:] == (
        ("C", 4, 1, 1.0, "S12"),
        ("C", 5, 1, 1.0, "S12"),
        ("C", 5, 1, 1.0, "S12"),
    )
    for name in list(presets)[:6]:
        scale = h.RATINGS_PRESET_SCALES[name]
        mle, _ = h.cached_ratings_mle(presets[name], h.RatingsOptions(scale_type=scale))
        assert mle.converged, name


def test_ratings_csv_wide_long_blank_lines_and_preview_collisions():
    wide_csv = (
        "\ufeffproduct,Product,5,4,3\r\n"
        "\r\n"
        '"=1+1",2,4,5,3\r\n'
        "\r\n"
        '"O\'Neil <script>",4,3,2,5\r\n'
        "\r\n"
    )
    wide = h.parse_ratings_csv(wide_csv, scale_type="standard")
    assert wide.format == "wide"
    assert wide.products == ("=1+1", "O'Neil <script>")
    assert wide.categories == ("Product", "5", "4", "3")
    preview = wide.preview()
    assert list(preview.columns) == ["Product", "Product", "5", "4", "3"]
    assert preview.iloc[0].tolist() == ["=1+1", 2, 4, 5, 3]
    html_table = preview.to_html(index=False, escape=True)
    assert html_table.count("<th>Product</th>") == 2
    assert "<td>=1+1</td>" in html_table
    assert "O'Neil &lt;script&gt;" in html_table

    long_csv = (
        "\ufeffproduct,rating,count,weight,subject_id\n"
        "\n"
        "A,1,2,0.5,01\n"
        "A,3,1,1,1\n"
        "B,2,3,1,NA\n"
        "B,5,0,1,S0\n"
        "B,4,2,1,01\n\n"
    )
    assert h.is_long_ratings_csv(long_csv)
    assert not h.is_long_ratings_csv(wide_csv)
    long_std = h.parse_ratings_csv(long_csv, scale_type="standard")
    assert long_std.format == "long"
    assert long_std.n_categories == 4
    assert long_std.subjects == ("01", "1", "NA")
    long_jar = h.parse_ratings_csv(long_csv, scale_type="jar", n_categories=5)
    assert long_jar.n_categories == 5


@pytest.mark.parametrize(
    "source,scale,k",
    [
        (b"product,1,2\nA,1,2\x00\nB,2,1", "standard", None),
        (b"product,1,2\nA,1,2\xff\nB,2,1", "standard", None),
        ("x" * 512_001, "standard", None),
        ("\nproduct,1,2\nA,1,2\nB,2,1", "standard", None),
        ("\ufeff\ufeffproduct,1,2\nA,1,2\nB,2,1", "standard", None),
        ('product,1,2\n"A"x,1,2\nB,2,1', "standard", None),
        ('product,"1\n2",3\nA,1,2\nB,2,1', "standard", None),
        ('product,1,2\n"A\nB",1,2\nC,2,1', "standard", None),
        ("product,1,1\nA,1,2\nB,2,1", "standard", None),
        ("product,1,2\nA,1,2\nA,2,1", "standard", None),
        ("product,1,2\nA,0,0\nB,2,1", "standard", None),
        ("product,1,2\nA,1,2", "standard", None),
        ("product,1,2,3,4\nA,1,2,3,4\nB,4,3,2,1", "jar", None),
        ("product,rating\nA,0\nB,2", "standard", None),
        ("product,rating\nA,6\nB,2", "standard", 5),
        ("product,rating\nA,1\nB,3", "jar", None),
        ("product,rating\nA,1\nB,3", "jar", 4),
        ("product,rating,extra\nA,1,x\nB,2,y", "standard", None),
        ("product,rating,weight\nA,1,1e-999\nB,2,1", "standard", None),
        ("product,rating,count\nA,1,1e0\nB,2,1", "standard", None),
        ("product,rating,count\nA,1,2147483648\nB,2,1", "standard", None),
        (
            "product,rating\n" + "A,1\nB,2\n" * 1001,
            "standard",
            2,
        ),
        (
            "product,1,2\n" + "".join(f"P{i},1,2\n" for i in range(13)),
            "standard",
            None,
        ),
        (
            "product,rating,subject_id\n"
            + "".join(f"A,1,S{i}\n" for i in range(201))
            + "B,2,S0\n",
            "standard",
            2,
        ),
    ],
)
def test_ratings_csv_rejects_invalid_inputs(source, scale, k):
    with pytest.raises(ValueError):
        h.parse_ratings_csv(source, scale_type=scale, n_categories=k)


def test_ratings_reference_mean_and_solver_zero_dust():
    from dataclasses import replace

    first_mean = h.parse_ratings_csv("product,1,2,3\nmean,2,5,3\nTest,4,3,3\n")
    assert "center:mean" not in h.ratings_reference_choices(first_mean.products)
    opts = h.RatingsOptions(scale_type="standard", reference_key="item:0")
    mle, _ = h.cached_ratings_mle(first_mean, opts)
    assert mle.converged
    assert mle.reference == "mean"
    assert h.format_ratings_reference(mle.reference, "standard", mle.products) == "mean"

    second_mean = h.parse_ratings_csv("product,1,2,3\nRef,4,3,3\nmean,2,5,3\n")
    opts2 = h.RatingsOptions(scale_type="standard", reference_key="item:1")
    mle2, _ = h.cached_ratings_mle(second_mean, opts2)
    assert mle2.converged
    assert mle2.reference == "mean"
    assert (
        h.format_ratings_reference(mle2.reference, "standard", mle2.products) == "mean"
    )

    normal_data = h.ratings_presets()["7-point hedonic (2 products)"]
    opts_cen = h.RatingsOptions(scale_type="standard", reference_key="center:mean")
    mle_cen, _ = h.cached_ratings_mle(normal_data, opts_cen)
    assert (
        h.format_ratings_reference(mle_cen.reference, "standard", mle_cen.products)
        == "Mean (zero-sum)"
    )

    # Zero-dust clamping on product/pairwise/boundary display and export.
    dust_mle = replace(
        mle,
        product_summary=mle.product_summary.assign(estimate=[-1e-15, 5e-14]),
    )
    exported = h.ratings_product_export(None, dust_mle, 0.95)
    assert exported["mle_estimate"].tolist() == [0.0, 0.0]
    assert not np.signbit(exported["mle_estimate"]).any()
    displayed = h.ratings_product_table(None, dust_mle, 0.95)
    assert displayed["MLE d′"].tolist() == ["0.00", "0.00"]


@pytest.mark.parametrize(
    ("csv_text", "expected_rows"),
    [
        # Bottom empty category ("1" dropped)
        (
            "product,1,2,3,4,5\nRef,0,5,8,6,4\nTest,0,8,7,5,3\n",
            [
                ("tau_1 (1 | 2)", "—"),
                ("tau_2 (2 | 3)", "finite"),
                ("tau_3 (3 | 4)", "finite"),
                ("tau_4 (4 | 5)", "finite"),
            ],
        ),
        # Top empty category ("5" dropped)
        (
            "product,1,2,3,4,5\nRef,4,6,8,5,0\nTest,6,7,5,4,0\n",
            [
                ("tau_1 (1 | 2)", "finite"),
                ("tau_2 (2 | 3)", "finite"),
                ("tau_3 (3 | 4)", "finite"),
                ("tau_4 (4 | 5)", "—"),
            ],
        ),
        # Interior empty category ("3" dropped -> merged cut "MLE (2 | 4)" appended)
        (
            "product,1,2,3,4,5\nRef,4,7,0,6,5\nTest,7,6,0,5,3\n",
            [
                ("tau_1 (1 | 2)", "finite"),
                ("tau_2 (2 | 3)", "—"),
                ("tau_3 (3 | 4)", "—"),
                ("tau_4 (4 | 5)", "finite"),
                ("MLE (2 | 4)", "finite"),
            ],
        ),
    ],
)
def test_ratings_boundary_alignment_across_empty_category_drops(
    csv_text, expected_rows
):
    data = h.parse_ratings_csv(csv_text, scale_type="standard")
    mle, _ = h.cached_ratings_mle(data, h.RatingsOptions(scale_type="standard"))
    assert mle.converged
    bayes = _mock_ratings_bayes_fit(
        products=("Ref", "Test"),
        categories=("1", "2", "3", "4", "5"),
        scale_type="standard",
        reference="Ref",
    )
    table = h.ratings_boundary_table(bayes, mle, 0.95)
    assert list(table["Boundary"]) == [label for label, _ in expected_rows]
    for idx, (_, kind) in enumerate(expected_rows):
        val = table.iloc[idx]["MLE"]
        if kind == "—":
            assert val == "—"
        else:
            assert val != "—"
    if len(expected_rows) == 5:
        assert table.iloc[4]["Bayes mean"] == "—"


def test_ratings_jar_ideal_collision_matrix_and_pairwise_matching():
    csv_text = "product,1,2,3,4,5\nIdeal,5,12,20,10,4\nIdeal (0),3,8,22,14,6\n"
    data = h.parse_ratings_csv(csv_text, scale_type="jar")
    mle, _ = h.cached_ratings_mle(data, h.RatingsOptions(scale_type="jar"))
    assert mle.converged
    bayes = _mock_ratings_bayes_fit(
        products=("Ideal", "Ideal (0)"),
        categories=("1", "2", "3", "4", "5"),
        scale_type="jar",
        reference="ideal",
    )
    mat = h.ratings_superiority_matrix(bayes)
    assert mat is not None
    assert mat.loc["Ideal", "Ideal"] == 0.5
    assert mat.loc["Ideal (0)", "Ideal (0)"] == 0.5
    # Must reflect the product-vs-product row (0.22), NOT baseline row (0.91).
    assert mat.loc["Ideal", "Ideal (0)"] == pytest.approx(0.22)
    assert mat.loc["Ideal (0)", "Ideal"] == pytest.approx(0.78)

    paired = h.ratings_pairwise_export(bayes, mle, 0.95)
    assert len(paired) == 3
    # Baseline and product-pair rows for ("Ideal", "Ideal (0)") stay distinct.
    assert paired.iloc[0]["mle_estimate"] == pytest.approx(
        mle.pairwise_summary.iloc[0]["estimate"]
    )
    assert paired.iloc[2]["mle_estimate"] == pytest.approx(
        mle.pairwise_summary.iloc[2]["estimate"]
    )
    assert paired.iloc[0]["mle_estimate"] != pytest.approx(
        paired.iloc[2]["mle_estimate"]
    )


def test_ratings_plots_and_executable_snippets_preserve_product_names(capsys):
    presets = h.ratings_presets()
    jar1 = presets["5-point JAR sweetness (single product)"]
    opts_jar = h.RatingsOptions(scale_type="jar")
    mle_jar, _ = h.cached_ratings_mle(jar1, opts_jar)
    assert mle_jar.converged
    code_jar = h.generate_ratings_code(jar1, opts_jar, {}, mle_only=True)
    assert "products=['Product 1']" in code_jar
    scope: dict = {}
    exec(code_jar, scope)
    capsys.readouterr()
    assert scope["mle"].products == ("Product 1",)
    pd.testing.assert_frame_equal(scope["mle"].product_summary, mle_jar.product_summary)
    pd.testing.assert_frame_equal(
        scope["mle"].ideal_proportions, mle_jar.ideal_proportions
    )

    hostile = h.parse_ratings_csv(
        'product,rating,subject_id\n"=1+1",1,01\n"=1+1",3,NA\n'
        '"O\'Neil <script>",2,01\n"O\'Neil <script>",4,NA\n',
        scale_type="standard",
        n_categories=4,
    )
    opts_std = h.RatingsOptions(scale_type="standard")
    mle_h, _ = h.cached_ratings_mle(hostile, opts_std)
    code_h = h.generate_ratings_code(hostile, opts_std, {}, mle_only=True)
    scope_h: dict = {}
    exec(code_h, scope_h)
    capsys.readouterr()
    pd.testing.assert_frame_equal(scope_h["mle"].product_summary, mle_h.product_summary)
    assert "'=1+1" in h.sanitize_csv_for_download(
        h.ratings_product_export(None, mle_h, 0.95)
    )

    bayes_code = h.generate_ratings_code(
        jar1,
        opts_jar,
        {
            "backend": "numpyro",
            "chains": 2,
            "tune": 100,
            "draws": 100,
            "random_seed": 42,
        },
        comparison=True,
    )
    ast.parse(bayes_code)
    assert "Prior.half_normal" in bayes_code and "ratings_mle(" in bayes_code

    hier_data = presets["Panelist scale usage (hierarchical)"]
    hier_code = h.generate_ratings_code(
        hier_data,
        h.RatingsOptions(scale_type="standard", hierarchical=True),
        {
            "backend": "numpyro",
            "chains": 2,
            "tune": 100,
            "draws": 100,
            "random_seed": 42,
        },
    )
    ast.parse(hier_code)
    assert (
        "hierarchical_ratings_bayes(" in hier_code and "ratings_mle(" not in hier_code
    )

    bayes_fit = _mock_ratings_bayes_fit(
        products=("=1+1", "O'Neil <script>"),
        categories=(
            "Much too low",
            "Slightly too low",
            "Just about right",
            "Slightly too high",
            "Much too high",
        ),
        scale_type="jar",
        reference="ideal",
        hierarchical=True,
    )
    forest = h.make_ratings_forest_figure(bayes_fit, None, 0.5, 0.95)
    assert "&lt;script&gt;" in str(forest.layout.yaxis.ticktext)
    assert h.make_ratings_prob_best_figure(bayes_fit).data
    assert h.make_ratings_ideal_figure(bayes_fit, None).data
    assert h.make_ratings_ideal_figure(None, mle_jar).data
    sup = h.make_ratings_superiority_figure(bayes_fit)
    assert sup is not None and sup.data


def test_apptest_ratings_mle_presets_jar_and_separation(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", dict)
    app = app_test.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == [
        "Compare",
        "A-not-A and similar",
        "Priors and protocols",
        "Sample size",
        "Panel",
        "Ratings",
        "Ranking",
    ]
    rat = app.tabs[-2]
    assert any("ratings_mle(" in c.value for c in rat.code)
    assert any(
        "Install a sampler to fit the Bayesian ratings model." in m.value
        for m in rat.markdown
    )
    assert len(rat.get("download_button")) == 3

    app.selectbox(key="rat-preset").set_value(
        "5-point JAR sweetness (single product)"
    ).run()
    rat = app.tabs[-2]
    assert not app.exception
    assert any("Expected category profile at ideal" in m.value for m in rat.markdown)
    assert any("products=['Product 1']" in c.value for c in rat.code)

    app.selectbox(key="rat-preset").set_value(
        "Panelist scale usage (hierarchical)"
    ).run()
    rat = app.tabs[-2]
    assert app.checkbox(key="rat-hierarchical").value
    assert any("fits aggregate ratings only" in c.value for c in rat.caption)
    app.checkbox(key="rat-hierarchical").uncheck().run()
    rat = app.tabs[-2]
    assert any("repeated ratings" in c.value for c in rat.caption)
    assert any("ratings_mle(" in c.value for c in rat.code)

    # Separated data with hostile label shows escaped warning and no charts/downloads.
    app.selectbox(key="rat-preset").set_value("Your data").run()
    app.text_area(key="rat-paste").set_value(
        "product,1,2,3\nRef,10,0,0\n<script>,0,0,10\n"
    ).run()
    rat = app.tabs[-2]
    assert not app.exception
    assert any(r"\<script\>" in w.value for w in rat.warning)
    assert not rat.get("plotly_chart") and not rat.get("download_button")

    # Dropped-category warning still renders when MLE fails due to separation.
    app.text_area(key="rat-paste").set_value(
        "product,1,2,3,4,5\nA,0,5,3,0,0\nB,0,0,3,4,2\n"
    ).run()
    rat = app.tabs[-2]
    assert any("Dropped empty rating categories" in w.value for w in rat.warning)
    assert any("separated" in w.value for w in rat.warning)


def test_apptest_ratings_bayesian_snapshot_and_hierarchical(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(
        h, "available_mcmc_backends", lambda: {"NumPyro": ("numpyro", None)}
    )
    state: dict = {"calls": 0, "error": None}

    def fake_fit(data, opts, sampling):
        state["calls"] += 1
        if state["error"] is not None:
            raise state["error"]
        return (
            _mock_ratings_bayes_fit(
                products=data.products,
                categories=data.categories,
                scale_type=opts.scale_type,
                reference="ideal" if opts.scale_type == "jar" else data.products[0],
                hierarchical=opts.hierarchical,
            ),
            ("mock bayes warning",),
        )

    monkeypatch.setattr(h, "fit_ratings", fake_fit)
    app = app_test.from_file(str(APP), default_timeout=60).run()
    app.button(key="rat-run").click().run()
    rat = app.tabs[-2]
    assert state["calls"] == 1
    assert not app.exception
    assert any("mock bayes warning" in w.value for w in rat.warning)
    assert any("Chance each product rates highest" in m.value for m in rat.markdown)
    assert any("Chance row product rates higher" in m.value for m in rat.markdown)
    paired_code = rat.code[-1].value
    assert "ratings_bayes(" in paired_code and "ratings_mle(" in paired_code

    app.checkbox(key="rat-compare").uncheck().run()
    assert "ratings_mle(" not in app.tabs[-2].code[-1].value
    assert not any("Inputs changed" in w.value for w in app.tabs[-2].warning)

    app.checkbox(key="rat-compare").check().run()
    app.number_input(key="rat-draws").set_value(20).run()
    assert app.tabs[-2].code[-1].value == paired_code
    assert any("Inputs changed" in w.value for w in app.tabs[-2].warning)

    # Clearing delta or selecting an invalid scale keeps the last Bayesian fit visible.
    app.number_input(key="rat-delta").set_value(None).run()
    assert not app.exception
    assert app.tabs[-2].error
    assert app.tabs[-2].code[-1].value == paired_code
    assert any("Inputs changed" in w.value for w in app.tabs[-2].warning)
    app.number_input(key="rat-delta").set_value(0.5).run()
    app.selectbox(key="rat-preset").set_value(
        "5-point JAR sweetness (single product)"
    ).run()
    app.selectbox(key="rat-scale").set_value("standard").run()
    assert app.tabs[-2].error
    assert app.tabs[-2].code[-1].value == paired_code
    app.selectbox(key="rat-preset").set_value("7-point hedonic (2 products)").run()

    state["error"] = RuntimeError("Sampler <script> failed")
    app.button(key="rat-run").click().run()
    assert app.tabs[-2].code[-1].value == paired_code
    assert any(r"\<script\>" in e.value for e in app.tabs[-2].error)

    state["error"] = None
    app.selectbox(key="rat-preset").set_value(
        "Panelist scale usage (hierarchical)"
    ).run()
    app.button(key="rat-run").click().run()
    rat = app.tabs[-2]
    assert any("Between-subject scale-usage SD" in m.value for m in rat.markdown)
    assert any("Subject scale-usage shifts" in m.value for m in rat.markdown)
    assert any(
        "population-marginal predicted category probabilities" in m.value
        for m in rat.markdown
    )
    assert "hierarchical_ratings_bayes(" in rat.code[-1].value
    assert "ratings_mle(" not in rat.code[-1].value


def test_ratings_small_and_near_unit_weights_preview_and_codegen():
    small_csv = (
        "product,rating,weight\nA,1,0.00001\nA,2,0.00001\nB,1,0.00001\nB,2,0.00001\n"
    )
    small = h.parse_ratings_csv(small_csv, scale_type="standard")
    raw_prev = small.preview()
    assert raw_prev.iloc[0, 1] == pytest.approx(1e-5)
    assert raw_prev.iloc[1, 2] == pytest.approx(1e-5)
    disp = h.format_ratings_preview(small)
    assert disp.iloc[0, 1] == "1e-05"
    assert disp.iloc[1, 2] == "1e-05"

    near_unit_csv = (
        "product,rating,weight\nA,1,1.0000000000000002\nA,2,1\nB,1,1\nB,2,1\n"
    )
    near_unit = h.parse_ratings_csv(near_unit_csv, scale_type="standard")
    opts = h.RatingsOptions(scale_type="standard")
    mle, _ = h.cached_ratings_mle(near_unit, opts)
    assert mle.is_weighted_likelihood is True
    code = h.generate_ratings_code(near_unit, opts, {}, mle_only=True)
    ns: dict[str, object] = {}
    with pytest.warns(UserWarning, match="pseudo-likelihood"):
        exec(code, ns)
    assert ns["data"]["weight"].tolist() == near_unit.frame()["weight"].tolist()
    assert ns["mle"].is_weighted_likelihood is True

    assert (
        h.format_ratings_reference("ideal", "jar", ("Ideal", "Ideal (0)"))
        == "Ideal at d′ = 0"
    )
    assert (
        h.format_ratings_reference("reference", "relative", ("Reference",))
        == "Reference at d′ = 0"
    )


def test_history_calibration_cache_and_generated_code():
    rows = h.HISTORY_PRESETS["Consistent category"]
    assert not h.history_noise_items({"triangle": 1.2, "tetrad": 1.2})
    assert h.history_protocol_notice(("tetrad",), "tetrad") == ""
    assert "assumed" in h.history_protocol_notice(("tetrad",), "triangle")
    noise = h.history_noise_items({"triangle": 1.2, "tetrad": 1.0})
    fit, _ = h.fit_dashboard_history(rows, 0.2, "triangle", noise)
    base, _ = h.fit_dashboard_history(rows, 0.2, "triangle")
    base_hex, _ = h.fit_dashboard_history(rows, 0.2, "hexad")
    with_safeguard, _ = h.fit_dashboard_history(rows, 0.25, "triangle", noise)
    assert fit.map_prior is with_safeguard.map_prior
    assert base.map_prior is base_hex.map_prior
    assert fit.noise_calibrated and not base.noise_calibrated
    assert fit.map_summary != base.map_summary
    assert "Tetrad = 1.00, Triangle = 1.20" in h.history_protocol_notice(
        ("tetrad",), "triangle", noise
    )
    adjusted_plan = h.planning_protocol_notice((fit.prior,), "triangle")
    assert "adjusted to the Triangle scale" in adjusted_plan
    assert "Priors and protocols" in adjusted_plan
    unadjusted_plan = h.planning_protocol_notice((base.prior,), "hexad")
    assert "Equal perceptual noise is assumed" in unadjusted_plan
    assert "choose Hexad in Priors and protocols" in unadjusted_plan
    assert h.planning_protocol_notice((base.prior,), "tetrad") == ""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Historical mixture l1_error")
        code = h.generate_history_code(rows, 0.2, 16, 31, "triangle", 1.5, 0.95, noise)
        replay = _execute(code)
    assert replay["history"].prior == fit.prior
    assert replay["conflict"] == fit.evaluate_conflict(16, 31)
    uncalibrated = h.generate_history_code(rows, 0.2, 16, 31, "triangle", 1.5, 0.95)
    assert "protocol_noise" not in uncalibrated and "target_method" not in uncalibrated


def test_apptest_history_noise_resets_and_refits_sample_size(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(h, "available_mcmc_backends", lambda: {})
    app = app_test.from_file(str(APP), default_timeout=90).run()
    app.radio(key="compare-mode").set_value("Use past tests").run()
    assert not any(
        (widget.key or "").startswith("hist-noise") for widget in app.number_input
    )
    app.selectbox(key="hist_method").set_value("triangle").run()
    assert (
        sum("Equal perceptual noise across protocols" in c.value for c in app.caption)
        == 1
    )
    app.number_input(key="hist-noise-triangle").set_value(1.2).run()
    assert any("Past tests are adjusted" in c.value for c in app.caption)
    assert any("protocol_noise=" in c.value for c in app.code)
    app.number_input(key="hist-noise-tetrad").set_value(1.2).run()
    assert not any("protocol_noise=" in c.value for c in app.code)
    app.number_input(key="hist-noise-tetrad").set_value(1.0).run()
    app.selectbox(key="assurance-analysis-prior").set_value(
        "Consistent category (synthetic)"
    ).run()
    app.number_input(key="assurance-max").set_value(12).run()
    app.button(key="assurance-compute").click().run()
    prior = app.session_state["assurance-result"][0]["analysis_prior"]
    assert prior.history_target_method == "triangle"
    assert any(
        "adjusted to the Triangle scale" in c.value
        and "Priors and protocols" in c.value
        for c in app.caption
    )
    app.selectbox(key="assurance-method").set_value("hexad").run()
    app.button(key="assurance-compute").click().run()
    assert any(
        "choose Hexad in Priors and protocols" in c.value for c in app.caption
    )
    app.selectbox(key="assurance-method").set_value("triangle").run()
    app.selectbox(key="hist_preset").set_value("Your data").run()
    assert app.number_input(key="hist-noise-tetrad").value == 1.0
    assert app.number_input(key="hist-noise-triangle").value == 1.0
    app.number_input(key="hist-noise-tetrad").set_value(1.2).run()
    app.text_area(key="hist_paste").set_value(
        h.HISTORY_SAMPLE_CSV.replace("12,30,Triangle", "13,30,Triangle")
    ).run()
    assert app.number_input(key="hist-noise-tetrad").value == 1.0
    app.selectbox(key="hist_method").set_value("duotrio").run()
    app.number_input(key="hist-noise-duotrio").set_value(1.2).run()
    app.selectbox(key="assurance-analysis-prior").set_value("Your past tests").run()
    app.button(key="assurance-compute").click().run()
    prior = app.session_state["assurance-result"][0]["analysis_prior"]
    assert prior.history_target_method is None and not prior.history_noise_calibrated
    app.number_input(key="hist-noise-tetrad").set_value(1.2).run()
    app.button(key="assurance-compute").click().run()
    prior = app.session_state["assurance-result"][0]["analysis_prior"]
    assert prior.history_target_method == "triangle" and prior.history_noise_calibrated
    assert not app.error and not app.exception
    assert not any("equal perceptual noise" in w.value.lower() for w in app.warning)
