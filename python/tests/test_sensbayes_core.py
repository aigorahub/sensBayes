"""Core unit tests for sensbayes (zero MCMC dependencies required).

Covers:
- Chebyshev surrogate accuracy (< 1e-12 vs exact integrals),
  C1 tail smoothness above d'=8, finite log1m_psi, byte-identical packaged JSON.
- Tier 1 exact mode-centered adaptive quadrature vs embedded brute-force
  scipy.integrate reference posteriors across ALL 1D and 2D cases in
  shared/test_cases.json (k=0, k/n<=p_g, k=n, n=1000, n=10000, 2D large-n, anota).
- Warmed median timing < 1 ms for ALL nine protocols (6 1D and 3 2D).
- Clean-subprocess lazy-import isolation (none of pymc/pytensor/nutpie/
  numpyro/jax/arviz loaded on import) and missing-extra ImportError messages.
- BayesDiscrimResult methods (summary, hdi, prob_similar, prob_different,
  to_dict, to_json, plot, lazy to_arviz) and Bayesian assurance calibration.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest
from scipy import integrate

import sensbayes
from sensbayes import (
    AssuranceResult,
    BayesDiscrimResult,
    Normal,
    Prior,
    TruncatedNormal,
    Uniform,
    assurance,
    discrim_bayes,
    hierarchical_discrim,
)
from sensbayes.surrogates import (
    CHEBYSHEV_PROTOCOLS,
    PROTOCOLS_1D,
    get_surrogate_spec,
    log1m_psi,
    p_guess,
    psi,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"
PKG_COEFFS_PATH = (
    REPO_ROOT / "python" / "src" / "sensbayes" / "data" / "chebyshev_coeffs.json"
)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x * _INV_SQRT2)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _exact_integral(proto: str, d: float) -> float:
    if d <= 0.0:
        return {
            "twoafc": 0.5,
            "threeafc": 1 / 3,
            "duotrio": 0.5,
            "triangle": 1 / 3,
            "tetrad": 1 / 3,
            "hexad": 0.1,
        }[proto]
    if proto in ("twoafc", "threeafc"):
        # Condition on the maximum of the noise samples.
        noise_samples = 1 if proto == "twoafc" else 2
        value, _ = integrate.quad(
            lambda z: (
                noise_samples * _norm_pdf(z) * _norm_cdf(z) ** (noise_samples - 1)
                * _norm_sf(z - d)
            ),
            -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13,
        )
        return float(value)
    if proto == "duotrio":
        def slope(x: float) -> float:
            z2, z6 = x / math.sqrt(2), x / math.sqrt(6)
            return (
                math.erf(z6 * _INV_SQRT2) * _norm_pdf(z2) / math.sqrt(2)
                + math.erf(z2 * _INV_SQRT2) * _norm_pdf(z6) / math.sqrt(6)
            )

        return 0.5 + float(integrate.quad(slope, 0, d, epsabs=1e-14)[0])
    if proto == "triangle":
        # Integrate the analytic derivative from the guessing probability.
        def slope(x: float) -> float:
            return math.exp(-x * x / 12) * math.erf(x / 2) / math.sqrt(3 * math.pi)

        return 1 / 3 + float(integrate.quad(slope, 0, d, epsabs=1e-14)[0])
    if proto == "tetrad":
        # The maximum of the lower product's two samples precedes both
        # samples from the upper product. Either product can be lower.
        value, _ = integrate.quad(
            lambda z: (
                2 * _norm_pdf(z) * _norm_cdf(z)
                * (_norm_sf(z - d) ** 2 + _norm_sf(z + d) ** 2)
            ),
            -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13,
        )
        return float(value)
    if proto == "hexad":
        # Condition on the maximum of the lower group of three observations.
        # A correct sorting can put either product in the lower group.
        value, _ = integrate.quad(
            lambda z: (
                3.0
                * _norm_pdf(z)
                * _norm_cdf(z) ** 2
                * (_norm_sf(z - d) ** 3 + _norm_sf(z + d) ** 3)
            ),
            -np.inf,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-13,
        )
        return float(value)
    raise ValueError(proto)


@pytest.fixture(scope="module")
def shared_test_cases() -> dict:
    path = SHARED_DIR / "test_cases.json"
    assert path.is_file(), f"Missing shared fixture: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# Surrogates Accuracy, C1 Smooth Tail, Safe log1m_psi, Packaged JSON


class TestSurrogates:
    def test_packaged_chebyshev_json_byte_identical(self) -> None:
        shared_bytes = (SHARED_DIR / "chebyshev_coeffs.json").read_bytes()
        pkg_bytes = PKG_COEFFS_PATH.read_bytes()
        r_coeffs = REPO_ROOT / "r" / "inst" / "extdata" / "chebyshev_coeffs.json"
        assert pkg_bytes == r_coeffs.read_bytes() == shared_bytes

    @pytest.mark.parametrize("proto", PROTOCOLS_1D)
    def test_exact_integral_accuracy_under_1e12(self, proto: str) -> None:
        # Dense non-node test points across [0, 8]
        d_grid = np.linspace(0.0, 8.0, 81)
        approx = psi(d_grid, proto)
        exact = np.array([_exact_integral(proto, float(d)) for d in d_grid])
        max_err = float(np.max(np.abs(approx - exact)))
        assert max_err < 1e-12, f"{proto}: max_err={max_err:.3e}"
        assert approx[0] == pytest.approx(p_guess(proto), abs=1e-15)

    @pytest.mark.parametrize("proto", CHEBYSHEV_PROTOCOLS)
    def test_c1_tail_continuity_and_monotonicity(self, proto: str) -> None:
        h = 1e-4
        # 2nd-order one-sided finite differences eliminate O(h) curvature bias at d'=8.
        p_m2 = float(psi(8.0 - 2.0 * h, proto))
        p_m1 = float(psi(8.0 - h, proto))
        p_0 = float(psi(8.0, proto))
        p_p1 = float(psi(8.0 + h, proto))
        p_p2 = float(psi(8.0 + 2.0 * h, proto))
        deriv_left = (3.0 * p_0 - 4.0 * p_m1 + p_m2) / (2.0 * h)
        deriv_right = (-3.0 * p_0 + 4.0 * p_p1 - p_p2) / (2.0 * h)
        assert abs(deriv_right - deriv_left) <= max(1e-7 * abs(deriv_left), 1e-10)

        # Monotonic approach to 1.0 above d'=8
        d_tail = np.array([8.0, 8.5, 9.0, 10.0, 12.0, 20.0, 50.0])
        vals = psi(d_tail, proto)
        assert np.all(np.diff(vals) >= -1e-15)
        assert vals[-1] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.isfinite(vals))

    @pytest.mark.parametrize("proto", PROTOCOLS_1D)
    def test_log1m_psi_finite_at_large_dprime(self, proto: str) -> None:
        d_large = np.array([0.0, 4.0, 8.0, 10.0, 20.0, 40.0])
        vals = log1m_psi(d_large, proto)
        assert np.all(np.isfinite(vals)), f"Non-finite log1m_psi for {proto}: {vals}"
        assert np.all(vals < 0.0)
        assert np.all(np.diff(vals) <= 1e-12)
        # Verify consistency with log(1 - psi) at d'=4
        expected_4 = math.log(1.0 - float(psi(4.0, proto)))
        assert float(vals[1]) == pytest.approx(expected_4, rel=1e-9, abs=1e-11)

    def test_protocol_aliases(self) -> None:
        assert float(psi(1.5, "2-AFC")) == pytest.approx(
            float(psi(1.5, "twoAFC")), abs=1e-15
        )
        assert float(psi(1.5, "3-AFC")) == pytest.approx(
            float(psi(1.5, "threeAFC")), abs=1e-15
        )
        assert float(psi(1.5, "duo-trio")) == pytest.approx(
            float(psi(1.5, "duotrio")), abs=1e-15
        )
        spec = get_surrogate_spec("3-AFC")
        assert spec.name == "threeafc"


# Tier 1 Exact Quadrature vs Brute-Force Reference Posteriors


class TestTier1Grid:
    def test_all_1d_cases_match_reference_posterior(
        self, shared_test_cases: dict
    ) -> None:
        for proto, cases in shared_test_cases["unreplicated_1d"].items():
            for case in cases:
                ref = case["reference_posterior"]
                res = discrim_bayes(case["k"], case["n"], method=proto)
                tol = 1e-4
                assert abs(res.mean - ref["mean"]) < tol, f"{proto}/{case['name']} mean"
                assert abs(res.median - ref["median"]) < tol, (
                    f"{proto}/{case['name']} median"
                )
                assert abs(res.sd - ref["sd"]) < tol, f"{proto}/{case['name']} sd"
                lo, hi = res.hdi(0.95)
                assert abs(lo - ref["hdi_95"][0]) < tol, (
                    f"{proto}/{case['name']} hdi_lo"
                )
                assert abs(hi - ref["hdi_95"][1]) < tol, (
                    f"{proto}/{case['name']} hdi_hi"
                )
                assert abs(res.prob_similar(1.0) - ref["prob_similar_1"]) < tol, (
                    f"{proto}/{case['name']} p_sim"
                )
                assert abs(res.prob_different(1.0) - ref["prob_different_1"]) < tol, (
                    f"{proto}/{case['name']} p_diff"
                )

    def test_all_2d_cases_match_reference_posterior(
        self, shared_test_cases: dict
    ) -> None:
        for proto, cases in shared_test_cases["unreplicated_2d"].items():
            for case in cases:
                ref = case["reference_posterior"]
                if proto == "anota":
                    res = discrim_bayes(
                        method="A-not-A",
                        hits=case["hits"],
                        n_a=case["n_a"],
                        false_alarms=case["false_alarms"],
                        n_not_a=case["n_not_a"],
                    )
                elif proto == "samediff":
                    res = discrim_bayes(
                        method="same-different",
                        data=(case["ss"], case["ds"], case["sd"], case["dd"]),
                    )
                else:
                    res = discrim_bayes(
                        method="2-AC",
                        data=(case["n_a"], case["n_no_pref"], case["n_b"]),
                    )
                tol = 1e-4
                assert abs(res.mean - ref["mean"]) < tol, f"{proto}/{case['name']} mean"
                assert abs(res.median - ref["median"]) < tol, (
                    f"{proto}/{case['name']} median"
                )
                assert abs(res.sd - ref["sd"]) < tol, f"{proto}/{case['name']} sd"
                lo, hi = res.hdi(0.95)
                assert abs(lo - ref["hdi_95"][0]) < tol, (
                    f"{proto}/{case['name']} hdi_lo"
                )
                assert abs(hi - ref["hdi_95"][1]) < tol, (
                    f"{proto}/{case['name']} hdi_hi"
                )
                assert abs(res.prob_similar(1.0) - ref["prob_similar_1"]) < tol, (
                    f"{proto}/{case['name']} p_sim"
                )
                assert abs(res.prob_different(1.0) - ref["prob_different_1"]) < tol, (
                    f"{proto}/{case['name']} p_diff"
                )
                assert res.tau_summary is not None
                assert math.isfinite(res.tau_summary["mean"])
                assert res.tau_summary["sd"] >= 0.0

    def test_anota_requires_keyword_only_and_matches_sensr_direction(self) -> None:
        # Require explicit hits and false-alarm counts for A-not-A.
        with pytest.raises(ValueError, match="keyword-only"):
            discrim_bayes(10, 20, method="anota")
        with pytest.raises(ValueError, match="keyword-only"):
            discrim_bayes(method="anota", data=(10, 20, 3, 20))

        # Asymmetric: high hits (16/20), low false alarms (3/20) -> strong d'.
        strong = discrim_bayes(
            method="anota", hits=16, n_a=20, false_alarms=3, n_not_a=20
        )
        # Reversed: low hits (3/20), high false alarms (16/20) -> near 0 on [0, 8].
        weak = discrim_bayes(
            method="anota", hits=3, n_a=20, false_alarms=16, n_not_a=20
        )
        assert strong.mean > 1.3
        assert weak.mean < 0.25

    def test_twoac_signed_prior_supports_negative_dprime(self) -> None:
        res = discrim_bayes(
            method="2-AC",
            data=(25, 5, 4),
            dprime_prior=Normal(0.0, 2.0),
        )
        assert res.mean < -0.5

    def test_custom_priors_and_validation(self) -> None:
        r_unif = discrim_bayes(
            18, 30, method="triangle", dprime_prior=Uniform(0.0, 6.0)
        )
        r_trunc = discrim_bayes(
            18, 30, method="triangle", dprime_prior=TruncatedNormal(1.0, 1.0, 0.0, 8.0)
        )

        def likelihood(d: float) -> float:
            pc = _exact_integral("triangle", d)
            return pc**18 * (1.0 - pc) ** 12

        def truncated_weight(d: float) -> float:
            return likelihood(d) * math.exp(-0.5 * (d - 1.0) ** 2)

        for fit, hi, weight in (
            (r_unif, 6.0, likelihood),
            (r_trunc, 8.0, truncated_weight),
        ):
            mass, _ = integrate.quad(weight, 0.0, hi, epsabs=1e-16)
            moment, _ = integrate.quad(lambda d: d * weight(d), 0.0, hi, epsabs=1e-16)
            assert fit.mean == pytest.approx(moment / mass, abs=1e-5)
        with pytest.raises(ValueError):
            discrim_bayes(31, 30, method="triangle")
        with pytest.raises(ValueError):
            discrim_bayes(-1, 30, method="triangle")


# Tier 1 Warmed Timing (dim=1): < 1 ms locally (< 2.5 ms on shared CI runners)


class TestTier1Timing:
    @pytest.mark.parametrize(
        "label,kwargs",
        [
            ("twoafc", {"correct": 24, "total": 30, "method": "twoafc"}),
            ("threeafc", {"correct": 22, "total": 30, "method": "3-AFC"}),
            ("duotrio", {"correct": 21, "total": 30, "method": "duotrio"}),
            ("triangle", {"correct": 18, "total": 30, "method": "triangle"}),
            ("tetrad", {"correct": 20, "total": 30, "method": "tetrad"}),
            ("hexad", {"correct": 13, "total": 30, "method": "hexad"}),
            (
                "anota",
                {
                    "method": "anota",
                    "hits": 16,
                    "n_a": 20,
                    "false_alarms": 5,
                    "n_not_a": 20,
                },
            ),
            ("samediff", {"method": "samediff", "data": (16, 4, 7, 13)}),
            ("twoac", {"method": "twoac", "data": (4, 8, 18)}),
        ],
    )
    def test_tier1_under_1ms_after_warmup(self, label: str, kwargs: dict) -> None:
        # Warm up Numba JIT + caches
        for _ in range(5):
            discrim_bayes(**kwargs)

        times_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            discrim_bayes(**kwargs)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = float(np.median(times_ms))
        is_ci = os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}
        limit_ms = 2.5 if is_ci else 1.0
        assert median_ms < limit_ms, (
            f"{label} Tier 1 median runtime {median_ms:.3f} ms >= {limit_ms:.1f} ms"
        )


# Lazy-Import Isolation & Missing-Backend ImportError Messages


class TestLazyImports:
    def test_top_level_import_pulls_no_mcmc_packages(self) -> None:
        code = (
            "import sys, sensbayes; "
            "forbidden = ('pymc', 'pytensor', 'nutpie', 'numpyro', 'jax', 'arviz'); "
            "loaded = [m for m in forbidden if any("
            "k == m or k.startswith(m + '.') for k in sys.modules)]; "
            "assert not loaded, f'Eagerly imported: {loaded}'; "
            "print('CLEAN')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "CLEAN" in proc.stdout

    def test_missing_backend_raises_clear_install_hint(self) -> None:
        if (
            importlib.util.find_spec("pymc") is None
            or importlib.util.find_spec("nutpie") is None
        ):
            with pytest.raises(
                ImportError, match=r'pip install "sensbayes\[bayes-pymc\]"'
            ):
                hierarchical_discrim(
                    [2, 3, 4], [4, 4, 4], method="triangle", backend="pymc"
                )

        if (
            importlib.util.find_spec("numpyro") is None
            or importlib.util.find_spec("jax") is None
        ):
            with pytest.raises(
                ImportError, match=r'pip install "sensbayes\[bayes-numpyro\]"'
            ):
                hierarchical_discrim(
                    [2, 3, 4], [4, 4, 4], method="triangle", backend="numpyro"
                )

        if importlib.util.find_spec("arviz") is None:
            res = discrim_bayes(18, 30, method="triangle")
            with pytest.raises(
                ImportError, match=r'pip install "sensbayes\[bayes-pymc\]"'
            ):
                res.to_arviz()


# Result Container, Plotting, and Bayesian Assurance


class TestResultsPlotsAndAssurance:
    def test_result_methods_and_json_roundtrip(self) -> None:
        res = discrim_bayes(18, 30, method="triangle")
        assert isinstance(res, BayesDiscrimResult)
        assert not res.is_hierarchical

        df = res.summary()
        assert "d_prime" in df.index
        for col in ("mean", "sd", "median", "hdi_low", "hdi_high"):
            assert col in df.columns

        hdi89 = res.hdi(0.89)
        hdi95 = res.hdi(0.95)
        assert hdi95[0] <= hdi89[0] <= res.median <= hdi89[1] <= hdi95[1]
        assert res.prob_similar(1.0) + res.prob_different(1.0) == pytest.approx(
            1.0, abs=1e-12
        )

        as_dict = res.to_dict()
        as_json = res.to_json()
        parsed = json.loads(as_json)
        assert parsed["protocol"] == "triangle"
        assert parsed["engine"] == "grid"
        assert parsed["d_prime"]["mean"] == pytest.approx(as_dict["d_prime"]["mean"])

        fig = res.plot(rope=1.0)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2
        assert "BayesDiscrimResult" in str(res)

    def test_assurance_monotonicity_and_mc_calibration(self) -> None:
        # Monotonicity with sample size for point design prior
        a30 = assurance(
            method="tetrad",
            design_prior=1.5,
            sample_size=30,
            criterion="difference",
            delta=0.5,
        )
        a80 = assurance(
            method="tetrad",
            design_prior=1.5,
            sample_size=80,
            criterion="difference",
            delta=0.5,
        )
        a150 = assurance(
            method="tetrad",
            design_prior=1.5,
            sample_size=150,
            criterion="difference",
            delta=0.5,
        )
        assert isinstance(a30, AssuranceResult)
        assert 0.0 <= a30.assurance <= a80.assurance <= a150.assurance <= 1.0

        # Solve for target assurance and verify returned sample size achieves it
        solved = assurance(
            method="tetrad",
            design_prior=Prior.truncated_normal(1.6, 0.3, 0.0, 8.0),
            target_assurance=0.80,
            criterion="difference",
            delta=0.5,
            n_min=10,
            n_max=300,
        )
        assert solved.reached_target
        assert solved.assurance >= 0.80

        # Monte Carlo calibration check against exact assurance for fixed n=50
        design_p = Prior.truncated_normal(1.5, 0.4, 0.0, 8.0)
        exact = assurance(
            method="tetrad",
            design_prior=design_p,
            sample_size=50,
            criterion="difference",
            delta=0.5,
            prob_threshold=0.95,
        )
        rng = np.random.default_rng(12345)
        # Rejection sample from TruncatedNormal(1.5, 0.4, 0, 8)
        raw_d = rng.normal(1.5, 0.4, size=10000)
        d_draws = raw_d[(raw_d >= 0.0) & (raw_d <= 8.0)][:5000]
        p_draws = psi(d_draws, "tetrad")
        k_draws = rng.binomial(50, p_draws)
        assert exact.critical_k_range is not None
        mc_est = float(np.mean(k_draws >= exact.critical_k_range[0]))
        assert abs(mc_est - exact.assurance) < 0.02

        # HDI-width criterion works cleanly
        width_res = assurance(
            method="twoafc",
            design_prior=1.2,
            sample_size=60,
            criterion="hdi_width",
            max_hdi_width=1.0,
        )
        assert 0.0 <= width_res.assurance <= 1.0

    def test_hdi_prob_does_not_corrupt_hdi_95(self) -> None:
        fit = discrim_bayes(18, 30, method="triangle", hdi_prob=0.80)
        fit_ref = discrim_bayes(18, 30, method="triangle", hdi_prob=0.95)
        assert fit.hdi_95 == pytest.approx(fit_ref.hdi_95, abs=1e-12)
        assert fit.hdi(0.95) == pytest.approx(fit_ref.hdi_95, abs=1e-12)
        hdi80 = fit.hdi()
        assert (fit.hdi_95[1] - fit.hdi_95[0]) - (hdi80[1] - hdi80[0]) > 0.1
        df = fit.summary()
        assert df.loc["d_prime", "hdi_low"] == pytest.approx(hdi80[0], abs=1e-12)
        assert df.loc["d_prime", "hdi_high"] == pytest.approx(hdi80[1], abs=1e-12)

        # JSON serialization preserves native booleans (not ints)
        parsed = json.loads(fit.to_json())
        assert parsed["is_hierarchical"] is False

    def test_bounded_priors_and_domain_validation(self) -> None:
        # Narrow bounded Uniform prior strictly inside [0, 8]
        f_narrow = discrim_bayes(
            6, 10, method="triangle", dprime_prior=Prior.uniform(3.01, 3.02)
        )
        assert abs(f_narrow.mean - 3.014987) < 1e-5
        assert abs(f_narrow.sd - 0.002887) < 1e-5
        assert 3.01 <= f_narrow.hdi_95[0] < f_narrow.hdi_95[1] <= 3.02

        # Bounded TruncatedNormal prior keeps HDI strictly inside support
        f_tn = discrim_bayes(
            15,
            30,
            method="triangle",
            dprime_prior=Prior.truncated_normal(1.5, 0.5, 1.0, 3.0),
        )
        assert 1.0 <= f_tn.hdi_95[0] < f_tn.hdi_95[1] <= 3.0

        # Bounded tau_prior on 2D anota
        f_tau = discrim_bayes(
            hits=20,
            n_a=30,
            false_alarms=8,
            n_not_a=30,
            method="anota",
            tau_prior=Prior.uniform(0.0, 1.0),
        )
        assert abs(f_tau.mean - 0.991841) < 1e-5
        assert abs(f_tau.sd - 0.310426) < 1e-5

        # Empty intersection & reversed bounds raise ValueError
        with pytest.raises(ValueError, match="empty intersection"):
            discrim_bayes(
                15, 30, method="triangle", dprime_prior=Prior.uniform(9.0, 12.0)
            )
        with pytest.raises(ValueError, match="lo < hi"):
            discrim_bayes(
                hits=20,
                n_a=30,
                false_alarms=8,
                n_not_a=30,
                method="anota",
                dprime_bounds=(5.0, 1.0),
            )

        # Extreme tail TruncatedNormal logpdf stays finite (no tail cancellation)
        tn_tail = Prior.truncated_normal(-10.0, 1.0, 0.0, math.inf)
        lp = tn_tail.logpdf(0.0)
        assert math.isfinite(lp)

    def test_assurance_handles_discrete_non_monotonic_sawtooth(self) -> None:
        res = assurance(
            method="triangle",
            design_prior=1.5,
            analysis_prior=Prior.half_normal(1.5),
            criterion="difference",
            delta=0.5,
            target_assurance=0.23,
            n_min=10,
            n_max=17,
        )
        assert res.reached_target is True
        assert res.sample_size == 16
        assert res.assurance >= 0.23

        # Verify narrow design prior quadrature stays accurate (no coarse-grid miss)
        narrow = assurance(
            method="tetrad",
            design_prior=Prior.truncated_normal(1.5, 0.02, 0.0, 8.0),
            sample_size=50,
            criterion="difference",
            delta=0.5,
        )
        point = assurance(
            method="tetrad",
            design_prior=1.5,
            sample_size=50,
            criterion="difference",
            delta=0.5,
        )
        assert abs(narrow.assurance - point.assurance) < 0.02

    def test_assurance_wide_uniform_prior_resolves_sharp_binomial_transition(
        self,
    ) -> None:
        # Regression test: wide Uniform(0, 8) design prior at large n has a sharp
        # binomial transition around Psi^{-1}(k_crit / n) missed by fixed panels.
        res = assurance(
            method="twoafc",
            design_prior=Prior.uniform(0.0, 8.0),
            target_assurance=0.9206,
            n_min=490,
            n_max=500,
        )
        assert res.reached_target is True
        assert res.sample_size == 491
        assert abs(res.assurance - 0.920745995) < 1e-6

    def test_2d_custom_priors_small_tau_and_large_n_stress_cases(self) -> None:
        # Narrow tau prior on A-not-A (must not drop mass before mode polish)
        r_anota = discrim_bayes(
            method="anota",
            hits=5,
            n_a=10,
            false_alarms=12,
            n_not_a=100,
            dprime_prior=Prior.truncated_normal(2.0, 0.3, 0.0, 8.0),
            tau_prior=Prior.normal(0.5, 0.05),
        )
        assert abs(r_anota.mean - 1.492431) < 1e-4
        assert abs(r_anota.sd - 0.242878) < 1e-4

        # Signed Normal dprime_prior on small-tau n=10,000 2-AC
        r_twoac1 = discrim_bayes(
            method="twoac",
            data=(3469, 125, 6406),
            dprime_prior=Prior.normal(0.5, 1.0),
        )
        assert abs(r_twoac1.mean - 0.533034) < 1e-4
        assert abs(r_twoac1.sd - 0.018064) < 1e-4

        r_twoac2 = discrim_bayes(
            method="twoac",
            data=(1578, 60, 8362),
            dprime_prior=Prior.normal(0.0, 0.5),
        )
        assert abs(r_twoac2.mean - 1.399533) < 1e-4
        assert abs(r_twoac2.sd - 0.021138) < 1e-4

        # Large-n (> 20,000) 2-AC and same-different normalize cleanly without overflow
        r_big_twoac = discrim_bayes(method="twoac", data=(11000, 300, 13700))
        assert abs(r_big_twoac.mean - 0.192032) < 1e-4
        assert abs(r_big_twoac.sd - 0.011180) < 1e-4

        r_big_sd = discrim_bayes(method="samediff", data=(10000, 10000, 6000, 14000))
        assert abs(r_big_sd.mean - 1.541305) < 1e-4
        assert abs(r_big_sd.sd - 0.020556) < 1e-4

        # Upper-tau ridge-exit cliff cases (zero preference count, positive & signed)
        r_cliff_signed = discrim_bayes(
            method="twoac",
            data=(2000, 8000, 0),
            dprime_prior=Prior.normal(0.0, 2.0),
        )
        assert abs(r_cliff_signed.mean - (-2.557973)) < 1e-4
        assert abs(r_cliff_signed.sd - 0.434082) < 1e-4

        r_cliff_3k = discrim_bayes(method="twoac", data=(0, 2700, 300))
        assert abs(r_cliff_3k.mean - 1.958589) < 1e-4
        assert abs(r_cliff_3k.sd - 0.405265) < 1e-4

        r_cliff_10k = discrim_bayes(method="twoac", data=(0, 6500, 3500))
        assert abs(r_cliff_10k.mean - 2.791950) < 1e-4
        assert abs(r_cliff_10k.sd - 0.408219) < 1e-4

        # Narrow-sigma tail probabilities near d' = 1 match independent quadrature
        r_tail1 = discrim_bayes(method="twoac", data=(1800, 1000, 7200))
        assert abs(r_tail1.prob_similar(1.0) - 0.000663657) < 1e-4

        r_tail2 = discrim_bayes(method="twoac", data=(1600, 1000, 7400))
        assert r_tail2.prob_similar(1.0) < 1e-5

    def test_public_exports_complete(self) -> None:
        for name in (
            "discrim_bayes",
            "hierarchical_discrim",
            "assurance",
            "Prior",
            "HalfNormal",
        ):
            assert hasattr(sensbayes, name)


def test_minimum_integration_width_and_zero_mass() -> None:
    counts = {
        "method": "anota",
        "hits": 3,
        "n_a": 20,
        "false_alarms": 16,
        "n_not_a": 20,
    }
    with pytest.raises(ValueError, match="integration width"):
        discrim_bayes(**counts, tau_bounds=(1.0, 1.0 + 4e-15))
    with pytest.raises(ValueError, match="zero probability mass"):
        discrim_bayes(4, 10, dprime_prior=Normal(1e150, 1.0))
    with pytest.raises(ValueError, match="zero probability mass"):
        discrim_bayes(**counts, tau_prior=Normal(1e200, 1.0))


def test_signed_anota_bounds_and_custom_truncation() -> None:
    import warnings

    counts = {
        "method": "anota",
        "hits": 3,
        "n_a": 20,
        "false_alarms": 16,
        "n_not_a": 20,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flat = discrim_bayes(4, 10)
        default = discrim_bayes(**counts)
        signed = discrim_bayes(**counts, dprime_prior=Normal(0, 2))
    assert flat.integration_bounds == {"d_prime": (0.0, 8.0)}
    assert default.integration_bounds == {"d_prime": (0.0, 8.0), "tau": (-5.0, 5.0)}
    assert signed.integration_bounds == {"d_prime": (-8.0, 8.0), "tau": (-5.0, 5.0)}
    assert signed.mean == pytest.approx(-1.80971, abs=1e-4)
    assert signed.sd == pytest.approx(0.45325, abs=1e-4)
    assert signed.to_dict()["integration_bounds"]["d_prime"] == [-8.0, 8.0]
    with pytest.warns(UserWarning, match=r"20.00% mass outside"):
        discrim_bayes(4, 10, dprime_prior=Uniform(0, 10))
    with pytest.warns(UserWarning, match="tau prior.*outside"):
        discrim_bayes(**counts, tau_bounds=(-1, 1))


def test_prior_validation_and_spaces_in_tau_protocol() -> None:
    from sensbayes.priors import default_tau_prior

    assert default_tau_prior("A not A").family == "normal"
    assert not hasattr(Prior, "beta_dist")
    with pytest.raises(ValueError, match="prior family"):
        Prior("beta")
    for loc, scale in ((math.nan, 1.0), (math.inf, 1.0), (0.0, math.inf), (0.0, 0.0)):
        with pytest.raises(ValueError, match="finite"):
            Normal(loc, scale)
    with pytest.raises(ValueError, match="lower < upper"):
        TruncatedNormal(lower=math.nan)
    assert TruncatedNormal(0, 1.5, lower=0, upper=math.inf).support == (0, math.inf)
    assert TruncatedNormal(0, 1.5, lower=-math.inf, upper=0).support == (-math.inf, 0)


def test_numba_log_ndtr_matches_scipy() -> None:
    from scipy.special import log_ndtr

    from sensbayes.grid import _log_norm_cdf

    knots = np.linspace(-35, -15, 2001)
    expected = log_ndtr(knots)
    actual = np.array([_log_norm_cdf(float(z)) for z in knots])
    assert np.max(np.abs((actual - expected) / expected)) < 1e-14


@pytest.mark.parametrize("sample_size", [10.9, 0.5, True, np.nan])
def test_assurance_requires_integer_sample_size(sample_size) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        assurance(sample_size=sample_size)


@pytest.mark.parametrize(
    "bad",
    [
        {"delta": np.nan},
        {"delta": 0},
        {"prob_threshold": 1.1},
        {"max_hdi_width": np.inf},
        {"max_hdi_width": -1},
        {"hdi_prob": np.nan},
    ],
)
def test_assurance_validates_thresholds(bad) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        assurance(sample_size=10, **bad)


def test_assurance_reports_disconnected_hdi_width_counts(monkeypatch) -> None:
    import importlib
    from types import SimpleNamespace

    from scipy.stats import binom

    module = importlib.import_module("sensbayes.assurance")

    def fake_fit(k, n, **kwargs):
        return SimpleNamespace(hdi=lambda prob: (0, 0.1 if k in (0, n) else 1.0))

    monkeypatch.setattr(module, "_discrim_bayes", fake_fit)
    with pytest.warns(UserWarning, match="disconnected"):
        fit = assurance(sample_size=2, design_prior=np.int64(1), criterion="hdi_width")
    assert fit.reached_target is None
    assert fit.critical_k_range is None
    probability = psi(1.0, "triangle")
    assert fit.assurance == pytest.approx(
        float(np.sum(binom.pmf([0, 2], 2, probability)))
    )


def test_rope_shading_stays_within_grid_and_small_sample_hdi() -> None:
    from sensbayes.results import _hdi_from_samples

    fit = discrim_bayes(18, 30, dprime_prior=Uniform(1, 3))
    fig = fit.plot(rope=4)
    rope = next(trace for trace in fig.data if trace.name.startswith("ROPE"))
    assert min(rope.x) == 1
    assert max(rope.x) == 3
    assert _hdi_from_samples(np.array([3.0, 1.0, 2.0])) == (1, 3)


@pytest.mark.parametrize(
    ("key", "ids"),
    [
        ("panelist_id", ["A", None]),
        ("session_id", ["A", np.nan]),
        ("batch_id", [0, np.inf]),
        ("product_pair", ["A", ""]),
    ],
)
def test_invalid_hierarchical_id_elements(key, ids) -> None:
    with pytest.raises(ValueError, match=key):
        hierarchical_discrim([5, 5], [10, 10], **{key: ids})


@pytest.mark.parametrize("correct", [[5, True], [5, 2**31 * 1.0], [5, np.nan]])
def test_invalid_hierarchical_counts(correct) -> None:
    with pytest.raises(ValueError, match="integer counts"):
        hierarchical_discrim(correct, [10, 10])


def test_hierarchical_requires_two_panelists_and_prior_objects() -> None:
    with pytest.raises(ValueError, match="at least 2 distinct panelists"):
        hierarchical_discrim([5], [10])
    with pytest.raises(ValueError, match="mu_prior"):
        hierarchical_discrim([5, 5], [10, 10], mu_prior={})
    with pytest.warns(UserWarning, match="lower bound 0"):
        assert discrim_bayes(5, 10).prob_different(0) == 1.0
    assert discrim_bayes(5, 10).priors["d_prime"] == {
        "family": "half_normal",
        "scale": 1.5,
    }


def test_far_truncated_normal_preserves_posterior_tilt() -> None:
    prior = TruncatedNormal(1e20, 1e10, 0, 1)
    result = discrim_bayes(10, 10, method="twoafc", dprime_prior=prior)

    def density(d: float) -> float:
        return math.exp(d - 1) * _norm_cdf(d / math.sqrt(2)) ** 10

    normalizer = integrate.quad(density, 0, 1)[0]
    reference = integrate.quad(lambda d: d * density(d), 0, 1)[0] / normalizer
    assert result.mean > 0.58
    assert result.mean == pytest.approx(reference, abs=1e-10)


def test_truncated_normal_uses_unstandardized_interval_width() -> None:
    near = TruncatedNormal(0, 1, 0, 0.0014)
    integral = integrate.quad(lambda d: math.exp(-0.5 * d**2), 0, 0.0014)[0]
    assert near.logpdf(0).item() == pytest.approx(-math.log(integral), abs=1e-13)

    prior = TruncatedNormal(1e16, 1e16, 0, 1)
    np.testing.assert_allclose(prior.logpdf([0, 0.5, 1]), 0, atol=1e-14)
    assert prior._mass_outside(0, 0.9999) == pytest.approx(1e-4, abs=1e-13)
    result = assurance(
        sample_size=10, criterion="similarity", delta=9, design_prior=prior
    )
    assert result.assurance == pytest.approx(1)
    assert result.critical_k_range == (0, 10)
    with pytest.raises(ValueError, match="after float conversion"):
        TruncatedNormal(0, 1, 2**53, 2**53 + 1)
    with pytest.raises(ValueError, match="after float conversion"):
        Uniform(2**53, 2**53 + 1)


@pytest.mark.parametrize(("method", "data"), [
    ("twoac", (4, 3, 2)),
    ("samediff", (4, 3, 2, 6)),
])
def test_positive_tau_protocols_reject_infinite_bound(method, data) -> None:
    with pytest.raises(ValueError, match="tau_bounds must be finite"):
        discrim_bayes(method=method, data=data, tau_bounds=(-math.inf, 5))


def test_far_normal_and_truncated_normal_match_on_effective_bounds() -> None:
    with pytest.warns(UserWarning, match="mass outside integration bounds"):
        normal = discrim_bayes(
            10, 10, method="twoafc", dprime_prior=Normal(1e20, 1e10),
            dprime_bounds=(0, 1),
        )
    truncated = discrim_bayes(
        10, 10, method="twoafc", dprime_prior=TruncatedNormal(1e20, 1e10, 0, 1)
    )
    assert normal.mean == pytest.approx(0.797157296, abs=1e-9)
    assert normal.mean == truncated.mean


def test_assurance_centers_design_prior_on_retained_support() -> None:
    options = dict(
        sample_size=1, method="twoafc", analysis_prior=Uniform(0, 1),
        delta=.5, prob_threshold=.5,
    )
    priors = [
        TruncatedNormal(1e20, 1e10, 0, math.inf),
        TruncatedNormal(1e20, 1e10, 0, 8),
        Normal(1e20, 1e10),
    ]
    for prior in priors:
        fit = assurance(**options, design_prior=prior)
        assert fit.assurance == pytest.approx(0.999327345, abs=1e-9)
        assert fit.critical_k_range == (1, 1)


def test_panelist_probability_queries_use_labels_and_warn_at_zero() -> None:
    from sensbayes.results import BayesDiscrimResult

    fit = BayesDiscrimResult(
        protocol="twoafc", engine="numpyro", mean=1, median=1, sd=.2,
        hdi_95=(.6, 1.4), data={}, priors={}, panelist_labels=["P0", "P1"],
        posterior_draws={"dprime_panelist": np.array([[[.2, 1.2], [.4, 1.4]]])},
    )
    parameter = "dprime_panelist[P1]"
    warning = r"lower bound 0 for dprime_panelist\[P1\]"
    with pytest.warns(UserWarning, match=warning):
        assert fit.prob_different(0, param=parameter) == 1
    with pytest.warns(UserWarning, match=warning):
        assert fit.prob_similar(0, param=parameter) == 0
    assert fit.prob_different(.5, param=parameter) == 1
    assert fit.prob_different(.5, param="dprime_panelist[P0]") == 0


@pytest.mark.parametrize("data", [(40, 5, 3), (3, 5, 40)])
def test_gapped_twoac_hdi_uses_the_active_support_end(data) -> None:
    prior = Prior.mixture([Uniform(-3, -2), Uniform(2, 3)], [0.5, 0.5])
    fit = discrim_bayes(method="twoac", data=data, dprime_prior=prior, hdi_prob=0.8)
    # Independent 96-point Gauss-Legendre integration of the 2-AC likelihood.
    for prob, endpoint in [(0.95, 2.537100957957), (0.8, 2.331910538854)]:
        expected = (-endpoint, -2.0) if data[0] > data[2] else (2.0, endpoint)
        assert fit.hdi(prob) == pytest.approx(expected, abs=4e-6)
        assert (
            fit.hdi(prob)[1 if data[0] > data[2] else 0]
            == expected[1 if data[0] > data[2] else 0]
        )
    row = fit.summary().loc["d_prime"]
    assert (row.hdi_low, row.hdi_high) == pytest.approx(fit.hdi(0.8), abs=1e-12)
    assert row["median"] == fit.median


def test_jointly_clipped_twoac_hdi_excludes_empty_leading_grid() -> None:
    prior = Prior.mixture([Uniform(-3, -2), Uniform(2, 3)], [0.5, 0.5])
    with pytest.warns(UserWarning, match="mass outside integration bounds"):
        fit = discrim_bayes(
            method="twoac",
            data=(5, 0, 5),
            dprime_prior=prior,
            dprime_bounds=(0.8, 3),
        )
    for prob, upper in [(0.95, 2.418241964923), (0.8, 2.232718928177)]:
        assert fit.hdi(prob)[0] == 2.0
        assert fit.hdi(prob)[1] == pytest.approx(upper, abs=4e-6)


@pytest.mark.parametrize(
    ("left_weight", "expected"),
    [
        (0.50, (-2.418241963005, 2.418241966841)),
        (0.96, (-2.612803443634, -2.0)),
        (0.94, (-2.508121281110, 2.118890706785)),
        (0.70, (-2.464231612610, 2.348442712036)),
        (1e-13, (2.0, 2.418241964923)),
        (0.001, (2.0, 2.420723828910)),
        (0.999, (-2.420723828910, -2.0)),
    ],
)
def test_gapped_twoac_hdi_matches_independent_shortest_interval(
    left_weight, expected
) -> None:
    prior = Prior.mixture(
        [Uniform(-3, -2), Uniform(2, 3)], [left_weight, 1 - left_weight]
    )
    fit = discrim_bayes(method="twoac", data=(5, 0, 5), dprime_prior=prior)
    lo, hi = fit.hdi()
    assert (lo, hi) == pytest.approx(expected, abs=4e-5)
    assert fit.prob_similar(hi) - fit.prob_similar(lo) == pytest.approx(0.95, abs=3e-7)
    if left_weight == 0.50:
        assert fit.prob_similar(fit.median) == pytest.approx(0.5, abs=1e-12)
        assert fit.d_grid is not None and fit.d_pdf is not None
        left, right = (fit.d_pdf[fit.d_grid == point] for point in (-2.0, 2.0))
        assert left[0] > 0 and left[1] == 0
        assert right[0] == 0 and right[1] > 0


@pytest.mark.parametrize(
    ("method", "upper"),
    [("triangle", 2.18882154), ("tetrad", 2.08813609), ("twoafc", 2.07421250)],
)
def test_forced_choice_hdi_respects_atomic_prior_support(method, upper) -> None:
    fit = discrim_bayes(0, 30, method=method, dprime_prior=Uniform(2, 3))
    assert fit.hdi() == pytest.approx((2.0, upper), abs=2e-7)


def test_gapped_triangle_hdi_stays_within_a_sufficient_component() -> None:
    prior = Prior.mixture([Uniform(0, 0.5), Uniform(2, 3)], [0.6, 0.4])
    fit = discrim_bayes(18, 30, method="triangle", dprime_prior=prior)
    lo, hi = fit.hdi()
    assert (lo, hi) == pytest.approx((2.0, 2.9528687), abs=3e-7)
    assert fit.prob_similar(hi) - fit.prob_similar(lo) == pytest.approx(0.95, abs=1e-7)


def test_one_sided_inverse_uses_the_active_density_at_duplicate_knots() -> None:
    from sensbayes.results import _hdi_from_grid, _one_sided_inverse

    x = np.array([-1.0, 0.0, 0.0, 1.0, 1.0, 2.0])
    pdf = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    cdf = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert _one_sided_inverse(0.0, x, pdf, cdf, True) == (0.0, 1.0)
    assert _one_sided_inverse(1.0, x, pdf, cdf, False) == (1.0, 1.0)
    assert _one_sided_inverse(0.0, x, pdf, cdf, False) == (-1.0, 0.0)
    assert _one_sided_inverse(1.0, x, pdf, cdf, True) == (2.0, 0.0)
    lo, hi = _hdi_from_grid(x, pdf, cdf, 0.8)
    assert 0.0 <= lo <= hi <= 1.0
    assert hi - lo == pytest.approx(0.8, abs=1e-12)


def test_tiny_component_gap_bypasses_the_single_peak_shortcut() -> None:
    from sensbayes.results import _hdi_from_grid

    # The second rise is below the PDF tolerance and the gap is below the
    # old CDF tolerance. Crossing the gap still cannot be the shortest HDI.
    tiny = 1e-13
    x = np.array([0.0, tiny, tiny, 1e12, 1e12, 1.2e12])
    height = (1.0 - tiny) / 2e11
    pdf = np.array([1.0, 1.0, 0.0, 0.0, height, height])
    cdf = np.array([0.0, tiny, tiny, tiny, tiny, 1.0])
    lo, hi = _hdi_from_grid(x, pdf, cdf, 0.95)
    assert 1e12 <= lo <= hi <= 1.2e12
    assert hi - lo == pytest.approx(0.95 / height, rel=1e-12)


@pytest.mark.parametrize(
    ("pdf", "cdf", "expected"),
    [
        ([0.25, 0.25, 0.75, 0.75], [0, 0.25, 0.25, 1], (1, 7 / 6)),
        ([0.75, 0.75, 0.25, 0.25], [0, 0.75, 0.75, 1], (0, 1 / 6)),
    ],
)
def test_hdi_scans_past_flat_shoulders_with_interior_density_jumps(
    pdf, cdf, expected
) -> None:
    from sensbayes.results import _hdi_from_grid

    x = np.array([0.0, 1.0, 1.0, 2.0])
    assert _hdi_from_grid(x, np.array(pdf), np.array(cdf), 0.125) == pytest.approx(
        expected, abs=1e-12
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_hdi_scans_past_continuous_flat_shoulders(mirror) -> None:
    from sensbayes.results import _hdi_from_grid

    x = np.arange(4, dtype=float)
    pdf = np.array([1 / 6, 1 / 6, 0.5, 0.5])
    cdf = np.array([0, 1 / 6, 0.5, 1])
    if mirror:
        pdf, cdf = pdf[::-1], 1 - cdf[::-1]
    lo, hi = _hdi_from_grid(x, pdf, cdf, 0.125)
    assert (0 <= lo <= hi <= 1) if mirror else (2 <= lo <= hi <= 3)
    assert hi - lo == pytest.approx(0.25, abs=1e-12)


def test_mixture_rejects_quadrature_panel_with_coincident_nodes() -> None:
    prior = Prior.mixture(
        [Uniform(1000, 1000 + 2**-37), Uniform(1001, 1002)], [0.5, 0.5]
    )
    with pytest.raises(ValueError, match="quadrature panel is unresolved"):
        discrim_bayes(
            1, 1, method="twoafc", dprime_bounds=(1000, 1002), dprime_prior=prior
        )


def test_hdi_rejects_probabilities_below_cdf_resolution_on_disjoint_support() -> None:
    from sensbayes.results import _hdi_from_grid

    x = np.array([0.0, 1, 1, 2, 2, 3])
    pdf = np.array([0.5, 0.5, 0, 0, 0.5, 0.5])
    cdf = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 1])
    with pytest.raises(ValueError, match="below float64 CDF resolution"):
        _hdi_from_grid(x, pdf, cdf, 1e-18)


@pytest.mark.parametrize("shift", [2.0, 0.0])
def test_hdi_rejects_zero_width_candidates_on_disjoint_support(shift) -> None:
    from sensbayes.results import _hdi_from_grid

    x = np.array([0.0, 1, 1, 2, 2, 3]) + shift
    pdf = np.array([0.5, 0.5, 0, 0, 0.5, 0.5])
    cdf = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 1])
    with pytest.raises(ValueError, match="HDI endpoints are unresolved"):
        _hdi_from_grid(x, pdf, cdf, 1e-16)


def test_narrow_uniform_mixture_hdi_rejects_sub_ulp_width() -> None:
    width = 2**-34
    prior = Prior.mixture(
        [Uniform(1000, 1000 + width), Uniform(1001, 1001 + width)], [0.5, 0.5]
    )
    fit = discrim_bayes(
        1, 1, method="twoafc", dprime_prior=prior, dprime_bounds=(1000, 1002)
    )
    for prob in (0.95, 0.5):
        lo, hi = fit.hdi(prob)
        assert 1000 <= lo < hi <= 1001 + width
    with pytest.raises(ValueError, match="HDI endpoints are unresolved"):
        fit.hdi(0.0001)


def test_hdi_preserves_the_explicit_sub_ulp_point_support() -> None:
    lo = 1e10
    with pytest.warns(UserWarning, match="mass outside integration bounds"):
        fit = discrim_bayes(
            1,
            1,
            method="twoafc",
            dprime_prior=Prior.half_normal(),
            dprime_bounds=(lo, lo + 8),
        )
    assert fit.hdi(0.95) == (lo, lo)
    assert fit.hdi(0.5) == (lo, lo)
    with pytest.raises(ValueError, match="below float64 CDF resolution"):
        fit.hdi(1e-18)


@pytest.mark.parametrize("hits,total,false_alarms", [(96, 100, 36), (193, 200, 75)])
def test_anota_rebuilds_signed_mixture_with_custom_tau(hits, total, false_alarms):
    priors = [Prior.normal(1, 0.4), Prior.normal(0, 2)]
    prior = Prior.mixture(priors, [0.8, 0.2])
    options = dict(
        method="anota",
        hits=hits,
        n_a=total,
        false_alarms=false_alarms,
        n_not_a=total,
        tau_prior=Prior.half_normal(1),
    )
    fit = discrim_bayes(**options, dprime_prior=prior)
    atomic = [discrim_bayes(**options, dprime_prior=p) for p in priors]
    joint = np.log(prior.weights) + [
        result.log_marginal_likelihood for result in atomic
    ]
    evidence = np.logaddexp.reduce(joint)
    weights = np.exp(joint - evidence)
    assert fit.log_marginal_likelihood == pytest.approx(evidence, abs=1e-11)
    assert fit.mean == pytest.approx(weights @ [res.mean for res in atomic], abs=1e-11)
    assert fit.d_weights @ fit.d_pdf == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(fit.d_grid) >= 0)


def test_half_normal_ignores_location_in_density_and_evidence():
    baseline = Prior.half_normal(1.5)
    with_location = Prior("half_normal", loc=9.0, scale=1.5)
    d = np.array([0.0, 0.1, 1.0, 2.0])
    np.testing.assert_array_equal(baseline.logpdf(d), with_location.logpdf(d))
    assert baseline._log_mass_inside(0, 2) == with_location._log_mass_inside(0, 2)
    fits = [
        discrim_bayes(
            20, 30, method="triangle", dprime_prior=prior, dprime_bounds=(1e-6, 8)
        )
        for prior in (baseline, with_location)
    ]
    assert fits[0].log_marginal_likelihood == fits[1].log_marginal_likelihood
    np.testing.assert_array_equal(fits[0].d_pdf, fits[1].d_pdf)


def test_narrow_boundary_prior_does_not_hide_an_interior_posterior_mode():
    scale = 0.0777743029192741
    fit = discrim_bayes(
        2548, 5000, method="triangle", dprime_prior=TruncatedNormal(-1, scale)
    )

    def density(d):
        return math.exp(
            2548 * (math.log(psi(d, "triangle")) - math.log(1 / 3))
            + 2452 * (log1m_psi(d, "triangle") - math.log(2 / 3))
            - d * (d + 2) / (2 * scale**2)
        )

    lower = integrate.quad(density, 0, 0.5, epsabs=1e-12)[0]
    upper = integrate.quad(density, 0.5, 8, points=[0.9, 1.1], epsabs=1e-12)[0]
    moment = integrate.quad(
        lambda d: d * density(d), 0, 8, points=[0.01, 0.5, 0.9, 1.1]
    )[0]
    assert fit.mean == pytest.approx(moment / (lower + upper), abs=1e-8)
    assert fit.prob_similar(0.5) == pytest.approx(lower / (lower + upper), abs=1e-8)


def test_tetrad_boundary_scan_resolves_both_posterior_modes():
    prior = TruncatedNormal(-0.9573, 0.08753, lower=0.0)
    fit = discrim_bayes(706, 1040, method="tetrad", dprime_prior=prior)
    # Independent adaptive integration of the likelihood times the prior.
    assert abs(fit.mean - 0.5840096683356668) < 1e-8


def test_plot_hdi_label_preserves_fractional_percentages():
    fit = discrim_bayes(18, 30, method="triangle")
    assert any(
        trace.name.startswith("99.9% HDI") for trace in fit.plot(hdi_prob=0.999).data
    )


def test_protocol_guide_rounds_errors_from_shipped_coefficients():
    root = Path(__file__).resolve().parents[2]
    specs = json.loads((root / "shared" / "chebyshev_coeffs.json").read_text())[
        "protocols"
    ]
    guide = (root / "docs" / "guide" / "protocols.md").read_text()
    for method, name in [
        ("threeafc", "3-AFC"),
        ("triangle", "Triangle"),
        ("tetrad", "Tetrad"),
    ]:
        coefficient = f"{specs[method]['max_abs_error'] * 1e15:.2f}"
        line = next(
            row for row in guide.splitlines() if row.startswith(f"| **{name}**")
        )
        assert coefficient + r" \times 10^{-15}" in line


@pytest.mark.parametrize(
    ("method", "counts"),
    [
        ("anota", dict(hits=5, n_a=10, false_alarms=2, n_not_a=12)),
        ("samediff", dict(data=(16, 4, 7, 13))),
        ("twoac", dict(data=(5, 2, 10))),
    ],
)
@pytest.mark.parametrize("extra", [{"correct": 0}, {"total": 1}])
def test_2d_rejects_binomial_count_arguments(method, counts, extra) -> None:
    with pytest.raises(ValueError, match="anota|does not accept correct or total"):
        discrim_bayes(method=method, **counts, **extra)


def test_samediff_named_counts_and_ambiguity() -> None:
    counts = dict(nsamesame=16, ndiffsame=4, nsamediff=7, ndiffdiff=13)
    for dim in (1, 2):
        named = discrim_bayes(method="samediff", **counts, dim=dim)
        vector = discrim_bayes(method="samediff", data=(16, 4, 7, 13), dim=dim)
        assert named.data == vector.data
        assert named.mean == vector.mean
        assert named.tau_summary == vector.tau_summary
        assert named.log_marginal_likelihood == vector.log_marginal_likelihood
    with pytest.raises(ValueError, match="data or named counts"):
        discrim_bayes(method="samediff", data=(16, 4, 7, 13), nsamesame=0)
    with pytest.raises(ValueError, match="keyword-only"):
        discrim_bayes(method="anota", data=(5, 10, 2, 12))


def test_assurance_stable_target_follows_final_qualifying_run() -> None:
    setup = dict(
        method="tetrad", design_prior=0.5, delta=1.5, criterion="similarity", n_min=10
    )
    first = assurance(**setup, target_assurance=0.8, n_max=22)
    stable = assurance(**setup, target_assurance=0.8, n_max=22, require_stable=True)
    missed = assurance(**setup, target_assurance=0.8, n_max=18, require_stable=True)
    assert first.reached_target and first.sample_size == 13 and not first.require_stable
    assert stable.reached_target and stable.sample_size == 19 and stable.require_stable
    assert first.assurance == pytest.approx(0.8193441993700176, abs=1e-12)
    assert stable.assurance == pytest.approx(0.8636585009610911, abs=1e-12)
    assert stable.critical_k_range == (0, 9)
    assert missed.reached_target is False and missed.sample_size == 17
    assert missed.assurance == pytest.approx(0.8506396656584789, abs=1e-12)
    assert "holds from 19 trials" in stable.interpret()
    assert "did not hold through the end" in missed.interpret()
    with pytest.raises(ValueError, match="require_stable"):
        assurance(sample_size=19, require_stable=1)


@pytest.mark.parametrize(
    "atom",
    [Uniform(1, 1 + 1e-15), Normal(1, 1e-17), TruncatedNormal(1, 1e-17, 0, 8)],
)
def test_assurance_rejects_unresolved_design_atoms_before_search(atom) -> None:
    design = Prior.mixture([Uniform(0, 8), atom], [0.5, 0.5])
    with pytest.raises(
        ValueError, match="Design prior contains an unresolved component"
    ):
        assurance(
            method="tetrad", design_prior=design, delta=1, target_assurance=0.8,
            n_min=29, n_max=30, require_stable=True,
        )


@pytest.mark.parametrize(
    "atom", [Uniform(1, 1 + 1e-10), TruncatedNormal(1, 1e-10, 0, 8)]
)
def test_assurance_preserves_resolved_narrow_design_atoms(atom) -> None:
    wide = Uniform(0, 8)
    design = Prior.mixture([wide, atom], [0.5, 0.5])
    options = dict(method="tetrad", delta=1)
    expected = (
        assurance(**options, sample_size=30, design_prior=wide).assurance
        + assurance(**options, sample_size=30, design_prior=1.0).assurance
    ) / 2
    result = assurance(
        **options, design_prior=design, target_assurance=0.8,
        n_min=29, n_max=30, require_stable=True,
    )
    assert result.sample_size == 30 and result.reached_target is False
    assert result.assurance == pytest.approx(expected, abs=1e-9, rel=0)
    assert result.assurance == pytest.approx(0.42635065, abs=1e-8, rel=0)


@pytest.mark.parametrize(
    ("method", "last_k", "chance", "disconnected_n"),
    [("triangle", 4, 0.36117114514, 25), ("tetrad", 6, 0.51070487729, 12)],
)
def test_assurance_warns_only_for_the_selected_width_row(
    method, last_k, chance, disconnected_n
) -> None:
    import warnings

    options = dict(method=method, criterion="hdi_width", max_hdi_width=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stable = assurance(
            **options, n_min=10, n_max=30, target_assurance=0.15, require_stable=True
        )
        empty = assurance(**{**options, "max_hdi_width": 0.001}, sample_size=10)
    assert stable.sample_size == 10 and stable.critical_k_range == (0, last_k)
    assert stable.assurance == pytest.approx(chance, abs=1e-10)
    assert empty.assurance == 0 and empty.critical_k_range is None

    with pytest.warns(UserWarning, match="disconnected") as caught:
        result = assurance(
            **options, n_min=disconnected_n, n_max=30,
            target_assurance=0.15, require_stable=True,
        )
    assert len(caught) == 1
    assert result.sample_size == disconnected_n
    assert result.critical_k_range is None and result.assurance > 0


def test_assurance_mixture_weights_condition_on_the_design_window() -> None:
    wide, clipped = Uniform(0, 8), Uniform(-1, 1)
    options = dict(method="tetrad", sample_size=30, delta=1)
    design = Prior.mixture([wide, clipped], [0.5, 0.5])
    expected = (
        2 * assurance(**options, design_prior=wide).assurance
        + assurance(**options, design_prior=Uniform(0, 1)).assurance
    ) / 3
    assert assurance(**options, design_prior=design).assurance == pytest.approx(
        expected, abs=1e-12, rel=0
    )
