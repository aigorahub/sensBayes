"""Tier 2 hierarchical backend tests (PyMC 6 nutpie/numpyro + native NumPyro JAX).

Covers:
- PyMC 6 non-centered softplus model (coords/dims, float64 PyTensor
  Clenshaw + C1 tail gradients across d'=8) under nutpie and numpyro samplers.
- Native NumPyro (JAX float64) model with identical variable names,
  shapes, gradients across d'=8, and ArviZ 1.x DataTree compatibility.
- 4x2000 convergence (0 divergences, max rhat < 1.01), 3-SD ground-truth
  recovery, and pairwise combined-MCSE mean & SD parity across all 3 engines.
- Optional extra random effects (hierarchical_with_session), unconstrained
  Normal mu_prior allowing dprime_pop < log(2), and softplus-floor warning.
- Clean-subprocess lazy-import isolation WITH [bayes] extras installed.
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

from sensbayes import Prior, discrim_bayes, hierarchical_discrim
from sensbayes.surrogates import (
    CHEBYSHEV_PROTOCOLS,
    PROTOCOLS_1D,
    get_surrogate_spec,
    log1m_psi,
    psi,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"


@pytest.fixture(scope="module")
def shared_test_cases() -> dict:
    path = SHARED_DIR / "test_cases.json"
    assert path.is_file(), f"Missing shared fixture: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# =============================================================================
# Lazy-Import Isolation WITH [bayes] Extras Installed
# =============================================================================


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_lazy_import_isolation_with_bayes_extras_installed() -> None:
    """Verify top-level import stays lazy even when MCMC packages are installed."""
    code = (
        "import importlib.util, sys; "
        "pkgs = ('pymc', 'pytensor', 'nutpie', 'numpyro', 'jax', 'arviz'); "
        "missing = [p for p in pkgs if importlib.util.find_spec(p) is None]; "
        "assert not missing, f'Expected bayes extras installed, missing: {missing}'; "
        "import sensbayes; "
        "res = sensbayes.discrim_bayes(18, 30, method='triangle'); "
        "assert res.mean > 0.5; "
        "loaded = [p for p in pkgs if any("
        "k == p or k.startswith(p + '.') for k in sys.modules)]; "
        "assert not loaded, f'Eagerly imported despite lazy contract: {loaded}'; "
        "print('LAZY_WITH_EXTRAS_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_WITH_EXTRAS_OK" in proc.stdout


# =============================================================================
# Autodiff Gradient Continuity Across d'=8 (PyTensor & JAX)
# =============================================================================


@pytest.mark.bayes_pymc
@pytest.mark.parametrize("proto", PROTOCOLS_1D)
def test_pytensor_surrogate_values_and_gradients_at_d8(proto: str) -> None:
    import pytensor
    import pytensor.tensor as pt

    from sensbayes.backends.pymc_backend import pt_psi_and_log1m_psi

    d_sym = pt.dscalar("d")
    p_sym, log1m_sym = pt_psi_and_log1m_psi(d_sym, proto)
    gp_sym = pt.grad(p_sym, d_sym)
    gl_sym = pt.grad(log1m_sym, d_sym)
    fn = pytensor.function([d_sym], [p_sym, gp_sym, log1m_sym, gl_sym])

    for d_val in (0.5, 2.0, 5.0, 8.0 - 1e-5, 8.0, 8.0 + 1e-5, 12.0, 25.0):
        p_v, gp_v, l_v, gl_v = [float(x) for x in fn(d_val)]
        assert math.isfinite(p_v) and math.isfinite(gp_v)
        assert math.isfinite(l_v) and math.isfinite(gl_v)
        assert gp_v >= -1e-15
        assert gl_v <= 1e-15
        if d_val <= 12.0:
            assert p_v == pytest.approx(float(psi(d_val, proto)), abs=1e-12)
            # At d'=8, 1-Psi ~ 1.5e-8 so 1 float64 ULP in Psi is ~1.4e-8 in log(1-Psi).
            assert l_v == pytest.approx(float(log1m_psi(d_val, proto)), rel=1e-7)

    if proto in CHEBYSHEV_PROTOCOLS:
        eps = 1e-5
        _, gp_l, _, gl_l = [float(x) for x in fn(8.0 - eps)]
        _, gp_r, _, gl_r = [float(x) for x in fn(8.0 + eps)]
        assert abs(gp_r - gp_l) <= max(1e-4 * abs(gp_l), 1e-10)
        assert abs(gl_r - gl_l) <= max(1e-4 * abs(gl_l), 1e-6)


@pytest.mark.bayes_numpyro
@pytest.mark.parametrize("proto", PROTOCOLS_1D)
def test_jax_surrogate_values_and_gradients_at_d8(proto: str) -> None:
    import jax
    import jax.numpy as jnp

    initial_precision = jax.config.jax_enable_x64
    from sensbayes.backends.numpyro_backend import _jax_x64, jax_psi_and_log1m_psi

    assert jax.config.jax_enable_x64 is initial_precision

    def psi_fn(d: jax.Array) -> jax.Array:
        return jax_psi_and_log1m_psi(d, proto)[0]

    def log1m_fn(d: jax.Array) -> jax.Array:
        return jax_psi_and_log1m_psi(d, proto)[1]

    with _jax_x64():
        g_psi = jax.grad(psi_fn)
        g_log1m = jax.grad(log1m_fn)

        for d_val in (0.5, 2.0, 5.0, 8.0 - 1e-5, 8.0, 8.0 + 1e-5, 12.0, 25.0):
            d_arr = jnp.asarray(d_val, dtype=jnp.float64)
            p_v = float(psi_fn(d_arr))
            gp_v = float(g_psi(d_arr))
            l_v = float(log1m_fn(d_arr))
            gl_v = float(g_log1m(d_arr))
            assert math.isfinite(p_v) and math.isfinite(gp_v)
            assert math.isfinite(l_v) and math.isfinite(gl_v)
            assert gp_v >= -1e-15
            assert gl_v <= 1e-15
            if d_val <= 12.0:
                assert p_v == pytest.approx(float(psi(d_val, proto)), abs=1e-12)
                # Near saturation a float64 ULP in Psi amplifies log error.
                assert l_v == pytest.approx(float(log1m_psi(d_val, proto)), rel=1e-7)

        if proto in CHEBYSHEV_PROTOCOLS:
            eps = 1e-5
            gp_l = float(g_psi(jnp.asarray(8.0 - eps, dtype=jnp.float64)))
            gp_r = float(g_psi(jnp.asarray(8.0 + eps, dtype=jnp.float64)))
            gl_l = float(g_log1m(jnp.asarray(8.0 - eps, dtype=jnp.float64)))
            gl_r = float(g_log1m(jnp.asarray(8.0 + eps, dtype=jnp.float64)))
            assert abs(gp_r - gp_l) <= max(1e-4 * abs(gp_l), 1e-10)
            assert abs(gl_r - gl_l) <= max(1e-4 * abs(gl_l), 1e-6)

            # Exact boundary d' = 8.0 must yield full derivative (not 0.5 clip subgrad).
            spec = get_surrogate_spec(proto)
            gp_at_8 = float(g_psi(jnp.asarray(8.0, dtype=jnp.float64)))
            gl_at_8 = float(g_log1m(jnp.asarray(8.0, dtype=jnp.float64)))
            assert abs(gp_at_8 - spec.deriv_max) < 1e-10
            assert abs(gl_at_8 - (-spec.tail_rate)) < 1e-6


@pytest.mark.bayes_pymc
@pytest.mark.parametrize("proto", list(CHEBYSHEV_PROTOCOLS))
def test_pytensor_clenshaw_uses_scan_and_exact_boundary_gradient(proto: str) -> None:
    """Verify literal Clenshaw via pytensor.scan and exact derivative at d' = 8.0."""
    import pytensor
    import pytensor.tensor as pt
    from pytensor.scan.op import Scan

    from sensbayes.backends.pymc_backend import pt_psi_and_log1m_psi

    d_sym = pt.dscalar("d")
    p_sym, l1m_sym = pt_psi_and_log1m_psi(d_sym, proto)
    f = pytensor.function(
        [d_sym],
        [p_sym, l1m_sym, pt.grad(p_sym, d_sym), pt.grad(l1m_sym, d_sym)],
    )
    assert any(isinstance(node.op, Scan) for node in f.maker.fgraph.apply_nodes)

    spec = get_surrogate_spec(proto)
    _, _, gp_at_8, gl_at_8 = [float(x) for x in f(8.0)]
    assert abs(gp_at_8 - spec.deriv_max) < 1e-10
    assert abs(gl_at_8 - (-spec.tail_rate)) < 1e-6


@pytest.mark.bayes_pymc
def test_diagnostics_propagate_nonfinite_rhat_and_ess() -> None:
    import arviz as az

    from sensbayes.backends._diagnostics import (
        _safe_max,
        _safe_min,
        build_hierarchical_result,
    )

    assert math.isnan(_safe_max([1.001, math.nan]))
    assert math.isnan(_safe_max([1.001, math.inf]))
    assert math.isnan(_safe_min([1500.0, math.nan]))
    assert _safe_max([1.001, 1.004]) == pytest.approx(1.004)
    assert _safe_min([1500.0, 900.0]) == pytest.approx(900.0)

    # Missing sample_stats / diverging must report divergences as None, not 0.
    rng = np.random.default_rng(7)
    mu = rng.normal(1.5, 0.2, size=(2, 200))
    sig = np.abs(rng.normal(0.5, 0.1, size=(2, 200)))
    dpop = np.logaddexp(0.0, mu)
    dpan = np.logaddexp(0.0, rng.normal(1.5, 0.3, size=(2, 200, 3)))
    idata_no_stats = az.from_dict(
        {
            "posterior": {
                "mu_dprime": mu,
                "sigma_dprime": sig,
                "dprime_pop": dpop,
                "dprime_panelist": dpan,
            }
        }
    )
    res = build_hierarchical_result(
        idata=idata_no_stats,
        protocol="twoafc",
        engine="numpyro",
        sampler="nuts",
        k=np.array([3, 4, 5], dtype=np.int64),
        n=np.array([6, 6, 6], dtype=np.int64),
        panelist_labels=["0", "1", "2"],
        extra_effect_names=[],
        mu_prior=Prior.half_normal(1.5),
        sigma_prior=Prior.half_normal(0.5),
        re_prior=Prior.half_normal(0.5),
    )
    assert res.diagnostics["divergences"] is None


@pytest.mark.bayes_numpyro
@pytest.mark.parametrize("chains", [1, 5, 6])
def test_numpyro_supports_chains_gt_host_devices_and_single_chain(
    chains: int,
) -> None:
    """Native NumPyro handles chains=1 and chains > device count via jit(vmap)."""
    res = hierarchical_discrim(
        [3, 4, 5, 4, 5],
        [6, 6, 6, 6, 6],
        method="twoafc",
        backend="numpyro",
        chains=chains,
        tune=100,
        draws=120,
        target_accept=0.90,
        random_seed=700 + chains,
    )
    assert res.posterior_draws is not None
    assert res.posterior_draws["mu_dprime"].shape == (chains, 120)
    assert res.posterior_draws["dprime_panelist"].shape == (chains, 120, 5)
    assert res.diagnostics["divergences"] == 0
    assert res.diagnostics["timing_includes_jit"] is (chains == 1)
    gc.collect()


@pytest.mark.bayes_numpyro
def test_numpyro_single_device_already_initialized_jax_subprocess() -> None:
    """Native NumPyro succeeds when JAX is already initialized with 1 host device."""
    import os

    code = (
        "import jax; "
        "assert jax.local_device_count() == 1, jax.local_device_count(); "
        "from sensbayes import hierarchical_discrim; "
        "res = hierarchical_discrim("
        "[3, 4, 5], [6, 6, 6], method='twoafc', backend='numpyro', "
        "chains=2, tune=80, draws=100, random_seed=11); "
        "assert res.posterior_draws['mu_dprime'].shape == (2, 100); "
        "assert res.posterior_draws['dprime_panelist'].shape == (2, 100, 3); "
        "assert res.diagnostics['divergences'] == 0; "
        "print('SINGLE_DEV_OK')"
    )
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SINGLE_DEV_OK" in proc.stdout


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_pymc_numpyro_uses_public_pm_sample_and_supports_chains_gt_devices() -> None:
    """PyMC sampler='numpyro' uses public pm.sample() and supports chains=6."""
    import inspect

    from sensbayes.backends import pymc_backend

    src = inspect.getsource(pymc_backend.fit_hierarchical)
    assert 'nuts_sampler="numpyro"' in src
    assert "pymc.sampling.jax" not in src

    res = hierarchical_discrim(
        [3, 4, 5, 4, 5],
        [6, 6, 6, 6, 6],
        method="twoafc",
        backend="pymc",
        sampler="numpyro",
        chains=6,
        tune=100,
        draws=120,
        target_accept=0.90,
        random_seed=806,
    )
    assert res.posterior_draws is not None
    assert res.posterior_draws["mu_dprime"].shape == (6, 120)
    assert res.posterior_draws["dprime_panelist"].shape == (6, 120, 5)
    assert res.diagnostics["divergences"] == 0
    assert res.diagnostics["timing_includes_jit"] is False
    assert res.diagnostics["compile_sec"] > 0.0
    assert res.diagnostics["sample_sec"] > 0.0
    gc.collect()


# =============================================================================
# Fast Smoke Tests (2 x 300/400): API, ArviZ 1.x, Extra Effects, Normal mu_prior
# =============================================================================


@pytest.mark.bayes_pymc
@pytest.mark.parametrize("sampler", ["nutpie", "numpyro"])
def test_pymc_smoke_and_arviz_roundtrip(shared_test_cases: dict, sampler: str) -> None:
    ds = shared_test_cases["hierarchical"]["triangle"]["small"]
    res = hierarchical_discrim(
        ds["k"],
        ds["n"],
        method="triangle",
        panelist_id=ds["panelist_id"],
        backend="pymc",
        sampler=sampler,
        chains=2,
        tune=300,
        draws=400,
        target_accept=0.95,
        mu_prior=Prior.half_normal(1.5),
        random_seed=101,
    )
    assert res.is_hierarchical
    assert res.engine == "pymc"
    assert res.sampler == sampler
    assert res.diagnostics["divergences"] == 0
    assert math.isfinite(res.diagnostics["max_rhat"])
    assert res.posterior_draws is not None
    assert set(res.posterior_draws.keys()) >= {
        "mu_dprime",
        "sigma_dprime",
        "dprime_pop",
        "dprime_panelist",
    }
    assert res.posterior_draws["mu_dprime"].shape == (2, 400)
    assert res.posterior_draws["dprime_panelist"].shape == (2, 400, 20)

    df = res.summary(include_panelists=True)
    assert {"mu_dprime", "sigma_dprime", "dprime_pop", "dprime_panelist[0]"} <= set(
        df.index
    )
    lo, hi = res.hdi(0.95, param="dprime_pop")
    assert lo < res.mean < hi
    assert res.prob_similar(1.0) + res.prob_different(1.0) == pytest.approx(
        1.0, abs=1e-12
    )

    # Softplus floor warning under the opt-in HalfNormal mu_prior for delta <= log(2)
    with pytest.warns(UserWarning, match=r"log\(2\)"):
        p_low = res.prob_similar(0.5)
    assert p_low == 0.0
    with pytest.warns(UserWarning, match=r"log\(2\)"):
        assert res.prob_different(math.log(2.0)) == 1.0
    assert df.loc["dprime_panelist[0]", "panelist_label"] == "0"
    assert np.isfinite(df.loc["dprime_panelist[0]", "mcse_mean"])
    assert np.isfinite(df.loc["dprime_panelist[0]", "mcse_sd"])

    # ArviZ 1.x DataTree, JSON, and Plotly figure
    idata = res.to_arviz()
    assert "posterior" in idata.children
    parsed = json.loads(res.to_json())
    assert parsed["engine"] == "pymc"
    fig = res.plot(rope=1.0)
    assert isinstance(fig, go.Figure)

    # Also verify Tier 1 lazy to_arviz() succeeds when ArviZ is installed
    t1 = discrim_bayes(18, 30, method="triangle")
    t1_idata = t1.to_arviz(n_draws=500)
    assert "posterior" in t1_idata.children
    gc.collect()


@pytest.mark.bayes_numpyro
def test_numpyro_smoke_and_arviz_roundtrip(shared_test_cases: dict) -> None:
    ds = shared_test_cases["hierarchical"]["triangle"]["small"]
    res = hierarchical_discrim(
        ds["k"],
        ds["n"],
        method="triangle",
        panelist_id=ds["panelist_id"],
        backend="numpyro",
        chains=2,
        tune=300,
        draws=400,
        target_accept=0.95,
        mu_prior=Prior.half_normal(1.5),
        random_seed=202,
    )
    assert res.is_hierarchical
    assert res.engine == "numpyro"
    assert res.sampler == "nuts"
    assert res.diagnostics["divergences"] == 0
    assert math.isfinite(res.diagnostics["max_rhat"])
    assert res.posterior_draws is not None
    assert res.posterior_draws["mu_dprime"].shape == (2, 400)
    assert res.posterior_draws["dprime_panelist"].shape == (2, 400, 20)

    idata = res.to_arviz()
    assert "posterior" in idata.children
    with pytest.warns(UserWarning, match=r"log\(2\)"):
        assert res.prob_similar(0.5) == 0.0
    gc.collect()


@pytest.mark.parametrize(
    "backend,sampler",
    [
        pytest.param("pymc", "nutpie", marks=pytest.mark.bayes_pymc),
        pytest.param("numpyro", "nuts", marks=pytest.mark.bayes_numpyro),
    ],
)
def test_extra_random_effects_and_unconstrained_mu_prior(
    shared_test_cases: dict, backend: str, sampler: str
) -> None:
    """session_id random effect and unconstrained Normal mu_prior."""
    ds_sess = shared_test_cases["hierarchical_with_session"]
    res_sess = hierarchical_discrim(
        ds_sess["k"],
        ds_sess["n"],
        method=ds_sess["protocol"],
        panelist_id=ds_sess["panelist_id"],
        session_id=ds_sess["session_id"],
        backend=backend,
        sampler=sampler,
        chains=2,
        tune=300,
        draws=400,
        target_accept=0.95,
        random_seed=303,
    )
    assert res_sess.diagnostics["divergences"] == 0
    df_sess = res_sess.summary()
    assert "sigma_session" in df_sess.index
    assert df_sess.loc["sigma_session", "mean"] > 0.0

    # Unconstrained Normal mu_prior allows dprime_pop < log(2) without warning
    # on near-chance triangle data (1/3 guessing).
    k_null = [1, 2, 1, 2, 1, 2, 1, 1, 2, 1]
    n_null = [4] * 10
    res_null = hierarchical_discrim(
        k_null,
        n_null,
        method="triangle",
        panelist_id=list(range(10)),
        backend=backend,
        sampler=sampler,
        mu_prior=Prior.normal(0.0, 1.5),
        chains=2,
        tune=300,
        draws=400,
        target_accept=0.95,
        random_seed=404,
    )
    assert res_null.diagnostics["divergences"] == 0
    assert not res_null.mu_prior_is_nonnegative
    p_sim_low = res_null.prob_similar(0.5)
    assert p_sim_low > 0.05
    assert res_null.posterior_draws is not None
    assert float(np.min(res_null.posterior_draws["dprime_pop"])) < math.log(2.0)
    gc.collect()


# =============================================================================
# Full 4 x 2,000 Convergence, 3-SD Recovery & Combined-MCSE Parity
# =============================================================================


@pytest.mark.slow
@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_three_python_engines_recovery_and_mcse_parity_medium(
    shared_test_cases: dict,
) -> None:
    """Verify 4x2000 convergence, 3-SD recovery, and MCSE parity across 3 engines."""
    ds = shared_test_cases["hierarchical"]["triangle"]["medium"]
    mu_true = float(ds["ground_truth"]["mu_dprime"])
    sigma_true = float(ds["ground_truth"]["sigma_dprime"])

    fits = {}
    for label, backend, sampler, seed in (
        ("numpyro", "numpyro", "nuts", 20261),
        ("pymc_nutpie", "pymc", "nutpie", 20262),
        ("pymc_numpyro", "pymc", "numpyro", 20263),
    ):
        res = hierarchical_discrim(
            ds["k"],
            ds["n"],
            method="triangle",
            panelist_id=ds["panelist_id"],
            backend=backend,
            sampler=sampler,
            chains=4,
            tune=1000,
            draws=2000,
            target_accept=0.95,
            cores=4,
            random_seed=seed,
        )
        assert res.diagnostics["divergences"] == 0, (
            f"{label}: divergences={res.diagnostics['divergences']}"
        )
        assert res.diagnostics["max_rhat"] < 1.01, (
            f"{label}: max_rhat={res.diagnostics['max_rhat']}"
        )
        assert res.diagnostics["timing_includes_jit"] is False
        assert res.diagnostics["compile_sec"] > 0.0
        assert res.diagnostics["sample_sec"] > 0.0

        df = res.summary()
        for param, truth in (("mu_dprime", mu_true), ("sigma_dprime", sigma_true)):
            mean_v = float(df.loc[param, "mean"])
            sd_v = float(df.loc[param, "sd"])
            assert abs(mean_v - truth) < 3.0 * sd_v, (
                f"{label} {param}: |{mean_v:.4f} - {truth:.4f}| >= 3 * {sd_v:.4f}"
            )
        fits[label] = df
        # Keep memory flat across sequential engines.
        del res
        gc.collect()

    labels = list(fits.keys())
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a_lbl, b_lbl = labels[i], labels[j]
            df_a, df_b = fits[a_lbl], fits[b_lbl]
            for param in ("mu_dprime", "sigma_dprime"):
                mean_diff = abs(
                    float(df_a.loc[param, "mean"]) - float(df_b.loc[param, "mean"])
                )
                mcse_m = math.hypot(
                    float(df_a.loc[param, "mcse_mean"]),
                    float(df_b.loc[param, "mcse_mean"]),
                )
                tol_m = max(0.02, 4.0 * mcse_m)
                assert mean_diff <= tol_m, (
                    f"{a_lbl} vs {b_lbl} {param} mean: {mean_diff:.4f} > {tol_m:.4f}"
                )

                sd_diff = abs(
                    float(df_a.loc[param, "sd"]) - float(df_b.loc[param, "sd"])
                )
                mcse_s = math.hypot(
                    float(df_a.loc[param, "mcse_sd"]),
                    float(df_b.loc[param, "mcse_sd"]),
                )
                tol_s = max(0.02, 4.0 * mcse_s)
                assert sd_diff <= tol_s, (
                    f"{a_lbl} vs {b_lbl} {param} sd diff {sd_diff:.4f} > {tol_s:.4f}"
                )


@pytest.mark.bayes_pymc
def test_pytensor_log_ndtr_matches_scipy() -> None:
    import pytensor
    import pytensor.tensor as pt
    from scipy.special import log_ndtr

    from sensbayes.backends.pymc_backend import _pt_log_ndtr

    z = pt.vector("z", dtype="float64")
    evaluate = pytensor.function([z], _pt_log_ndtr(z))
    knots = np.linspace(-35, -15, 2001, dtype=np.float64)
    expected = log_ndtr(knots)
    assert np.max(np.abs((evaluate(knots) - expected) / expected)) < 1e-14


@pytest.mark.parametrize(
    "backend,sampler",
    [
        pytest.param("pymc", "nutpie", marks=pytest.mark.bayes_pymc),
        pytest.param("pymc", "numpyro", marks=pytest.mark.bayes_pymc),
        pytest.param("numpyro", None, marks=pytest.mark.bayes_numpyro),
    ],
)
def test_chance_level_default_prior_and_cores_one(
    backend, sampler, monkeypatch
) -> None:
    import warnings

    methods = []
    prior_precision = None
    if sampler == "numpyro" or backend == "numpyro":
        import jax

        prior_precision = jax.config.jax_enable_x64
        if backend == "numpyro":
            from sensbayes.backends import numpyro_backend

            original_mcmc = numpyro_backend.MCMC

            def check_chain_method(*args, **kwargs):
                methods.append(kwargs["chain_method"])
                assert jax.config.jax_enable_x64
                return original_mcmc(*args, **kwargs)

            monkeypatch.setattr(numpyro_backend, "MCMC", check_chain_method)
        else:
            from sensbayes.backends import pymc_backend

            original_sample = pymc_backend.pm.sample

            def check_sampler(*args, **kwargs):
                methods.append(kwargs["nuts"]["chain_method"])
                assert jax.config.jax_enable_x64
                return original_sample(*args, **kwargs)

            monkeypatch.setattr(pymc_backend.pm, "sample", check_sampler)

    fit = hierarchical_discrim(
        [5] * 20,
        [10] * 20,
        method="twoafc",
        panelist_id=[f"P{i:02d}" for i in range(20)],
        backend=backend,
        sampler=sampler,
        chains=4,
        tune=800,
        draws=800,
        cores=1,
        random_seed=20261224,
    )
    if prior_precision is not None:
        assert methods == ["sequential"]
        assert jax.config.jax_enable_x64 is prior_precision

    assert fit.priors["mu_dprime"] == {"family": "normal", "loc": 0, "scale": 1.5}
    assert fit.mean < 0.55
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chance_probability = fit.prob_similar(math.log(2.0))
    sigma_mean = fit.summary().loc["sigma_dprime", "mean"]
    assert chance_probability > 0.70
    assert sigma_mean < 0.50
    print(
        f"CHANCE FIXTURE {backend}/{fit.sampler}: dprime_pop={fit.mean:.5f}, "
        f"P(dprime_pop < log(2))={chance_probability:.5f}, sigma={sigma_mean:.5f}"
    )
    with pytest.warns(UserWarning, match="lower bound 0"):
        assert fit.prob_different(0) == 1.0
    panelist = fit.summary(include_panelists=True).loc["dprime_panelist[P00]"]
    assert panelist["panelist_label"] == "P00"
    assert np.isfinite(panelist[["mcse_mean", "mcse_sd"]].to_numpy(dtype=float)).all()
    assert "divergences=" in str(fit) and "max_rhat=" in str(fit)


@pytest.mark.bayes_pymc
@pytest.mark.parametrize("sampler", [" NUMPYRO ", " nutpie ", None])
def test_load_pymc_normalizes_sampler(sampler) -> None:
    from sensbayes.backends import load_backend

    assert load_backend("pymc", sampler=sampler).__name__.endswith("pymc_backend")


@pytest.mark.bayes_numpyro
def test_diagnostics_warn_for_failed_convergence() -> None:
    import arviz as az

    from sensbayes.backends._diagnostics import build_hierarchical_result

    rng = np.random.default_rng(81)
    mu = rng.normal(size=(2, 20)) + np.array([0, 3])[:, None]
    sigma = rng.uniform(size=mu.shape)
    idata = az.from_dict(
        {
            "posterior": {
                "mu_dprime": mu,
                "sigma_dprime": sigma,
                "dprime_pop": np.logaddexp(0, mu),
            },
            "sample_stats": {"diverging": np.ones(mu.shape, dtype=bool)},
        }
    )
    with pytest.warns(UserWarning, match=r"divergences.*max_rhat.*ESS"):
        build_hierarchical_result(
            idata=idata,
            protocol="twoafc",
            engine="numpyro",
            sampler="nuts",
            k=np.array([5, 5]),
            n=np.array([10, 10]),
            panelist_labels=["A", "B"],
            extra_effect_names=[],
            mu_prior=Prior.normal(0, 1.5),
            sigma_prior=Prior.half_normal(0.5),
            re_prior=Prior.half_normal(0.5),
        )


@pytest.mark.bayes_numpyro
def test_missing_panelist_ids_are_rejected_before_encoding() -> None:
    import pandas as pd

    for ids in (
        ["A", "B", pd.NA],
        pd.Series(["A", "B", pd.NA], dtype="string"),
        pd.Series([3, 4, pd.NA], dtype="Int64"),
        ["A", "B", pd.NaT],
        ["A", "B", np.datetime64("NaT", "ns")],
        ["A", "B", None],
        ["A", "B", math.nan],
    ):
        with pytest.raises(ValueError, match="panelist_id cannot contain missing"):
            hierarchical_discrim([5, 6, 7], [10, 10, 10], panelist_id=ids)


@pytest.mark.bayes_numpyro
@pytest.mark.parametrize(("chains", "missing"), [(1, math.nan), (2, math.inf)])
def test_diagnostics_warn_and_keep_finite_breaches(
    chains, missing, monkeypatch
) -> None:
    import arviz as az

    from sensbayes.backends import _diagnostics

    rng = np.random.default_rng(41)
    mu = rng.normal(size=(chains, 30))
    mu.flat[0] = missing
    draws = {
        "mu_dprime": mu,
        "sigma_dprime": rng.uniform(size=mu.shape),
        "dprime_pop": rng.uniform(size=mu.shape),
    }
    idata = az.from_dict({"posterior": draws})
    # Backends may report either infinity or NaN for an invalid chain.
    values = iter([
        {"mu_dprime": missing, "sigma_dprime": 1.05, "dprime_pop": 1.0},
        {"mu_dprime": missing, "sigma_dprime": 5.0, "dprime_pop": 900.0},
        {"mu_dprime": 900.0, "sigma_dprime": 900.0, "dprime_pop": 900.0},
        {},
        {},
    ])
    monkeypatch.setattr(_diagnostics, "_extract_stat_map", lambda *args: next(values))
    with pytest.warns(
        UserWarning, match="R-hat is undefined.*max_rhat=1.050.*ESS is undefined.*below"
    ):
        fit = _diagnostics.build_hierarchical_result(
            idata=idata,
            protocol="twoafc",
            engine="numpyro",
            sampler="nuts",
            k=np.array([5, 6]),
            n=np.array([10, 10]),
            panelist_labels=["A", "B"],
            extra_effect_names=[],
            mu_prior=Prior.normal(0, 1.5),
            sigma_prior=Prior.half_normal(0.5),
            re_prior=Prior.half_normal(0.5),
        )
    assert math.isnan(fit.diagnostics["max_rhat"])
    assert math.isnan(fit.diagnostics["min_ess_bulk"])
    assert fit.diagnostics["min_ess_tail"] == 900.0


@pytest.mark.bayes_pymc
@pytest.mark.bayes_numpyro
def test_pymc_numpyro_does_not_leak_jax_x64_in_fresh_process() -> None:
    code = """
import warnings
import jax
jax.config.update("jax_enable_x64", False)
from sensbayes import hierarchical_discrim
for backend, sampler in [("pymc", "numpyro"), ("numpyro", "nuts")]:
    assert jax.config.jax_enable_x64 is False
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fit = hierarchical_discrim(
            [6, 7, 8], [10, 10, 10], method="twoafc", backend=backend,
            sampler=sampler, chains=1, cores=1, tune=40, draws=30, random_seed=41
        )
    diagnostics = [w for w in seen if "headline R-hat" in str(w.message)]
    assert diagnostics and diagnostics[0].filename == "<string>", diagnostics
    assert fit.engine == backend
    assert jax.config.jax_enable_x64 is False, backend
    assert fit.diagnostics["max_rhat"] != fit.diagnostics["max_rhat"]
print("JAX_X64_RESTORED")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        check=False, timeout=150,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "JAX_X64_RESTORED" in proc.stdout
