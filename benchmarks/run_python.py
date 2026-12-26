#!/usr/bin/env python3
"""Sequential 3-engine Python benchmark runner with subprocess engine isolation.

Benchmarks PyMC (`nutpie`), PyMC (`numpyro`), and native NumPyro (JAX float64)
across the shared `small` (20x4), `medium` (50x6), and `large` (150x10)
datasets for `triangle` and `tetrad` from `shared/test_cases.json`.

Each engine runs in its own isolated Python subprocess with verified 4-chain
parallelism (`chains=4`, `parallel_chains=4`, `warmup=1000`, `draws=2000`,
`target_accept=0.95`) and the same explicit Normal(0, 1.5) mean prior.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_CASES_PATH = REPO_ROOT / "shared" / "test_cases.json"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "results_python.csv"

SUMMARY_FIELDS = ("mean", "sd", "hdi_low", "hdi_high", "mcse_mean", "mcse_sd")

CSV_COLUMNS = [
    "engine",
    "protocol",
    "dataset",
    "n_panelists",
    "n_trials_per_panelist",
    "chains",
    "parallel_chains",
    "warmup",
    "draws",
    "compile_sec",
    "sample_sec",
    "total_sec",
    "ess_bulk_mu",
    "ess_bulk_sigma",
    "ess_per_sec_mu",
    "ess_per_sec_sigma",
    "mu_mean",
    "mu_sd",
    "mu_hdi_low",
    "mu_hdi_high",
    "mu_mcse_mean",
    "mu_mcse_sd",
    "mu_true",
    "sigma_mean",
    "sigma_sd",
    "sigma_hdi_low",
    "sigma_hdi_high",
    "sigma_mcse_mean",
    "sigma_mcse_sd",
    "sigma_true",
    "mu_prior_family",
    "mu_prior_loc",
    "mu_prior_scale",
    *(f"dprime_pop_{field}" for field in SUMMARY_FIELDS),
    "dprime_panelist_labels",
    *(f"dprime_panelist_{field}" for field in SUMMARY_FIELDS),
    "divergences",
    "max_rhat",
]

ENGINE_SPECS = {
    "pymc_nutpie": ("pymc", "nutpie", 31000),
    "pymc_numpyro": ("pymc", "numpyro", 32000),
    "numpyro": ("numpyro", "nuts", 33000),
}

PROTOCOLS = ("triangle", "tetrad")
SIZES = ("small", "medium", "large")


def _run_single_engine(engine_key: str, out_csv: Path) -> None:
    backend, sampler, seed_base = ENGINE_SPECS[engine_key]

    # Configure JAX 4 CPU host devices + float64 BEFORE importing PyMC or touching JAX.
    if engine_key in ("pymc_numpyro", "numpyro"):
        import jax
        import numpyro

        jax.config.update("jax_enable_x64", True)
        numpyro.set_host_device_count(4)
        n_dev = int(jax.local_device_count())
        if n_dev != 4:
            raise RuntimeError(
                f"Expected jax.local_device_count() == 4 for {engine_key}, got {n_dev}"
            )
        print(
            f"[{engine_key}] verified jax_enable_x64={jax.config.jax_enable_x64}, "
            f"jax.local_device_count={n_dev}",
            flush=True,
        )

    from sensbayes import Normal, hierarchical_discrim

    cases = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    run_idx = 0

    for proto in PROTOCOLS:
        for size in SIZES:
            run_idx += 1
            ds = cases["hierarchical"][proto][size]
            gt = ds["ground_truth"]
            print(
                f"[{engine_key}] running {proto}/{size} "
                f"(P={ds['n_panelists']}, T={ds['n_trials_per_panelist']})...",
                flush=True,
            )
            res = hierarchical_discrim(
                ds["k"],
                ds["n"],
                method=proto,
                panelist_id=ds["panelist_id"],
                backend=backend,
                sampler=sampler,
                mu_prior=Normal(0.0, 1.5),
                chains=4,
                tune=1000,
                draws=2000,
                target_accept=0.95,
                cores=4,
                random_seed=seed_base + run_idx,
            )

            df = res.summary(prob=0.95, include_panelists=True)
            panelist_rows = [
                f"dprime_panelist[{label}]" for label in res.panelist_labels
            ]
            panelists = df.loc[panelist_rows]
            prior = res.priors["mu_dprime"]
            if res.diagnostics.get("timing_includes_jit", False):
                raise RuntimeError(
                    f"{engine_key}/{proto}/{size}: expected separated XLA compile "
                    "timing (timing_includes_jit=False)"
                )
            compile_sec = float(res.diagnostics.get("compile_sec", 0.0))
            sample_sec = float(res.diagnostics.get("sample_sec", 0.0))
            total_sec = compile_sec + sample_sec

            ess_mu = float(df.loc["mu_dprime", "ess_bulk"])
            ess_sig = float(df.loc["sigma_dprime", "ess_bulk"])
            eps_mu = ess_mu / sample_sec if sample_sec > 0 else 0.0
            eps_sig = ess_sig / sample_sec if sample_sec > 0 else 0.0

            row = {
                "engine": engine_key,
                "protocol": proto,
                "dataset": size,
                "n_panelists": int(ds["n_panelists"]),
                "n_trials_per_panelist": int(ds["n_trials_per_panelist"]),
                "chains": 4,
                "parallel_chains": 4,
                "warmup": 1000,
                "draws": 2000,
                "compile_sec": round(compile_sec, 4),
                "sample_sec": round(sample_sec, 4),
                "total_sec": round(total_sec, 4),
                "ess_bulk_mu": round(ess_mu, 2),
                "ess_bulk_sigma": round(ess_sig, 2),
                "ess_per_sec_mu": round(eps_mu, 2),
                "ess_per_sec_sigma": round(eps_sig, 2),
                "mu_mean": round(float(df.loc["mu_dprime", "mean"]), 6),
                "mu_sd": round(float(df.loc["mu_dprime", "sd"]), 6),
                "mu_hdi_low": round(float(df.loc["mu_dprime", "hdi_low"]), 6),
                "mu_hdi_high": round(float(df.loc["mu_dprime", "hdi_high"]), 6),
                "mu_mcse_mean": round(float(df.loc["mu_dprime", "mcse_mean"]), 6),
                "mu_mcse_sd": round(float(df.loc["mu_dprime", "mcse_sd"]), 6),
                "mu_true": float(gt["mu_dprime"]),
                "sigma_mean": round(float(df.loc["sigma_dprime", "mean"]), 6),
                "sigma_sd": round(float(df.loc["sigma_dprime", "sd"]), 6),
                "sigma_hdi_low": round(float(df.loc["sigma_dprime", "hdi_low"]), 6),
                "sigma_hdi_high": round(float(df.loc["sigma_dprime", "hdi_high"]), 6),
                "sigma_mcse_mean": round(float(df.loc["sigma_dprime", "mcse_mean"]), 6),
                "sigma_mcse_sd": round(float(df.loc["sigma_dprime", "mcse_sd"]), 6),
                "sigma_true": float(gt["sigma_dprime"]),
                "mu_prior_family": prior["family"],
                "mu_prior_loc": prior["loc"],
                "mu_prior_scale": prior["scale"],
                **{
                    f"dprime_pop_{field}": round(float(df.loc["dprime_pop", field]), 8)
                    for field in SUMMARY_FIELDS
                },
                "dprime_panelist_labels": json.dumps(res.panelist_labels),
                **{
                    f"dprime_panelist_{field}": json.dumps(
                        panelists[field].round(8).tolist(), allow_nan=False
                    )
                    for field in SUMMARY_FIELDS
                },
                "divergences": int(res.diagnostics["divergences"]),
                "max_rhat": round(float(res.diagnostics["max_rhat"]), 6),
            }
            rows.append(row)
            print(
                f"  -> total={total_sec:.2f}s (compile={compile_sec:.2f}s, "
                f"sample={sample_sec:.2f}s), div={row['divergences']}, "
                f"max_rhat={row['max_rhat']:.4f}, "
                f"mu={row['mu_mean']:.3f}±{row['mu_sd']:.3f}, "
                f"sigma={row['sigma_mean']:.3f}±{row['sigma_sd']:.3f}",
                flush=True,
            )
            del res
            gc.collect()

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated Python MCMC benchmarks.")
    parser.add_argument("--engine", choices=list(ENGINE_SPECS.keys()), default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.engine is not None:
        _run_single_engine(args.engine, args.out)
        return

    all_rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="sensbayes_bench_") as tmpdir:
        for engine_key in ("pymc_nutpie", "pymc_numpyro", "numpyro"):
            part_csv = Path(tmpdir) / f"{engine_key}.csv"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--engine",
                engine_key,
                "--out",
                str(part_csv),
            ]
            print(
                f"\n=== Launching isolated subprocess for {engine_key} ===",
                flush=True,
            )
            subprocess.run(cmd, check=True)
            with part_csv.open("r", newline="", encoding="utf-8") as fh:
                all_rows.extend(csv.DictReader(fh))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nWrote {len(all_rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
