#!/usr/bin/env python3
"""Merge Python & R benchmark CSVs, verify cross-engine parity, write results.md."""

from __future__ import annotations

import csv
import json
import math
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_CSV = REPO_ROOT / "benchmarks" / "results_python.csv"
R_CSV = REPO_ROOT / "benchmarks" / "results_r.csv"
OUT_MD = REPO_ROOT / "benchmarks" / "results.md"

ENGINE_ORDER = ("pymc_nutpie", "pymc_numpyro", "numpyro", "stan_cmdstanr")
ENGINE_LABELS = {
    "pymc_nutpie": "PyMC 6 (`nutpie`)",
    "pymc_numpyro": "PyMC 6 (`numpyro`)",
    "numpyro": "Native NumPyro (JAX)",
    "stan_cmdstanr": "Stan (`cmdstanr`)",
}
PROTOCOLS = ("triangle", "tetrad")
SIZES = ("small", "medium", "large")


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


SUMMARY_FIELDS = ("mean", "sd", "hdi_low", "hdi_high", "mcse_mean", "mcse_sd")
MCSE_FLOOR = 0.005
HDI_WIDTH_FRACTION = 0.15


def _posterior_summary(
    row: dict[str, str],
) -> dict[str, dict[str, float]]:
    summary = {
        param: {field: _f(row, f"{param}_{field}") for field in SUMMARY_FIELDS}
        for param in ("mu", "sigma", "dprime_pop")
    }
    labels = json.loads(row["dprime_panelist_labels"])
    if (
        not isinstance(labels, list)
        or not all(isinstance(label, str) and label for label in labels)
        or len(labels) != int(row["n_panelists"])
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Invalid panelist labels in benchmark CSV")
    fields = {
        name: json.loads(row[f"dprime_panelist_{name}"]) for name in SUMMARY_FIELDS
    }
    if not all(isinstance(v, list) and len(v) == len(labels) for v in fields.values()):
        raise ValueError("Panelist summaries do not match the labels")
    for index, label in enumerate(labels):
        summary[f"dprime_panelist[{label}]"] = {
            field: float(fields[field][index]) for field in SUMMARY_FIELDS
        }
    for param, values in summary.items():
        if (
            not all(math.isfinite(value) for value in values.values())
            or min(values["sd"], values["mcse_mean"], values["mcse_sd"]) < 0
            or values["hdi_low"] > values["hdi_high"]
        ):
            raise ValueError(f"Invalid posterior summary for {param}: {values}")
    return summary


def main() -> None:
    rows = _load_csv(PY_CSV) + _load_csv(R_CSV)
    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["protocol"], row["dataset"], row["engine"])
        if key in by_key:
            raise SystemExit(f"Duplicate benchmark row for {key}")
        by_key[key] = row
    expected = {
        (proto, size, engine)
        for proto in PROTOCOLS
        for size in SIZES
        for engine in ENGINE_ORDER
    }
    if set(by_key) != expected:
        raise SystemExit(
            f"Invalid benchmark rows: missing={sorted(expected - set(by_key))}, "
            f"unexpected={sorted(set(by_key) - expected)}"
        )

    failures: list[str] = []
    n_conv_total = 0
    n_conv_pass = 0
    n_mcse_total = 0
    n_mcse_pass = 0
    n_hdi_total = 0
    n_hdi_pass = 0
    n_recovery_total = 0
    n_recovery_pass = 0

    for proto in PROTOCOLS:
        for size in SIZES:
            group = []
            for eng in ENGINE_ORDER:
                key = (proto, size, eng)
                r = by_key[key]
                group.append((eng, _posterior_summary(r)))
                if (
                    r["mu_prior_family"] != "normal"
                    or _f(r, "mu_prior_loc") != 0
                    or _f(r, "mu_prior_scale") != 1.5
                ):
                    failures.append(f"{key}: expected explicit Normal(0, 1.5)")

                div = int(r["divergences"])
                rhat = _f(r, "max_rhat")
                n_conv_total += 1
                conv_ok = True
                if div != 0:
                    failures.append(f"{proto}/{size}/{eng}: divergences={div} != 0")
                    conv_ok = False
                if not (math.isfinite(rhat) and rhat < 1.01):
                    failures.append(
                        f"{proto}/{size}/{eng}: max_rhat={rhat:.4f} >= 1.01"
                    )
                    conv_ok = False
                if conv_ok:
                    n_conv_pass += 1

                # Calibrated 3-SD rule: medium & large (mu + sigma), small (mu).
                params = ("mu", "sigma") if size in ("medium", "large") else ("mu",)
                for p in params:
                    mean_v = _f(r, f"{p}_mean")
                    true_v = _f(r, f"{p}_true")
                    err = abs(mean_v - true_v)
                    lim = 3.0 * _f(r, f"{p}_sd")
                    n_recovery_total += 1
                    if err < lim:
                        n_recovery_pass += 1
                    else:
                        failures.append(
                            f"{proto}/{size}/{eng} {p} 3-SD recovery failed: "
                            f"|{mean_v:.4f} - {true_v:.4f}| = {err:.4f} >= {lim:.4f}"
                        )

            for (ea, sa), (eb, sb) in combinations(group, 2):
                context = f"{proto}/{size} {ea} vs {eb}"
                if sa.keys() != sb.keys():
                    failures.append(f"{context}: mismatched panelist labels")
                    continue
                for param in sa:
                    va, vb = sa[param], sb[param]
                    multiple = 5.0 if param.startswith("dprime_panelist[") else 4.0
                    for field in ("mean", "sd"):
                        error = abs(va[field] - vb[field])
                        mcse = math.hypot(va[f"mcse_{field}"], vb[f"mcse_{field}"])
                        tolerance = max(MCSE_FLOOR, multiple * mcse)
                        n_mcse_total += 1
                        if error <= tolerance:
                            n_mcse_pass += 1
                        else:
                            failures.append(
                                f"{context} {param}.{field}: "
                                f"diff {error:.4g} > {tolerance:.4g}"
                            )

                    # An empirical shortest interval has sampling error at both
                    # endpoints. Compare them on the scale of the interval and
                    # include the combined location and spread MCSE.
                    width = max(
                        va["hdi_high"] - va["hdi_low"],
                        vb["hdi_high"] - vb["hdi_low"],
                    )
                    uncertainty = math.hypot(
                        va["mcse_mean"],
                        va["mcse_sd"],
                        vb["mcse_mean"],
                        vb["mcse_sd"],
                    )
                    hdi_tol = max(
                        MCSE_FLOOR, multiple * uncertainty, HDI_WIDTH_FRACTION * width
                    )
                    for field in ("hdi_low", "hdi_high"):
                        n_hdi_total += 1
                        error = abs(va[field] - vb[field])
                        if error <= hdi_tol:
                            n_hdi_pass += 1
                        else:
                            failures.append(
                                f"{context} {param}.{field}: "
                                f"diff {error:.4g} > {hdi_tol:.4g}"
                            )

    if failures:
        print("BENCHMARK PARITY FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    lines: list[str] = [
        "# 4-Way Cross-Language Hierarchical MCMC Benchmarks",
        "",
        "Matched 4-engine comparison of the identical non-centered softplus",
        "hierarchical Thurstonian discrimination model across Python and R.",
        "Every fit explicitly used `mu_prior = Normal(0, 1.5)`.",
        "",
        (
            "- **Engines:** PyMC 6 (`nutpie`), PyMC 6 (`numpyro`), "
            "Native NumPyro (JAX `float64`), Stan (`cmdstanr`)"
        ),
        (
            "- **Sampling budget (identical on all 4 engines):** `chains = 4`, "
            "`parallel_chains = 4`, `warmup = 1,000`, `draws = 2,000` "
            "(8,000 post-warmup draws), `target_accept / adapt_delta = 0.95`"
        ),
        (
            "- **Datasets:** Shared fixed-seed datasets from `shared/test_cases.json`: "
            "`small` (20 panelists x 4 trials), `medium` (50 x 6), `large` (150 x 10) "
            "for both `triangle` and `tetrad`"
        ),
        (
            "- **Comparable timing & execution hygiene:** Each Python engine ran in "
            "its own isolated subprocess (`jax.local_device_count() == 4`); R/Stan "
            "ran sequentially afterwards (`MAKEFLAGS=-j2` for C++ compile). All four "
            "engines explicitly separate compilation (`nutpie.compile_pymc_model`, "
            "PyTensor->JAX lowering + XLA AOT `jax.pmap(...).lower(...).compile()`, "
            "XLA AOT `lower().compile()`, and `cmdstan_model()`) from synchronized "
            "post-compile sampling time (`sample_sec` = 1,000 warmup + 2,000 draws "
            "across 4 parallel chains, `jax.block_until_ready()`, excluding "
            "ArviZ/posterior postprocessing). `ESS/s` is computed as "
            "`ess_bulk / sample_sec`; `total_sec = compile_sec + sample_sec`. Note "
            "that `stan_cmdstanr` compiles its C++ binary once on `triangle/small` "
            "and reuses it across the remaining 5 datasets (`compile_sec = 0.00`), "
            "whereas Python/JAX backends compile per model shape."
        ),
        "",
    ]

    header = (
        "| Dataset | Engine | Compile (s) | Sample (s) | Total (s) | "
        "ESS/s (`mu`) | ESS/s (`sigma`) | `mu_dprime` mean ± sd [95% HDI] (true) | "
        "`sigma_dprime` mean ± sd [95% HDI] (true) | "
        "`dprime_pop` mean ± sd [95% HDI] | Div | Max R-hat |"
    )
    sep = (
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"
        " --- | ---: | ---: |"
    )

    for proto in PROTOCOLS:
        lines.extend([f"## Protocol: `{proto}`", "", header, sep])
        for size in SIZES:
            for eng in ENGINE_ORDER:
                key = (proto, size, eng)
                if key not in by_key:
                    continue
                r = by_key[key]
                ds_lbl = f"`{size}` ({r['n_panelists']}x{r['n_trials_per_panelist']})"
                mu_str = (
                    f"{_f(r, 'mu_mean'):.3f} ± {_f(r, 'mu_sd'):.3f} "
                    f"[{_f(r, 'mu_hdi_low'):.3f}, {_f(r, 'mu_hdi_high'):.3f}] "
                    f"({_f(r, 'mu_true'):.2f})"
                )
                sig_str = (
                    f"{_f(r, 'sigma_mean'):.3f} ± {_f(r, 'sigma_sd'):.3f} "
                    f"[{_f(r, 'sigma_hdi_low'):.3f}, {_f(r, 'sigma_hdi_high'):.3f}] "
                    f"({_f(r, 'sigma_true'):.2f})"
                )
                pop_str = (
                    f"{_f(r, 'dprime_pop_mean'):.3f} ± {_f(r, 'dprime_pop_sd'):.3f} "
                    f"[{_f(r, 'dprime_pop_hdi_low'):.3f}, "
                    f"{_f(r, 'dprime_pop_hdi_high'):.3f}]"
                )
                eps_mu = _f(r, "ess_per_sec_mu")
                eps_sig = _f(r, "ess_per_sec_sigma")
                div = int(r["divergences"])
                rhat = _f(r, "max_rhat")
                lines.append(
                    f"| {ds_lbl} | {ENGINE_LABELS[eng]} | {_f(r, 'compile_sec'):.2f} | "
                    f"{_f(r, 'sample_sec'):.2f} | {_f(r, 'total_sec'):.2f} | "
                    f"{eps_mu:.0f} | {eps_sig:.0f} | {mu_str} | {sig_str} | "
                    f"{pop_str} | "
                    f"{div} | {rhat:.4f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Statistical Parity & Convergence Verification",
            "",
            (
                f"- **Convergence (`divergences == 0`, `max_rhat < 1.01`):** "
                f"{n_conv_pass}/{n_conv_total} engine-dataset runs passed"
            ),
            (
                "- **Pairwise mean and SD parity:** "
                f"{n_mcse_pass}/{n_mcse_total} checks passed. The tolerance is "
                "`max(0.005, m × combined MCSE)`, with `m = 4` for scalars "
                "and `m = 5` for the larger set of panelist comparisons."
            ),
            (
                "- **Pairwise HDI endpoints:** "
                f"{n_hdi_pass}/{n_hdi_total} checks passed. The tolerance is "
                "the largest of 0.005, `m` times the combined mean and SD MCSE, "
                "and 15% of the wider interval."
            ),
            (
                "- **Calibrated 3-SD ground-truth recovery "
                "(`|mean - truth| < 3 * posterior_sd`):** "
                f"{n_recovery_pass}/{n_recovery_total} checks passed"
            ),
            "- **Overall status:** PASS (0 failures)",
            "",
        ]
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Wrote {OUT_MD} ({n_conv_pass}/{n_conv_total} runs converged, "
        f"{n_mcse_pass}/{n_mcse_total} MCSE checks, "
        f"{n_hdi_pass}/{n_hdi_total} HDI checks, "
        f"{n_recovery_pass}/{n_recovery_total} recovery checks)"
    )


if __name__ == "__main__":
    main()
