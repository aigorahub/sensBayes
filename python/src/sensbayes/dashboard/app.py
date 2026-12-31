"""Local workflows for sensory discrimination, ranking and study design."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from sensbayes import (
    BayesDiscrimResult,
    BayesRankingResult,
    BayesRatingsResult,
    FrequentistRankingResult,
    FrequentistRatingsResult,
    Prior,
    discrim_bayes,
    hierarchical_discrim,
)
from sensbayes.dashboard import helpers as h


def _download(frame: pd.DataFrame, filename: str, *, index: bool = False) -> None:
    st.download_button(
        "Download " + filename.removesuffix(".csv").replace("-", " "),
        h.sanitize_csv_for_download(frame, index=index),
        filename,
        mime="text/csv",
        key=filename,
    )


def _display_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for name in display:
        values = display[name]
        if name.startswith("P(") or name in {"Assurance", "rhat"}:
            display[name] = values.map(lambda x: "—" if pd.isna(x) else f"{x:z.4f}")
        elif name in {"ess_bulk", "ess_tail"}:
            display[name] = values.map(lambda x: "—" if pd.isna(x) else f"{x:z.0f}")
        elif pd.api.types.is_float_dtype(values) and values.isna().any():
            display[name] = values.map(
                lambda x: f"{x:z.4f}" if not pd.isna(x) and math.isfinite(x) else "—"
            )
        elif pd.api.types.is_float_dtype(values):
            rounded = values.round(4)
            display[name] = rounded.mask(rounded == 0, 0.0)
        elif values.isna().any():
            display[name] = values.map(lambda x: "—" if pd.isna(x) else str(x))
    return display


def _table(frame: pd.DataFrame, *, literal_text: bool = False) -> None:
    def escape(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if literal_text:
            return _markdown_literal(value)
        return "\\" + value if value.startswith(">") else value

    display = frame.map(escape)
    if literal_text:
        # Indexed parameters can include user-supplied labels inside brackets.
        display = display.rename(
            index=lambda label: (
                escape(label) if isinstance(label, str) and "[" in label else label
            ),
            columns=escape,
        )
    st.table(display)


def _warning_text(message: Warning | str) -> str:
    text = str(message)
    bound = re.fullmatch(
        r"delta=(\S+) is at or below the lower bound (\S+) for d_prime\. .*", text
    )
    if bound:
        threshold, lower = bound.groups()
        return (
            f"Smallest d′ that matters ({threshold}) is at or below the model’s "
            f"lower bound ({lower}). All posterior probability is above the threshold."
        )
    return text.replace("d_prime", "d′")


def _run_section(section: Callable[[], None]) -> None:
    with h._warning_lock, warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        try:
            section()
        except (ValueError, UnicodeError, ImportError, RuntimeError) as error:
            st.error(str(error))
    for message in dict.fromkeys(
        _warning_text(warning.message)
        for warning in messages
        if not h.history_protocol_warning(warning.message)
    ):
        st.warning(message)


def _chart(figure: Any, key: str) -> None:
    st.plotly_chart(figure, width="stretch", key=key, config={"displayModeBar": False})


def _takeaway(text: str, key: str) -> None:
    with st.container(key=f"takeaway-{key}"):
        st.markdown(f"**{text}**")


def _clear_compare_preset() -> None:
    st.session_state["one-preset"] = None


def _interval(key: str, on_change: Callable[[], None] | None = None) -> float:
    level = st.number_input(
        "Interval level",
        0.50,
        0.99,
        value=None if f"{key}-hdi" in st.session_state else 0.95,
        step=0.01,
        format="%.2f",
        key=f"{key}-hdi",
        on_change=on_change,
    )
    if level is None:
        raise ValueError("Choose an interval level between 0.50 and 0.99.")
    return float(level)


def _threshold(
    key: str, default: float = 0.5, *, on_change: Callable[[], None] | None = None
) -> float:
    value = st.number_input(
        "Smallest d′ that matters",
        min_value=0.01,
        value=None if f"{key}-rope" in st.session_state else default,
        step=0.05,
        key=f"{key}-rope",
        on_change=on_change,
    )
    if value is None:
        raise ValueError("Enter a positive smallest d′ that matters.")
    return float(value)


def _prior(
    key: str,
    label: str,
    default: str = "HalfNormal",
    *,
    default_scale: float = 1.5,
    on_change: Callable[[], None] | None = None,
    history_role: str | None = None,
    history_method: str | None = None,
) -> Prior:
    historical = (
        *[f"{item} (synthetic)" for item in h.HISTORY_PRESETS],
        "Your past tests",
    )
    families = (*h.PRIOR_FAMILIES, *historical) if history_role else h.PRIOR_FAMILIES

    family = st.selectbox(
        label,
        families,
        index=h.PRIOR_FAMILIES.index(default),
        key=key,
        on_change=on_change,
    )
    if history_role and family in historical:
        if family == "Your past tests" and _history_text()[1]:
            st.caption("Sample past tests. Replace them with your own CSV.")
        return _historical_prior(family, history_role, history_method)
    loc, scale, lower, upper = 0.0, default_scale, 0.0, 8.0
    if family in ("Normal", "TruncatedNormal"):
        loc = float(
            st.number_input(
                f"{label} location",
                value=0.0,
                key=f"{key}-loc",
                on_change=on_change,
            )
        )
    if family != "Uniform":
        selected_scale = st.number_input(
            f"{label} scale",
            min_value=0.00001,
            value=None if f"{key}-scale" in st.session_state else default_scale,
            key=f"{key}-scale",
            on_change=on_change,
        )
        if selected_scale is None:
            raise ValueError("Enter a positive prior scale.")
        scale = float(selected_scale)
    if family in ("TruncatedNormal", "Uniform"):
        a, b = st.columns(2)
        lower = float(
            a.number_input(
                f"{label} lower bound",
                value=0.0,
                key=f"{key}-lo",
                on_change=on_change,
            )
        )
        upper = float(
            b.number_input(
                f"{label} upper bound",
                value=8.0,
                key=f"{key}-hi",
                on_change=on_change,
            )
        )
    return h.build_prior(family, loc=loc, scale=scale, lower=lower, upper=upper)


def _protocol(
    key: str, protocols: dict[str, str], *, on_change: Callable[[], None] | None = None
) -> str:
    return str(
        st.selectbox(
            "Protocol",
            list(protocols),
            format_func=protocols.__getitem__,
            key=key,
            on_change=on_change,
        )
    )


def _counts(
    key: str,
    n_col: Any,
    k_col: Any,
) -> tuple[int, int]:
    n = int(n_col.number_input("Trials", 1, 10_000, 30, key=f"{key}-n"))
    count_key = f"{key}-k"
    st.session_state[count_key] = min(int(st.session_state.get(count_key, 12)), n)
    k = int(k_col.number_input("Correct", 0, n, key=count_key))
    return n, k


def _select_preset(label: str) -> None:
    correct, total = h.COMPARE_PRESETS[label]
    st.session_state.update(
        {
            "one-preset": label,
            "one-method": "triangle",
            "one-n": total,
            "one-k": correct,
            "one-rope": 1.0,
            "one-prior": "HalfNormal",
            "one-prior-scale": 1.5,
            "one-hdi": 0.95,
            "one-overlay": False,
        }
    )


def _tier1_one() -> None:
    if "one-preset" not in st.session_state:
        _select_preset("Small panel")
    with st.container(key="preset-strip"):
        for col, label in zip(
            st.columns(5, gap="small"), h.COMPARE_PRESETS, strict=True
        ):
            col.button(
                label,
                key=f"preset-{label}",
                on_click=_select_preset,
                args=(label,),
                width="stretch",
                type="primary"
                if label == st.session_state["one-preset"]
                else "secondary",
            )
    with st.container(key="compare-inputs"):
        method_col, n_col, k_col, threshold_col = st.columns([1.2, 0.8, 0.8, 1.4])
        with method_col:
            method = _protocol(
                "one-method", h.PROTOCOLS_1D_LABELS, on_change=_clear_compare_preset
            )
        n = int(
            n_col.number_input(
                "Trials", 1, 10_000, key="one-n", on_change=_clear_compare_preset
            )
        )
        st.session_state["one-k"] = min(n, st.session_state["one-k"])
        k = int(
            k_col.number_input(
                "Correct", 0, n, key="one-k", on_change=_clear_compare_preset
            )
        )
        with threshold_col:
            delta = _threshold("one", 1.0, on_change=_clear_compare_preset)
    result = st.container(key="compare-result")
    with st.expander("Details"):
        prior = _prior("one-prior", "d′ prior", on_change=_clear_compare_preset)
        hdi = _interval("one", on_change=_clear_compare_preset)
        overlay = st.checkbox(
            "Overlay prior", key="one-overlay", on_change=_clear_compare_preset
        )
        options: dict[str, Any] = dict(
            correct=k, total=n, method=method, dprime_prior=prior, hdi_prob=hdi
        )
        freq = h.compute_frequentist_1d(k, n, method, delta=delta, conf_level=hdi)
        fit = discrim_bayes(**options)
        lo, hi = fit.hdi(prob=hdi)
        p = fit.prob_different(delta)
        _chart(h.make_psychometric_figure(method), "one-psi")
        _download(h.compare_table(freq, fit, delta, hdi), "comparison-results.csv")
        st.code(
            h.generate_compare_tab_code(options, delta=delta, hdi_prob=hdi),
            language=None,
        )
    with result:
        _takeaway(h.compare_takeaway(k, n, freq, p, hi, hdi), "compare")
        level = h.format_interval_level(hdi)
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Frequentist")
            st.metric(
                "Chance of a result this strong if the products are the same",
                h.format_pvalue(freq.p_diff),
            )
            st.markdown(
                f"d′ **{h.format_dprime(freq.d_prime)}**  \n"
                f"{level} interval **{h.format_interval(freq.lower, freq.upper)}**  \n"
                f"Similarity test **{h.format_pvalue(freq.p_sim)}**"
            )
        with right:
            st.markdown("#### Bayesian")
            st.metric(
                "Chance the difference is big enough to matter", h.format_percent(p)
            )
            other = h.compute_prior_sensitivity_range(k, n, method, delta)
            st.markdown(
                f"d′ **{h.format_dprime(fit.mean)}**  \n"
                f"{level} interval **{h.format_interval(lo, hi)}**  \n"
                f"Too small to matter **{h.format_percent(fit.prob_similar(delta))}**"
                "  \n"
                f"Other priors: **{other}**"
            )
        _chart(
            h.make_compare_figure(freq, fit, delta, hdi, prior if overlay else None),
            "one-posterior",
        )


def _two_counts(method: str) -> dict[str, Any]:
    if method == "anota":
        a_labels = ("A trials", "Not-A trials", "Hits", "False alarms")
        a, hits, b, alarms = st.columns(4)
        n_a = int(a.number_input(a_labels[0], 1, 100_000, 20, key="two-na"))
        n_b = int(b.number_input(a_labels[1], 1, 100_000, 20, key="two-nb"))
        for key, total, default in (("two-hits", n_a, 16), ("two-fa", n_b, 3)):
            st.session_state[key] = min(total, st.session_state.get(key, default))
        return {
            "n_a": n_a,
            "n_not_a": n_b,
            "hits": int(hits.number_input(a_labels[2], 0, n_a, key="two-hits")),
            "false_alarms": int(alarms.number_input(a_labels[3], 0, n_b, key="two-fa")),
        }
    labels, defaults = (
        (("SS", "DS", "SD", "DD"), (20, 10, 8, 22))
        if method == "samediff"
        else (("Prefer A", "No preference", "Prefer B"), (10, 5, 25))
    )
    return {
        "data": [
            int(
                col.number_input(
                    label, 0, 100_000, default, key=f"two-{method}-{label}"
                )
            )
            for col, label, default in zip(
                st.columns(len(labels)), labels, defaults, strict=True
            )
        ]
    }


def _tier1_two() -> None:
    with st.container(key="two-inputs"):
        method_col, threshold_col, _, _ = st.columns(4)
        with method_col:
            method = _protocol("two-method", h.PROTOCOLS_2D_LABELS)
        with threshold_col:
            delta = _threshold("two", 1.0)
        counts = _two_counts(method)
    results = st.container()
    with st.expander("Details"):
        d_prior = _prior(f"two-d-{method}", "d′ prior")
        tau_prior = _prior(
            f"two-tau-{method}",
            "τ prior",
            "Normal" if method == "anota" else "HalfNormal",
            default_scale=2.0,
        )
        hdi = _interval("two")
        default_tau = Prior.normal(0, 2) if method == "anota" else Prior.half_normal(2)
        options: dict[str, Any] = dict(
            method=method,
            dprime_prior=d_prior,
            tau_prior=None if tau_prior == default_tau else tau_prior,
            hdi_prob=hdi,
            **counts,
        )
        fit = discrim_bayes(**options)
        p, similar = fit.prob_different(delta), fit.prob_similar(delta)
        lo, hi = fit.hdi(prob=hdi)
        _chart(
            h.make_joint_contour_figure(
                h.compute_2d_joint_surface(fit, d_prior, tau_prior)
            ),
            "two-contour",
        )
        table = fit.summary(prob=hdi).assign(
            chance_above=[p, math.nan], chance_below=[similar, math.nan]
        )
        _download(table, "two-dimensional-summary.csv", index=True)
        st.code(h.generate_tier1_2d_code(options, delta=delta), language=None)
    with results:
        _takeaway(h.two_dimensional_takeaway(method, delta, p), "two")
        tail_label = "Too small to matter" if method == "samediff" else "Chance d′ < δ"
        tau = fit.tau_summary
        assert tau is not None
        st.markdown(
            f"d′ **{h.format_dprime(fit.mean)}** · "
            f"{h.format_interval_level(hdi)} interval "
            f"**{h.format_interval(lo, hi)}**  \n"
            f"Chance d′ > δ **{h.format_percent(p)}** · "
            f"{tail_label} **{h.format_percent(similar)}**  \n"
            f"τ mean **{h.format_dprime(tau['mean'])}** · "
            f"SD **{h.format_dprime(tau['sd'])}**"
        )
        _chart(h.make_posterior_figure(fit, rope=delta, hdi_prob=hdi), "two-posterior")


def _history_text() -> tuple[str | bytes, bool]:
    return (
        st.session_state.get("history-user-text", h.HISTORY_SAMPLE_CSV),
        not st.session_state.get("history-user-edited", False),
    )


def _history_editor() -> tuple[tuple[h.Study, ...], bool] | None:
    raw, sample = _history_text()
    try:
        studies = h.parse_historical_csv(raw)
        error = None
    except ValueError as exc:
        studies = ()
        error = str(exc)

    def save_text() -> None:
        st.session_state["history-user-text"] = st.session_state["hist_paste"]
        st.session_state["history-user-edited"] = True

    def save_file() -> None:
        uploaded = st.session_state["hist_upload"]
        if uploaded is not None:
            content = uploaded.getvalue()
            st.session_state["history-user-text"] = content
            st.session_state["history-user-edited"] = True
            st.session_state["hist_paste"] = content.decode(
                "utf-8-sig", errors="replace"
            )

    title = f"Edit past tests ({len(studies)})" if studies else "Edit past tests"
    with st.expander(title, expanded=not studies):
        if "hist_paste" not in st.session_state:
            st.session_state["hist_paste"] = (
                raw.decode("utf-8-sig", errors="replace")
                if isinstance(raw, bytes)
                else raw
            )
        st.text_area("Paste past tests CSV", key="hist_paste", on_change=save_text)
        st.file_uploader(
            "Upload past tests CSV", type="csv", key="hist_upload", on_change=save_file
        )
        if error:
            st.error(error)
    return (studies, sample) if studies else None


def _historical_prior(family: str, role: str, method: str | None) -> Prior:
    name = family.removesuffix(" (synthetic)")
    if name in h.HISTORY_PRESETS:
        studies = h.HISTORY_PRESETS[name]
    else:
        try:
            studies = h.parse_historical_csv(_history_text()[0])
        except ValueError as exc:
            raise ValueError(
                "Fix the past tests CSV under Priors and protocols."
            ) from exc
    safeguard = (
        st.session_state.get("history-safeguard", 0.2) if role == "analysis" else 0.0
    )
    preset = name if name in h.HISTORY_PRESETS else "Your data"
    saved = st.session_state.get("history-calibration")
    effective: tuple[tuple[str, float], ...] = ()
    if saved and method is not None:
        saved_preset, saved_studies, noise_items = saved
        required = {row[2] for row in studies} | {method}
        noise_map = dict(noise_items)
        if (
            saved_preset == preset
            and saved_studies == studies
            and required <= noise_map.keys()
        ):
            effective = h.history_noise_items({k: noise_map[k] for k in required})
    history, _ = h.fit_dashboard_history(studies, safeguard, method, effective)
    return history.prior if role == "analysis" else history.map_prior


def _history_noise(
    preset: str,
    studies: tuple[h.Study, ...],
    method: str,
) -> tuple[tuple[str, float], ...]:
    archive = (preset, _history_text()[0] if preset == "Your data" else studies)
    values = st.session_state.get("history-noise-values", {})
    if st.session_state.get("history-noise-archive") != archive:
        for key in h.PROTOCOLS_1D_LABELS:
            st.session_state.pop(f"hist-noise-{key}", None)
        st.session_state["history-noise-archive"] = archive
        values = {}
    protocols = {row[2] for row in studies}
    active: dict[str, float] = {}
    if protocols != {method}:
        st.caption(
            "Higher values mean more perceptual noise from extra samples, fatigue, "
            "or memory load. Only ratios matter."
        )
        for key in sorted(protocols | {method}):
            widget = f"hist-noise-{key}"
            value = st.number_input(
                f"{h.PROTOCOLS_1D_LABELS[key]} noise",
                0.25,
                4.0,
                value=None if widget in st.session_state else values.get(key, 1.0),
                step=0.05,
                format="%.2f",
                key=widget,
            )
            if value is None:
                raise ValueError("Enter a noise value for each protocol.")
            active[key] = float(value)
    st.session_state["history-noise-values"] = {**values, **active}
    noise_items = h.history_noise_items(active)
    st.session_state["history-calibration"] = (preset, studies, noise_items)
    return noise_items


def _history(preset: str) -> None:
    default_values = ("tetrad", 31, 16, 1.5)
    value_keys = ("hist_method", "hist_n", "hist_k", "hist_delta")

    def save_values() -> None:
        if st.session_state.get("hist_preset") == "Your data":
            st.session_state["history-user-values"] = tuple(
                st.session_state[key] for key in value_keys
            )

    previous = st.session_state.get("history-preset")
    fallback = (
        st.session_state.get("history-user-values", default_values)
        if preset == "Your data"
        else default_values
    )
    for key, value in zip(value_keys, fallback, strict=True):
        if previous != preset or key not in st.session_state:
            st.session_state[key] = value
    st.session_state["history-preset"] = preset
    if preset == "Your data":
        validated = _history_editor()
        if validated is None:
            return
        studies, sample = validated
    else:
        studies, sample = h.HISTORY_PRESETS[preset], False

    with st.container(key="history-inputs"):
        method_col, n_col, k_col, delta_col = st.columns(4)
        with method_col:
            method = _protocol(
                "hist_method", h.PROTOCOLS_1D_LABELS, on_change=save_values
            )
        total = int(
            n_col.number_input(
                "Trials", 1, h._INT32_MAX, key="hist_n", on_change=save_values
            )
        )
        st.session_state["hist_k"] = min(int(st.session_state["hist_k"]), total)
        correct = int(
            k_col.number_input("Correct", 0, total, key="hist_k", on_change=save_values)
        )
        delta = float(
            delta_col.number_input(
                "Smallest d′ that matters",
                min_value=0.01,
                step=0.05,
                key="hist_delta",
                on_change=save_values,
            )
        )
    answers = st.container()

    def save_safeguard() -> None:
        st.session_state["history-safeguard"] = st.session_state["hist_safeguard"]

    st.session_state.setdefault(
        "hist_safeguard", st.session_state.get("history-safeguard", 0.2)
    )
    details = st.expander("Details")
    with details:
        safeguard = st.slider(
            "Safeguard weight",
            0.0,
            0.5,
            step=0.05,
            key="hist_safeguard",
            on_change=save_safeguard,
        )
        st.session_state["history-safeguard"] = safeguard
        level = _interval("hist")
        overlay = st.checkbox("Show historical prior curve", key="hist_overlay")
        noise_items = _history_noise(preset, studies, method)
    history, messages = h.fit_dashboard_history(studies, safeguard, method, noise_items)
    conflict = history.evaluate_conflict(correct, total, method)
    none, guarded, bare = h.HISTORY_MODELS
    priors = {none: Prior.half_normal(), bare: history.map_prior}
    if safeguard > 0:
        priors[guarded] = history.prior
    fits = {
        name: discrim_bayes(
            correct, total, method=method, dprime_prior=prior, hdi_prob=level
        )
        for name, prior in priors.items()
    }
    table = h.history_table(fits, conflict, delta, level)
    active = (
        h.dashboard_history_ess(studies, safeguard, method, noise_items)
        if conflict.level != "strong"
        else None
    )
    with answers:
        _takeaway(h.history_takeaway(fits, conflict, delta, level), "history")
        notice = h.history_protocol_notice(
            tuple(history.source_protocols), method, noise_items
        )
        if notice:
            st.caption(notice)
        chart = st.container()
        with st.container(key="history-table"):
            _table(table)
        st.caption(
            h.history_footnote(len(studies), sample, method, conflict.level, active)
        )
    with chart:
        comparison_priors = {key: value for key, value in priors.items() if key != none}
        _chart(
            h.make_history_figure(fits, delta, comparison_priors if overlay else None),
            "history-figure",
        )
    with details:
        if conflict.level == "strong":
            st.write(
                "Because this result strongly conflicts with past tests, "
                "do not rely on this history alone to size a follow-up study."
            )
            if safeguard:
                st.caption(
                    "When past tests and a new result disagree, the safeguard can "
                    "widen the interval by allowing both explanations."
                )
        else:
            st.write(h.history_study_size(studies, method, delta, noise_items))
        for message in messages:
            st.caption(message)
        bare_ess = h.dashboard_history_ess(studies, 0.0, method, noise_items)
        with_ess = active or h.dashboard_history_ess(
            studies, safeguard, method, noise_items
        )
        st.write(
            f"MAP mean {history.map_summary['mean']:.4f}, "
            f"SD {history.map_summary['sd']:.4f}. "
            f"Hyperparameter means μ {history.hyper_summary['mu']['mean']:.4f}, "
            f"σ {history.hyper_summary['sigma']['mean']:.4f}. "
            f"{len(history.map_prior.components) or 1} component(s), "
            f"L1 error {history.l1_error:.4f}."
        )
        st.write(
            f"ESS with safeguard {with_ess.ess:.2f}, without {bare_ess.ess:.2f}. "
            f"Conflict Bayes factor {conflict.bf_conflict:.4g}, "
            f"predictive p {conflict.p_predictive:.4g}."
        )
        preview = pd.DataFrame(studies[:12], columns=["Correct", "Trials", "Protocol"])
        preview["Protocol"] = preview["Protocol"].map(h.PROTOCOLS_1D_LABELS)
        _table(preview)
        _download(table, "historical-comparison.csv", index=True)
        st.code(
            h.generate_history_code(
                studies, safeguard, correct, total, method, delta, level, noise_items
            ),
            language=None,
        )


def _sample_size_uses_history() -> bool:
    analysis = st.session_state.get("assurance-analysis-prior")
    design = (
        st.session_state.get("assurance-design-prior")
        if st.session_state.get("assurance-design")
        else None
    )
    return any(
        family is not None and family not in h.PRIOR_FAMILIES
        for family in (analysis, design)
    )


def _compare() -> None:
    mode = st.radio(
        "Comparison",
        ("Compare priors", "Compare protocols", "Use past tests"),
        key="compare-mode",
        horizontal=True,
    )
    if mode == "Use past tests":
        if "hist_preset" not in st.session_state:
            st.session_state["hist_preset"] = st.session_state.get(
                "history-preset", "Consistent category"
            )
        preset = st.selectbox(
            "Past tests", (*h.HISTORY_PRESETS, "Your data"), key="hist_preset"
        )
        # Refresh the other tabs when they depend on these inputs.
        if preset == "Your data" or _sample_size_uses_history():
            _history(preset)
        else:
            _history_fragment(preset)
        return
    with st.container(key="prior-inputs"):
        if mode == "Compare priors":
            method_col, n_col, k_col, threshold_col = st.columns(4)
            with method_col:
                method = _protocol("compare-method", h.PROTOCOLS_1D_LABELS)
            n, k = _counts("compare", n_col, k_col)
            with threshold_col:
                delta = _threshold("compare", 1.0)
            presets = st.multiselect(
                "Priors",
                list(h.PRIOR_SENSITIVITY_PRESETS),
                default=list(h.PRIOR_SENSITIVITY_PRESETS)[:3],
                key="compare-presets",
            )
        else:
            method_col, d_col, n_col, threshold_col = st.columns([1.7, 1, 0.8, 1.25])
            methods = method_col.multiselect(
                "Protocols",
                list(h.PROTOCOLS_1D_LABELS),
                default=["triangle", "tetrad", "twoafc"],
                format_func=h.PROTOCOLS_1D_LABELS.__getitem__,
                key="compare-protocols",
            )
            true_d = float(d_col.number_input("Assumed true d′", 0.0, 8.0, 1.5))
            n = int(n_col.number_input("Trials", 1, 10_000, 30, key="compare-eff-n"))
            with threshold_col:
                delta = _threshold("compare", 1.0)
    results = st.container()
    with st.expander("Details"):
        hdi = _interval("compare")
        if mode == "Compare priors":
            chosen = {name: h.PRIOR_SENSITIVITY_PRESETS[name] for name in presets}
            options: dict[str, Any] = dict(
                correct=k, total=n, method=method, hdi_prob=hdi
            )
            fits = {
                name: discrim_bayes(**options, dprime_prior=prior)
                for name, prior in chosen.items()
            }
            options["presets"] = chosen
        else:
            prior = _prior("compare-eff-prior", "Analysis prior")
            options = dict(
                methods=methods, true_d=true_d, n=n, prior=prior, hdi_prob=hdi
            )
            fits = h.compute_protocol_comparison(**options)
        if not fits:
            results.info("Choose at least one prior or protocol to compare.")
            return
        table = h.comparison_table(fits, delta, hdi)
        _download(table, "model-comparison.csv")
        st.code(h.generate_compare_code(mode, options, delta=delta), language=None)
    with results:
        if mode == "Compare priors":
            _takeaway(h.prior_takeaway(table["P(d′ > δ)"].tolist()), "priors")
        else:
            best = str(table.loc[table["HDI Width"].idxmin(), "Model"])
            _takeaway(h.protocol_takeaway(best, true_d), "priors")
        _chart(h.make_comparison_figure(fits), "compare-figure")
        visible = pd.DataFrame(
            {
                "Model": table["Model"],
                "d′": table["Mean"].map(h.format_dprime),
                f"{h.format_interval_level(hdi)} interval": [
                    h.format_interval(lo, hi)
                    for lo, hi in zip(
                        table["HDI lower"], table["HDI upper"], strict=True
                    )
                ],
                "Chance d′ > δ": table["P(d′ > δ)"].map(h.format_percent),
            }
        )
        _table(visible.set_index("Model"))


@st.fragment
def _history_fragment(preset: str) -> None:
    _run_section(lambda: _history(preset))


def _assurance() -> None:
    goal_labels = {
        "difference": "Confirm difference",
        "similarity": "Confirm similarity",
        "hdi_width": "Narrow interval",
    }
    with st.container(key="assurance-inputs"):
        method_col, goal_col, d_col, n_col = st.columns(4)
        with method_col:
            method = _protocol("assurance-method", h.PROTOCOLS_1D_LABELS)
        criterion = goal_col.selectbox(
            "Goal",
            list(goal_labels),
            format_func=goal_labels.__getitem__,
            key="assurance-criterion",
        )
        use_design = st.session_state.get("assurance-design", False)
        expected = (
            1.5
            if use_design
            else float(
                d_col.number_input("Expected d′", 0.0, 8.0, 1.5, key="assurance-d")
            )
        )
        n_max = int(n_col.number_input("Maximum n", 1, 500, 120, key="assurance-max"))
        delta, threshold, width, hdi = 0.5, 0.95, 1.2, 0.95
        left, right, _, _ = st.columns(4)
        if criterion == "hdi_width":
            width = float(
                left.number_input(
                    "Maximum interval width", 0.001, 16.0, 1.2, key="assurance-width"
                )
            )
            with right:
                hdi = _interval("assurance")
        else:
            with left:
                delta = _threshold("assurance")
            threshold = float(
                right.number_input(
                    "Required certainty", 0.01, 0.999, 0.95, key="assurance-threshold"
                )
            )
    update = st.button("Calculate sample size", key="assurance-compute", type="primary")
    results = st.container()
    with st.expander("Details"):
        design_prior = st.checkbox("Design prior", key="assurance-design")
        design: Prior | float = (
            _prior(
                "assurance-design-prior",
                "Design prior family",
                history_role="design",
                history_method=method,
            )
            if design_prior
            else expected
        )
        analysis = _prior(
            "assurance-analysis-prior",
            "Analysis prior",
            history_role="analysis",
            history_method=method,
        )
        n_min = int(st.number_input("Minimum n", 1, 500, 10, key="assurance-min"))
        target = float(
            st.number_input(
                "Target chance of success", 0.01, 0.999, 0.8, key="assurance-target"
            )
        )
        options: dict[str, Any] = dict(
            method=method,
            criterion=criterion,
            design_prior=design,
            analysis_prior=analysis,
            n_min=n_min,
            n_max=n_max,
            target_assurance=target,
            delta=delta,
            hdi_prob=hdi,
            prob_threshold=threshold,
            max_hdi_width=width,
        )
        def _opt_key(opts: dict[str, Any]) -> tuple[Any, ...]:
            def _prov(p: Any) -> Any:
                return (
                    (
                        p.history_protocols,
                        p.history_target_method,
                        p.history_noise_calibrated,
                    )
                    if isinstance(p, Prior)
                    else None
                )

            return (
                opts,
                _prov(opts["design_prior"]),
                _prov(opts["analysis_prior"]),
            )

        snapshot = st.session_state.get("assurance-result")
        if not snapshot or (update and _opt_key(snapshot[0]) != _opt_key(options)):
            bar = results.progress(0.0, text="Evaluating sample sizes")

            def advance(value: float) -> None:
                bar.progress(value)

            try:
                snapshot = (
                    options,
                    h.compute_sample_size_comparison(**options, progress=advance),
                )
                st.session_state["assurance-result"] = snapshot
            finally:
                bar.empty()
        recorded, curve = snapshot
        _table(_display_table(curve.curves))
        _download(curve.curves, "sample-sizes.csv", index=True)
        st.code(h.generate_sample_size_code(recorded), language=None)
    with results:
        if _opt_key(recorded) != _opt_key(options):
            st.warning("Inputs changed. Update the sample size to recalculate.")
        _takeaway(h.comparison_takeaway(curve, **recorded), "assurance")
        _chart(
            h.make_sample_size_figure(curve, recorded["target_assurance"]),
            "assurance-figure",
        )
        with st.container(key="size-table"):
            _table(
                h.sample_size_table(
                    curve,
                    recorded["n_min"],
                    recorded["n_max"],
                    recorded["target_assurance"],
                )
            )
        if curve.frequentist is None:
            st.caption(
                "This goal concerns interval width, so only Bayesian assurance "
                "is shown."
            )
        else:
            limit = h.format_dprime(recorded["delta"])
            note = f"Both approaches test against d′ = {limit}, not guessing."
            if isinstance(recorded["design_prior"], Prior):
                mean = h.format_dprime(curve.design_mean)
                note += f" Frequentist evaluates at the fixed mean d′ = {mean}."
            st.caption(note)

        notice = h.planning_protocol_notice(
            (recorded["design_prior"], recorded["analysis_prior"]),
            recorded["method"],
        )
        if notice:
            st.caption(notice)


@dataclass(frozen=True)
class FitSnapshot:
    dataset: str
    csv_text: str
    groups: tuple[str, ...]
    options: dict[str, Any]
    fit: BayesDiscrimResult
    timestamp: str
    sampling_warnings: tuple[str, ...]


def _hierarchical() -> None:
    with st.container():
        datasets = h.bundled_datasets()
        dataset = st.selectbox(
            "Dataset",
            [*datasets, "Upload or paste CSV"],
            format_func=lambda name: name.replace("_", " ").capitalize(),
            key="tier2-dataset",
        )
        method_default = "triangle"
        raw: str | bytes
        if dataset in datasets:
            method_default, sample = datasets[dataset]
            raw = sample.to_csv(index=False)
        else:
            upload = st.file_uploader("CSV file", type="csv", key="tier2-upload")
            paste = st.text_area("Or paste CSV", key="tier2-paste")
            raw = upload.getvalue() if upload else paste
        frame = None
        text = ""
        try:
            if raw:
                frame = h.parse_hierarchical_csv(raw)
                text = (
                    raw.decode("utf-8-sig")
                    if isinstance(raw, bytes)
                    else raw.removeprefix("\ufeff")
                )
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        backends = h.available_mcmc_backends()
        if not backends:
            st.write("Install a sampler to fit this model.")
            st.code(
                'pip install "sensbayes[bayes]"\n'
                "# Or from GitHub:\n"
                'pip install "sensbayes[bayes] @ '
                'git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"',
                language=None,
            )
            if frame is not None:
                with st.container(key="panel-preview"):
                    _table(h.format_panel_preview(frame.head(12)), literal_text=True)
            return
        if st.session_state.get("tier2-prev-dataset") != dataset:
            st.session_state["tier2-method"] = method_default
            st.session_state["tier2-prev-dataset"] = dataset
        method = _protocol("tier2-method", h.PROTOCOLS_1D_LABELS)
        group_choices = [g for g in h.GROUP_COLUMNS if frame is not None and g in frame]
        group_signature = (dataset, text)
        if st.session_state.get("tier2-group-signature") != group_signature:
            st.session_state["tier2-groups"] = (
                ["session_id"] if "session_id" in group_choices else []
            )
            st.session_state["tier2-group-signature"] = group_signature
        groups = (
            tuple(st.multiselect("Random effects", group_choices, key="tier2-groups"))
            if group_choices
            else ()
        )
        mu_type = st.selectbox(
            "Population prior", ("Normal", "HalfNormal"), key="tier2-mu"
        )
        mu = h.build_prior(mu_type)
        sigma = Prior.half_normal(0.5)
        with st.expander("Sampling"):
            chains = int(st.number_input("Chains", 1, 8, 4, key="tier2-chains"))
            tune = int(st.number_input("Warmup draws", 0, 5000, 1000, key="tier2-tune"))
            draws = int(
                st.number_input("Draws per chain", 1, 5000, 1000, key="tier2-draws")
            )
            seed = int(st.number_input("Seed", 0, 2_147_483_647, 42, key="tier2-seed"))
        label = st.selectbox("Backend", list(backends), key="tier2-backend")
        backend, sampler = backends.get(label, ("pymc", None))
        run = st.button(
            "Run panel model",
            disabled=frame is None or not backends,
            type="primary",
            key="tier2-run",
        )
    options: dict[str, Any] = dict(
        method=method,
        backend=backend,
        sampler=sampler,
        mu_prior=mu,
        sigma_prior=sigma,
        chains=chains,
        tune=tune,
        draws=draws,
        random_seed=seed,
    )
    with st.container():
        if run:
            valid = h.parse_hierarchical_csv(raw, groups)
            grouping = {
                g: valid[g].tolist() for g in ("panelist_id", *groups) if g in valid
            }
            with (
                st.spinner("Sampling the hierarchical model…"),
                warnings.catch_warnings(record=True) as sampling,
            ):
                warnings.simplefilter("always")
                fit = hierarchical_discrim(
                    valid["correct"].tolist(),
                    valid["total"].tolist(),
                    **options,
                    **grouping,
                )
            st.session_state["tier2-fit"] = FitSnapshot(
                dataset,
                text,
                groups,
                options,
                fit,
                datetime.now(UTC).isoformat(timespec="seconds"),
                tuple(dict.fromkeys(_warning_text(item.message) for item in sampling)),
            )
        snapshot: FitSnapshot | None = st.session_state.get("tier2-fit")
        if snapshot is None:
            if frame is not None:
                with st.container(key="panel-preview"):
                    _table(h.format_panel_preview(frame.head(12)), literal_text=True)
            return
        if (dataset, text, groups, options) != (
            snapshot.dataset,
            snapshot.csv_text,
            snapshot.groups,
            snapshot.options,
        ):
            st.warning("Inputs changed. These results and downloads show the last fit.")
        population = snapshot.fit._get_draws_1d("dprime_pop")
        if population.size and np.all(np.isfinite(population)):
            _takeaway(h.panel_takeaway(snapshot.fit), "panel")
        fit = snapshot.fit
        for message in snapshot.sampling_warnings:
            st.warning(message)
        summary = h.hierarchical_summary(fit)
        with st.container(key="panel-diagnostics"):
            keys = ("divergences", "max_rhat", "min_ess_bulk", "min_ess_tail")
            for col, key, label_text in zip(
                st.columns(4),
                keys,
                ("Divergences", "Max R-hat", "Min bulk ESS", "Min tail ESS"),
                strict=True,
            ):
                value = fit.diagnostics.get(key)
                shown = "—"
                if value is not None and math.isfinite(value):
                    shown = f"{value:.4f}" if key == "max_rhat" else f"{value:.0f}"
                col.metric(label_text, shown)
        density = None
        if h.has_density(population):
            try:
                density = h.make_panel_posterior_figure(fit)
            except np.linalg.LinAlgError:
                pass
        if density is None:
            st.info("Population density needs at least two finite, varying draws.")
        else:
            _chart(density, "tier2-pop")
        _chart(h.make_forest_figure(summary), "tier2-forest")
        with st.expander("Details"):
            st.caption(
                f"{snapshot.dataset} · {snapshot.options['method']} · "
                f"{snapshot.options['backend']} · "
                f"μ prior {h.prior_code(snapshot.options['mu_prior'])} · "
                f"σ prior {h.prior_code(snapshot.options['sigma_prior'])} · "
                f"{snapshot.timestamp}"
            )
            _table(_display_table(summary), literal_text=True)
            _download(summary, "hierarchical-summary.csv", index=True)
            st.code(
                h.generate_hierarchical_code(
                    snapshot.csv_text, snapshot.groups, snapshot.options
                ),
                language=None,
            )


@dataclass(frozen=True)
class RankingSnapshot:
    preset: str
    data: h.RankingData
    options: h.RankingOptions
    sampling: dict[str, Any]
    fit: BayesRankingResult
    warnings: tuple[str, ...]


def _markdown_literal(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|~$<>&-])", r"\\\1", text)


def _ranking_editor() -> h.RankingData | None:
    key = "rank-source"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get("rank-source-saved", "Paste CSV")
    source = st.radio(
        "CSV source", ("Paste CSV", "Upload file"), horizontal=True, key=key
    )
    st.session_state["rank-source-saved"] = source
    if source == "Paste CSV":
        if "rank-paste" not in st.session_state:
            st.session_state["rank-paste"] = st.session_state.get(
                "rank-paste-saved", h.RANKING_SAMPLE_CSV
            )

        def save_paste() -> None:
            st.session_state["rank-paste-saved"] = st.session_state["rank-paste"]

        content: str | bytes = st.text_area(
            "Paste ranking CSV", key="rank-paste", on_change=save_paste
        )
        if "rank-paste-saved" not in st.session_state:
            st.caption("Sample data. Replace it with your own CSV.")
    else:
        uploaded = st.file_uploader("Upload ranking CSV", type="csv", key="rank-upload")
        if uploaded is None:
            st.info("Upload a CSV or switch to Paste CSV.")
            return None
        content = uploaded.getvalue()
    return h.parse_ranking_csv(content)


def _rank_settings() -> dict[str, Any]:
    saved: dict[str, Any] = st.session_state.setdefault("rank-widget-settings", {})
    return saved


def _restore_rank_setting(key: str) -> None:
    saved = _rank_settings()
    if key not in st.session_state and key in saved:
        st.session_state[key] = saved[key]


def _ranking_number(
    label: str,
    default: int | float,
    key: str,
    *,
    allow_blank: bool = False,
    **bounds: Any,
) -> int | float:
    _restore_rank_setting(key)
    if key not in st.session_state:
        st.session_state[key] = default
    value: int | float | None = st.number_input(
        label,
        value=None,
        key=key,
        **bounds,
    )
    _rank_settings()[key] = value
    if value is None:
        if allow_blank:
            return math.nan
        raise ValueError(f"Enter a value for {label}.")
    return value


def _ranking_context(preset: str, data: h.RankingData) -> bool:
    if data.subjects is None:
        return False
    key = "rank-hierarchical"
    saved = _rank_settings()
    if key not in saved:
        st.session_state[key] = preset == "Subject panel (hierarchical)" or (
            preset == "Your data" and len(set(data.subjects)) >= 2
        )
    else:
        _restore_rank_setting(key)

    def remember_choice() -> None:
        _rank_settings()[key] = st.session_state[key]

    return bool(
        st.checkbox("Fit subject-level variation", key=key, on_change=remember_choice)
    )


def _ranking_reference(products: tuple[str, ...]) -> str:
    choices = h.ranking_reference_choices(products)
    _restore_rank_setting("rank-reference")
    key = st.session_state.get("rank-reference", "item:0")
    previous = _rank_settings().get("rank-products")
    if previous is not None and previous != products and key.startswith("item:"):
        index = int(key.split(":")[1])
        if index < len(previous) and previous[index] in products:
            key = f"item:{products.index(previous[index])}"
        else:
            key = "item:0"
    if key not in choices:
        key = "item:0"
    if st.session_state.get("rank-reference") != key:
        st.session_state["rank-reference"] = key
    selected = st.selectbox(
        "Reference product",
        list(choices),
        format_func=choices.__getitem__,
        key="rank-reference",
    )
    _rank_settings().update({"rank-reference": selected, "rank-products": products})
    if "mean" in products:
        st.caption("Zero-sum centering is unavailable when a product is named mean.")
    return str(selected)


def _ranking_table(data: pd.DataFrame) -> None:
    classes = ["sb-ranking-table"]
    if {"Bayes d′", "MLE d′"} <= set(data.columns):
        classes.append("sb-ranking-product-paired")
    if {"Pair", "MLE diff"} <= set(data.columns):
        classes.append("sb-ranking-pairwise")
    table = data.to_html(index=False, escape=True, border=0, classes=classes)
    st.html(f'<div class="sb-ranking-table-scroll">{table}</div>')


def _ranking_preview(data: h.RankingData) -> None:
    sizes = ", ".join(str(n) for n in sorted({len(row) for row in data.rankings}))
    text = (
        f"{len(data.products)} active products · "
        f"{data.effective_trials:.6g} effective trials"
    )
    text += f" · Block sizes {sizes}"
    if data.subjects is not None:
        text += f" · {len(set(data.subjects))} active subjects"
    st.caption(text)
    st.text("Products: " + ", ".join(data.products))
    _ranking_table(data.preview())


def _ranking_sampling(backends: dict[str, tuple[str, str | None]]) -> dict[str, Any]:
    with st.expander("Sampling"):
        chains = _ranking_number(
            "Chains", 4, "rank-chains", min_value=1, max_value=8, allow_blank=True
        )
        tune = _ranking_number(
            "Warmup draws",
            1000,
            "rank-tune",
            min_value=0,
            max_value=5000,
            allow_blank=True,
        )
        draws = _ranking_number(
            "Draws per chain",
            1000,
            "rank-draws",
            allow_blank=True,
            min_value=0,
            max_value=2_147_483_647,
            step=1,
        )
        seed = _ranking_number(
            "Seed",
            42,
            "rank-seed",
            min_value=0,
            max_value=2_147_483_647,
            allow_blank=True,
        )
        _restore_rank_setting("rank-backend")
        label = st.selectbox("Backend", list(backends), key="rank-backend")
        _rank_settings()["rank-backend"] = label
    for title, value in (("Chains", chains), ("Warmup draws", tune), ("Seed", seed)):
        if not math.isfinite(value):
            raise ValueError(f"Enter a value for {title}.")
    backend, sampler = backends[label]
    return dict(
        backend=backend,
        sampler=sampler,
        chains=chains,
        tune=tune,
        draws=draws,
        random_seed=seed,
        cores=1,
    )


def _ranking_downloads(
    fit: BayesRankingResult | None,
    mle: FrequentistRankingResult | None,
    level: float,
) -> None:
    for pairwise, title, filename in (
        (False, "Download product summary", "ranking-products.csv"),
        (True, "Download pairwise contrasts", "ranking-pairwise.csv"),
    ):
        table = h.ranking_mle_export(fit, mle, level, pairwise=pairwise)
        st.download_button(
            title,
            h.sanitize_csv_for_download(table),
            filename,
            mime="text/csv",
            key=filename,
        )


def _ranking_mle_fit(
    data: h.RankingData,
    opts: h.RankingOptions,
) -> FrequentistRankingResult:
    with st.spinner("Computing frequentist MLE…"):
        return h.cached_ranking_mle(data, opts)


def _ranking_lrt_caption(mle: FrequentistRankingResult) -> None:
    caption = h.ranking_mle_caption(mle)
    if caption:
        st.caption(_markdown_literal(caption))


def _ranking_correlations(correlation: Any) -> None:
    if correlation is None:
        return
    adjacent = np.diag(correlation, k=1)
    values = ", ".join(h.format_dprime(value) for value in adjacent)
    st.text(f"Adjacent rank correlations: {values}")
    if len(adjacent) == 3:
        st.text(
            f"Lowest pair V₁₂ = {h.format_dprime(adjacent[0])}. "
            f"Highest pair V₃₄ = {h.format_dprime(adjacent[-1])}."
        )


def _ranking_predictions(
    fit: BayesRankingResult | FrequentistRankingResult, data: h.RankingData
) -> None:
    if not fit.predicted_probs.empty:
        st.markdown("#### Top predicted rankings")
        _ranking_table(h.ranking_prediction_table(fit))
    if any(len(row) > 8 for row in data.rankings):
        st.caption("Predicted rankings omit blocks with more than 8 items.")


def _render_ranking_mle_only(
    data: h.RankingData,
    opts: h.RankingOptions,
    preset: str,
    details: Any,
) -> None:
    mle = _ranking_mle_fit(data, opts)
    if not mle.converged:
        st.warning(_markdown_literal(mle.status_message))
        return
    _takeaway(_markdown_literal(h.ranking_mle_takeaway(mle)), "ranking")
    st.markdown("#### Product locations")
    _chart(h.make_ranking_comparison_figure(None, mle, opts.level), "rank-locations")
    st.markdown("#### Product summary")
    _ranking_table(h.ranking_mle_product_table(None, mle, opts.level))
    if opts.dependency == "free" and mle.r_summary is not None:
        st.markdown("#### Rank thresholds (r)")
        _ranking_table(h.ranking_mle_threshold_table(None, mle, opts.level))
        _ranking_correlations(mle.correlation_matrix)
    with details:
        st.markdown("#### Pairwise contrasts")
        _ranking_lrt_caption(mle)
        _ranking_table(h.ranking_mle_pairwise_table(None, mle, opts.level))
        _ranking_predictions(mle, data)
        st.markdown("#### Active data")
        _ranking_preview(data)
        _ranking_downloads(None, mle, opts.level)
        st.code(
            h.generate_ranking_code(data, opts, {}, preset, mle_only=True),
            language=None,
        )


def _render_ranking(
    snapshot: RankingSnapshot, details: Any, tier: int, compare: bool
) -> None:
    fit, opts = snapshot.fit, snapshot.options
    mle = (
        _ranking_mle_fit(snapshot.data, opts)
        if compare and not opts.hierarchical
        else None
    )
    for message in snapshot.warnings:
        st.warning(_markdown_literal(_warning_text(message)))
    _takeaway(_markdown_literal(h.ranking_takeaway(fit, snapshot.data)), "ranking")
    if mle is not None and not mle.converged:
        st.warning(_markdown_literal(mle.status_message))
    if tier == 2:
        for col, (key, title) in zip(
            st.columns(4),
            (
                ("divergences", "Divergences"),
                ("max_rhat", "Max R-hat"),
                ("min_ess_bulk", "Min bulk ESS"),
                ("min_ess_tail", "Min tail ESS"),
            ),
            strict=True,
        ):
            value = fit.diagnostics.get(key)
            shown = (
                "—"
                if value is None or not math.isfinite(value)
                else (f"{value:.4f}" if key == "max_rhat" else f"{value:.0f}")
            )
            col.metric(title, shown)
    st.markdown("#### Product locations")
    forest = (
        h.make_ranking_forest_figure(fit)
        if mle is None
        else h.make_ranking_comparison_figure(fit, mle, opts.level)
    )
    _chart(forest, "rank-locations")
    st.markdown("#### Rank probabilities")
    _chart(h.make_ranking_heatmap_figure(fit), "rank-probabilities")
    if len(fit.products) > 12:
        st.caption("Cell values are available on hover and in Details.")
    st.markdown("#### Product summary")
    _ranking_table(
        h.ranking_summary_table(fit, opts.level)
        if mle is None
        else h.ranking_mle_product_table(fit, mle, opts.level)
    )
    if opts.dependency == "free" and fit.r_summary is not None:
        st.markdown("#### Rank thresholds (r)")
        _ranking_table(h.ranking_mle_threshold_table(fit, mle, opts.level))
        _ranking_correlations(fit.correlation_matrix)
    if fit.tau_mu_summary is not None:
        st.markdown("#### Between-subject SD (τμ)")
        _ranking_table(h.ranking_tau_table(fit.tau_mu_summary, opts.level))
    with details:
        st.markdown("#### Pairwise contrasts")
        if mle is None:
            _ranking_table(h.ranking_pairwise_table(fit, opts.level))
        else:
            _ranking_lrt_caption(mle)
            _ranking_table(h.ranking_mle_pairwise_table(fit, mle, opts.level))
        if len(fit.products) > 12:
            _ranking_table(fit.rank_probabilities.rename_axis("Product").reset_index())
        _ranking_predictions(fit, snapshot.data)
        if fit.subject_summary is not None:
            st.markdown("#### Subject estimates")
            _ranking_table(_display_table(fit.subject_summary))
        st.markdown("#### Active data")
        _ranking_preview(snapshot.data)
        _ranking_downloads(fit, mle, opts.level)
        st.code(
            h.generate_ranking_code(
                snapshot.data,
                opts,
                snapshot.sampling,
                snapshot.preset,
                comparison=mle is not None,
            ),
            language=None,
        )


_RANK_SETTINGS = (
    "rank-order",
    "rank-dependency",
    "rank-hierarchical",
    "rank-reference",
    "rank-prior-sd",
    "rank-level",
    "rank-delta",
    "rank-concentration",
    "rank-sigma",
)

_RANK_SAMPLING_SETTINGS = (
    "rank-chains",
    "rank-tune",
    "rank-draws",
    "rank-seed",
    "rank-backend",
)


def _ranking_comparison(options: h.RankingOptions, container: Any) -> bool:
    if options.hierarchical:
        return False
    key = "rank-compare"
    st.session_state.setdefault(key, st.session_state.get("rank-compare-saved", True))
    with container:
        selected = st.checkbox("Compare with frequentist MLE", key=key)
    st.session_state["rank-compare-saved"] = selected
    return bool(selected)


@dataclass(frozen=True)
class RatingsSnapshot:
    preset: str
    data: h.RatingsData
    options: h.RatingsOptions
    sampling: dict[str, Any]
    fit: BayesRatingsResult
    warnings: tuple[str, ...]


def _rat_settings() -> dict[str, Any]:
    saved: dict[str, Any] = st.session_state.setdefault("rat-widget-settings", {})
    return saved


def _restore_rat_setting(key: str) -> None:
    saved = _rat_settings()
    if key not in st.session_state and key in saved:
        st.session_state[key] = saved[key]


def _ratings_number(
    label: str,
    default: int | float,
    key: str,
    *,
    allow_blank: bool = False,
    **bounds: Any,
) -> int | float:
    _restore_rat_setting(key)
    if key not in st.session_state:
        st.session_state[key] = default
    value: int | float | None = st.number_input(
        label,
        value=None,
        key=key,
        **bounds,
    )
    _rat_settings()[key] = value
    if value is None:
        if allow_blank:
            return math.nan
        raise ValueError(f"Enter a value for {label}.")
    return value


def _ratings_editor(scale_type: str) -> tuple[h.RatingsData | None, int | None]:
    key = "rat-source"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get("rat-source-saved", "Paste CSV")
    source = st.radio(
        "CSV source", ("Paste CSV", "Upload file"), horizontal=True, key=key
    )
    st.session_state["rat-source-saved"] = source
    st.caption(
        "Wide counts: product,1,2,3,4,5. Long rows: product,rating, "
        "with optional count, weight and subject_id."
    )
    if source == "Paste CSV":
        if "rat-paste" not in st.session_state:
            st.session_state["rat-paste"] = st.session_state.get(
                "rat-paste-saved", h.RATINGS_SAMPLE_CSV
            )

        def save_paste() -> None:
            st.session_state["rat-paste-saved"] = st.session_state["rat-paste"]

        content: str | bytes = st.text_area(
            "Paste ratings CSV", key="rat-paste", on_change=save_paste
        )
        if "rat-paste-saved" not in st.session_state:
            st.caption("Sample data. Replace it with your own CSV.")
    else:
        uploaded = st.file_uploader("Upload ratings CSV", type="csv", key="rat-upload")
        if uploaded is None:
            st.info("Upload a CSV or switch to Paste CSV.")
            return None, None
        content = uploaded.getvalue()

    n_categories: int | None = None
    if h.is_long_ratings_csv(content):
        raw_k = _ratings_number(
            "Scale points (K)",
            5,
            "rat-k",
            min_value=2,
            max_value=11,
            step=1,
            allow_blank=True,
        )
        if not math.isfinite(raw_k):
            if scale_type in ("jar", "relative"):
                raise ValueError("Enter an odd whole number of scale points (3 to 11).")
            n_categories = None
        else:
            n_categories = int(raw_k)
    return h.parse_ratings_csv(content, scale_type, n_categories), n_categories


def _ratings_context(preset: str, data: h.RatingsData) -> bool:
    if len(data.subjects) < 2:
        return False
    key = "rat-hierarchical"
    saved = _rat_settings()
    if key not in saved:
        st.session_state[key] = preset == "Panelist scale usage (hierarchical)" or (
            preset == "Your data" and len(data.subjects) >= 2
        )
    else:
        _restore_rat_setting(key)

    def remember_choice() -> None:
        _rat_settings()[key] = st.session_state[key]

    return bool(
        st.checkbox(
            "Fit subject scale-usage variation", key=key, on_change=remember_choice
        )
    )


def _ratings_reference(products: tuple[str, ...]) -> str:
    choices = h.ratings_reference_choices(products)
    _restore_rat_setting("rat-reference")
    key = st.session_state.get("rat-reference", "item:0")
    previous = _rat_settings().get("rat-products")
    if previous is not None and previous != products and key.startswith("item:"):
        index = int(key.split(":")[1])
        if index < len(previous) and previous[index] in products:
            key = f"item:{products.index(previous[index])}"
        else:
            key = "item:0"
    if key not in choices:
        key = "item:0"
    if st.session_state.get("rat-reference") != key:
        st.session_state["rat-reference"] = key
    selected = st.selectbox(
        "Reference product",
        list(choices),
        format_func=choices.__getitem__,
        key="rat-reference",
    )
    _rat_settings().update({"rat-reference": selected, "rat-products": products})
    if "mean" in products:
        st.caption("Zero-sum centering is unavailable when a product is named mean.")
    return str(selected)


def _ratings_table(data: pd.DataFrame) -> None:
    classes = ["sb-ranking-table"]
    if {"Bayes d′", "MLE d′"} <= set(data.columns):
        classes.append("sb-ranking-product-paired")
    if {"Pair", "MLE diff"} <= set(data.columns):
        classes.append("sb-ranking-pairwise")
    table = data.to_html(index=False, escape=True, border=0, classes=classes)
    st.html(f'<div class="sb-ranking-table-scroll">{table}</div>')


def _ratings_preview(data: h.RatingsData) -> None:
    text = (
        f"{len(data.products)} products · {data.n_categories} categories · "
        f"{data.effective_trials:.6g} effective observations"
    )
    if data.subjects:
        text += f" · {len(data.subjects)} subjects"
    st.caption(text)
    _ratings_table(h.format_ratings_preview(data))


def _ratings_sampling(backends: dict[str, tuple[str, str | None]]) -> dict[str, Any]:
    with st.expander("Sampling"):
        chains = _ratings_number(
            "Chains", 4, "rat-chains", min_value=1, max_value=8, allow_blank=True
        )
        tune = _ratings_number(
            "Warmup draws",
            1000,
            "rat-tune",
            min_value=0,
            max_value=5000,
            allow_blank=True,
        )
        draws = _ratings_number(
            "Draws per chain",
            1000,
            "rat-draws",
            allow_blank=True,
            min_value=0,
            max_value=2_147_483_647,
            step=1,
        )
        seed = _ratings_number(
            "Seed",
            42,
            "rat-seed",
            min_value=0,
            max_value=2_147_483_647,
            allow_blank=True,
        )
        _restore_rat_setting("rat-backend")
        label = st.selectbox("Backend", list(backends), key="rat-backend")
        _rat_settings()["rat-backend"] = label
    for title, value in (("Chains", chains), ("Warmup draws", tune), ("Seed", seed)):
        if not math.isfinite(value):
            raise ValueError(f"Enter a value for {title}.")
    if not math.isfinite(draws) or not 2 <= int(draws) <= 5000:
        raise ValueError("Draws per chain must be an integer from 2 to 5000.")
    backend, sampler = backends[label]
    return dict(
        backend=backend,
        sampler=sampler,
        chains=int(chains),
        tune=int(tune),
        draws=int(draws),
        random_seed=int(seed),
        cores=1,
    )


def _ratings_downloads(
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    level: float,
) -> None:
    use_mle = mle if mle is not None and mle.converged else None
    exports: list[tuple[str, str, pd.DataFrame]] = [
        (
            "Download product summary",
            "ratings-products.csv",
            h.ratings_product_export(fit, use_mle, level),
        ),
        (
            "Download category boundaries",
            "ratings-boundaries.csv",
            h.ratings_boundary_export(fit, use_mle, level),
        ),
    ]
    pairs = h.ratings_pairwise_export(fit, use_mle, level)
    if not pairs.empty:
        exports.insert(
            1, ("Download pairwise contrasts", "ratings-pairwise.csv", pairs)
        )
    for title, filename, table in exports:
        st.download_button(
            title,
            h.sanitize_csv_for_download(table),
            filename,
            mime="text/csv",
            key=filename,
        )


def _ratings_mle_fit(
    data: h.RatingsData,
    opts: h.RatingsOptions,
) -> tuple[FrequentistRatingsResult, tuple[str, ...]]:
    with st.spinner("Computing frequentist MLE…"):
        return h.cached_ratings_mle(data, opts)


def _render_ratings_body(
    *,
    fit: BayesRatingsResult | None,
    mle: FrequentistRatingsResult | None,
    data: h.RatingsData,
    opts: h.RatingsOptions,
    sampling: dict[str, Any],
    captured_warnings: tuple[str, ...],
    details: Any,
    compare: bool,
) -> None:
    use_mle = mle if mle is not None and mle.converged else None
    main = fit if fit is not None else use_mle
    for message in captured_warnings:
        st.warning(_markdown_literal(_warning_text(message)))
    if main is None:
        if mle is not None and not mle.converged:
            st.warning(_markdown_literal(mle.status_message))
        _ratings_preview(data)
        return

    _takeaway(_markdown_literal(h.ratings_takeaway(main)), "ratings")
    if fit is not None and mle is not None and not mle.converged:
        st.warning(_markdown_literal(mle.status_message))

    scale = main.scale_type
    is_jar = scale == "jar"
    is_relative = scale in ("jar", "relative")
    multi = len(main.products) >= 2
    ref_text = h.format_ratings_reference(main.reference, scale, main.products)
    ref_heading = "Anchor" if is_relative else "Reference"
    st.caption(
        _markdown_literal(
            f"{h.RATINGS_SCALE_SHORT_LABELS[scale]} · {len(main.products)} products · "
            f"{len(main.categories)} categories · {ref_heading}: {ref_text} · "
            f"{h.format_interval_level(opts.level)} interval"
        )
    )

    if fit is not None:
        for col, (key, title) in zip(
            st.columns(4),
            (
                ("divergences", "Divergences"),
                ("max_rhat", "Max R-hat"),
                ("min_ess_bulk", "Min bulk ESS"),
                ("min_ess_tail", "Min tail ESS"),
            ),
            strict=True,
        ):
            value = fit.diagnostics.get(key)
            shown = (
                "—"
                if value is None or not math.isfinite(value)
                else (f"{value:.4f}" if key == "max_rhat" else f"{value:.0f}")
            )
            col.metric(title, shown)

    loc_heading = (
        "Deviation from ideal (d′)"
        if is_jar
        else "Deviation from reference (d′)"
        if scale == "relative"
        else "Product locations (d′)"
    )
    st.markdown(f"#### {loc_heading}")
    _chart(
        h.make_ratings_forest_figure(fit, use_mle, opts.delta, opts.level),
        "rat-locations",
    )

    if fit is not None and multi:
        best_heading = (
            "Chance each product is closest to ideal"
            if is_jar
            else "Chance each product rates highest"
        )
        st.markdown(f"#### {best_heading}")
        _chart(h.make_ratings_prob_best_figure(fit), "rat-prob-best")

    if is_relative:
        ideal_fig = h.make_ratings_ideal_figure(fit, use_mle)
        if ideal_fig is not None:
            is_hier = fit is not None and fit.tau_subject_summary is not None
            ideal_heading = (
                "Expected population-marginal category profile at ideal"
                if is_jar and is_hier
                else "Expected category profile at ideal"
                if is_jar
                else "Expected population-marginal category profile at reference"
                if is_hier
                else "Expected category profile at reference"
            )
            st.markdown(f"#### {ideal_heading}")
            _chart(ideal_fig, "rat-ideal")

    if fit is not None and multi:
        sup_fig = h.make_ratings_superiority_figure(fit)
        if sup_fig is not None:
            st.markdown("#### Chance row product rates higher than column product")
            _chart(sup_fig, "rat-superiority")

    st.markdown("#### Product summary")
    _ratings_table(h.ratings_product_table(fit, use_mle, opts.level))

    pair_tab = h.ratings_pairwise_table(fit, use_mle, opts.level)
    if not pair_tab.empty:
        st.markdown("#### Pairwise contrasts")
        lrt_caption = h.ratings_mle_caption(use_mle)
        if lrt_caption:
            st.caption(_markdown_literal(lrt_caption))
        _ratings_table(pair_tab)

    bound_tab = h.ratings_boundary_table(fit, use_mle, opts.level)
    if not bound_tab.empty:
        st.markdown("#### Category boundaries (τ)")
        _ratings_table(bound_tab)

    if fit is not None and fit.tau_subject_summary is not None:
        st.markdown("#### Between-subject scale-usage SD")
        _ratings_table(h.ranking_tau_table(fit.tau_subject_summary, opts.level))

    with details:
        ideal_tab = h.ratings_ideal_table(fit, use_mle, opts.level)
        if ideal_tab is not None:
            is_hier = fit is not None and fit.tau_subject_summary is not None
            st.markdown(
                "#### Population-marginal ideal category proportions"
                if is_jar and is_hier
                else "#### Ideal category proportions"
                if is_jar
                else "#### Population-marginal reference category proportions"
                if is_hier
                else "#### Reference category proportions"
            )
            _ratings_table(ideal_tab)
        if fit is not None:
            subj_tab = h.ratings_subject_table(fit, opts.level)
            if subj_tab is not None:
                st.markdown("#### Subject scale-usage shifts")
                _ratings_table(subj_tab)
        st.markdown(
            "#### Observed vs. population-marginal predicted category probabilities"
            if fit is not None and fit.tau_subject_summary is not None
            else "#### Observed vs. predicted category probabilities"
        )
        _ratings_table(h.ratings_predicted_table(fit, use_mle))
        st.markdown("#### Active data")
        _ratings_preview(data)
        _ratings_downloads(fit, use_mle, opts.level)
        st.code(
            h.generate_ratings_code(
                data,
                opts,
                sampling,
                comparison=compare and mle is not None,
                mle_only=fit is None,
            ),
            language=None,
        )


_RAT_SETTINGS = (
    "rat-scale",
    "rat-delta",
    "rat-level",
    "rat-k",
    "rat-reference",
    "rat-hierarchical",
    "rat-prior-sd",
    "rat-tau-sd",
    "rat-sigma",
)

_RAT_SAMPLING_SETTINGS = (
    "rat-chains",
    "rat-tune",
    "rat-draws",
    "rat-seed",
    "rat-backend",
)


def _ratings_comparison(options: h.RatingsOptions, container: Any) -> bool:
    if options.hierarchical:
        return False
    key = "rat-compare"
    st.session_state.setdefault(key, st.session_state.get("rat-compare-saved", True))
    with container:
        selected = st.checkbox("Compare with frequentist MLE", key=key)
    st.session_state["rat-compare-saved"] = selected
    return bool(selected)


def _ratings() -> None:
    presets = h.ratings_presets()
    with st.container(key="ratings-fields"):
        dataset_col, scale_col, delta_col, level_col = st.columns([1.5, 1, 1, 1])
        with dataset_col:
            preset = st.selectbox("Dataset", [*presets, "Your data"], key="rat-preset")
        previous = st.session_state.get("rat-previous-preset")
        if previous != preset:
            if previous == "Your data":
                st.session_state["rat-custom-settings"] = _rat_settings().copy()
            settings: dict[str, Any] = {
                "rat-scale": h.RATINGS_PRESET_SCALES.get(preset, "standard"),
            }
            if preset == "Your data":
                settings.update(st.session_state.get("rat-custom-settings", {}))
            for key in _RAT_SAMPLING_SETTINGS:
                if key in _rat_settings():
                    settings[key] = _rat_settings()[key]
            st.session_state["rat-widget-settings"] = settings
            for key in _RAT_SETTINGS + _RAT_SAMPLING_SETTINGS:
                st.session_state.pop(key, None)
            _restore_rat_setting("rat-scale")
            st.session_state["rat-previous-preset"] = preset
        with scale_col:
            scale_type = st.selectbox(
                "Scale type",
                list(h.RATINGS_SCALE_LABELS),
                format_func=h.RATINGS_SCALE_LABELS.__getitem__,
                key="rat-scale",
            )
        with delta_col:
            delta = float(
                _ratings_number(
                    "Smallest d′ that matters", 0.5, "rat-delta", allow_blank=True
                )
            )
        with level_col:
            level = float(
                _ratings_number(
                    "Interval level",
                    0.95,
                    "rat-level",
                    min_value=0.50,
                    max_value=0.99,
                    step=0.01,
                    allow_blank=True,
                )
            )
    _rat_settings()["rat-scale"] = scale_type

    snapshot: RatingsSnapshot | None = st.session_state.get("rat-fit")
    data: h.RatingsData | None = None
    input_error: str | None = None
    try:
        if preset == "Your data":
            data, _ = _ratings_editor(scale_type)
        else:
            data = presets[preset]
            h.validate_ratings_scale(data, scale_type)
    except ValueError as error:
        input_error = str(error)

    hierarchical = False
    opts: h.RatingsOptions | None = None
    comparison_controls = st.container()
    if data is not None:
        is_relative = scale_type in ("jar", "relative")
        if is_relative:
            reference = "item:0"
            anchor_name = "ideal" if scale_type == "jar" else "the reference"
            st.caption(
                f"The middle category anchors {anchor_name} at d′ = 0 "
                "with symmetric boundaries."
            )
        else:
            reference = _ratings_reference(data.products)

        hierarchical = _ratings_context(preset, data)

        with st.expander("Priors"):
            prior_sd = float(
                _ratings_number(
                    "Location prior SD", 2.5, "rat-prior-sd", allow_blank=True
                )
            )
            tau_sd = float(
                _ratings_number(
                    "Boundary prior SD", 2.0, "rat-tau-sd", allow_blank=True
                )
            )
            sigma = (
                float(
                    _ratings_number(
                        "Subject SD prior scale", 0.5, "rat-sigma", allow_blank=True
                    )
                )
                if hierarchical
                else 0.5
            )

        opts = h.RatingsOptions(
            scale_type=scale_type,
            reference_key=reference,
            prior_sd=prior_sd,
            tau_sd=tau_sd,
            delta=delta,
            level=level,
            hierarchical=hierarchical,
            sigma=sigma,
        )
        try:
            opts.mle_arguments(data)
        except ValueError as error:
            input_error = str(error)

    result = st.container(key="ratings-result")
    details = st.expander("Details")

    def render_frozen_snapshot(
        snap: RatingsSnapshot, *, stale: bool, current_hierarchical: bool
    ) -> None:
        compare = _ratings_comparison(snap.options, comparison_controls)
        if snap.options.hierarchical:
            st.caption(
                "The last fit includes subject scale-usage variation. "
                "Run an aggregate model to compare."
                if not current_hierarchical
                else h.RATINGS_MLE_AGGREGATE_NOTE
            )
        elif snap.data.subjects:
            st.caption(h.RATINGS_POOLING_NOTE)
        if stale:
            st.warning("Inputs changed. These results and downloads show the last fit.")
        mle_result: FrequentistRatingsResult | None = None
        all_warnings = list(snap.warnings)
        if compare and not snap.options.hierarchical:
            mle_result, mle_warnings = _ratings_mle_fit(snap.data, snap.options)
            for msg in mle_warnings:
                if msg not in all_warnings:
                    all_warnings.append(msg)
        _render_ratings_body(
            fit=snap.fit,
            mle=mle_result,
            data=snap.data,
            opts=snap.options,
            sampling=snap.sampling,
            captured_warnings=tuple(all_warnings),
            details=details,
            compare=compare,
        )

    with result:
        if input_error is not None or data is None or opts is None:
            if input_error is not None:
                st.error(_markdown_literal(input_error))
            if snapshot is not None:
                render_frozen_snapshot(
                    snapshot, stale=True, current_hierarchical=hierarchical
                )
            return

        sampling: dict[str, Any] | None = None
        failure: str | None = None
        validation_ok = True
        try:
            opts.arguments(data)
        except ValueError as error:
            st.error(_markdown_literal(str(error)))
            validation_ok = False

        if validation_ok:
            backends = h.available_mcmc_backends()
            if not backends:
                st.write("Install a sampler to fit the Bayesian ratings model.")
                st.code(
                    'pip install "sensbayes[bayes]"\n'
                    "# Or from GitHub:\n"
                    'pip install "sensbayes[bayes] @ '
                    'git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"',
                    language=None,
                )
            else:
                try:
                    sampling = _ratings_sampling(backends)
                except ValueError as error:
                    st.error(_markdown_literal(str(error)))
                    sampling = None
                if sampling is not None:
                    request = (preset, data, opts, sampling)
                    prior_failure = st.session_state.get("rat-failed-run")
                    if prior_failure is not None and request == prior_failure[0]:
                        failure = prior_failure[1]
                    else:
                        st.session_state.pop("rat-failed-run", None)
                    if st.button("Run ratings model", type="primary", key="rat-run"):
                        with st.spinner("Sampling the ratings model…"):
                            try:
                                fit, captured = h.fit_ratings(data, opts, sampling)
                            except Exception as error:
                                failure = str(error) or type(error).__name__
                                st.session_state["rat-failed-run"] = (request, failure)
                            else:
                                failure = None
                                st.session_state.pop("rat-failed-run", None)
                                snapshot = RatingsSnapshot(
                                    preset, data, opts, sampling, fit, captured
                                )
                                st.session_state["rat-fit"] = snapshot
                    if failure is not None:
                        st.error(_markdown_literal(failure))

        with st.container():
            if snapshot is None:
                compare = _ratings_comparison(opts, comparison_controls)
                if opts.hierarchical:
                    st.caption(h.RATINGS_MLE_AGGREGATE_NOTE)
                elif data.subjects:
                    st.caption(h.RATINGS_POOLING_NOTE)
                if compare and not hierarchical:
                    mle, mle_warnings = _ratings_mle_fit(data, opts)
                    _render_ratings_body(
                        fit=None,
                        mle=mle,
                        data=data,
                        opts=opts,
                        sampling={},
                        captured_warnings=mle_warnings,
                        details=details,
                        compare=True,
                    )
                else:
                    _ratings_preview(data)
                return

            stale = failure is not None or (preset, data, opts, sampling) != (
                snapshot.preset,
                snapshot.data,
                snapshot.options,
                snapshot.sampling,
            )
            render_frozen_snapshot(
                snapshot, stale=stale, current_hierarchical=hierarchical
            )


def _ranking() -> None:
    presets = h.ranking_presets()
    with st.container(key="ranking-fields"):
        dataset, order_col, dep_col, delta_col = st.columns(4)
        with dataset:
            preset = st.selectbox("Dataset", [*presets, "Your data"], key="rank-preset")
        previous = st.session_state.get("rank-previous-preset")
        if previous != preset:
            if previous == "Your data":
                st.session_state["rank-custom-settings"] = _rank_settings().copy()
            settings: dict[str, Any] = {
                "rank-dependency": "free"
                if preset in h._RANKING_PUBLISHED
                else "equal",
            }
            if preset == "Your data":
                settings.update(st.session_state.get("rank-custom-settings", {}))
            for key in _RANK_SAMPLING_SETTINGS:
                if key in _rank_settings():
                    settings[key] = _rank_settings()[key]
            st.session_state["rank-widget-settings"] = settings
            for key in _RANK_SETTINGS + _RANK_SAMPLING_SETTINGS:
                st.session_state.pop(key, None)
            for key in ("rank-order", "rank-dependency"):
                _restore_rank_setting(key)
            st.session_state["rank-previous-preset"] = preset
        with order_col:
            order = st.selectbox(
                "Rank order",
                ("low_to_high", "high_to_low"),
                format_func={
                    "low_to_high": "Lowest to highest",
                    "high_to_low": "Highest to lowest",
                }.__getitem__,
                key="rank-order",
            )
        with dep_col:
            dependency = st.selectbox(
                "Rank dependency",
                ("equal", "free"),
                format_func={
                    "equal": "Equal",
                    "free": "Free (learn thresholds)",
                }.__getitem__,
                key="rank-dependency",
            )
        with delta_col:
            delta = _ranking_number("Smallest d′ that matters", 0.5, "rank-delta")
    _rank_settings().update({"rank-order": order, "rank-dependency": dependency})
    try:
        data = _ranking_editor() if preset == "Your data" else presets[preset]
    except ValueError as error:
        st.error(_markdown_literal(str(error)))
        return
    if data is None:
        return
    hierarchical = _ranking_context(preset, data)
    comparison_controls = st.container()
    result = st.container(key="ranking-result")
    details = st.expander("Details")
    with details:
        reference = _ranking_reference(data.products)
        prior_sd = _ranking_number(
            "Contrast prior SD", 2.5, "rank-prior-sd", allow_blank=True
        )
        level = _ranking_number(
            "Interval level",
            0.95,
            "rank-level",
            min_value=0.50,
            max_value=0.99,
            step=0.01,
        )
        concentration = (
            _ranking_number(
                "Threshold concentration", 2.0, "rank-concentration", allow_blank=True
            )
            if dependency == "free"
            else 2.0
        )
        sigma = (
            _ranking_number(
                "Between-subject SD prior scale", 0.5, "rank-sigma", allow_blank=True
            )
            if hierarchical
            else 0.5
        )
    opts = h.RankingOptions(
        order,
        dependency,
        reference,
        prior_sd,
        delta,
        level,
        hierarchical,
        concentration,
        sigma,
    )
    try:
        opts.mle_arguments(data)
        tier = h.ranking_tier(data, dependency, False)
    except ValueError as error:
        result.error(_markdown_literal(str(error)))
        return
    if hierarchical:
        tier = 2
    snapshot: RankingSnapshot | None = (
        st.session_state.get("rank-fit") if tier == 2 else None
    )
    with result:
        if tier == 1:
            if data.subjects is not None:
                st.caption(h.RANKING_POOLING_NOTE)
            try:
                opts.arguments(data)
                with st.spinner("Computing ranking posterior…"):
                    fit, captured = h.cached_ranking_quadrature(data, opts)
            except ValueError as error:
                st.error(_markdown_literal(str(error)))
                return
            _render_ranking(
                RankingSnapshot(
                    preset, data, opts, {"backend": "quadrature"}, fit, captured
                ),
                details,
                tier,
                _ranking_comparison(opts, comparison_controls),
            )
            return

        _ranking_preview(data)
        sampling: dict[str, Any] | None = None
        failure: str | None = None
        validation_ok = True
        try:
            opts.arguments(data)
            h.ranking_tier(data, dependency, hierarchical)
        except ValueError as error:
            st.error(_markdown_literal(str(error)))
            validation_ok = False
        if validation_ok:
            backends = h.available_mcmc_backends()
            if not backends:
                st.write("Install a sampler to fit this ranking model.")
                st.code(
                    'pip install "sensbayes[bayes]"\n'
                    "# Or from GitHub:\n"
                    'pip install "sensbayes[bayes] @ '
                    'git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"',
                    language=None,
                )
            else:
                try:
                    sampling = _ranking_sampling(backends)
                    h.ranking_tier(
                        data, dependency, hierarchical, draws=sampling["draws"]
                    )
                except ValueError as error:
                    st.error(_markdown_literal(str(error)))
                    sampling = None
                if sampling is not None:
                    request = (preset, data, opts, sampling)
                    prior_failure = st.session_state.get("rank-failed-run")
                    if prior_failure is not None and request == prior_failure[0]:
                        failure = prior_failure[1]
                    else:
                        st.session_state.pop("rank-failed-run", None)
                    if st.button("Run ranking model", type="primary", key="rank-run"):
                        with st.spinner("Sampling the ranking model…"):
                            try:
                                fit, captured = h.fit_ranking(data, opts, sampling)
                            except Exception as error:
                                failure = str(error) or type(error).__name__
                                st.session_state["rank-failed-run"] = (request, failure)
                            else:
                                failure = None
                                st.session_state.pop("rank-failed-run", None)
                                snapshot = RankingSnapshot(
                                    preset, data, opts, sampling, fit, captured
                                )
                                st.session_state["rank-fit"] = snapshot
                    if failure is not None:
                        st.error(_markdown_literal(failure))

        with st.container():
            render_opts = snapshot.options if snapshot is not None else opts
            compare = _ranking_comparison(render_opts, comparison_controls)
            render_data = snapshot.data if snapshot is not None else data
            if render_opts.hierarchical:
                st.caption(
                    "The last fit includes subject-level variation. "
                    "Run an aggregate model to compare."
                    if not hierarchical
                    else h.RANKING_MLE_AGGREGATE_NOTE
                )
            elif render_data.subjects is not None:
                st.caption(h.RANKING_POOLING_NOTE)
            if snapshot is None:
                if compare and not hierarchical:
                    _render_ranking_mle_only(data, opts, preset, details)
                return
            if failure is not None or (preset, data, opts, sampling) != (
                snapshot.preset,
                snapshot.data,
                snapshot.options,
                snapshot.sampling,
            ):
                st.warning(
                    "Inputs changed. These results and downloads show the last fit."
                )
            _render_ranking(snapshot, details, tier, compare)


def main() -> None:
    st.set_page_config(page_title="sensBayes", layout="wide")
    st.html(
        """
    <style>
    :root {
      --sb-page: #F7F6F2; --sb-sub: #EFECE4; --sb-raised: #FCFBF8;
      --sb-ink: #1A2721; --sb-ink-2: #344840; --sb-muted: #566660;
      --sb-rule: #D9D4C7; --sb-rule-strong: #6B7B72;
      --sb-accent: #A34A38; --sb-accent-hover: #8B3F30; --sb-accent-pale: #F1DDD7;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background-color: var(--sb-page); color: var(--sb-ink);
    }
    * { scrollbar-width: thin; scrollbar-color: #C9C3B4 transparent; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #C9C3B4; border-radius: 4px; }
    header[data-testid="stHeader"] { height: 0; background: transparent; }
    .block-container {
      padding-top: .35rem !important; padding-bottom: 2rem; max-width: 1160px;
    }
    .sb-wordmark {
      font: italic 400 1.6rem/1.1 "Instrument Serif", Georgia, "Times New Roman", serif;
      letter-spacing: -0.01em; color: var(--sb-ink); margin: 1.1rem 0 .2rem;
    }
    [data-testid="stCaptionContainer"] { opacity: 1; }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p { color: var(--sb-muted); }
    :is(table, [data-testid="stMetricValue"], [data-testid="stNumberInput"] input,
        .sb-ranking-table) {
      font-variant-numeric: tabular-nums;
    }
    [data-testid="stMetricValue"] { color: var(--sb-ink); }
    [data-testid="stMetricLabel"] { color: var(--sb-ink-2); }
    [data-baseweb="input"], [data-baseweb="select"] > div,
    [data-baseweb="textarea"], [data-testid="stFileUploaderDropzone"] {
      border-radius: 6px !important;
    }
    [data-testid="stExpander"] details {
      border: 1px solid var(--sb-rule); border-radius: 10px;
    }
    [data-testid="stExpander"] summary:hover { color: var(--sb-accent); }
    hr { border-color: var(--sb-rule); }
    :is(.stButton, .stDownloadButton) button {
      border-radius: 6px; padding: .45rem 1.1rem; box-shadow: none;
      transition: transform 80ms cubic-bezier(0.16,1,0.3,1), background-color 120ms;
    }
    :is(.stButton, .stDownloadButton) button:active { transform: scale(0.97); }
    button[data-testid="stBaseButton-primary"] {
      background-color: var(--sb-accent); border-color: var(--sb-accent);
      color: var(--sb-raised);
    }
    button[data-testid="stBaseButton-primary"]:hover {
      background-color: var(--sb-accent-hover); border-color: var(--sb-accent-hover);
      color: var(--sb-raised);
    }
    button[data-testid="stBaseButton-secondary"] {
      background-color: var(--sb-raised); border-color: var(--sb-rule);
      color: var(--sb-ink);
    }
    button[data-testid="stBaseButton-secondary"]:hover {
      background-color: var(--sb-sub); border-color: var(--sb-rule-strong);
      color: var(--sb-ink);
    }
    [role="tab"] { color: var(--sb-ink-2); }
    [role="tab"][aria-selected="true"], [role="tab"]:hover { color: var(--sb-accent); }
    [data-baseweb="tab-highlight"] { background-color: var(--sb-accent); }
    [data-baseweb="tab-border"] { background-color: var(--sb-rule); height: 1px; }
    .st-key-compare-result [data-testid="stMetric"] { min-height: 71px; }
    .st-key-compare-result [data-testid="stMetricLabel"] { white-space: normal; }
    [class*="st-key-takeaway-"] p {
      font-size: clamp(1.18rem, 2.4vw, 1.55rem); line-height: 1.3;
    }
    .st-key-panel-diagnostics [data-testid="stMetricValue"] { font-size: 1.12rem; }
    [class*="-rope"] [data-testid="stNumberInputClearButton"],
    [class*="-rope"] svg[aria-label="Clear value"] {
      display: none;
    }
    [data-testid="stHeaderActionElements"] { display: none; }
    [data-testid="stMarkdownContainer"] h4 {
      font-size: 1.15rem; font-weight: 600; letter-spacing: -0.005em;
    }
    .st-key-compare-result h4 { padding-block: 0.1rem; font-size: 1rem; }
    .st-key-preset-strip button { min-height: 36px; }
    [data-testid="stPlotlyChart"] [data-testid="stElementToolbar"] { display: none; }
    [data-testid="stTable"] [data-testid="stTableStyledTable"],
    [data-testid="stTable"] > div {
      border: 0 !important; border-radius: 0 !important;
      background: transparent !important;
    }
    [data-testid="stTable"] table {
      border-collapse: collapse; font-size: .9rem; background: transparent !important;
    }
    [data-testid="stTable"] :is(td, th) {
      border: 0 !important; border-bottom: 1px solid var(--sb-rule) !important;
      padding: .34rem .44rem !important; background: transparent !important;
      text-align: left !important;
    }
    [data-testid="stTable"] :is(td, th),
    [data-testid="stTable"] :is(td, th) :is(p, div, span) {
      overflow-wrap: normal !important; word-break: normal !important;
    }
    [data-testid="stTable"] thead th {
      color: var(--sb-ink) !important; font-weight: 600 !important;
      border-bottom-color: var(--sb-rule-strong) !important;
    }
    .st-key-panel-preview [data-testid="stTable"] :is(thead th:first-child, tbody th) {
      display: none !important;
    }
    :is(button, input, select, textarea, summary, [role="combobox"], [role="button"],
        [role="checkbox"], [role="radio"]):focus-visible,
    [data-baseweb="select"]:has(input:focus-visible) {
      outline: 2px solid var(--sb-ink-2) !important;
      outline-offset: 2px;
      box-shadow: none !important;
    }
    [role="tab"]:focus-visible {
      outline: 2px solid var(--sb-ink-2) !important;
      outline-offset: 2px;
      box-shadow: none !important;
    }
    .st-key-ranking-result [data-testid="stMetricValue"],
    .st-key-ratings-result [data-testid="stMetricValue"] { font-size: 1.12rem; }
    .sb-ranking-table-scroll { max-width: 100%; overflow-x: auto; }
    .sb-ranking-table {
      width: 100%; border-collapse: collapse; font-size: .9rem;
    }
    .sb-ranking-table :is(th, td) {
      padding: .34rem .44rem; text-align: left; white-space: nowrap;
      border-bottom: 1px solid var(--sb-rule);
    }
    .sb-ranking-table th {
      color: var(--sb-ink); font-weight: 600;
      border-bottom-color: var(--sb-rule-strong);
    }
    .sb-ranking-pairwise :is(th, td):first-child {
      position: sticky; left: 0; z-index: 1; background: var(--sb-page);
    }
    .sb-ranking-table :is(th, td):first-child {
      white-space: normal; overflow-wrap: anywhere; min-width: 3.3rem; max-width: 26rem;
    }
    @media (max-width: 520px) {
      .sb-ranking-table :is(th, td) { font-size: .78rem; padding: .27rem .24rem; }
      .sb-ranking-table th:first-child { overflow-wrap: normal; min-width: 3.4rem; }
      .sb-ranking-product-paired :is(th, td) {
        padding-inline: .18rem; white-space: normal;
      }
      .sb-ranking-product-paired th:first-child {
        overflow-wrap: normal; min-width: 3.4rem;
      }
      .sb-ranking-product-paired td:first-child { min-width: 2.85rem; }
      [data-testid="stTable"] td, [data-testid="stTable"] th {
        font-size: .75rem !important; padding: .28rem .23rem !important;
      }
      [data-testid="stTable"] :is(td, th) :is(p, div, span) {
        font-size: inherit !important; line-height: 1.22;
      }
      .st-key-history-table table :is(td, th):nth-child(2) {
        white-space: nowrap; min-width: 3.1ch;
      }
      .st-key-history-table [data-testid="stTable"] table,
      .st-key-size-table [data-testid="stTable"] table { width: 100%; }
    }
    @media (max-width: 640px) {
      .block-container { padding-inline: 1rem; }
      .sb-ranking-pairwise :is(th, td) { font-size: .75rem; padding: .25rem .2rem; }
      .sb-ranking-pairwise :is(th, td):first-child {
        box-sizing: border-box; min-width: 76px; max-width: 76px;
        white-space: normal; overflow-wrap: anywhere;
      }
      [role="tablist"] {
        flex-wrap: wrap; overflow: visible; row-gap: .25rem;
      }
      [role="tablist"] [data-baseweb="tab-highlight"] { display: none; }
      [role="tab"] { border-bottom: 2px solid transparent; }
      [role="tab"][aria-selected="true"] { border-bottom-color: var(--sb-accent); }
      .st-key-preset-strip [data-testid="stHorizontalBlock"] {
        display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: .35rem;
      }
      :is(.st-key-compare-inputs, .st-key-two-inputs, .st-key-prior-inputs,
          .st-key-assurance-inputs, .st-key-history-inputs, .st-key-ratings-fields,
          .st-key-ranking-fields)
          [data-testid="stHorizontalBlock"] {
        display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: .35rem;
      }
      :is(.st-key-preset-strip, .st-key-compare-inputs, .st-key-two-inputs,
          .st-key-prior-inputs, .st-key-assurance-inputs, .st-key-history-inputs,
          .st-key-ratings-fields, .st-key-ranking-fields)
          [data-testid="stColumn"] {
        width: auto; min-width: 0;
      }
      [data-testid="stMetricValue"] { overflow-wrap: anywhere; }
    }
    </style>
    """
    )
    st.html('<p class="sb-wordmark">sensBayes</p>')
    tabs = st.tabs(h.TAB_TITLES)
    sections = (
        _tier1_one,
        _tier1_two,
        _compare,
        _assurance,
        _hierarchical,
        _ratings,
        _ranking,
    )
    for tab, section in zip(tabs, sections, strict=True):
        with tab:
            _run_section(section)


if __name__ == "__main__":
    main()
