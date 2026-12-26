"""Plotly visualizations for Bayesian sensory discrimination posteriors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from scipy import stats

if TYPE_CHECKING:
    from sensbayes.results import BayesDiscrimResult


def plot_posterior(
    result: BayesDiscrimResult,
    *,
    rope: float | None = None,
    hdi_prob: float = 0.95,
    param: str | None = None,
    title: str | None = None,
) -> go.Figure:
    """Plot posterior density with shaded HDI and optional ROPE regions."""
    target = param or ("dprime_pop" if result.is_hierarchical else "d_prime")
    hdi_lo, hdi_hi = result.hdi(prob=hdi_prob, param=target)

    if not result.is_hierarchical:
        assert result.d_grid is not None and result.d_pdf is not None
        x = result.d_grid
        y = result.d_pdf
        mean_val = result.mean
    else:
        draws = result._get_draws_1d(target)
        mean_val = float(np.mean(draws))
        x_lo = float(np.min(draws))
        x_hi = float(np.max(draws))
        pad = 0.05 * max(x_hi - x_lo, 0.2)
        x = np.linspace(
            max(0.0, x_lo - pad) if target != "mu_dprime" else x_lo - pad,
            x_hi + pad,
            400,
        )
        kde = stats.gaussian_kde(draws)
        y = kde(x)

    fig = go.Figure()

    # Full posterior curve
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="Posterior density",
            line=dict(color="#1f77b4", width=2.5),
        )
    )

    # Shaded HDI interval
    hdi_mask = (x >= hdi_lo) & (x <= hdi_hi)
    if np.any(hdi_mask):
        x_hdi = np.concatenate(([hdi_lo], x[hdi_mask], [hdi_hi]))
        y_hdi = np.concatenate(
            (
                [float(np.interp(hdi_lo, x, y))],
                y[hdi_mask],
                [float(np.interp(hdi_hi, x, y))],
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_hdi,
                y=y_hdi,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(31, 119, 180, 0.25)",
                line=dict(width=0),
                name=f"{int(round(hdi_prob * 100))}% HDI [{hdi_lo:.3f}, {hdi_hi:.3f}]",
            )
        )

    # Mean vertical marker
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color="#1f77b4",
        annotation_text=f"Mean = {mean_val:.3f}",
        annotation_position="top right",
    )

    # Optional ROPE threshold line + similarity shading
    if rope is not None:
        p_sim = result.prob_similar(rope, param=target)
        p_diff = result.prob_different(rope, param=target)
        shade_end = min(rope, float(x[-1]))
        if shade_end > x[0]:
            rope_mask = x < shade_end
            x_rope = np.concatenate((x[rope_mask], [shade_end]))
            y_rope = np.concatenate((y[rope_mask], [float(np.interp(shade_end, x, y))]))
            fig.add_trace(
                go.Scatter(
                    x=x_rope,
                    y=y_rope,
                    mode="lines",
                    fill="tozeroy",
                    fillcolor="rgba(44, 160, 44, 0.20)",
                    line=dict(width=0),
                    name=f"ROPE < {rope:.2f} (P={p_sim:.3f})",
                )
            )
        fig.add_vline(
            x=rope,
            line_dash="dot",
            line_color="#2ca02c",
            annotation_text=(
                f"ROPE δ={rope:.2f} | P(sim)={p_sim:.2f}, P(diff)={p_diff:.2f}"
            ),
            annotation_position="top left",
        )

    plot_title = title or f"Posterior for {target} ({result.protocol}, {result.engine})"
    fig.update_layout(
        title=plot_title,
        xaxis_title=target,
        yaxis_title="Posterior Density",
        template="plotly_white",
        hovermode="x unified",
    )
    return fig
