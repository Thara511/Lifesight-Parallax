"""Visualization helpers."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from parallax.core.types import LiftEstimate


def plot_concordance_forest(
    estimates: list[LiftEstimate],
    title: str = "Triangulated Lift Estimates",
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 0.6 * len(estimates) + 1.5))
    else:
        fig = ax.figure

    rels = [e.relative_effect for e in estimates]
    los = [e.relative_ci_lower for e in estimates]
    his = [e.relative_ci_upper for e in estimates]
    labels = [f"{e.method} ({e.kpi})" for e in estimates]
    ys = np.arange(len(estimates))

    for y, lo, hi, r in zip(ys, los, his, rels):
        ax.plot([lo, hi], [y, y], color="#444", lw=2)
        ax.scatter([r], [y], color="#1f77b4", zorder=3, s=70)
    ax.axvline(0, color="red", linestyle="--", lw=1)
    if rels:
        ax.axvline(np.median(rels), color="green", linestyle=":", lw=1.2, label="Median")
        ax.legend(loc="best", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Relative lift")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_causalimpact_panels(estimate: LiftEstimate, ax=None):
    if estimate.observed is None or estimate.predicted is None:
        return None
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    obs, pred = estimate.observed, estimate.predicted
    pw = estimate.pointwise_effect
    cum = estimate.cumulative_effect

    axes[0].plot(obs.index, obs.values, label="observed", color="#222")
    axes[0].plot(pred.index, pred.values, label="counterfactual", color="#1f77b4", linestyle="--")
    axes[0].set_title(f"{estimate.method}: observed vs counterfactual ({estimate.treatment_location})")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    if pw is not None:
        axes[1].plot(pw.index, pw.values, color="#2ca02c")
        axes[1].axhline(0, color="red", lw=0.7)
        axes[1].set_title("Pointwise effect")
        axes[1].grid(alpha=0.3)
    if cum is not None:
        axes[2].plot(cum.index, cum.values, color="#9467bd")
        axes[2].axhline(0, color="red", lw=0.7)
        axes[2].set_title("Cumulative effect")
        axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_overview(result, path: Optional[str] = None):
    """High-level multi-panel summary figure."""
    fig = plt.figure(figsize=(12, 8))
    ax_forest = fig.add_subplot(2, 2, 1)
    plot_concordance_forest(result.primary_aggregate_estimates, ax=ax_forest)

    # SCM panel
    scm = next((e for e in result.primary_estimates if e.method == "SCM"), None)
    if scm and scm.observed is not None:
        ax = fig.add_subplot(2, 2, 2)
        ax.plot(scm.observed.index, scm.observed.values, label="observed", color="#222")
        ax.plot(scm.predicted.index, scm.predicted.values, label="SCM CF", linestyle="--")
        ax.set_title("SCM: observed vs synthetic control")
        ax.legend(); ax.grid(alpha=0.3)

    bsts = next((e for e in result.primary_estimates if e.method == "BSTS"), None)
    if bsts and bsts.pointwise_effect is not None:
        ax = fig.add_subplot(2, 2, 3)
        ax.plot(bsts.pointwise_effect.index, bsts.pointwise_effect.values, color="#ff7f0e")
        ax.axhline(0, color="red", lw=0.7)
        ax.set_title("BSTS pointwise effect")
        ax.grid(alpha=0.3)

    did = next((e for e in result.primary_estimates if e.method == "DiD"), None)
    if did:
        ax = fig.add_subplot(2, 2, 4)
        ext = did.extras
        cats = ["Treatment\nPre", "Treatment\nPost", "Control\nPre", "Control\nPost"]
        vals = [ext.get("treat_pre_mean", 0), ext.get("treat_post_mean", 0),
                ext.get("ctrl_pre_mean", 0), ext.get("ctrl_post_mean", 0)]
        ax.bar(cats, vals, color=["#1f77b4", "#1f77b4", "#7f7f7f", "#7f7f7f"])
        ax.set_title(f"DiD pre/post means (τ = {did.average_effect:,.2f})")
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Parallax Triangulated Result", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig
