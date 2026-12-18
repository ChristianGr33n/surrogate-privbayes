"""Publication-quality plotting and LaTeX table generation reading strictly from results/."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from src.config import PLOTS_DIR, RESULTS_DIR

REGIMES: tuple[str, ...] = ("adult_small", "adult_large", "edad")

REGIME_TITLES: dict[str, str] = {
    "adult_small": r"Adult Small-$N$ ($N = 1,500$)",
    "adult_large": r"Adult Large-$N$ ($N = 25,000$)",
    "edad": r"EDAD Survey ($N = 1,175$)",
}

REGIME_CAPTIONS: dict[str, str] = {
    "adult_small": r"Adult Small-$N$ ($N_{\mathrm{train}}=1,500$, $N_{\mathrm{test}}=10,000$)",
    "adult_large": r"Adult Large-$N$ ($N_{\mathrm{train}}=25,000$, $N_{\mathrm{test}}=10,000$)",
    "edad": r"EDAD Survey ($N_{\mathrm{train}}=1,175$, $N_{\mathrm{test}}=294$)",
}

EPSILON_TICKS: list[float] = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
EPSILON_LABELS: list[str] = ["0.2", "0.5", "1", "2", "4", "8"]

METHOD_ORDER: tuple[str, ...] = (
    "surrogate_llm",
    "public_proxy",
    "standard_privbayes_50",
    "standard_privbayes_20",
    "surrogate_random",
    "oracle_private",
)

METHOD_STYLES: dict[str, dict[str, Any]] = {
    "surrogate_llm": {
        "label": "Surrogate-LLM (Ours)",
        "color": "#4F2683",
        "ls": "-",
        "lw": 2.5,
        "marker": "o",
        "ms": 6.0,
        "zorder": 6,
    },
    "public_proxy": {
        "label": "Public Proxy (Real)",
        "color": "#1E8C4B",
        "ls": "-",
        "lw": 2.0,
        "marker": "s",
        "ms": 5.5,
        "zorder": 5,
    },
    "standard_privbayes_50": {
        "label": "PrivBayes (50/50)",
        "color": "#BE2828",
        "ls": "--",
        "lw": 2.0,
        "marker": "^",
        "ms": 5.5,
        "zorder": 4,
    },
    "standard_privbayes_20": {
        "label": "PrivBayes (20/80)",
        "color": "#D97706",
        "ls": "-.",
        "lw": 1.9,
        "marker": "D",
        "ms": 5.0,
        "zorder": 3,
    },
    "surrogate_random": {
        "label": "Surrogate-Random",
        "color": "#64748B",
        "ls": ":",
        "lw": 1.9,
        "marker": "x",
        "ms": 5.5,
        "zorder": 2,
    },
    "oracle_private": {
        "label": "Oracle (Non-Private DAG)",
        "color": "#111827",
        "ls": "--",
        "lw": 1.4,
        "marker": "*",
        "ms": 6.5,
        "zorder": 3,
    },
}

SHADED_METHODS: tuple[str, ...] = (
    "surrogate_llm",
    "standard_privbayes_50",
    "public_proxy",
)


def _configure_style() -> None:
    """Apply clean academic publication styling."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
        }
    )


def _format_log_epsilon_axis(ax: plt.Axes) -> None:
    """Configure log-scale epsilon x-axis with clean explicit tick labels."""
    ax.set_xscale("log")
    ax.set_xticks(EPSILON_TICKS)
    ax.set_xticklabels(EPSILON_LABELS)
    ax.minorticks_off()
    ax.set_xlim(0.175, 9.2)
    ax.set_xlabel(r"Total Privacy Budget ($\epsilon$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_figure(fig: plt.Figure, plots_dir: Path, stem: str) -> list[Path]:
    """Save a figure as both vector PDF and 300-DPI PNG."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = plots_dir / f"{stem}.pdf"
    png_path = plots_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def _shared_legend_handles(methods: tuple[str, ...] = METHOD_ORDER) -> list[Line2D]:
    """Build consistent legend handles for line/marker plots."""
    handles: list[Line2D] = []
    for method in methods:
        st = METHOD_STYLES[method]
        handles.append(
            Line2D(
                [0],
                [0],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markersize=st["ms"],
                label=st["label"],
            )
        )
    return handles


def plot_fig1_roc_auc_curves(
    summary_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Figure 1: Downstream LR ROC-AUC vs. epsilon across all 3 regimes."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), sharey=False)

    for idx, regime in enumerate(REGIMES):
        ax = axes[idx]
        sub = summary_df[summary_df["regime"] == regime].sort_values("eps_total")
        ceiling = float(sub["real_ceiling_roc_auc"].iloc[0])

        for method in METHOD_ORDER:
            m_df = sub[sub["method"] == method]
            st = METHOD_STYLES[method]
            x = m_df["eps_total"].to_numpy()
            y = m_df["roc_auc_mean"].to_numpy()
            s = m_df["roc_auc_std"].to_numpy()

            ax.plot(
                x,
                y,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markersize=st["ms"],
                zorder=st["zorder"],
            )
            if method in SHADED_METHODS:
                ax.fill_between(
                    x,
                    np.clip(y - s, 0.0, 1.0),
                    np.clip(y + s, 0.0, 1.0),
                    color=st["color"],
                    alpha=0.14,
                    linewidth=0.0,
                    zorder=max(1, st["zorder"] - 2),
                )

        ax.axhline(
            ceiling,
            color="#334155",
            linestyle=(0, (4, 3)),
            linewidth=1.2,
            zorder=1,
        )
        ax.text(
            0.19,
            ceiling + 0.008 if regime != "adult_large" else ceiling + 0.004,
            f"Real ceiling ({ceiling:.3f})",
            fontsize=8.5,
            color="#334155",
            ha="left",
            va="bottom",
        )

        if regime == "adult_large":
            ax.set_ylim(0.73, 0.928)
            ax.annotate(
                "Bias-variance crossover\n"
                r"(PrivBayes overtakes LLM at $\epsilon \approx 0.5$)",
                xy=(0.5, 0.8512),
                xytext=(1.05, 0.768),
                fontsize=8.2,
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", lw=0.8),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#B45309",
                    lw=1.1,
                    connectionstyle="arc3,rad=-0.18",
                ),
                zorder=8,
            )
        elif regime == "adult_small":
            ax.set_ylim(0.47, 0.945)
        else:
            ax.set_ylim(0.32, 0.92)

        ax.set_title(REGIME_TITLES[regime], pad=8)
        _format_log_epsilon_axis(ax)
        if idx == 0:
            ax.set_ylabel("Downstream LR ROC-AUC")

    handles = _shared_legend_handles()
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        columnspacing=1.1,
        handletextpad=0.5,
    )
    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.06, right=0.985, wspace=0.22)
    return _save_figure(fig, plots_dir, "fig1_roc_auc_curves")


def plot_fig2_2way_tvd_curves(
    summary_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Figure 2: Mean all-pairs 2-way TVD vs. epsilon across all 3 regimes."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), sharey=False)

    for idx, regime in enumerate(REGIMES):
        ax = axes[idx]
        sub = summary_df[summary_df["regime"] == regime].sort_values("eps_total")

        for method in METHOD_ORDER:
            m_df = sub[sub["method"] == method]
            st = METHOD_STYLES[method]
            x = m_df["eps_total"].to_numpy()
            y = m_df["mean_2way_tvd_mean"].to_numpy()
            s = m_df["mean_2way_tvd_std"].to_numpy()

            ax.plot(
                x,
                y,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markersize=st["ms"],
                zorder=st["zorder"],
            )
            if method in SHADED_METHODS:
                ax.fill_between(
                    x,
                    np.clip(y - s, 0.0, 1.0),
                    np.clip(y + s, 0.0, 1.0),
                    color=st["color"],
                    alpha=0.14,
                    linewidth=0.0,
                    zorder=max(1, st["zorder"] - 2),
                )

        if regime == "adult_large":
            ax.set_ylim(0.01, 0.22)
        elif regime == "adult_small":
            ax.set_ylim(0.04, 0.64)
        else:
            ax.set_ylim(0.04, 0.56)

        ax.set_title(REGIME_TITLES[regime], pad=8)
        _format_log_epsilon_axis(ax)
        if idx == 0:
            ax.set_ylabel("Mean All-Pairs 2-Way TVD")

    handles = _shared_legend_handles()
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        columnspacing=1.1,
        handletextpad=0.5,
    )
    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.06, right=0.985, wspace=0.22)
    return _save_figure(fig, plots_dir, "fig2_2way_tvd_curves")


def plot_fig3_auc_advantage(
    raw_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Figure 3: Paired Delta LR ROC-AUC relative to PrivBayes (50/50) baseline."""
    delta_methods: tuple[str, ...] = (
        "surrogate_llm",
        "public_proxy",
        "surrogate_random",
        "oracle_private",
    )

    baseline = raw_df[raw_df["method"] == "standard_privbayes_50"][
        ["regime", "eps_total", "seed", "roc_auc"]
    ].rename(columns={"roc_auc": "baseline_auc"})

    merged = raw_df[raw_df["method"].isin(delta_methods)].merge(
        baseline,
        on=["regime", "eps_total", "seed"],
        how="inner",
    )
    merged["delta_auc"] = merged["roc_auc"] - merged["baseline_auc"]

    agg = (
        merged.groupby(["regime", "method", "eps_total"], as_index=False)["delta_auc"]
        .agg(mean="mean", std="std")
        .fillna(0.0)
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), sharey=False)

    for idx, regime in enumerate(REGIMES):
        ax = axes[idx]
        sub = agg[agg["regime"] == regime].sort_values("eps_total")

        ax.axhspan(0.0, 0.5, color="#ECFDF5", alpha=0.35, zorder=0)
        ax.axhline(0.0, color="#BE2828", linestyle="-", linewidth=1.8, zorder=2)

        for method in delta_methods:
            m_df = sub[sub["method"] == method]
            st = METHOD_STYLES[method]
            x = m_df["eps_total"].to_numpy()
            y = m_df["mean"].to_numpy()
            s = m_df["std"].to_numpy()

            ax.plot(
                x,
                y,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markersize=st["ms"],
                zorder=st["zorder"],
            )
            if method == "surrogate_llm":
                ax.fill_between(
                    x,
                    y - s,
                    y + s,
                    color=st["color"],
                    alpha=0.14,
                    linewidth=0.0,
                    zorder=4,
                )

        if regime == "adult_small":
            ax.set_ylim(-0.07, 0.22)
        elif regime == "adult_large":
            ax.set_ylim(-0.12, 0.14)
        else:
            ax.set_ylim(-0.24, 0.42)

        ax.set_title(REGIME_TITLES[regime], pad=8)
        _format_log_epsilon_axis(ax)
        if idx == 0:
            ax.set_ylabel(r"$\Delta$ LR ROC-AUC vs. PrivBayes (50/50)")

    handles = _shared_legend_handles(delta_methods) + [
        Line2D(
            [0],
            [0],
            color="#BE2828",
            linestyle="-",
            linewidth=1.8,
            label="PrivBayes (50/50) baseline (y = 0)",
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        columnspacing=1.1,
        handletextpad=0.5,
    )
    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.065, right=0.985, wspace=0.23)
    return _save_figure(fig, plots_dir, "fig3_auc_advantage")


def plot_fig4_structural_diagnostics(
    summary_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Figure 4: Structural MI capture and CPT-cardinality vs. utility trade-off at eps=1.0."""
    eps1 = summary_df[summary_df["eps_total"] == 1.0].copy()

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(13.4, 4.7),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )

    # Left panel: grouped bar chart of dag_true_mi_sum across all 3 regimes
    x_pos = np.arange(len(REGIMES))
    n_methods = len(METHOD_ORDER)
    bar_width = 0.13
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_width

    for m_idx, method in enumerate(METHOD_ORDER):
        st = METHOD_STYLES[method]
        means = []
        stds = []
        for regime in REGIMES:
            row = eps1[(eps1["regime"] == regime) & (eps1["method"] == method)].iloc[0]
            means.append(float(row["dag_true_mi_sum_mean"]))
            stds.append(float(row["dag_true_mi_sum_std"]))

        ax_left.bar(
            x_pos + offsets[m_idx],
            means,
            width=bar_width,
            color=st["color"],
            edgecolor="white",
            linewidth=0.6,
            yerr=stds,
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
            label=st["label"],
            zorder=3,
        )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(
        ["Adult Small-N\n(N=1,500)", "Adult Large-N\n(N=25,000)", "EDAD Survey\n(N=1,175)"]
    )
    ax_left.set_ylabel("Sum of True Private Edge MI (nats)")
    ax_left.set_title(r"Structural Signal Captured ($\epsilon = 1.0$)", pad=8)
    ax_left.set_ylim(0.0, 3.32)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.legend(
        loc="upper right",
        ncol=2,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    # Right panel: CPT-Cardinality vs. Mean 2-Way TVD (sized by ROC-AUC) for Small-N regimes
    small_regimes = ("adult_small", "edad")
    regime_markers = {"adult_small": "o", "edad": "D"}
    regime_short = {"adult_small": "Adult-S", "edad": "EDAD"}

    # Explicit non-overlapping label offsets (dx, dy) in points
    label_offsets: dict[tuple[str, str], tuple[float, float]] = {
        ("adult_small", "surrogate_llm"): (-52, 8),
        ("adult_small", "public_proxy"): (10, 4),
        ("adult_small", "standard_privbayes_50"): (-42, 8),
        ("adult_small", "standard_privbayes_20"): (-32, 11),
        ("adult_small", "surrogate_random"): (10, -4),
        ("adult_small", "oracle_private"): (-46, -15),
        ("edad", "surrogate_llm"): (-62, 6),
        ("edad", "public_proxy"): (10, -10),
        ("edad", "standard_privbayes_50"): (9, 5),
        ("edad", "standard_privbayes_20"): (-28, 10),
        ("edad", "surrogate_random"): (9, -5),
        ("edad", "oracle_private"): (-26, -18),
    }

    for regime in small_regimes:
        r_sub = eps1[eps1["regime"] == regime]
        for method in METHOD_ORDER:
            row = r_sub[r_sub["method"] == method].iloc[0]
            st = METHOD_STYLES[method]
            x_val = float(row["dag_mean_cpt_cells_mean"])
            y_val = float(row["mean_2way_tvd_mean"])
            auc_val = float(row["roc_auc_mean"])
            marker_size = 55.0 + 360.0 * max(0.0, auc_val - 0.60)

            ax_right.scatter(
                x_val,
                y_val,
                s=marker_size,
                color=st["color"],
                marker=regime_markers[regime],
                edgecolors="white",
                linewidths=0.9,
                alpha=0.92,
                zorder=5,
            )
            dx, dy = label_offsets[(regime, method)]
            ax_right.annotate(
                f"{regime_short[regime]} ({auc_val:.3f})",
                xy=(x_val, y_val),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                color="#1E293B",
                zorder=6,
            )

    ax_right.set_xlim(34, 138)
    ax_right.set_ylim(0.155, 0.405)
    ax_right.set_xlabel("Mean CPT Cells per Node")
    ax_right.set_ylabel("Mean All-Pairs 2-Way TVD")
    ax_right.set_title(
        r"CPT Cardinality vs. TVD & Utility ($\epsilon = 1.0$, size $\propto$ AUC)",
        pad=8,
    )
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    shape_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="#475569",
            linestyle="None",
            markersize=7,
            label="Adult Small-N (N=1,500)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="#475569",
            linestyle="None",
            markersize=6.5,
            label="EDAD Survey (N=1,175)",
        ),
    ]
    ax_right.legend(
        handles=shape_handles,
        loc="lower right",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    fig.subplots_adjust(top=0.89, bottom=0.15, left=0.06, right=0.985, wspace=0.24)
    return _save_figure(fig, plots_dir, "fig4_structural_diagnostics")


def _format_cell(mean_val: float, std_val: float, bold: bool) -> str:
    """Format mean +/- std for LaTeX table cells."""
    text = f"{mean_val:.4f} $\\pm$ {std_val:.4f}"
    return f"\\textbf{{{text}}}" if bold else text


def export_regime_latex_table(
    summary_df: pd.DataFrame,
    regime: str,
    tables_dir: Path,
) -> Path:
    """Write a standalone booktabs .tex table for one experimental regime."""
    sub = summary_df[summary_df["regime"] == regime].copy()
    ceiling_auc = float(sub["real_ceiling_roc_auc"].iloc[0])
    dp_methods = [m for m in METHOD_ORDER if m != "oracle_private"]

    # Determine best DP method per epsilon column (excluding non-private oracle_private)
    best_tvd_by_eps: dict[float, str] = {}
    best_auc_by_eps: dict[float, str] = {}
    for eps in EPSILON_TICKS:
        eps_dp = sub[(sub["eps_total"] == eps) & (sub["method"].isin(dp_methods))]
        best_tvd_by_eps[eps] = str(eps_dp.loc[eps_dp["mean_2way_tvd_mean"].idxmin(), "method"])
        best_auc_by_eps[eps] = str(eps_dp.loc[eps_dp["roc_auc_mean"].idxmax(), "method"])

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{REGIME_CAPTIONS[regime]}: Mean All-Pairs 2-Way TVD ($\\downarrow$) and Downstream LR ROC-AUC ($\\uparrow$) across $\\epsilon$ (mean $\\pm$ std over 5 seeds). Bold marks the best differentially private method per column (excluding non-private Oracle).}}",
        f"\\label{{tab:{regime}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & $\\epsilon = 0.2$ & $\\epsilon = 0.5$ & $\\epsilon = 1.0$ & $\\epsilon = 2.0$ & $\\epsilon = 4.0$ & $\\epsilon = 8.0$ \\\\",
        "\\midrule",
        "\\multicolumn{7}{l}{\\textit{Panel A: Mean All-Pairs 2-Way Marginal TVD ($\\downarrow$)}} \\\\",
        "\\midrule",
    ]

    for method in METHOD_ORDER:
        m_sub = sub[sub["method"] == method].set_index("eps_total")
        cells = []
        for eps in EPSILON_TICKS:
            row = m_sub.loc[eps]
            is_best = (method != "oracle_private") and (best_tvd_by_eps[eps] == method)
            cells.append(
                _format_cell(float(row["mean_2way_tvd_mean"]), float(row["mean_2way_tvd_std"]), is_best)
            )
        label = METHOD_STYLES[method]["label"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\midrule",
            f"\\multicolumn{{7}}{{l}}{{\\textit{{Panel B: Downstream LR ROC-AUC ($\\uparrow$, Real-Data Ceiling = {ceiling_auc:.4f})}}}} \\\\",
            "\\midrule",
        ]
    )

    for method in METHOD_ORDER:
        m_sub = sub[sub["method"] == method].set_index("eps_total")
        cells = []
        for eps in EPSILON_TICKS:
            row = m_sub.loc[eps]
            is_best = (method != "oracle_private") and (best_auc_by_eps[eps] == method)
            cells.append(
                _format_cell(float(row["roc_auc_mean"]), float(row["roc_auc_std"]), is_best)
            )
        label = METHOD_STYLES[method]["label"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )

    tables_dir.mkdir(parents=True, exist_ok=True)
    out_path = tables_dir / f"table_{regime}.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_structural_diagnostics_table(
    summary_df: pd.DataFrame,
    tables_dir: Path,
) -> Path:
    """Write combined structural diagnostic booktabs .tex table at epsilon = 1.0."""
    eps1 = summary_df[summary_df["eps_total"] == 1.0].copy()
    dp_methods = [m for m in METHOD_ORDER if m != "oracle_private"]

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Structural and Downstream Diagnostics at $\\epsilon = 1.0$ (mean over 5 seeds). Bold marks the best differentially private method per regime (excluding non-private Oracle).}",
        "\\label{tab:structural_diagnostics}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Regime & Method & True Edge MI Sum ($\\uparrow$) & Mean CPT Cells & Jaccard vs. Oracle ($\\uparrow$) & LR ROC-AUC ($\\uparrow$) & HGB ROC-AUC ($\\uparrow$) \\\\",
    ]

    for r_idx, regime in enumerate(REGIMES):
        if r_idx > 0:
            lines.append("\\midrule")
        else:
            lines.append("\\midrule")
        r_sub = eps1[eps1["regime"] == regime]
        r_dp = r_sub[r_sub["method"].isin(dp_methods)]
        best_mi = str(r_dp.loc[r_dp["dag_true_mi_sum_mean"].idxmax(), "method"])
        best_lr = str(r_dp.loc[r_dp["roc_auc_mean"].idxmax(), "method"])
        best_hgb = str(r_dp.loc[r_dp["hgb_roc_auc_mean"].idxmax(), "method"])

        for m_idx, method in enumerate(METHOD_ORDER):
            row = r_sub[r_sub["method"] == method].iloc[0]
            regime_col = REGIME_TITLES[regime] if m_idx == 0 else ""
            is_dp = method != "oracle_private"

            mi_str = _format_cell(
                float(row["dag_true_mi_sum_mean"]),
                float(row["dag_true_mi_sum_std"]),
                is_dp and (method == best_mi),
            )
            cells_str = f"{float(row['dag_mean_cpt_cells_mean']):.2f}"
            jacc_str = f"{float(row['dag_undirected_jaccard_mean']):.3f}"

            lr_str = f"{float(row['roc_auc_mean']):.4f}"
            if is_dp and method == best_lr:
                lr_str = f"\\textbf{{{lr_str}}}"

            hgb_str = f"{float(row['hgb_roc_auc_mean']):.4f}"
            if is_dp and method == best_hgb:
                hgb_str = f"\\textbf{{{hgb_str}}}"

            lines.append(
                f"{regime_col} & {METHOD_STYLES[method]['label']} & "
                f"{mi_str} & {cells_str} & {jacc_str} & {lr_str} & {hgb_str} \\\\"
            )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )

    tables_dir.mkdir(parents=True, exist_ok=True)
    out_path = tables_dir / "table_structural_diagnostics.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_all_outputs(
    results_dir: Path = RESULTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    tables_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Load saved CSVs from ``results_dir`` and generate all Phase 5 plots and LaTeX tables."""
    target_tables_dir = tables_dir if tables_dir is not None else results_dir / "tables"
    raw_path = results_dir / "experiment_results.csv"
    summary_path = results_dir / "summary_metrics.csv"

    if not raw_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Expected CSVs not found in {results_dir}. Run Phase 4 (`run_experiments.py`) first."
        )

    raw_df = pd.read_csv(raw_path)
    summary_df = pd.read_csv(summary_path)

    _configure_style()
    plot_paths: list[Path] = []
    plot_paths.extend(plot_fig1_roc_auc_curves(summary_df, plots_dir))
    plot_paths.extend(plot_fig2_2way_tvd_curves(summary_df, plots_dir))
    plot_paths.extend(plot_fig3_auc_advantage(raw_df, plots_dir))
    plot_paths.extend(plot_fig4_structural_diagnostics(summary_df, plots_dir))

    table_paths: list[Path] = [
        export_regime_latex_table(summary_df, regime, target_tables_dir)
        for regime in REGIMES
    ]
    table_paths.append(export_structural_diagnostics_table(summary_df, target_tables_dir))

    return {"plots": plot_paths, "tables": table_paths}


def main() -> None:
    """CLI entry point for Phase 5 plotting and LaTeX table export."""
    parser = argparse.ArgumentParser(
        description="Phase 5: Generate publication figures and booktabs LaTeX tables."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory containing saved experiment CSVs (default: {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=PLOTS_DIR,
        help=f"Output directory for PDF/PNG plots (default: {PLOTS_DIR}).",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        help="Output directory for LaTeX tables (default: <results-dir>/tables).",
    )
    args = parser.parse_args()

    manifest = generate_all_outputs(
        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
        tables_dir=args.tables_dir,
    )
    print("=== Generated Plots ===")
    for p in manifest["plots"]:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")
    print("=== Generated LaTeX Tables ===")
    for p in manifest["tables"]:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
