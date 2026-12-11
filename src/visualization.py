"""Chart styles shared with the interface, and the static figures for the report.

Colour/dash encoding: only three hues pass the colour-vision checks when lines
cross, so every model gets a unique (hue, dash) pair that stays the same in
every chart:  solid = VSM / LSI / BM25 / LTR, dashed and dotted = BIR family,
dash-dot = language models.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

from . import config, evaluation, evaluation_runner as runner   # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED, INK, MUTED = "#ec4647", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

SOLID, DASHED, DOTTED, DASHDOT = (), (7, 3), (2, 2), (7, 2, 2, 2)
MODEL_STYLE = {                       # key: (short label, colour, dash)
    "vsm": ("VSM", BLUE, SOLID),
    "lsi": ("LSI", ORANGE, SOLID),
    "bm25": ("BM25", AQUA, SOLID),
    "ltr": ("LTR (RF)", INK, SOLID),
    "bir_norel": ("BIR", BLUE, DASHED),
    "ext_bir_norel": ("Ext. BIR", ORANGE, DASHED),
    "bir_rel": ("BIR + rel.", BLUE, DOTTED),
    "ext_bir_rel": ("Ext. BIR + rel.", ORANGE, DOTTED),
    "lm_jm": ("LM Jelinek-Mercer", BLUE, DASHDOT),
    "lm_dirichlet": ("LM Dirichlet", ORANGE, DASHDOT),
    "lm_laplace": ("LM Add-1", AQUA, DASHDOT),
    "lm_mle": ("LM MLE", AQUA, DASHED),
}
PANELS = [
    ("Vector, latent, BM25 and LTR", ["vsm", "lsi", "bm25", "ltr"]),
    ("BIR family (BM25 for reference)",
     ["bir_norel", "ext_bir_norel", "bir_rel", "ext_bir_rel", "bm25"]),
    ("Language models (BM25 for reference)",
     ["lm_jm", "lm_dirichlet", "lm_laplace", "lm_mle", "bm25"]),
]
# Bar colours by the relevance information a model used
JUDGMENT_COLORS = {
    runner.NO_JUDGMENTS: (BLUE, "No judgments"),
    runner.SAME_QUERY: (ORANGE, "Uses the query's own judgments (optimistic)"),
    runner.OTHER_QUERIES: (AQUA, "Trained on other queries' judgments"),
}


def short_label(key: str) -> str:
    return MODEL_STYLE[key][0]


def _line_style(key):
    _, color, dash = MODEL_STYLE[key]
    return {"color": color, "linestyle": (0, dash) if dash else "-",
            "linewidth": 1.8}


def _style_axes(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _save(fig, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _curve_panels(curves, keys_present, title, xlabel="Recall", markers=False):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, (panel_title, keys) in zip(axes, PANELS):
        for key in keys:
            if key not in keys_present:
                continue
            data = curves[curves["model"] == key]
            ax.plot(data["recall"], data["precision"], label=short_label(key),
                    marker="o" if markers else None, markersize=3,
                    **_line_style(key))
        ax.set_title(panel_title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False, handlelength=3.2,
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    axes[0].set_ylabel("Precision", fontsize=8)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def horizontal_bars(experiment, metric: str, title: str, folder: Path, name: str):
    """Ranking of the models on one metric, coloured by judgments used."""
    values = experiment.summary[metric].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [JUDGMENT_COLORS[experiment.judgments[k]][0] for k in values.index]
    ax.barh([short_label(k) for k in values.index], values, color=colors, height=0.62)
    for position, value in enumerate(values):
        ax.text(value + values.max() * 0.01, position, f"{value:.3f}",
                va="center", fontsize=8, color=INK)
    used = {experiment.judgments[k] for k in values.index}
    handles = [plt.Rectangle((0, 0), 1, 1, color=color)
               for key, (color, _) in JUDGMENT_COLORS.items() if key in used]
    labels = [label for key, (_, label) in JUDGMENT_COLORS.items() if key in used]
    ax.legend(handles, labels, fontsize=7, frameon=False, ncol=3,
              loc="upper left", bbox_to_anchor=(-0.02, -0.07))
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlim(0, values.max() * 1.1)
    _style_axes(ax, "x")
    return _save(fig, folder, name)


def grouped_bars(experiment, metrics: list, title: str, folder: Path, name: str):
    """Two or three metrics side by side for every model."""
    summary = experiment.summary.sort_values(metrics[0])
    positions = np.arange(len(summary))
    height = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for i, (metric, color) in enumerate(zip(metrics, (BLUE, ORANGE, AQUA))):
        offset = (i - (len(metrics) - 1) / 2) * height
        ax.barh(positions + offset, summary[metric], height=height * 0.86,
                color=color, label=evaluation.METRIC_LABELS[metric])
    ax.set_yticks(positions, [short_label(k) for k in summary.index])
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left",
              bbox_to_anchor=(-0.02, -0.06))
    _style_axes(ax, "x")
    return _save(fig, folder, name)


def gain_chart(experiment, folder: Path):
    table = runner.gain_table(experiment).drop(config.GAIN_BASELINE)
    values = table["gain_percent"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh([short_label(k) for k in values.index], values, height=0.62,
            color=[BLUE if v >= 0 else RED for v in values])
    span = values.max() - min(values.min(), 0)
    for position, value in enumerate(values):
        ax.text(value + (0.01 if value >= 0 else -0.01) * span, position,
                f"{value:+.1f}%", va="center", fontsize=8, color=INK,
                ha="left" if value >= 0 else "right")
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlim(min(values.min(), 0) - 0.14 * span, max(values.max(), 0) + 0.14 * span)
    ax.set_title(f"Gain in mean nDCG@20 over {short_label(config.GAIN_BASELINE)}, "
                 "queries I1-I10 (%)", fontsize=11, color=INK, loc="left")
    _style_axes(ax, "x")
    return _save(fig, folder, "gain.png")


def single_query_curves(experiment, query_id: int, folder: Path):
    """Raw (saw-tooth) and interpolated curves of one query."""
    keys = [k for k in ("vsm", "lsi", "bm25", "lm_dirichlet", "ltr")
            if k in experiment.rankings]
    relevant = experiment.dataset.qrels[query_id]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for key in keys:
        ranking = [d for d, _ in experiment.rankings[key][query_id]]
        recall, precision = evaluation.precision_recall_points(ranking, relevant)
        end = int(np.argmax(recall)) + 1          # stop once recall stops rising
        recall, precision = recall[:end], precision[:end]
        axes[0].plot(recall, precision, label=short_label(key), **_line_style(key))
        axes[1].plot(config.RECALL_LEVELS,
                     evaluation.interpolated_precision(ranking, relevant),
                     marker="o", markersize=3, **_line_style(key))
    for ax, title in zip(axes, ("Precision-Recall", "Interpolated (11 points)")):
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.04)
        _style_axes(ax)
    axes[0].set_ylabel("Precision", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, handlelength=3.2, ncol=5,
                   loc="upper left", bbox_to_anchor=(0, -0.17))
    fig.suptitle(f"Query I{query_id}", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, folder, f"query{query_id}_pr.png")


def feature_importance_chart(experiment, folder: Path):
    importances = experiment.ltr.importances.mean(axis=0)
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([experiment.ltr.feature_names[i] for i in order], importances[order],
            color=BLUE, height=0.62)
    ax.set_title("LTR feature importance (impurity based, mean of the folds)",
                 fontsize=11, color=INK, loc="left")
    _style_axes(ax, "x")
    return _save(fig, folder, "ltr_feature_importance.png")


def save_report_figures(experiment, folder: Path = config.FIGURES_DIR) -> list[Path]:
    folder = Path(folder)
    present = set(experiment.rankings)
    interpolated = runner.interpolated_curves(experiment)
    by_rank = runner.rank_averaged_curves(experiment)
    paths = [
        _save(_curve_panels(interpolated, present,
                            "Interpolated Precision-Recall, mean of 30 queries",
                            markers=True), folder, "pr_interpolated.png"),
        _save(_curve_panels(by_rank, present,
                            "Precision-Recall: mean Precision@k and Recall@k "
                            "at every rank k"), folder, "pr_curves.png"),
        horizontal_bars(experiment, "average_precision",
                        "Mean Average Precision (MAP)", folder, "map.png"),
        horizontal_bars(experiment, "interpolated_ap",
                        "Interpolated MAP (11 points)", folder, "map_interpolated.png"),
        horizontal_bars(experiment, "ndcg", "nDCG@20", folder, "ndcg20.png"),
        grouped_bars(experiment, ["p_at_5", "p_at_10"], "Precision@5 and @10",
                     folder, "precision_at_k.png"),
        grouped_bars(experiment, ["reciprocal_rank", "r_precision"],
                     "Mean Reciprocal Rank and R-Precision", folder,
                     "rr_rprecision.png"),
        grouped_bars(experiment, ["precision", "recall", "f1"],
                     "Precision, Recall and F1 of the top 20 documents", folder,
                     "precision_recall_f1.png"),
        gain_chart(experiment, folder),
        single_query_curves(experiment, 1, folder),
    ]
    if experiment.ltr is not None:
        paths.append(feature_importance_chart(experiment, folder))
    return paths
