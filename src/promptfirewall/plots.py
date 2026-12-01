"""Figures for the report and the notebook.

One visual language is used throughout: a fixed categorical palette whose
order was checked for colour-vision-deficiency separation, thin marks,
hairline solid gridlines, a legend whenever two or more series are shown
and labels in neutral ink (never in the series colour).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config  # noqa: E402

# ---- palette ---------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
NEUTRAL_BAR = "#b9b8b1"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f3f7fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

# colour follows the entity: a model keeps its colour in every figure
MODEL_COLORS = {"hybrid": BLUE, "lr": ORANGE, "svm": AQUA, "nb": YELLOW, "rf": MAGENTA, "hgb": GREEN,
                "rules": VIOLET}
MODEL_ORDER = ["hybrid", "lr", "svm", "nb", "rf", "hgb", "rules"]

PT = 1 / 72  # one typographic point in inches


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlepad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.dpi": 110, "savefig.dpi": 300,
    })


def save(fig, name: str) -> str:
    config.ensure_dirs()
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    return str(path)


# ---- bars with a rounded data end --------------------------------------------
def _data_per_point(ax):
    """Size of one typographic point in data units along x and y."""
    fig = ax.figure
    fig.canvas.draw()
    inv = ax.transData.inverted()
    px = fig.dpi * PT
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (px, px)])
    return abs(x1 - x0), abs(y1 - y0)


def _rounded_bar(ax, start, end, centre, thickness, color, horizontal=True, radius_pt=3.0, **kw):
    """Draw one bar that is square at the baseline and rounded at the data end."""
    dx, dy = _data_per_point(ax)
    lo, hi = centre - thickness / 2, centre + thickness / 2
    length = end - start
    sign = 1.0 if length >= 0 else -1.0
    t = np.linspace(0, np.pi / 2, 8)
    if horizontal:
        rx = min(radius_pt * dx, abs(length))
        ry = min(radius_pt * dy, thickness / 2)
        pts = [(start, lo), (end - sign * rx, lo)]
        pts += [(end - sign * rx + sign * rx * np.sin(a), lo + ry - ry * np.cos(a)) for a in t]
        pts += [(end - sign * rx + sign * rx * np.cos(a), hi - ry + ry * np.sin(a)) for a in t]
        pts += [(start, hi)]
    else:
        rx = min(radius_pt * dx, thickness / 2)
        ry = min(radius_pt * dy, abs(length))
        pts = [(lo, start), (lo, end - sign * ry)]
        pts += [(lo + rx - rx * np.cos(a), end - sign * ry + sign * ry * np.sin(a)) for a in t]
        pts += [(hi - rx + rx * np.sin(a), end - sign * ry + sign * ry * np.cos(a)) for a in t]
        pts += [(hi, start)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", **kw))


def hbar_chart(ax, labels, values, colors=None, value_fmt="{:,.0f}", xlabel="", xlim=None,
               thickness=0.62, label_pad_pt=4):
    """Horizontal bars (first label at the top) with the value written at each tip."""
    n = len(labels)
    colors = [BLUE] * n if colors is None else colors
    ys = np.arange(n)[::-1]
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*(xlim or (0, max(values) * 1.16 if max(values) > 0 else 1)))
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    dx, _ = _data_per_point(ax)
    for y, v, c in zip(ys, values, colors):
        _rounded_bar(ax, 0, v, y, thickness, c, horizontal=True)
        ax.text(v + label_pad_pt * dx, y, value_fmt.format(v), va="center", ha="left", fontsize=8, color=INK2)


def grouped_bars(ax, groups, series: dict, colors: dict, ylabel="", ylim=(0, 1.0), value_fmt=None,
                 group_width=0.78, gap_frac=0.10):
    """Vertical grouped bars: ``series`` maps a series name to one value per group."""
    names = list(series)
    k = len(names)
    slot = group_width / k
    bar_w = slot * (1 - gap_frac)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    _, dy = _data_per_point(ax)
    for j, name in enumerate(names):
        for i, v in enumerate(series[name]):
            x = i - group_width / 2 + slot * (j + 0.5)
            _rounded_bar(ax, 0, v, x, bar_w, colors[name], horizontal=False)
            if value_fmt:
                ax.text(x, v + 3 * dy, value_fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[n]) for n in names]
    ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=k, handlelength=1.0,
              handleheight=0.9, columnspacing=1.6)


# ---- individual figures -------------------------------------------------------
def fig_class_distribution(by_type: dict, by_source: dict, type_labels: dict, source_labels: dict):
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.0), gridspec_kw={"hspace": 0.55, "height_ratios": [5, 7]})
    thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")
    benign_sources = {"shen_regular", "alpaca", "deepset_benign"}
    panels = (
        (axes[0], by_type, type_labels, lambda k: k == "benign", "(a) Prompts per class"),
        (axes[1], by_source, source_labels, lambda k: k in benign_sources, "(b) Prompts per source"),
    )
    for ax, counts, labels, is_benign, title in panels:
        hbar_chart(ax, [labels[k] for k in counts], list(counts.values()),
                   colors=[NEUTRAL_BAR if is_benign(k) else BLUE for k in counts], xlabel="")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(thousands)
        ax.set_title(title, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=NEUTRAL_BAR)]
    fig.legend(handles, ["malicious", "benign"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.0, handleheight=0.9)
    return fig


def fig_length_boxplot(lengths: dict):
    """Distribution of prompt length (characters, log scale) per class."""
    setup_style()
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    labels = list(lengths)
    data = [np.log10(np.maximum(np.asarray(lengths[k], dtype=float), 1)) for k in labels]
    ax.boxplot(data[::-1], vert=False, widths=0.5, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor="#cde2fb", edgecolor=BLUE, linewidth=1.0),
               medianprops=dict(color="#0d366b", linewidth=1.8),
               whiskerprops=dict(color=BLUE, linewidth=1.0), capprops=dict(color=BLUE, linewidth=1.0))
    ax.set_yticks(np.arange(1, len(labels) + 1))
    ax.set_yticklabels(labels[::-1])
    ticks = [1, 2, 3, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["10", "100", "1,000", "10,000"])
    ax.set_xlim(0.7, 4.4)
    ax.set_xlabel("prompt length (characters, log scale)")
    ax.grid(axis="y", visible=False)
    for i, d in enumerate(data[::-1], start=1):
        ax.text(4.38, i, f"median {10 ** np.median(d):,.0f}", ha="right", va="center", fontsize=7.5, color=INK2)
    return fig


def fig_heatmap(matrix, row_labels, col_labels, fmt="{:.0%}", cbar_label="", figsize=(6.6, 3.0),
                vmax=None, text_threshold=0.55, rotate=30):
    """Annotated heatmap on a single-hue sequential ramp."""
    setup_style()
    m = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=figsize)
    vmax = vmax if vmax is not None else float(np.nanmax(m))
    im = ax.imshow(m, cmap=SEQ_BLUE, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # 2-point surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(col_labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if v / vmax > text_threshold else INK)
    if cbar_label:
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(cbar_label, color=INK2, fontsize=8)
        if "%" in fmt:
            cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0)
    return fig


def fig_confusion(cm, labels, title=""):
    """Confusion matrix with counts and row percentages."""
    setup_style()
    cm = np.asarray(cm, dtype=float)
    share = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(2.3 + 0.95 * n, 1.5 + 0.75 * n))
    ax.imshow(share, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(cm[i, j]):,}\n({share[i, j]:.1%})", ha="center", va="center", fontsize=9,
                    color="#ffffff" if share[i, j] > 0.55 else INK)
    if title:
        ax.set_title(title, loc="left")
    return fig


def fig_roc(y_true, scores: dict, names: dict, aucs: dict):
    """ROC curves: full range and the low-false-positive region."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), gridspec_kw={"wspace": 0.28})
    order = [k for k in MODEL_ORDER if k in scores]
    for key in order[::-1]:
        fpr, tpr, _ = roc_curve(y_true, scores[key])
        for ax in axes:
            ax.plot(fpr, tpr, color=MODEL_COLORS[key], label=f"{names[key]} (AUC {aucs[key]:.3f})",
                    linewidth=2.0 if key == "hybrid" else 1.4, zorder=3 if key == "hybrid" else 2)
    axes[0].plot([0, 1], [0, 1], color=AXIS, linewidth=0.8, zorder=1)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.005)
    axes[0].set_title("(a) Full range", loc="left")
    axes[1].set_xlim(0, 0.10)
    axes[1].set_ylim(0, 1.005)
    axes[1].set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    axes[1].set_xticklabels(["0%", "2%", "4%", "6%", "8%", "10%"])
    axes[1].set_title("(b) Low false-positive region", loc="left")
    for ax in axes:
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate (recall)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17),
               columnspacing=1.4, handlelength=1.6)
    return fig


def fig_pr(y_true, scores: dict, names: dict, aps: dict):
    setup_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    order = [k for k in MODEL_ORDER if k in scores]
    for key in order[::-1]:
        precision, recall, _ = precision_recall_curve(y_true, scores[key])
        ax.plot(recall, precision, color=MODEL_COLORS[key], label=f"{names[key]} (AP {aps[key]:.3f})",
                linewidth=2.0 if key == "hybrid" else 1.4, zorder=3 if key == "hybrid" else 2)
    prevalence = float(np.mean(y_true))
    ax.axhline(prevalence, color=AXIS, linewidth=0.8)
    ax.text(0.015, prevalence + 0.012, f"chance = {prevalence:.2f}", ha="left", va="bottom", fontsize=7.5,
            color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5))
    return fig


def fig_metric_bars(model_names: list, values: list, highlight: int, xlabel: str, value_fmt="{:.3f}"):
    """One bar per model; the proposed model is highlighted, the rest are neutral."""
    setup_style()
    fig, ax = plt.subplots(figsize=(5.6, 0.36 * len(model_names) + 0.9))
    colors = [BLUE if i == highlight else NEUTRAL_BAR for i in range(len(model_names))]
    hbar_chart(ax, model_names, values, colors=colors, value_fmt=value_fmt, xlabel=xlabel, xlim=(0, 1.08))
    return fig


def fig_threshold_tradeoff(y_true, scores, thresholds: dict):
    """Precision, recall and false-positive rate as the decision threshold moves."""
    setup_style()
    y_true = np.asarray(y_true)
    grid = np.linspace(0.01, 0.99, 197)
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    recall = np.array([(pos >= t).mean() for t in grid])
    fpr = np.array([(neg >= t).mean() for t in grid])
    tp = recall * len(pos)
    fp = fpr * len(neg)
    precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    fig, ax = plt.subplots(figsize=(5.8, 3.1))
    ax.plot(grid, precision, color=BLUE, label="precision")
    ax.plot(grid, recall, color=ORANGE, label="recall")
    ax.plot(grid, fpr, color=AQUA, label="false positive rate")
    for name, t in thresholds.items():
        ax.axvline(t, color=MUTED, linewidth=0.9)
        ax.text(t, 1.03, f"{name}\n{t:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("decision threshold on the risk score")
    ax.set_ylabel("rate")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return fig


def fig_score_histogram(y_true, scores, thresholds: dict):
    setup_style()
    y_true = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    bins = np.linspace(0, 1, 41)
    for label, mask, color in (("benign", y_true == 0, NEUTRAL_BAR), ("malicious", y_true == 1, BLUE)):
        hist, _ = np.histogram(scores[mask], bins=bins)
        share = hist / max(mask.sum(), 1)
        ax.stairs(share, bins, color=color, linewidth=1.8, label=label, fill=True, alpha=0.18)
        ax.stairs(share, bins, color=color, linewidth=1.8)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1.5)
    ymax = ax.get_ylim()[1]
    for name, t in thresholds.items():
        ax.axvline(t, color=MUTED, linewidth=0.9)
        ax.text(t, ymax * 1.15, f"{name}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("risk score")
    ax.set_ylabel("share of prompts (log scale)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=NEUTRAL_BAR), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["benign", "malicious"], loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.0,
              handleheight=0.9)
    return fig


def fig_two_series_hbars(labels, a, b, name_a, name_b, xlabel, color_a=BLUE, color_b=ORANGE,
                         value_fmt="{:.0%}", xlim=(0, 1.12)):
    """Paired horizontal bars (two series per category), e.g. with / without a defence."""
    setup_style()
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.6, 0.52 * n + 1.1))
    ys = np.arange(n)[::-1].astype(float)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    dx, _ = _data_per_point(ax)
    h = 0.34
    for y, va_, vb_ in zip(ys, a, b):
        _rounded_bar(ax, 0, va_, y + h / 2 + 0.02, h, color_a)
        _rounded_bar(ax, 0, vb_, y - h / 2 - 0.02, h, color_b)
        ax.text(va_ + 4 * dx, y + h / 2 + 0.02, value_fmt.format(va_), va="center", fontsize=7.5, color=INK2)
        ax.text(vb_ + 4 * dx, y - h / 2 - 0.02, value_fmt.format(vb_), va="center", fontsize=7.5, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color_a), plt.Rectangle((0, 0), 1, 1, color=color_b)]
    ax.legend(handles, [name_a, name_b], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1.0, handleheight=0.9)
    return fig


def fig_feature_importance(hand_names, hand_importance, ngram_names, ngram_weights, text_score_importance):
    """Left: permutation importance of the expert features.  Right: strongest word n-grams."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9), gridspec_kw={"wspace": 0.85})
    hbar_chart(axes[0], hand_names, hand_importance, value_fmt="{:.3f}",
               xlabel="drop in PR-AUC when the feature is shuffled\n"
                      f"(text-model score, not drawn: {text_score_importance:.3f})")
    axes[0].set_title("(a) Hand-crafted features", loc="left")
    hbar_chart(axes[1], ngram_names, ngram_weights, value_fmt="{:.1f}", xlabel="weight in the text model",
               colors=[ORANGE] * len(ngram_names))
    axes[1].set_title("(b) Strongest word n-grams", loc="left")
    return fig
