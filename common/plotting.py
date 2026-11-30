"""Matplotlib helpers: one look for every figure the team makes.

Colours are the Okabe-Ito colour-blind-safe set. Periods are also told apart by
marker shape, so meaning never rests on colour alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

PALETTE = {
    "blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00",
    "green": "#009E73", "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#6E6E6E",
}
DOMAIN_COLOR = {"climate": PALETTE["red"], "mortality": PALETTE["blue"],
                "disasters": PALETTE["orange"], "pandemic": PALETTE["purple"]}
PERIOD_STYLE = {  # name: (colour, marker)
    "calm": (PALETTE["green"], "o"),
    "stressed": (PALETTE["orange"], "s"),
    "crisis": (PALETTE["red"], "^"),
}


def new_axes(ylabel: str, xlabel: str = "Year", figsize=(7.2, 3.6)):
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, ax, path, legend=True):
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    if config.is_stub():
        fig.text(0.5, 0.5, "SYNTHETIC STUB DATA", ha="center", va="center", fontsize=26,
                 color="#999999", alpha=0.35, rotation=20)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def confusion_grid(panels: dict, path, ncols: int = 2):
    """Confusion matrices side by side. panels: {title: DataFrame (true x predicted counts)}."""
    import numpy as np
    n = len(panels)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows), dpi=150, squeeze=False)
    for ax, (title, cm) in zip(axes.ravel(), panels.items()):
        v = cm.values
        ax.imshow(v, cmap="Blues", vmin=0, vmax=max(v.max(), 1))
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, str(v[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if v[i, j] > v.max() * 0.55 else "#17232B")
        ax.set_xticks(range(len(cm.columns)), [str(c).capitalize() for c in cm.columns], fontsize=7.5)
        ax.set_yticks(range(len(cm.index)), [str(c).capitalize() for c in cm.index], fontsize=7.5)
        ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
        acc = np.trace(v) / v.sum() if v.sum() else 0
        ax.set_title(f"{title}\naccuracy {acc:.0%}", fontsize=8.5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if config.is_stub():
        fig.text(0.5, 0.5, "SYNTHETIC STUB DATA", ha="center", va="center", fontsize=26,
                 color="#999999", alpha=0.35, rotation=20)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def roc_plot(panels: dict, path):
    """ROC curves. panels: {panel title: {label: (y_true_binary, score)}}."""
    from sklearn.metrics import roc_auc_score, roc_curve
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["red"]]
    styles = ["-", "--", "-.", ":", "-"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), dpi=150, squeeze=False)
    for ax, (title, curves) in zip(axes.ravel(), panels.items()):
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1, ls="--")
        for (label, (yt, sc)), c, ls in zip(curves.items(), colors, styles):
            fpr, tpr, _ = roc_curve(yt, sc)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.8, label=f"{label} (AUC {roc_auc_score(yt, sc):.2f})")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("False positive rate (1 - specificity)", fontsize=8)
        ax.set_ylabel("True positive rate (recall)", fontsize=8)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#E3E3E3", linewidth=0.7); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    if config.is_stub():
        fig.text(0.5, 0.5, "SYNTHETIC STUB DATA", ha="center", va="center", fontsize=26,
                 color="#999999", alpha=0.35, rotation=20)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
