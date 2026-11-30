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
