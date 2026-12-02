"""Shared chart style."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import FIGURES

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT = "#8a8a8a", "#333333"
MODEL_COLORS = {"Rule: amount > $200": GRAY, "Logistic Regression": BLUE, "LightGBM": ORANGE}


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
        "font.size": 10, "legend.frameon": False,
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
