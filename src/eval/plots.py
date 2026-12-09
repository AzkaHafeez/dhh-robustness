"""Report figures, all drawn from results/metrics/all_metrics.csv.

    python -m src.eval.plots

Static figures; the numbers behind them are in all_metrics.csv (the table view).
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..utils import results_dir
from .calibration import ece, reliability_curve

# colour and marker follow the model, whichever models are present
STYLE = {"m1": ("M1 MFCC + SVM", "#257de0", "o"), "m2": ("M2 log-mel CNN", "#f47230", "s"),
         "m3": ("M3 YAMNet + LR", "#00b894", "^"), "m4": ("M4 CNN14 fine-tuned", "#f2a600", "D")}
SNRS = [20, 10, 5, 0, -5]
CLEAN_X = 28                       # clean has no SNR: drawn as its own marker, left of 20 dB
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def spread(values, gap):
    """Move end labels apart (keeping their order) so none overlap."""
    order = np.argsort(values)
    placed = np.array(values, float)
    for prev, cur in zip(order[:-1], order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + gap)
    return placed


def snr_curves(table, out, cond="clean"):
    metrics = [("accuracy", "Accuracy"), ("critical_recall", "Mean recall, 7 critical classes")]
    t = table[(table.cond == cond) & table.kind.isin(["clean", "noise"])]
    models = [m for m in STYLE if m in set(t.model)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        ends = []
        for m in models:
            label, colour, marker = STYLE[m]
            d = t[(t.model == m) & (t.metric == metric)]
            stats = d.groupby(["kind", "level"]).value.agg(["mean", "std"]).fillna(0.0)
            noise = stats.loc["noise"].loc[[str(s) for s in SNRS]]
            kw = dict(color=colour, marker=marker, markersize=7, markeredgecolor="white",
                      markeredgewidth=1.2, capsize=3, elinewidth=1)
            ax.errorbar(SNRS, noise["mean"], yerr=noise["std"], linewidth=2, label=label, **kw)
            clean = stats.loc["clean"].loc["none"]
            ax.errorbar([CLEAN_X], [clean["mean"]], yerr=[clean["std"]], linestyle="none", **kw)
            ends.append(noise["mean"].iloc[-1])
        for m, y in zip(models, spread(ends, 0.055)):
            ax.text(-6.4, y, m.upper(), va="center", fontsize=9, color=INK)
        ax.axvline(24, color=GRID, linewidth=1)
        ax.set_xticks([CLEAN_X] + SNRS, ["clean"] + [str(s) for s in SNRS])
        ax.set_xlim(31, -8.5)                          # noise increases to the right
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("SNR (dB), unseen DEMAND noise", color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        tidy(ax)
    folds = int(t.groupby("model").fold.nunique().min())
    fig.suptitle(f"Clean-trained models under added noise (mean ± SD over {folds} folds)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_reliability(probs_by_label, y, out, n_bins=15):
    """One reliability diagram per entry, e.g. {"before": probs, "after T": probs_t}."""
    fig, axes = plt.subplots(1, len(probs_by_label), figsize=(4.2 * len(probs_by_label), 4), squeeze=False)
    width = 1 / n_bins
    for ax, (label, probs) in zip(axes[0], probs_by_label.items()):
        acc, _, count = reliability_curve(probs, y, n_bins)
        centres = (np.arange(n_bins) + 0.5) * width
        used = count > 0
        ax.bar(centres[used], acc[used], width=width * 0.9, color="#257de0")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy")
        ax.set_title(f"{label}: ECE {ece(probs, y, n_bins):.3f}", fontsize=10, color=INK)
        tidy(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    table = pd.read_csv(results_dir() / "metrics" / "all_metrics.csv", dtype={"level": str})
    out = results_dir() / "figures" / "snr_clean.png"
    snr_curves(table, out)
    print("->", out)


if __name__ == "__main__":
    main()
