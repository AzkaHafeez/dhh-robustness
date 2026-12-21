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


# training conditions (RQ2): their own validated hues (violet, green, magenta), plus marker and line style
COND_STYLE = {"clean": ("(a) clean training", "#6a4ce2", "o", "-"),
              "aug": ("(b) noise + reverb augmentation", "#008a17", "s", "-"),
              "denoise": ("(c) denoiser first", "#ee7fac", "^", "--")}
OTHER_KINDS = {"reverb": ("Reverberation (measured RIRs)", ["short", "medium", "long"], "RT60 bin"),
               "clip": ("Clipping", ["0.5", "0.3", "0.15", "0.08"], "clip level (fraction of peak)"),
               "overlap": ("Overlap with another class", ["5", "0", "-5"], "target-to-interferer ratio (dB)")}


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("->", out)


def rq2_conditions(table, out):
    """Per model: clean training vs augmentation vs denoiser, accuracy and critical recall vs SNR."""
    t = table[table.kind.isin(["clean", "noise"])]
    models = [m for m in STYLE if m in set(t.model)]
    metrics = [("accuracy", "Accuracy"), ("critical_recall", "Critical recall")]
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6.4), sharey=True, squeeze=False)
    for col, m in enumerate(models):
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for cond, (label, colour, marker, ls) in COND_STYLE.items():
                d = t[(t.model == m) & (t.cond == cond) & (t.metric == metric)]
                if d.empty:
                    continue
                stats = d.groupby(["kind", "level"]).value.agg(["mean", "std"]).fillna(0.0)
                if "noise" not in stats.index.get_level_values(0):
                    continue
                noise = stats.loc["noise"].reindex([str(x) for x in SNRS])
                kw = dict(color=colour, marker=marker, markersize=6, markeredgecolor="white",
                          markeredgewidth=1, capsize=2.5, elinewidth=0.8)
                ax.errorbar(SNRS, noise["mean"], yerr=noise["std"], linewidth=2, linestyle=ls, label=label, **kw)
                if "clean" in stats.index.get_level_values(0):
                    c = stats.loc["clean"].loc["none"]
                    ax.errorbar([CLEAN_X], [c["mean"]], yerr=[c["std"]], linestyle="none", **kw)
            ax.axvline(24, color=GRID, linewidth=1)
            ax.set_xticks([CLEAN_X] + SNRS, ["clean"] + [str(x) for x in SNRS])
            ax.set_xlim(31, -8.5)
            ax.set_ylim(0, 1.02)
            if row == 0:
                ax.set_title(STYLE[m][0], color=INK, fontsize=10, loc="left")
            if col == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=9)
            if row == 1:
                ax.set_xlabel("SNR (dB), unseen DEMAND noise", color=INK, fontsize=8)
            tidy(ax)
    fig.suptitle("RQ2: does augmentation or a denoiser recover performance on unseen noise? (mean ± SD over folds)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, out)


def other_corruptions(table, out, metric="accuracy"):
    """Reverb, clipping and overlap: one row per training condition, grouped bars per model."""
    t = table[(table.metric == metric) & table.kind.isin(["clean", *OTHER_KINDS])]
    conds = [c for c in COND_STYLE if c in set(t.cond)]
    models = [m for m in STYLE if m in set(t.model)]
    widths = [len(v[1]) + 1 for v in OTHER_KINDS.values()]
    fig, axes = plt.subplots(len(conds), 3, figsize=(13, 3.1 * len(conds)), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": widths})
    bar = 0.8 / len(models)
    for r, cond in enumerate(conds):
        for c, (kind, (title, levels, xlabel)) in enumerate(OTHER_KINDS.items()):
            ax = axes[r, c]
            ticks = ["clean"] + levels
            for i, m in enumerate(models):
                d = t[(t.model == m) & (t.cond == cond)]
                stats = d.groupby(["kind", "level"]).value.agg(["mean", "std"])
                keys = [("clean", "none")] + [(kind, lv) for lv in levels]
                mean = [stats["mean"].get(k, np.nan) for k in keys]
                std = [stats["std"].get(k, np.nan) for k in keys]
                x = np.arange(len(keys)) + (i - (len(models) - 1) / 2) * bar
                ax.bar(x, mean, width=bar * 0.88, yerr=std, color=STYLE[m][1], label=STYLE[m][0],
                       error_kw=dict(elinewidth=0.7, capsize=1.5, ecolor=MUTED))
            ax.set_xticks(np.arange(len(ticks)), ticks)
            ax.set_ylim(0, 1.02)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=10, loc="left")
            if r == len(conds) - 1:
                ax.set_xlabel(xlabel, color=INK, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{COND_STYLE[cond][0]}\n{metric.replace('_', ' ')}", color=INK, fontsize=8)
            tidy(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    fig.suptitle(f"RQ1: reverberation, clipping and overlap ({metric.replace('_', ' ')}, mean ± SD over folds)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save(fig, out)


def per_class_recall(preds_dir, model, cond, classes, kinds_levels):
    """Recall of each class in `classes`, pooled over all folds, for each (kind, level)."""
    out = np.full((len(classes), len(kinds_levels)), np.nan)
    for j, (kind, level) in enumerate(kinds_levels):
        files = sorted((preds_dir / f"{model}_{cond}").glob(f"fold*/{kind}_{level}.npz"))
        if not files:
            continue
        y = np.concatenate([np.load(f)["y"] for f in files])
        pred = np.concatenate([np.load(f)["probs"].argmax(1) for f in files])
        for i, c in enumerate(classes):
            out[i, j] = (pred[y == c] == c).mean()
    return out


def critical_heatmap(preds_dir, out, critical, names, cond="clean"):
    """Recall of each critical class as noise rises, one panel per model (pooled over the 5 folds)."""
    cols = [("clean", "none")] + [("noise", str(x)) for x in SNRS]
    models = [m for m in STYLE if (preds_dir / f"{m}_{cond}").exists()]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models) + 1, 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        r = per_class_recall(preds_dir, m, cond, critical, cols)
        im = ax.imshow(r, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(r):
            if not np.isnan(v):
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(cols)), ["clean"] + [str(x) for x in SNRS], fontsize=8)
        ax.set_yticks(range(len(critical)), [names[c].replace("_", " ") for c in critical], fontsize=8)
        ax.set_title(STYLE[m][0], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("SNR (dB)", color=INK, fontsize=8)
        ax.tick_params(length=0, colors=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01, label="recall (cell values in %)")
    fig.suptitle(f"Critical-class recall under DEMAND noise, condition ({'abc'[list(COND_STYLE).index(cond)]}) "
                 f"{cond}, pooled over folds", color=INK, fontsize=11, x=0.01, ha="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("->", out)


def reliability_grid(preds_dir, temps, out, cond="clean", kind="clean", level="none", n_bins=15):
    """Reliability diagrams per model before and after temperature scaling (pooled over folds)."""
    from .calibration import apply_temperature
    models = [m for m in STYLE if (preds_dir / f"{m}_{cond}").exists()]
    fig, axes = plt.subplots(2, len(models), figsize=(3.1 * len(models), 6), squeeze=False)
    width = 1 / n_bins
    centres = (np.arange(n_bins) + 0.5) * width
    for col, m in enumerate(models):
        files = sorted((preds_dir / f"{m}_{cond}").glob(f"fold*/{kind}_{level}.npz"))
        y, before, after = [], [], []
        for f in files:
            d, fold = np.load(f), int(f.parent.name[4:])
            T = temps[(m, cond, fold)]
            y.append(d["y"])
            before.append(d["probs"])
            after.append(apply_temperature(d["logprobs"], T))
        y = np.concatenate(y)
        for row, (label, probs) in enumerate([("before", np.concatenate(before)),
                                               ("after T", np.concatenate(after))]):
            ax = axes[row, col]
            acc, _, count = reliability_curve(probs, y, n_bins)
            used = count > 0
            ax.bar(centres[used], acc[used], width=width * 0.88, color=STYLE[m][1])
            ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.set_title(f"{m.upper()} {label}: ECE {ece(probs, y, n_bins):.3f}", fontsize=9, color=INK, loc="left")
            if row == 1:
                ax.set_xlabel("confidence", color=INK, fontsize=8)
            if col == 0:
                ax.set_ylabel("accuracy", color=INK, fontsize=8)
            tidy(ax)
    where = "clean test input" if kind == "clean" else f"{kind} {level} dB" if kind == "noise" else f"{kind} {level}"
    fig.suptitle(f"RQ3: reliability, condition {cond}, {where} (pooled over folds; T fitted on validation)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out)


def tau_sweep(fa, out, cond="clean"):
    """False-alarm rate and alert recall against the alert threshold tau (raw probabilities, condition a).
    Lines are told apart by colour, marker and an end label (identity is never colour alone)."""
    t = fa[(fa.cond == cond) & (~fa.temperature_scaled)]
    cells = [(("clean", "none"), "clean test input"), (("noise", "0"), "DEMAND noise at 0 dB")]
    rows = [("false_alarm", "False-alarm rate\n(non-critical clips that fire)"),
            ("alert_recall", "Alert recall\n(critical clips that fire correctly)")]
    models = [m for m in STYLE if m in set(t.model)]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True, squeeze=False)
    for c, ((kind, level), title) in enumerate(cells):
        for r, (metric, ylabel) in enumerate(rows):
            ax = axes[r, c]
            ends = []
            for m in models:
                label, colour, marker = STYLE[m]
                d = t[(t.model == m) & (t.kind == kind) & (t.level == level)].sort_values("tau")
                ax.errorbar(d.tau, d[f"{metric}_mean"], yerr=d[f"{metric}_std"], color=colour, marker=marker,
                            markersize=7, markeredgecolor="white", markeredgewidth=1.2, linewidth=2, capsize=2.5,
                            elinewidth=0.8, label=label)
                ends.append(d[f"{metric}_mean"].iloc[-1])
            top = 1.02 if metric == "alert_recall" else max(0.05, float(t[f"{metric}_mean"].max()) * 1.25)
            if metric == "alert_recall":     # false-alarm lines sit on top of each other near 0: legend + markers only
                for m, y in zip(models, spread(ends, top * 0.06)):
                    ax.text(0.915, y, m.upper(), va="center", fontsize=9, color=INK)
            ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
            ax.set_ylim(0, top)
            ax.set_xlim(0.27, 0.95)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=10, loc="left")
            if c == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=9)
            if r == 1:
                ax.set_xlabel("alert threshold \u03c4 (dotted: \u03c4 = 0.5, D2)", color=INK, fontsize=9)
            tidy(ax)
    fig.suptitle(f"RQ3: alert trade-off against \u03c4, condition (a) clean training, uncalibrated "
                 f"(mean \u00b1 SD over folds)", color=INK, fontsize=11, x=0.01, ha="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, out)


def auc_bars(auc, out):
    """Area under accuracy / critical recall over SNR -5..20 dB, per model and training condition."""
    metrics = [("accuracy", "Accuracy"), ("critical_recall", "Critical recall")]
    models = [m for m in STYLE if m in set(auc.model)]
    conds = [c for c in COND_STYLE if c in set(auc.cond)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    bar = 0.8 / len(conds)
    for ax, (metric, title) in zip(axes, metrics):
        for i, cond in enumerate(conds):
            label, colour, _, _ = COND_STYLE[cond]
            d = auc[(auc.metric == metric) & (auc.cond == cond)].set_index("model").reindex(models)
            x = np.arange(len(models)) + (i - (len(conds) - 1) / 2) * bar
            ax.bar(x, d.auc_mean, width=bar * 0.9, yerr=d.auc_std, color=colour, label=label,
                   edgecolor="white", linewidth=2, error_kw=dict(elinewidth=0.8, capsize=2, ecolor=MUTED))
            for xi, v, sd in zip(x, d.auc_mean, d.auc_std.fillna(0)):
                ax.text(xi, v + sd + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(np.arange(len(models)), [STYLE[m][0].replace(" ", "\n", 1) for m in models], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{title}: area under the curve over SNR \u22125 to 20 dB / 25 dB", color=INK, fontsize=10,
                     loc="left")
        tidy(ax)
    axes[0].set_ylabel("mean over the SNR range", color=INK, fontsize=9)
    fig.suptitle("RQ1/RQ2: one number per curve (unseen DEMAND noise; mean \u00b1 SD over folds)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(conds), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    save(fig, out)


def main():
    from ..data.esc50 import class_names, critical_ids, load_meta
    from ..utils import load_config
    table = pd.read_csv(results_dir() / "metrics" / "all_metrics.csv", dtype={"level": str})
    figs, preds = results_dir() / "figures", results_dir() / "preds"
    for cond in COND_STYLE:
        if ((table.cond == cond) & (table.kind == "noise")).any():
            snr_curves(table, figs / f"snr_{cond}.png", cond)
            print("->", figs / f"snr_{cond}.png")
    if table.cond.nunique() > 1:
        rq2_conditions(table, figs / "rq2_conditions.png")
    if table.kind.isin(list(OTHER_KINDS)).any():
        other_corruptions(table, figs / "reverb_clip_overlap.png")
        other_corruptions(table, figs / "reverb_clip_overlap_critical.png", metric="critical_recall")
    meta = load_meta()
    critical_heatmap(preds, figs / "critical_heatmap_clean.png", critical_ids(meta, load_config()),
                     class_names(meta))
    calib_path = results_dir() / "metrics" / "calibration.csv"
    if calib_path.exists():
        from .calibration import load_temperatures
        temps = load_temperatures(calib_path)     # full precision, as in calibration.csv
        reliability_grid(preds, temps, figs / "reliability_clean.png")
        reliability_grid(preds, temps, figs / "reliability_noise0.png", kind="noise", level="0")
    tables = results_dir() / "tables"
    if (tables / "false_alarm.csv").exists():
        tau_sweep(pd.read_csv(tables / "false_alarm.csv", dtype={"level": str}), figs / "tau_sweep.png")
    if (tables / "auc_snr.csv").exists():
        auc_bars(pd.read_csv(tables / "auc_snr.csv"), figs / "auc_snr.png")


if __name__ == "__main__":
    main()
