"""Statistics and alert metrics for the report (T10, A4.1). Planned in decisions.md (Week 4) before running.

    python -m src.eval.stats     # -> results/tables/auc_snr.csv, false_alarm.csv, stats.csv

Reads the saved predictions, all_metrics.csv and the full-precision temperatures in calibration.csv.
- auc_snr.csv     area under accuracy / critical recall over SNR -5..20 dB, divided by 25 dB (a mean over SNR)
- false_alarm.csv false-alarm rate and alert recall at tau = 0.5 for every test condition, and a tau sweep
                  (0.3-0.9) on clean input and 0 dB noise; before and after temperature scaling
- stats.csv       exact McNemar on the 2,000 pooled clips (Holm-corrected within each family) and an exact
                  Wilcoxon signed-rank test over the 5 fold accuracies (n = 5: smallest two-sided p is 0.0625)
"""
from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from .calibration import apply_temperature, load_temperatures

SNRS = [-5, 0, 5, 10, 20]
MODELS = ["m1", "m2", "m3", "m4"]
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FOLDS = [1, 2, 3, 4, 5]


# --- tests -------------------------------------------------------------------------------------------------

def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired per-clip correctness -> (n a-only correct, n b-only correct, p)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    assert a.shape == b.shape
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return only_a, only_b, min(p, 1.0)


def wilcoxon_exact(x, y):
    """Exact two-sided Wilcoxon signed-rank test on paired values (zero differences dropped, tied ranks
    averaged), by enumerating every sign assignment. -> (p, n non-zero differences). p = 1 if all are zero."""
    d = np.asarray(y, float) - np.asarray(x, float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0, 0
    ranks = rankdata(np.abs(d))
    observed = ranks[d > 0].sum()
    centre = ranks.sum() / 2
    signs = np.array(list(product([0, 1], repeat=n)), float)      # 2^n assignments (n <= 5 here)
    w = signs @ ranks
    p = float(np.mean(np.abs(w - centre) >= abs(observed - centre) - 1e-9))
    return p, n


def holm(pvalues):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


# --- AUC over SNR -----------------------------------------------------------------------------------------

def auc_over_snr(values_by_snr):
    """{snr: value} for SNR -5..20 dB -> trapezoidal area / 25 dB (a mean over the SNR range)."""
    x = np.array(SNRS, float)
    y = np.array([values_by_snr[s] for s in SNRS], float)
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def auc_table(table, metrics=("accuracy", "critical_recall")):
    t = table[(table.kind == "noise") & table.metric.isin(metrics)]
    rows = []
    for (model, cond, metric), g in t.groupby(["model", "cond", "metric"]):
        per_fold = {}
        for fold, h in g.groupby("fold"):
            v = dict(zip(h.level.astype(int), h.value))
            if set(SNRS) <= set(v):
                per_fold[int(fold)] = auc_over_snr(v)
        vals = np.array(list(per_fold.values()))
        row = {"model": model, "cond": cond, "metric": metric, "n_folds": len(vals),
               "auc_mean": vals.mean(), "auc_std": vals.std(ddof=1) if len(vals) > 1 else np.nan}
        row.update({f"auc_f{f}": per_fold.get(f, np.nan) for f in FOLDS})
        rows.append(row)
    return pd.DataFrame(rows)


# --- predictions ------------------------------------------------------------------------------------------

def load_cell(preds_dir, model, cond, kind, level, folds=FOLDS):
    """[(fold, probs, logprobs, y, clip_id)] for one model-condition pair and test condition."""
    out = []
    for fold in folds:
        d = np.load(preds_dir / f"{model}_{cond}" / f"fold{fold}" / f"{kind}_{level}.npz")
        out.append((fold, d["probs"], d["logprobs"], d["y"], d["clip_id"]))
    return out


def alert_rates(probs, y, critical, tau):
    """(false-alarm rate, alert recall). An alert fires when the top-1 class is critical and p >= tau (D2).
    False alarm: a non-critical clip fires. Alert recall: a critical clip fires for its own class."""
    probs, y = np.asarray(probs), np.asarray(y)
    top, conf = probs.argmax(1), probs.max(1)
    fires = np.isin(top, critical) & (conf >= tau)
    is_crit = np.isin(y, critical)
    fa = float(fires[~is_crit].mean()) if (~is_crit).any() else np.nan
    recall = float((fires & (top == y))[is_crit].mean()) if is_crit.any() else np.nan
    return fa, recall


def false_alarm_table(preds_dir, temps, pairs, critical, conditions, sweep_cells=(("clean", "none"), ("noise", "0")),
                      taus=TAUS, tau=0.5):
    """tau = 0.5 on every test condition, plus the tau sweep on `sweep_cells`; raw and temperature-scaled."""
    rows = []
    for model, cond in pairs:
        for kind, level in conditions:
            cell_taus = taus if (kind, level) in set(sweep_cells) else [tau]
            per = {(t, s): [] for t in cell_taus for s in (False, True)}
            for fold, probs, logprobs, y, _ in load_cell(preds_dir, model, cond, kind, level):
                scaled = apply_temperature(logprobs, temps[(model, cond, fold)])
                for t in cell_taus:
                    per[(t, False)].append(alert_rates(probs, y, critical, t))
                    per[(t, True)].append(alert_rates(scaled, y, critical, t))
            for (t, s), vals in per.items():
                v = np.array(vals)
                rows.append({"model": model, "cond": cond, "kind": kind, "level": level, "tau": t,
                             "temperature_scaled": s, "n_folds": len(v),
                             "false_alarm_mean": v[:, 0].mean(), "false_alarm_std": v[:, 0].std(ddof=1),
                             "alert_recall_mean": v[:, 1].mean(), "alert_recall_std": v[:, 1].std(ddof=1)})
    return pd.DataFrame(rows)


# --- planned comparisons (decisions.md, Week 4) -----------------------------------------------------------

def planned_comparisons(models=MODELS):
    """[(family, (model_a, cond_a), (model_b, cond_b), kind, level)]: the 28 planned tests (one Holm family)."""
    out = []
    for m in models:
        for other in ("aug", "denoise"):
            for level in ("0", "-5"):
                out.append(("main", (m, "clean"), (m, other), "noise", level))
    for a, b in combinations(models, 2):
        for kind, level in (("clean", "none"), ("noise", "0")):
            out.append(("main", (a, "clean"), (b, "clean"), kind, level))
    return out


def control_comparisons():
    """M2 schedule control (separate Holm family): clean120 vs aug and vs clean, on clean, 0 and -5 dB."""
    out = []
    for other in ("aug", "clean"):
        for kind, level in (("clean", "none"), ("noise", "0"), ("noise", "-5")):
            out.append(("m2_control", ("m2", "clean120"), ("m2", other), kind, level))
    return out


def compare(preds_dir, a, b, kind, level, folds=FOLDS):
    """One paired comparison of pair a against pair b on one test condition (positive = b better)."""
    ca, cb = load_cell(preds_dir, *a, kind, level, folds), load_cell(preds_dir, *b, kind, level, folds)
    right_a, right_b, fold_a, fold_b = [], [], [], []
    for (fa, pa, _, ya, ida), (fb, pb, _, yb, idb) in zip(ca, cb):
        if not (fa == fb and np.array_equal(ida, idb) and np.array_equal(ya, yb)):
            raise ValueError(f"clips do not match: {a} vs {b}, fold {fa}, {kind}_{level}")
        right_a.append(pa.argmax(1) == ya)
        right_b.append(pb.argmax(1) == yb)
        fold_a.append(right_a[-1].mean())
        fold_b.append(right_b[-1].mean())
    ra, rb = np.concatenate(right_a), np.concatenate(right_b)
    only_a, only_b, p = mcnemar_exact(ra, rb)
    w_p, w_n = wilcoxon_exact(fold_a, fold_b)
    diffs = np.array(fold_b) - np.array(fold_a)
    return {"n_clips": len(ra), "acc_a": ra.mean(), "acc_b": rb.mean(), "diff_b_minus_a": rb.mean() - ra.mean(),
            "only_a_correct": only_a, "only_b_correct": only_b, "p_mcnemar": p,
            "fold_diff_mean": diffs.mean(), "fold_diff_std": diffs.std(ddof=1) if len(diffs) > 1 else np.nan,
            "folds_b_better": int(np.sum(diffs > 0)), "folds_a_better": int(np.sum(diffs < 0)),
            "p_wilcoxon_exact": w_p, "wilcoxon_n_nonzero": w_n}


def stats_table(preds_dir, comparisons, alpha=0.05):
    rows = []
    for family, a, b, kind, level in comparisons:
        rows.append({"family": family, "model_a": a[0], "cond_a": a[1], "model_b": b[0], "cond_b": b[1],
                     "kind": kind, "level": level, **compare(preds_dir, a, b, kind, level)})
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for family, idx in df.groupby("family").groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_mcnemar"])
    df["significant_holm"] = df.p_holm < alpha
    return df


def main():
    from ..data.esc50 import critical_ids, load_meta
    from ..data.manifest import conditions
    from ..utils import load_config, results_dir
    from .metrics import PAIRS
    cfg = load_config()
    critical = critical_ids(load_meta(), cfg)
    preds, tables = results_dir() / "preds", results_dir() / "tables"
    table = pd.read_csv(results_dir() / "metrics" / "all_metrics.csv", dtype={"level": str})
    temps = load_temperatures(results_dir() / "metrics" / "calibration.csv")

    have_control = (preds / "m2_clean120").exists()
    pairs = PAIRS + ([("m2", "clean120")] if have_control else [])

    auc = auc_table(table[[(m, c) in set(pairs) for m, c in zip(table.model, table.cond)]])
    auc.to_csv(tables / "auc_snr.csv", index=False, lineterminator="\n", float_format="%.4f")
    print("-> auc_snr.csv")
    print(auc[auc.metric == "accuracy"][["model", "cond", "auc_mean", "auc_std"]].round(4).to_string(index=False))

    fa = false_alarm_table(preds, temps, pairs, critical, conditions(["all"], cfg), tau=cfg["tau"])
    fa.to_csv(tables / "false_alarm.csv", index=False, lineterminator="\n", float_format="%.4f")
    print(f"-> false_alarm.csv ({len(fa)} rows)")

    comps = planned_comparisons() + (control_comparisons() if have_control else [])
    st = stats_table(preds, comps)
    st.to_csv(tables / "stats.csv", index=False, lineterminator="\n", float_format="%.6g")
    print(f"-> stats.csv ({len(st)} comparisons; {'with' if have_control else 'WITHOUT'} the M2 control family)")
    cols = ["family", "model_a", "cond_a", "model_b", "cond_b", "kind", "level", "acc_a", "acc_b",
            "p_mcnemar", "p_holm", "p_wilcoxon_exact"]
    print(st[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
