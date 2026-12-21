"""Report tables, built only from the result CSVs (A4.3): no number in a report table is typed by hand.

    python -m src.eval.tables_md      # -> report/tables/*.md

Each function returns a DataFrame of formatted strings; report/build_docx.py uses the same functions, so the
Markdown and the Word report show identical numbers. Accuracy-type metrics are percentages (mean +- SD over the
five folds), ECE and temperatures are plain decimals.
"""
import numpy as np
import pandas as pd

from ..utils import ROOT, results_dir

MODEL_NAMES = {"m1": "M1 MFCC + SVM", "m2": "M2 log-mel CNN", "m3": "M3 YAMNet + LR", "m4": "M4 CNN14 fine-tuned"}
COND_NAMES = {"clean": "(a) clean", "aug": "(b) augmentation", "denoise": "(c) denoiser",
              "clean120": "clean, 120 epochs (control)"}
PAIRS = [(m, c) for m in MODEL_NAMES for c in ("clean", "aug", "denoise")]
OUT = ROOT / "report" / "tables"


def pct(mean, std=None, digits=1):
    if pd.isna(mean):
        return "–"
    s = f"{100 * mean:.{digits}f}"
    return s if std is None or pd.isna(std) else f"{s} ± {100 * std:.{digits}f}"


def dec(x, digits=3):
    return "–" if pd.isna(x) else f"{x:.{digits}f}"


def signed(x, digits=1):
    """Percentage-point difference with a sign; the minus is the typographic one."""
    return "–" if pd.isna(x) else f"{100 * x:+.{digits}f}".replace("-", "−")


def pval(p):
    if pd.isna(p):
        return "–"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def tables_dir():
    return results_dir() / "tables"


def summary():
    return pd.read_csv(tables_dir() / "condition_summary.csv", dtype={"level": str})


def clean_baselines():
    b = pd.read_csv(tables_dir() / "clean_baselines.csv").set_index("model")
    rows = []
    for m, name in MODEL_NAMES.items():
        r = b.loc[m]
        rows.append({"Model": name, "Accuracy (%)": pct(r.accuracy_mean, r.accuracy_std),
                     "Macro-F1 (%)": pct(r.macro_f1_mean, r.macro_f1_std),
                     "Critical recall (%)": pct(r.critical_recall_mean, r.critical_recall_std),
                     "False alarms at τ = 0.5 (%)": pct(r.false_alarm_rate_mean, r.false_alarm_rate_std, 2),
                     "ECE": dec(r.ece_mean)})
    return pd.DataFrame(rows)


def _cell(s, model, cond, kind, level, metric="accuracy", digits=1, sd=False):
    r = s[(s.model == model) & (s.cond == cond) & (s.kind == kind) & (s.level == level)]
    if r.empty:
        return "–"
    r = r.iloc[0]
    return pct(r[f"{metric}_mean"], r[f"{metric}_std"] if sd else None, digits)


def noise_table(metric="accuracy", pairs=PAIRS):
    """Per pair: clean input and each SNR, plus the area under the curve over SNR."""
    s = summary()
    auc = pd.read_csv(tables_dir() / "auc_snr.csv").set_index(["model", "cond", "metric"])
    rows = []
    for m, c in pairs:
        row = {"Model": MODEL_NAMES[m], "Training": COND_NAMES[c], "clean": _cell(s, m, c, "clean", "none", metric)}
        for snr in ("20", "10", "5", "0", "-5"):
            row[f"{snr} dB".replace("-", "−")] = _cell(s, m, c, "noise", snr, metric)
        a = auc.loc[(m, c, metric)] if (m, c, metric) in auc.index else None
        row["AUC (−5 to 20 dB)"] = "–" if a is None else pct(a.auc_mean, a.auc_std)
        rows.append(row)
    return pd.DataFrame(rows)


def other_table(metric="accuracy", pairs=PAIRS):
    s = summary()
    cols = [("reverb", "short"), ("reverb", "medium"), ("reverb", "long"), ("clip", "0.5"), ("clip", "0.3"),
            ("clip", "0.15"), ("clip", "0.08"), ("overlap", "5"), ("overlap", "0"), ("overlap", "-5")]
    head = {"reverb": "rev", "clip": "clip", "overlap": "ovl"}
    rows = []
    for m, c in pairs:
        row = {"Model": MODEL_NAMES[m], "Training": COND_NAMES[c]}
        for kind, level in cols:
            row[f"{head[kind]} {level}".replace("-", "−")] = _cell(s, m, c, kind, level, metric)
        rows.append(row)
    return pd.DataFrame(rows)


def overlap_top3():
    s = summary()
    rows = []
    for m, c in PAIRS:
        row = {"Model": MODEL_NAMES[m], "Training": COND_NAMES[c]}
        for level in ("5", "0", "-5"):
            lv = level.replace("-", "−")
            row[f"top-1, {lv} dB"] = _cell(s, m, c, "overlap", level, "accuracy")
            row[f"top-3, {lv} dB"] = _cell(s, m, c, "overlap", level, "top3_recall")
        rows.append(row)
    return pd.DataFrame(rows)


def sanity():
    t = pd.read_csv(tables_dir() / "sanity_week3.csv").set_index("model")
    rows = []
    for m, name in MODEL_NAMES.items():
        r = t.loc[m]
        rows.append({"Model": name, "Validation (a)": pct(r.val_clean), "Validation (b)": pct(r.val_aug),
                     "Test (a)": pct(r.test_clean), "Test (b)": pct(r.test_aug), "Test (c)": pct(r.test_denoise),
                     "(b) − (a), test": signed(r.aug_minus_clean_test),
                     "(c) − (a), test": signed(r.denoise_minus_clean_test)})
    return pd.DataFrame(rows)


def stats(family="main"):
    t = pd.read_csv(tables_dir() / "stats.csv", dtype={"level": str})
    t = t[t.family == family]
    rows = []
    for _, r in t.iterrows():
        where = "clean input" if r.kind == "clean" else f"noise {r.level} dB".replace("-", "−")
        a = f"{r.model_a.upper()} {COND_NAMES[r.cond_a]}"
        b = f"{r.model_b.upper()} {COND_NAMES[r.cond_b]}"
        rows.append({"A": a, "B": b, "Test input": where, "Acc. A (%)": pct(r.acc_a), "Acc. B (%)": pct(r.acc_b),
                     "B − A (pts)": signed(r.diff_b_minus_a),
                     "Clips A only / B only": f"{r.only_a_correct} / {r.only_b_correct}",
                     "McNemar p": pval(r.p_mcnemar), "Holm p": pval(r.p_holm),
                     "Folds B better": f"{r.folds_b_better}/5", "Wilcoxon p (n = 5)": dec(r.p_wilcoxon_exact, 4)})
    return pd.DataFrame(rows)


def calibration(cells=(("clean", "none"), ("noise", "0"), ("noise", "-5")), pairs=PAIRS):
    c = pd.read_csv(results_dir() / "metrics" / "calibration.csv", dtype={"level": str})
    g = c.groupby(["model", "cond", "kind", "level"])[["T", "ece_before", "ece_after"]].mean()
    rows = []
    for m, cond in pairs:
        row = {"Model": MODEL_NAMES[m], "Training": COND_NAMES[cond],
               "T (mean of folds)": dec(g.loc[(m, cond, "clean", "none")]["T"], 2)}
        for kind, level in cells:
            r = g.loc[(m, cond, kind, level)]
            where = "clean" if kind == "clean" else f"{level} dB".replace("-", "−")
            row[f"ECE {where}: before → after"] = f"{r.ece_before:.3f} → {r.ece_after:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def false_alarms(pairs=PAIRS):
    f = pd.read_csv(tables_dir() / "false_alarm.csv", dtype={"level": str})
    f = f[f.tau == 0.5].set_index(["model", "cond", "kind", "level", "temperature_scaled"])
    rows = []
    for m, c in pairs:
        row = {"Model": MODEL_NAMES[m], "Training": COND_NAMES[c]}
        for kind, level, where in (("clean", "none", "clean"), ("noise", "0", "0 dB")):
            raw, cal = f.loc[(m, c, kind, level, False)], f.loc[(m, c, kind, level, True)]
            row[f"False alarms {where} (%)"] = f"{pct(raw.false_alarm_mean, digits=2)} → {pct(cal.false_alarm_mean, digits=2)}"
            row[f"Alert recall {where} (%)"] = f"{pct(raw.alert_recall_mean)} → {pct(cal.alert_recall_mean)}"
        rows.append(row)
    return pd.DataFrame(rows)


def real_world():
    t = pd.read_csv(tables_dir() / "real_world.csv")
    rows = []
    for _, r in t.iterrows():
        rows.append({"Model": MODEL_NAMES[r.model], "Training": COND_NAMES[r.cond],
                     "Accuracy (%)": pct(r.accuracy_mean, r.accuracy_std),
                     "Critical recall (%)": pct(r.critical_recall_mean, r.critical_recall_std),
                     "False alarms (%)": pct(r.false_alarm_rate_mean, r.false_alarm_rate_std)})
    return pd.DataFrame(rows)


def latency():
    t = pd.read_csv(tables_dir() / "latency.csv")
    names = {**MODEL_NAMES, "denoise": "Denoiser (spectral gating)"}
    return pd.DataFrame([{"Model": names[r.model], "Median (ms)": f"{r.median_ms:.1f}",
                          "IQR (ms)": f"{r.q25_ms:.1f}–{r.q75_ms:.1f}", "What is timed": r.what}
                         for _, r in t.iterrows()])


def control():
    """M2 schedule control: accuracy and critical recall of the three M2 runs on clean input, 0 and -5 dB."""
    s = summary()
    m2 = [("m2", c) for c in ("clean", "clean120", "aug") if ((s.model == "m2") & (s.cond == c)).any()]
    rows = []
    for m, c in m2:
        val = pd.read_csv(results_dir() / "metrics" / f"m2_{c}.csv").val_accuracy
        epochs = {"clean": 60, "clean120": 120, "aug": 120}[c]
        row = {"Run": COND_NAMES[c], "Epochs": str(epochs), "Validation (%)": pct(val.mean(), val.std())}
        for kind, level, where in (("clean", "none", "clean"), ("noise", "0", "0 dB"), ("noise", "-5", "−5 dB")):
            row[f"Accuracy {where} (%)"] = _cell(s, m, c, kind, level, sd=True)
        row["Critical recall 0 dB (%)"] = _cell(s, m, c, "noise", "0", "critical_recall", sd=True)
        rows.append(row)
    return pd.DataFrame(rows)


TABLES = {"clean_baselines": clean_baselines, "noise_accuracy": noise_table,
          "noise_critical_recall": lambda: noise_table("critical_recall"), "other_accuracy": other_table,
          "other_critical_recall": lambda: other_table("critical_recall"), "overlap_top3": overlap_top3,
          "sanity": sanity, "stats_main": stats, "stats_control": lambda: stats("m2_control"),
          "calibration": calibration, "false_alarms": false_alarms, "real_world": real_world,
          "latency": latency, "m2_control": control}


def to_markdown(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in TABLES.items():
        try:
            df = fn()
        except (FileNotFoundError, KeyError) as e:
            print(f"skip {name}: {e!r}")
            continue
        if df.empty:
            print(f"skip {name}: empty")
            continue
        (OUT / f"{name}.md").write_text(to_markdown(df), encoding="utf-8", newline="\n")
        print(f"-> report/tables/{name}.md ({len(df)} rows)")


if __name__ == "__main__":
    main()
