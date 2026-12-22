"""Numbers for the slides, read from results/ (no value in the deck is typed by hand).

    python report/slides/slide_data.py     # -> report/build/slide_data.json, read by report/slides/build_deck.js
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.esc50 import class_names, load_meta  # noqa: E402
from src.eval.plots import per_class_recall  # noqa: E402

T, M = ROOT / "results" / "tables", ["m1", "m2", "m3", "m4"]
SNRS = ["20", "10", "5", "0", "-5"]


def collect():
    """-> every number the slides and the website show, as one dictionary."""
    s = pd.read_csv(T / "condition_summary.csv", dtype={"level": str}).set_index(["model", "cond", "kind", "level"])

    def acc(m, c, k, l, met="accuracy_mean"):
        return round(100 * float(s.loc[(m, c, k, l), met]), 1)

    out = {"snr_labels": ["clean", "20", "10", "5", "0", "−5"]}
    out["snr_clean"] = {m: [acc(m, "clean", "clean", "none")] + [acc(m, "clean", "noise", l) for l in SNRS] for m in M}
    for key, (kind, level, met) in {"noise0": ("noise", "0", "accuracy_mean"), "noiseM5": ("noise", "-5", "accuracy_mean"),
                                    "crit0": ("noise", "0", "critical_recall_mean"),
                                    "cleaninput": ("clean", "none", "accuracy_mean")}.items():
        out[key] = {c: [acc(m, c, kind, level, met) for m in M] for c in ["clean", "aug", "denoise"]}
    out["other"] = {m: [acc(m, "clean", "clean", "none"), acc(m, "clean", "reverb", "long"),
                        acc(m, "clean", "clip", "0.08"), acc(m, "clean", "overlap", "0")] for m in M}
    fa = pd.read_csv(T / "false_alarm.csv", dtype={"level": str})
    f = fa[(fa.tau.round(2) == 0.5) & (fa.kind == "noise") & (fa.level == "0") & (~fa.temperature_scaled)]
    out["alert0"] = {c: [round(100 * float(f[(f.model == m) & (f.cond == c)].alert_recall_mean.iloc[0]), 1) for m in M]
                     for c in ["clean", "aug"]}
    out["fa0"] = {c: [round(100 * float(f[(f.model == m) & (f.cond == c)].false_alarm_mean.iloc[0]), 2) for m in M]
                  for c in ["clean", "aug"]}
    rw = pd.read_csv(T / "real_world.csv").set_index(["model", "cond"])
    out["rw"] = {c: [round(100 * float(rw.loc[(m, c), "accuracy_mean"]), 1) for m in M] for c in ["clean", "aug", "denoise"]}
    out["lat"] = {r.model: round(float(r.median_ms), 1) for r in pd.read_csv(T / "latency.csv").itertuples()}
    auc = pd.read_csv(T / "auc_snr.csv")
    out["auc"] = {m: round(100 * float(auc.query("model == @m and cond == 'clean' and metric == 'accuracy'").auc_mean.iloc[0]), 1)
                  for m in M}
    cal = pd.read_csv(ROOT / "results" / "metrics" / "calibration.csv", dtype={"level": str})

    def ece(cond, col):
        return [round(float(cal[(cal.model == m) & (cal.cond == cond) & (cal.kind == "noise") & (cal.level == "0")][col].mean()), 3)
                for m in M]

    out["ece0"] = {f"{c}_{w}": ece(c, f"ece_{w}") for c in ["clean", "aug"] for w in ["before", "after"]}
    names = class_names(load_meta())
    cls = ["train", "rain", "sea_waves", "footsteps", "crow", "cat", "rooster", "door_wood_knock", "clock_alarm", "siren"]
    ids = [names.index(c) for c in cls]
    preds = ROOT / "results" / "preds"
    a = per_class_recall(preds, "m4", "clean", ids, [("clean", "none")]).ravel()
    b = per_class_recall(preds, "m4", "denoise", ids, [("clean", "none")]).ravel()
    out["perclass"] = [[c.replace("_", " "), round(100 * float(x)), round(100 * float(y))] for c, x, y in zip(cls, a, b)]
    ctl = pd.read_csv(T / "stats.csv")
    out["has_control"] = bool((ctl.family == "m2_control").any())
    return out


def main():
    dest = ROOT / "report" / "build"
    dest.mkdir(exist_ok=True)
    (dest / "slide_data.json").write_text(json.dumps(collect(), indent=1), encoding="utf-8")
    print("-> report/build/slide_data.json")


if __name__ == "__main__":
    main()
