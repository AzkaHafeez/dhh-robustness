"""Alert-focused metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from ..data.esc50 import critical_ids, load_meta
from ..utils import load_config, results_dir
from .calibration import ece


def accuracy(y, pred):
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0))


def per_class_recall(y, pred, labels):
    return recall_score(y, pred, labels=labels, average=None, zero_division=0)


def critical_recall(y, pred, critical):
    """Mean per-class recall over the critical classes present in y."""
    present = [c for c in critical if c in set(np.asarray(y).tolist())]
    return float(np.mean(per_class_recall(y, pred, present))) if present else float("nan")


def false_alarm_rate(probs, y, critical, tau=0.5):
    """Share of non-critical clips whose top-1 class is critical with probability >= tau."""
    probs, y = np.asarray(probs), np.asarray(y)
    quiet = ~np.isin(y, critical)
    if not quiet.any():
        return float("nan")
    top = probs[quiet].argmax(axis=1)
    fired = np.isin(top, critical) & (probs[quiet].max(axis=1) >= tau)
    return float(fired.mean())


def confusion(y, pred, n_classes=50):
    return confusion_matrix(y, pred, labels=np.arange(n_classes))


def top_k_recall(probs, y, k=3):
    top = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([t in row for t, row in zip(y, top)]))


def summarise(probs, y, critical, tau=0.5):
    pred = np.asarray(probs).argmax(axis=1)
    return {"accuracy": accuracy(y, pred), "macro_f1": macro_f1(y, pred),
            "critical_recall": critical_recall(y, pred, critical),
            "false_alarm_rate": false_alarm_rate(probs, y, critical, tau)}


def collect(preds_dir, critical, tau):
    """Every saved prediction file -> long table (model, cond, fold, kind, level, metric, value)."""
    rows = []
    for path in sorted(preds_dir.glob("*_*/fold*/*.npz")):
        if path.name.endswith(".tmp.npz") or path.stem == "real_world":
            continue
        model, cond = path.parent.parent.name.rsplit("_", 1)
        kind, level = path.stem.split("_", 1)
        d = np.load(path)
        probs, y = d["probs"], d["y"]
        values = {**summarise(probs, y, critical, tau), "top3_recall": top_k_recall(probs, y, 3),
                  "ece": ece(probs, y)}
        base = {"model": model, "cond": cond, "fold": int(path.parent.name[4:]), "kind": kind, "level": level}
        rows += [{**base, "metric": m, "value": v} for m, v in values.items()]
    return pd.DataFrame(rows, columns=["model", "cond", "fold", "kind", "level", "metric", "value"])


def clean_baselines(table):
    """Mean and SD over folds of the clean-training, clean-test results."""
    t = table[(table.cond == "clean") & (table.kind == "clean")]
    out = t.groupby(["model", "metric"]).value.agg(["mean", "std"]).unstack("metric")
    out.columns = [f"{metric}_{stat}" for stat, metric in out.columns]
    out.insert(0, "n_folds", t.groupby("model").fold.nunique())
    order = ["n_folds"] + [f"{m}_{s}" for m in ("accuracy", "macro_f1", "critical_recall",
                                                 "false_alarm_rate", "top3_recall", "ece")
                           for s in ("mean", "std")]
    return out[order].reset_index()


METRICS = ["accuracy", "macro_f1", "critical_recall", "false_alarm_rate", "top3_recall", "ece"]
PAIRS = [(m, c) for m in ("m1", "m2", "m3", "m4") for c in ("clean", "aug", "denoise")]


def completeness(table, pairs=PAIRS, folds=range(1, 6), n_metrics=len(METRICS)):
    """-> (expected rows, missing (model, cond, fold, kind, level) cells, cells with a NaN value)."""
    from ..data.manifest import conditions
    want = {(m, c, f, k, v) for m, c in pairs for f in folds for k, v in conditions(["all"])}
    t = table[[(m, c) in set(pairs) for m, c in zip(table.model, table.cond)]]
    cells = t.groupby(["model", "cond", "fold", "kind", "level"]).value
    have = {key for key, n in cells.count().items() if n == n_metrics}
    nan = sorted(key for key, n in cells.apply(lambda v: v.isna().sum()).items() if n)
    return len(want) * n_metrics, sorted(want - have), nan


def condition_summary(table):
    """Mean and SD over folds for every model x training condition x test condition."""
    out = table.groupby(["model", "cond", "kind", "level", "metric"]).value.agg(["mean", "std"]).unstack("metric")
    out.columns = [f"{metric}_{stat}" for stat, metric in out.columns]
    cols = [f"{m}_{s}" for m in METRICS for s in ("mean", "std") if f"{m}_{s}" in out.columns]
    return out[cols].reset_index()


def sanity(table, metrics_dir):
    """Week 3 sanity checks on clean test input: aug vs clean training, denoiser vs none (plus validation)."""
    t = table[(table.kind == "clean") & (table.metric == "accuracy")]
    acc = t.groupby(["model", "cond"]).value.mean().unstack("cond")
    rows = []
    for model in acc.index:
        row = {"model": model}
        for cond in ("clean", "aug", "denoise"):
            row[f"test_{cond}"] = acc.loc[model].get(cond, float("nan"))
        for cond in ("clean", "aug"):
            f = metrics_dir / f"{model}_{cond}.csv"
            row[f"val_{cond}"] = pd.read_csv(f).val_accuracy.mean() if f.exists() else float("nan")
        row["aug_minus_clean_test"] = row["test_aug"] - row["test_clean"]
        row["aug_minus_clean_val"] = row["val_aug"] - row["val_clean"]
        row["denoise_minus_clean_test"] = row["test_denoise"] - row["test_clean"]
        row["aug_within_3_points"] = abs(row["aug_minus_clean_test"]) <= 0.03
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    critical = critical_ids(load_meta(), cfg)
    table = collect(results_dir() / "preds", critical, cfg["tau"])
    assert len(table), "no prediction files found"
    for sub in ("metrics", "tables"):
        (results_dir() / sub).mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir() / "metrics" / "all_metrics.csv", index=False, lineterminator="\n")
    base = clean_baselines(table)
    base.to_csv(results_dir() / "tables" / "clean_baselines.csv", index=False, lineterminator="\n",
                float_format="%.4f")
    condition_summary(table).to_csv(results_dir() / "tables" / "condition_summary.csv", index=False,
                                    lineterminator="\n", float_format="%.4f")
    checks = sanity(table, results_dir() / "metrics")
    checks.to_csv(results_dir() / "tables" / "sanity_week3.csv", index=False, lineterminator="\n",
                  float_format="%.4f")
    print(f"all_metrics.csv: {len(table)} rows")
    print(base[["model", "n_folds", "accuracy_mean", "accuracy_std", "critical_recall_mean",
                "false_alarm_rate_mean"]].to_string(index=False))
    print("\nsanity (clean test input, mean accuracy over folds):")
    print(checks.round(4).to_string(index=False))
    expected, missing, nan = completeness(table)
    print(f"\ncompleteness: {expected - len(missing) * len(METRICS)}/{expected} metric rows for the 12 pairs; "
          f"{len(missing)} cells missing, {len(nan)} with NaN")
    for cell in (missing + nan)[:10]:
        print("  ", cell)


if __name__ == "__main__":
    main()
