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
    print(f"all_metrics.csv: {len(table)} rows")
    print(base[["model", "n_folds", "accuracy_mean", "accuracy_std", "critical_recall_mean",
                "false_alarm_rate_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
