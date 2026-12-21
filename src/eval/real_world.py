"""Real-world check (A3.3): the 12 pairs on the openly licensed third-party clips, reported apart from ESC-50.

    python -m src.eval.real_world        # -> results/tables/real_world.csv

A sanity check, not a statistical result (about 25 clips). Each fold's checkpoint predicts every clip;
the table gives mean and SD over the 5 folds.
"""
import numpy as np
import pandas as pd

from ..data.esc50 import critical_ids, load_meta
from ..utils import load_config, results_dir
from .metrics import critical_recall, false_alarm_rate

MODELS, CONDS = ["m1", "m2", "m3", "m4"], ["clean", "aug", "denoise"]


def fold_scores(probs, y, critical, tau):
    pred, known = probs.argmax(1), y >= 0
    return {"accuracy": float((pred[known] == y[known]).mean()) if known.any() else np.nan,
            "critical_recall": critical_recall(y[known], pred[known], critical),
            "false_alarm_rate": false_alarm_rate(probs, y, critical, tau)}


def table(preds_dir, critical, tau, models=MODELS, conds=CONDS):
    rows = []
    for model in models:
        for cond in conds:
            files = sorted((preds_dir / f"{model}_{cond}").glob("fold*/real_world.npz"))
            if not files:
                continue
            scores = []
            for path in files:
                d = np.load(path)
                scores.append(fold_scores(d["probs"], d["y"], critical, tau))
            df, y = pd.DataFrame(scores), np.load(files[0])["y"]
            row = {"model": model, "cond": cond, "n_folds": len(files), "n_clips": len(y),
                   "n_esc50": int((y >= 0).sum()), "n_critical": int(np.isin(y, critical).sum())}
            for metric in df.columns:
                row[f"{metric}_mean"], row[f"{metric}_std"] = df[metric].mean(), df[metric].std()
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    t = table(results_dir() / "preds", critical_ids(load_meta(), cfg), cfg["tau"])
    if t.empty:
        raise SystemExit("no real-world predictions: run src.eval.run_grid --real-world first")
    out = results_dir() / "tables" / "real_world.csv"
    t.to_csv(out, index=False, lineterminator="\n", float_format="%.4f")
    print(t.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
