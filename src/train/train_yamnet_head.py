"""Train the logistic-regression head on cached frozen embeddings (K2.2). CPU only.

    python -m src.train.train_yamnet_head                    # M3 (YAMNet)
    python -m src.train.train_yamnet_head --features panns   # frozen-PANNs fallback for M4
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..data.esc50 import critical_ids, load_meta, split_indices
from ..eval.io import save_preds, upsert_fold_row
from ..eval.metrics import summarise
from ..models.yamnet_head import HeadPredictor
from ..utils import load_config, parse_folds, results_dir

MODEL_NAME = {"yamnet": "m3", "panns": "m4frozen"}


def fit_head(X, y, tr, va, Cs, max_iter=2000):
    """Scaler and classifier see training rows only; C is picked on validation (ties: smallest C)."""
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=max_iter).fit(Xtr, y[tr])
        acc = float(clf.score(Xva, y[va]))
        if best is None or acc > best[3]:
            best = (scaler, clf, C, acc)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="yamnet", choices=list(MODEL_NAME))
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    args = ap.parse_args()
    cfg, meta, out = load_config(), load_meta(), results_dir()
    y, critical = meta.target.to_numpy(), critical_ids(meta, cfg)
    X = np.load(out / "features" / args.features / "clean.npy")
    assert len(X) == len(meta), X.shape
    name = MODEL_NAME[args.features]

    for fold in parse_folds(args.folds):
        tr, va, te = split_indices(meta, fold, cfg)
        scaler, clf, C, val_acc = fit_head(X, y, tr, va, cfg["head"]["C"], cfg["head"]["max_iter"])
        model = HeadPredictor(scaler, clf, args.features, f"{name}_clean")
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        model.save(out / "checkpoints" / f"{name}_clean_f{fold}.joblib")
        pv, lv = model.predict_features(X[va])
        save_preds(out / "val" / f"{name}_clean_f{fold}.npz", pv, y[va], meta.filename[va], lv)
        row = {"fold": fold, "C": C, "val_accuracy": val_acc,
               **summarise(model.predict_features(X[te])[0], y[te], critical, cfg["tau"])}
        upsert_fold_row(out / "metrics" / f"{name}_clean.csv", row)
        print(row, flush=True)

    df = pd.read_csv(out / "metrics" / f"{name}_clean.csv")
    print(df[["accuracy", "macro_f1", "critical_recall", "false_alarm_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
