"""Train the logistic-regression head on cached frozen embeddings (K2.2). CPU only.

    python -m src.train.train_yamnet_head                    # M3 (YAMNet), condition (a)
    python -m src.train.train_yamnet_head --cond aug         # M3, condition (b): clean + 3 augmented copies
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
from .augmented import feature_copies, stack_augmented

MODEL_NAME = {"yamnet": "m3", "panns": "m4frozen"}


def fit_head(Xtr, ytr, Xva, yva, Cs, max_iter=2000):
    """Scaler and classifier see training rows only; C is picked on (clean) validation (ties: smallest C)."""
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xva = scaler.transform(Xtr), scaler.transform(Xva)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=max_iter).fit(Xtr, ytr)
        acc = float(clf.score(Xva, yva))
        if best is None or acc > best[3]:
            best = (scaler, clf, C, acc)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="yamnet", choices=list(MODEL_NAME))
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    ap.add_argument("--cond", default="clean", choices=["clean", "aug"])
    args = ap.parse_args()
    cfg, meta, out = load_config(), load_meta(), results_dir()
    y, critical = meta.target.to_numpy(), critical_ids(meta, cfg)
    X = np.load(out / "features" / args.features / "clean.npy")
    assert len(X) == len(meta), X.shape
    tag = f"{MODEL_NAME[args.features]}_{args.cond}"
    copies = feature_copies(out, args.features) if args.cond == "aug" else []

    for fold in parse_folds(args.folds):
        tr, va, te = split_indices(meta, fold, cfg)
        Xtr, ytr = stack_augmented(X, copies, tr, y)
        scaler, clf, C, val_acc = fit_head(Xtr, ytr, X[va], y[va], cfg["head"]["C"], cfg["head"]["max_iter"])
        model = HeadPredictor(scaler, clf, args.features, tag)
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        model.save(out / "checkpoints" / f"{tag}_f{fold}.joblib")
        pv, lv = model.predict_features(X[va])
        save_preds(out / "val" / f"{tag}_f{fold}.npz", pv, y[va], meta.filename[va], lv)
        row = {"fold": fold, "C": C, "val_accuracy": val_acc,
               **summarise(model.predict_features(X[te])[0], y[te], critical, cfg["tau"])}
        if copies:
            row = {"fold": fold, "n_train": len(ytr), **{k: v for k, v in row.items() if k != "fold"}}
        upsert_fold_row(out / "metrics" / f"{tag}.csv", row)
        print(row, flush=True)

    df = pd.read_csv(out / "metrics" / f"{tag}.csv")
    print(df[["val_accuracy", "accuracy", "macro_f1", "critical_recall", "false_alarm_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
