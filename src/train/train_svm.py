"""Train M1 over the 5 official folds (T4; augmented arm A3.1).

    python -m src.train.train_svm                 # condition (a): clean audio
    python -m src.train.train_svm --cond aug      # condition (b): clean + 3 augmented copies per clip

Test predictions are written by src.eval.run_grid, not here.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..data.esc50 import critical_ids, load_esc50, split_indices
from ..eval.io import save_npy, save_preds
from ..eval.metrics import summarise
from ..features.mfcc import mfcc_features
from ..models.svm import SVMPredictor
from ..utils import load_config, results_dir
from .augmented import N_COPIES, stack_augmented

C_GRID = [1, 10, 100]
GAMMA_GRID = ["scale", 0.01, 0.001]


def fit_svm(Xtr, ytr, Xva, yva, seed):
    """Scaler and SVM see training rows only; C and gamma are picked on (clean) validation."""
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xva = scaler.transform(Xtr), scaler.transform(Xva)
    scores = {(C, g): SVC(C=C, gamma=g).fit(Xtr, ytr).score(Xva, yva) for C in C_GRID for g in GAMMA_GRID}
    (C, g), val_acc = max(scores.items(), key=lambda kv: kv[1])
    clf = SVC(C=C, gamma=g, probability=True, random_state=seed).fit(Xtr, ytr)
    return scaler, clf, C, g, val_acc


def cached_mfcc(path, wavs, cfg):
    if path.exists():
        return np.load(path)
    X = mfcc_features(np.asarray(wavs, np.float32), cfg)
    save_npy(path, X)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="clean", choices=["clean", "aug"])
    args = ap.parse_args()
    cfg = load_config()
    wavs, meta = load_esc50()
    y = meta.target.to_numpy()
    critical = critical_ids(meta, cfg)

    out = results_dir()
    X = cached_mfcc(out / "features" / "mfcc" / "clean.npy", wavs, cfg)
    copies = []
    if args.cond == "aug":
        from ..corrupt.augment import load_copies
        copies = [cached_mfcc(out / "features" / "mfcc" / f"aug{c}.npy", a, cfg)
                  for c, a in enumerate(load_copies(N_COPIES, cfg))]

    rows = []
    for fold in range(1, 6):
        tr, va, te = split_indices(meta, fold, cfg)
        Xtr, ytr = stack_augmented(X, copies, tr, y)
        scaler, clf, C, g, val_acc = fit_svm(Xtr, ytr, X[va], y[va], cfg["seed"])
        tag = f"m1_{args.cond}"
        model = SVMPredictor(scaler, clf, name=tag)
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        model.save(out / "checkpoints" / f"{tag}_f{fold}.joblib")
        save_preds(out / "val" / f"{tag}_f{fold}.npz", model.proba_from_features(X[va]), y[va],
                   meta.filename[va])
        row = {"fold": fold, "n_train": len(ytr), "C": C, "gamma": g, "val_accuracy": val_acc,
               **summarise(model.proba_from_features(X[te]), y[te], critical, cfg["tau"])}
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics" / f"m1_{args.cond}.csv", index=False, lineterminator="\n")
    print(df[["val_accuracy", "accuracy", "macro_f1", "critical_recall", "false_alarm_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
