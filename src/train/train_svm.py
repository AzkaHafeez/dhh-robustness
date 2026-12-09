"""Train M1 on clean audio over the 5 official folds (T4).

    python -m src.train.train_svm

Test predictions are written by src.eval.run_grid, not here.
"""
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

C_GRID = [1, 10, 100]
GAMMA_GRID = ["scale", 0.01, 0.001]


def fit_svm(X, y, tr, va, seed):
    """Scaler and SVM see training rows only; C and gamma are picked on validation."""
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
    scores = {(C, g): SVC(C=C, gamma=g).fit(Xtr, y[tr]).score(Xva, y[va]) for C in C_GRID for g in GAMMA_GRID}
    (C, g), val_acc = max(scores.items(), key=lambda kv: kv[1])
    clf = SVC(C=C, gamma=g, probability=True, random_state=seed).fit(Xtr, y[tr])
    return scaler, clf, C, g, val_acc


def main():
    cfg = load_config()
    wavs, meta = load_esc50()
    y = meta.target.to_numpy()
    critical = critical_ids(meta, cfg)

    out = results_dir()
    cache = out / "features" / "mfcc" / "clean.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = mfcc_features(wavs, cfg)
        save_npy(cache, X)

    rows = []
    for fold in range(1, 6):
        tr, va, te = split_indices(meta, fold, cfg)
        scaler, clf, C, g, val_acc = fit_svm(X, y, tr, va, cfg["seed"])
        model = SVMPredictor(scaler, clf)
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        model.save(out / "checkpoints" / f"m1_clean_f{fold}.joblib")
        save_preds(out / "val" / f"m1_clean_f{fold}.npz", model.proba_from_features(X[va]), y[va],
                   meta.filename[va])
        row = {"fold": fold, "C": C, "gamma": g, "val_accuracy": val_acc,
               **summarise(model.proba_from_features(X[te]), y[te], critical, cfg["tau"])}
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics" / "m1_clean.csv", index=False, lineterminator="\n")
    print(df[["accuracy", "macro_f1", "critical_recall", "false_alarm_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
