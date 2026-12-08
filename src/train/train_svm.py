"""Train M1 on clean audio over the 5 official folds (T4).

    python -m src.train.train_svm
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..data.esc50 import critical_ids, load_esc50, split_indices
from ..eval.io import save_preds
from ..eval.metrics import summarise
from ..features.mfcc import mfcc_features
from ..models.svm import SVMPredictor
from ..utils import ROOT, load_config

C_GRID = [1, 10, 100]
GAMMA_GRID = ["scale", 0.01, 0.001]


def main():
    cfg = load_config()
    wavs, meta = load_esc50()
    y = meta.target.to_numpy()
    critical = critical_ids(meta, cfg)

    cache = ROOT / "results" / "features" / "mfcc_clean.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = mfcc_features(wavs, cfg)
        np.save(cache, X)

    rows = []
    for fold in range(1, 6):
        tr, va, te = split_indices(meta, fold, cfg)
        scaler = StandardScaler().fit(X[tr])             # training data only
        Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
        scores = {(C, g): SVC(C=C, gamma=g).fit(Xtr, y[tr]).score(Xva, y[va])
                  for C in C_GRID for g in GAMMA_GRID}
        (C, g), val_acc = max(scores.items(), key=lambda kv: kv[1])
        clf = SVC(C=C, gamma=g, probability=True, random_state=cfg["seed"]).fit(Xtr, y[tr])

        model = SVMPredictor(scaler, clf)
        model.save(ROOT / "results" / "checkpoints" / f"m1_clean_f{fold}.joblib")
        pv, pt = model.proba_from_features(X[va]), model.proba_from_features(X[te])
        save_preds(ROOT / "results" / "val" / f"m1_clean_f{fold}.npz", pv, y[va], meta.filename[va])
        save_preds(ROOT / "results" / "preds" / "m1_clean" / f"fold{fold}" / "clean_none.npz",
                   pt, y[te], meta.filename[te])
        row = {"fold": fold, "C": C, "gamma": g, "val_accuracy": val_acc,
               **summarise(pt, y[te], critical, cfg["tau"])}
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "metrics" / "m1_clean.csv", index=False)
    print(df[["accuracy", "macro_f1", "critical_recall", "false_alarm_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
