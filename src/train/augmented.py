"""Offline augmentation arm (condition b) for the feature models M1 and M3. No torch imports here."""
import numpy as np

N_COPIES = 3   # augmented copies per training clip, shared by M1 and M3 (decisions.md, Week 3)


def stack_augmented(X_clean, X_copies, tr, y):
    """Training rows only: the clean features of `tr` plus every augmented copy of the same rows.

    Validation and test rows never enter, so copies of those clips are unused.
    """
    tr = np.asarray(tr)
    X = np.concatenate([X_clean[tr]] + [np.asarray(Xc)[tr] for Xc in X_copies])
    return X, np.tile(np.asarray(y)[tr], 1 + len(X_copies))


def feature_copies(results, key, k=N_COPIES):
    """Cached features of the augmented copies: results/features/{key}/aug{c}.npy."""
    paths = [results / "features" / key / f"aug{c}.npy" for c in range(k)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing augmented features {missing[0]}")
    return [np.load(p) for p in paths]
