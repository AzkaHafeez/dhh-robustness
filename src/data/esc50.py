"""ESC-50 at 16 kHz with the official folds and a grouped validation split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..utils import data_dir, load_config


def load_meta():
    return pd.read_csv(data_dir() / "processed" / "esc50_index.csv")


def load_esc50():
    """(wavs (2000, 80000) float32, meta) in matching row order. Run prepare_data first."""
    return np.load(data_dir() / "processed" / "esc50_16k.npy"), load_meta()


def class_names(meta):
    return meta.drop_duplicates("target").sort_values("target").category.tolist()


def critical_ids(meta, cfg=None):
    names = class_names(meta)
    return [names.index(c) for c in (cfg or load_config())["critical_classes"]]


def split_indices(meta, test_fold, cfg=None):
    """(train, val, test) row indices. Val is ~10% of the 4 training folds, grouped by src_file."""
    cfg = cfg or load_config()
    test = np.where(meta.fold.to_numpy() == test_fold)[0]
    rest = np.where(meta.fold.to_numpy() != test_fold)[0]
    splitter = StratifiedGroupKFold(n_splits=round(1 / cfg["val_fraction"]), shuffle=True,
                                    random_state=cfg["seed"] + test_fold)
    tr, va = next(splitter.split(rest, meta.target.to_numpy()[rest], meta.src_file.to_numpy()[rest]))
    return rest[tr], rest[va], test
