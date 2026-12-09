"""Saved prediction files (shared format for all models)."""
import os

import numpy as np
import pandas as pd

from ..utils import git_commit


def save_npy(path, array):
    """Atomic np.save: an interrupted run never leaves a half-written file that later runs would skip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def save_preds(path, probs, y, clip_id, logprobs=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if logprobs is None:
        logprobs = np.log(probs + 1e-12)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, probs=probs.astype(np.float32), logprobs=logprobs.astype(np.float32),
                        y=np.asarray(y), clip_id=np.asarray(clip_id, dtype=str), git_commit=git_commit())
    os.replace(tmp, path)


def upsert_fold_row(path, row):
    """Add or replace one fold's row in a per-model metrics CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old.fold != row["fold"]], df])
    df.sort_values("fold").to_csv(path, index=False, lineterminator="\n")
