"""Saved prediction files (shared format for all models)."""
import numpy as np

from ..utils import git_commit


def save_preds(path, probs, y, clip_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probs=probs.astype(np.float32), logprobs=np.log(probs + 1e-12).astype(np.float32),
                        y=np.asarray(y), clip_id=np.asarray(clip_id, dtype=str), git_commit=git_commit())
