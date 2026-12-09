"""One fold of a deep model: train, save checkpoint + validation predictions + metrics row."""
import numpy as np

from ..corrupt.augment import Augmenter
from ..data.esc50 import split_indices
from ..eval.io import save_preds, upsert_fold_row
from ..eval.metrics import summarise
from ..utils import results_dir
from .loop import fit, predict_logprobs


def run_fold(name, cond, fold, build_model, wavs, meta, critical, cfg, hp, *, workers=0, limit=None,
             state_of=lambda m: m.state_dict()):
    """`build_model(tr, seed)` returns a fresh waveform -> logits module. `limit` is for smoke tests."""
    out, seed = results_dir(), cfg["seed"] + fold
    labels = meta.target.to_numpy()
    tr, va, te = split_indices(meta, fold, cfg)
    if limit:
        tr, va, te = tr[:limit], va[:limit], te[:limit]
    tag = f"{name}_{cond}_f{fold}"
    model = build_model(tr, seed)
    augmenter = Augmenter(cfg, seed=seed) if cond == "aug" else None   # validation stays clean
    last = out / "checkpoints" / f"{tag}.last"
    val_lp, val_acc = fit(model, wavs, labels, tr, va, lr=hp["lr"], epochs=hp["epochs"],
                          patience=hp["patience"], batch=hp["batch"], schedule=hp.get("schedule"), seed=seed, augmenter=augmenter,
                          workers=workers, ckpt=out / "checkpoints" / f"{tag}.pt", last=last,
                          log=out / "logs" / f"{tag}.csv", state_of=state_of, tag=tag)
    save_preds(out / "val" / f"{tag}.npz", np.exp(val_lp), labels[va], meta.filename.to_numpy()[va], val_lp)
    probs = np.exp(predict_logprobs(model, wavs, te))
    row = {"fold": fold, "val_accuracy": val_acc, **summarise(probs, labels[te], critical, cfg["tau"])}
    upsert_fold_row(out / "metrics" / f"{name}_{cond}.csv", row)
    last.unlink()   # finished; the resumable state (optimiser included) is no longer needed
    print(row, flush=True)
    return row


def done(name, cond, fold):
    """A fold is complete when its validation file exists and no resumable state is left."""
    tag = f"{name}_{cond}_f{fold}"
    return ((results_dir() / "val" / f"{tag}.npz").exists()
            and (results_dir() / "checkpoints" / f"{tag}.pt").exists()
            and not (results_dir() / "checkpoints" / f"{tag}.last").exists())
