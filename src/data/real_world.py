"""Openly licensed third-party real-world clips (D9): wav files + labels.csv -> one 16 kHz array like the test sets.

    python -m src.data.real_world

Put recordings in real_world/clips/ and describe each in real_world/labels.csv:
    file,category,room,noise,notes
    knock_01.wav,door_wood_knock,SEECS lab 2,ceiling fans and talking,
`category` is an ESC-50 class name (see data/processed/esc50_index.csv). Anything else (e.g. doorbell)
is kept with label -1: it can only count as a false alarm, never as a hit (D9).

Writes <data>/real_world/clips.npy (N, 80000) float32 and index.csv (file, category, label, critical, ...).
"""
import numpy as np
import pandas as pd

from .esc50 import class_names, load_meta
from ..eval.io import save_npy
from ..utils import ROOT, data_dir, load_audio, load_config

CLIPS = ROOT / "real_world" / "clips"
LABELS = ROOT / "real_world" / "labels.csv"
COLUMNS = ["file", "category", "room", "noise", "notes"]


def loudest_window(x, n, hop=1600):
    """The n-sample window with the most energy (recordings are usually longer than 5 s); pad if shorter."""
    if len(x) <= n:
        return np.pad(x, (0, n - len(x)))
    energy = np.concatenate([[0.0], np.cumsum(np.square(x, dtype=np.float64))])
    starts = np.arange(0, len(x) - n + 1, hop)
    best = starts[np.argmax(energy[starts + n] - energy[starts])]
    return x[best:best + n]


def prepare(clips_dir=CLIPS, labels_path=LABELS, cfg=None):
    cfg = cfg or load_config()
    labels = pd.read_csv(labels_path, dtype=str).fillna("")
    assert list(labels.columns[:len(COLUMNS)]) == COLUMNS, f"labels.csv columns must start with {COLUMNS}"
    if labels.empty:
        raise SystemExit(f"{labels_path} has no rows yet: add clips to {clips_dir} and label them")
    missing = [f for f in labels.file if not (clips_dir / f).is_file()]
    assert not missing, f"listed in labels.csv but not in {clips_dir}: {missing}"
    unlabelled = sorted({p.name for p in clips_dir.glob("*.wav")} - set(labels.file))
    if unlabelled:
        print("warning: not in labels.csv, ignored:", unlabelled)

    names = class_names(load_meta())
    critical = set(cfg["critical_classes"])
    labels["label"] = [names.index(c) if c in names else -1 for c in labels.category]
    labels["critical"] = labels.category.isin(critical)
    other = sorted(set(labels.category[labels.label < 0]))
    if other:
        print(f"not ESC-50 classes (false-alarm check only): {other}")

    sr, n = cfg["sample_rate"], cfg["clip_len"]
    wavs = []
    for f in labels.file:
        x = load_audio(clips_dir / f, sr)
        peak = np.abs(x).max()
        assert peak > 0, f"{f} is silent"
        wavs.append(loudest_window(x / peak if peak > 1 else x, n).astype(np.float32))
    out = data_dir(cfg) / "real_world"
    save_npy(out / "clips.npy", np.stack(wavs))
    labels.to_csv(out / "index.csv", index=False, lineterminator="\n")
    known = labels[labels.label >= 0]
    print(f"{len(labels)} clips ({len(known)} ESC-50, {int(labels.critical.sum())} critical) -> {out}")
    print(known.category.value_counts().to_string())
    return labels


if __name__ == "__main__":
    prepare()
