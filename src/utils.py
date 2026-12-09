"""Shared helpers: config, audio loading, paths."""
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    with open(path or ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir(cfg=None):
    cfg = cfg or load_config()
    d = Path(os.environ.get("DHH_DATA_DIR", cfg["data_dir"]))
    return d if d.is_absolute() else ROOT / d


def load_audio(path, sr=16000, start=0, frames=-1):
    """First channel, float32, resampled to `sr`. `start`/`frames` are in source samples."""
    x, native = sf.read(str(path), start=start, frames=frames, dtype="float32", always_2d=True)
    x = x[:, 0]
    if native != sr:
        g = np.gcd(native, sr)
        x = resample_poly(x, sr // g, native // g).astype(np.float32)
    return x


def fix_length(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def results_dir():
    """`results/`, or DHH_RESULTS_DIR (used for smoke tests so they do not touch real results)."""
    return Path(os.environ.get("DHH_RESULTS_DIR", ROOT / "results"))


def parse_folds(tokens):
    """['1-5'] or ['1', '3'] -> [1, 2, 3, 4, 5] / [1, 3]."""
    folds = []
    for t in tokens:
        lo, _, hi = str(t).partition("-")
        folds += range(int(lo), int(hi or lo) + 1)
    assert folds and set(folds) <= {1, 2, 3, 4, 5}, f"bad folds: {tokens}"
    return sorted(set(folds))
