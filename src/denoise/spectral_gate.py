"""Condition (c): a spectral-gating denoiser (noisereduce) in front of the clean-trained models (T8).

Every materialised test set is denoised once and shared by all four models; nothing is retrained.

    python -m src.denoise.spectral_gate --folds 1-5 --kinds all --save-reference   # reference machine
    python -m src.denoise.spectral_gate --folds 1-5 --kinds all --verify           # anywhere else (Kaggle)
    python -m src.denoise.spectral_gate --listen       # 5 denoised alarms + before/after figure
    python -m src.denoise.spectral_gate --real-world   # the openly licensed third-party clips

Writes <data>/denoised/fold{k}/{kind}_{level}.npy: (400, 80000) float16 in manifest order.
"""
import argparse
import inspect

import numpy as np
import noisereduce
import pandas as pd
from joblib import Parallel, delayed

from ..corrupt.materialize import out_path, save_reference, stats, verify
from ..corrupt.noise import limit_peak
from ..data.manifest import conditions
from ..eval.io import save_npy
from ..utils import ROOT, data_dir, load_config, parse_folds

REFERENCE = ROOT / "results" / "logs" / "denoise_stats.csv"
PARAMS = {"stationary": False}   # everything else: noisereduce defaults (recorded by `settings()`)


def settings():
    """noisereduce version and every parameter actually used (the proposal fixes none of them)."""
    defaults = {k: p.default for k, p in inspect.signature(noisereduce.reduce_noise).parameters.items()
                if p.default is not inspect.Parameter.empty}
    from importlib.metadata import version
    return {"noisereduce": version("noisereduce"), **defaults, **PARAMS}


def denoise(wav, sr=16000):
    """One clip -> denoised clip of the same length, float32, |x| <= 1 (peak-limited like the mixtures)."""
    x = np.asarray(wav, np.float32)
    y = noisereduce.reduce_noise(y=x, sr=sr, **PARAMS)
    y = np.nan_to_num(np.asarray(y, np.float32)[:len(x)])
    assert len(y) == len(x)
    return limit_peak(y)


def denoise_set(wavs, sr=16000):
    return np.stack([denoise(w, sr) for w in np.asarray(wavs, np.float32)])


def denoise_one(fold, kind, level):
    path = out_path(fold, kind, level, "denoised")
    if path.exists():
        return 0
    src = out_path(fold, kind, level, "corrupted")
    if not src.exists():
        raise SystemExit(f"missing test audio {src}\nrun: python -m src.corrupt.materialize --kinds all")
    out = denoise_set(np.load(src).astype(np.float32))
    assert out.shape == (400, 80000) and np.isfinite(out).all() and np.abs(out).max() <= 1.0
    save_npy(path, out.astype(np.float16))
    return 1


def listen(cfg, fold=1, level="0"):
    """Five critical sounds at 0 dB SNR: noisy and denoised wavs, plus a log-mel figure for two of them."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf

    from ..data.esc50 import load_meta
    sr, lm = cfg["sample_rate"], cfg["logmel"]
    index = pd.read_csv(out_path(fold, "clean", "none").parent / "index.csv")
    category = dict(zip(load_meta().filename, load_meta().category))
    sets = {name: np.load(out_path(fold, kind, lvl, src)).astype(np.float32)
            for name, (kind, lvl, src) in {"clean": ("clean", "none", "corrupted"),
                                           "noisy": ("noise", level, "corrupted"),
                                           "denoised": ("noise", level, "denoised"),
                                           "clean denoised": ("clean", "none", "denoised")}.items()}
    samples = ROOT / "results" / "figures" / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    picked = []
    for cls in ["clock_alarm", "siren", "car_horn", "door_wood_knock", "crying_baby"]:
        i = int(np.flatnonzero(index.clip_id.map(category) == cls)[0])
        picked.append((cls, i))
        for name in ("noisy", "denoised"):
            sf.write(samples / f"denoise_{cls}_{name.replace(' ', '_')}_{level}dB.wav", sets[name][i], sr)

    rows = picked[:2]
    fig, axes = plt.subplots(len(rows), len(sets), figsize=(3.2 * len(sets), 2.6 * len(rows)), squeeze=False)
    for r, (cls, i) in enumerate(rows):
        for c, (name, x) in enumerate(sets.items()):
            mel = librosa.feature.melspectrogram(y=x[i], sr=sr, n_fft=lm["n_fft"], hop_length=lm["hop"],
                                                 n_mels=lm["n_mels"])
            librosa.display.specshow(librosa.power_to_db(mel, ref=1.0, top_db=None), sr=sr, hop_length=lm["hop"],
                                     ax=axes[r, c], vmin=-60, vmax=30, cmap="magma")
            title = name if name.startswith("clean") else f"{name} ({level} dB)"
            axes[r, c].set_title(f"{cls}: {title}", fontsize=9)
            axes[r, c].set(xlabel="", ylabel="")
    fig.tight_layout()
    out = ROOT / "results" / "figures" / "denoise_examples.png"
    fig.savefig(out, dpi=110)
    print("listening samples ->", samples, "\nfigure ->", out)


def real_world():
    src = data_dir() / "real_world" / "clips.npy"
    if not src.exists():
        raise SystemExit("run python -m src.data.real_world first")
    save_npy(src.with_name("clips_denoised.npy"), denoise_set(np.load(src)).astype(np.float16))
    print("->", src.with_name("clips_denoised.npy"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    ap.add_argument("--kinds", default="all")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--save-reference", action="store_true")
    ap.add_argument("--listen", action="store_true")
    ap.add_argument("--real-world", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    print("denoiser settings:", settings(), flush=True)
    if args.real_world:
        real_world()
        return
    if args.listen:
        listen(cfg)
        return

    jobs = [(f, k, v) for f in parse_folds(args.folds) for k, v in conditions(args.kinds.split(","))]
    made = sum(Parallel(n_jobs=args.jobs, verbose=5)(delayed(denoise_one)(*j) for j in jobs))
    print(f"{made} files written, {len(jobs) - made} already there -> {data_dir() / 'denoised'}")
    if args.verify or args.save_reference:
        table = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(stats)(*j, "denoised") for j in jobs))
        if args.verify:
            verify(table, REFERENCE)
        if args.save_reference:
            save_reference(table, REFERENCE)


if __name__ == "__main__":
    main()
