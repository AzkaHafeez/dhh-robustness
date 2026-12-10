"""Training-time augmentation for condition (b): simulated-RIR reverb, then MUSAN noise at SNR ~ U(0, 20) dB.

Only noise_train.csv and rir_train.csv are ever read; DEMAND and measured RIRs are test-only.

    python -m src.corrupt.augment --hist           # results/figures/augment_snr_hist.png
    python -m src.corrupt.augment --copies 3 --save-reference   # offline copies for M1 / M3 -> <data>/augmented/
    python -m src.corrupt.augment --copies 3 --verify           # elsewhere (Kaggle): same copies?
"""
import argparse

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .noise import add_noise_snr, rms
from .reverb import add_reverb
from ..eval.io import save_npy
from ..utils import ROOT, data_dir, load_audio, load_config, results_dir

NOISE_PREFIXES = ("musan/", "processed/babble/")
RIR_PREFIXES = ("slr28/simulated_rirs/",)


def train_sources():
    noise = pd.read_csv(ROOT / "manifests" / "noise_train.csv").path.tolist()
    rirs = pd.read_csv(ROOT / "manifests" / "rir_train.csv").path.tolist()
    return noise, rirs


def noise_segment(path, length, rng, sr):
    """A random `length`-sample segment; files shorter than that are repeated, not zero-padded."""
    frames = sf.info(str(path)).frames
    start = int(rng.integers(frames - length + 1)) if frames > length else 0
    x = load_audio(path, sr, start=start, frames=min(frames, length))
    return np.tile(x, length // len(x) + 1)[:length] if len(x) < length else x


class Augmenter:
    """Holds a seeded pool of training noise and RIRs in memory, so augmentation is cheap per clip."""

    def __init__(self, cfg=None, seed=None, root=None, noise_paths=None, rir_paths=None,
                 noise_pool=None, rir_pool=None):
        cfg = cfg or load_config()
        a = cfg["augment"]
        self.p_noise, self.p_rev, self.snr = a["p_noise"], a["p_rev"], a["snr_db"]
        root, sr = root or data_dir(cfg), cfg["sample_rate"]
        if noise_paths is None or rir_paths is None:
            listed_noise, listed_rirs = train_sources()
            noise_paths = noise_paths if noise_paths is not None else listed_noise
            rir_paths = rir_paths if rir_paths is not None else listed_rirs
        for paths, allowed in ((noise_paths, NOISE_PREFIXES), (rir_paths, RIR_PREFIXES)):
            leaked = [p for p in paths if not p.startswith(allowed)]
            if leaked:
                raise ValueError(f"not a training source: {leaked[0]}")

        rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
        self.noise, self.rirs = [], []
        for i in rng.permutation(len(noise_paths))[:noise_pool or a["noise_pool"]]:
            seg = noise_segment(root / noise_paths[i], cfg["clip_len"], rng, sr)
            if rms(seg) > 1e-4:
                self.noise.append((noise_paths[i], seg))
        for i in rng.permutation(len(rir_paths))[:rir_pool or a["rir_pool"]]:
            h = load_audio(root / rir_paths[i], sr)
            if np.any(h):
                self.rirs.append((rir_paths[i], h))
        assert self.noise and self.rirs, "empty augmentation pool"

    def __call__(self, wav, rng):
        """-> (augmented wav, info). All randomness comes from `rng`."""
        x = np.asarray(wav, np.float32).copy()
        info = {"snr_db": None, "noise_path": None, "rir_path": None}
        if rng.random() < self.p_rev:
            info["rir_path"], h = self.rirs[rng.integers(len(self.rirs))]
            x = add_reverb(x, h).astype(np.float32)
        if rng.random() < self.p_noise and np.any(x):
            info["noise_path"], seg = self.noise[rng.integers(len(self.noise))]
            info["snr_db"] = float(rng.uniform(*self.snr))
            x = add_noise_snr(x, np.roll(seg, rng.integers(len(seg))), info["snr_db"])
        return x, info


class WavDataset(torch.utils.data.Dataset):
    """Waveforms for the training loop, augmented on the fly when an Augmenter is given.

    The augmentation of a clip depends only on (seed, epoch, clip), not on the worker that loads it.
    """

    def __init__(self, wavs, labels, indices, augmenter=None, seed=0):
        self.wavs, self.labels, self.indices = wavs, labels, np.asarray(indices)
        self.augmenter, self.seed, self.epoch = augmenter, seed, 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        x = np.array(self.wavs[j], np.float32)
        if self.augmenter is not None:
            x, _ = self.augmenter(x, np.random.default_rng([self.seed, self.epoch, j]))
        return torch.from_numpy(x), int(self.labels[j])


REFERENCE = ROOT / "results" / "logs" / "augment_stats.csv"


def copy_path(c, cfg=None):
    return data_dir(cfg) / "augmented" / f"esc50_aug{c}.npy"


def load_copies(k, cfg=None):
    """[(2000, 80000) float16 array per copy], rows in esc50_index order."""
    return [np.load(copy_path(c, cfg), mmap_mode="r") for c in range(k)]


def write_copies(k, cfg):
    """K augmented copies of every clip (offline arm for M1 and M3). A fold trains only on the copies of
    its own training rows; validation stays clean. Existing copies are kept."""
    from ..data.esc50 import load_esc50
    wavs, meta = load_esc50()
    for c in range(k):
        path = copy_path(c, cfg)
        if path.exists():
            print(f"copy {c} already there: {path}")
            continue
        seed = cfg["seed"] + 100 + c
        augmenter = Augmenter(cfg, seed=seed)
        results = [augmenter(w, np.random.default_rng([seed, i])) for i, w in enumerate(wavs)]
        save_npy(path, np.stack([x for x, _ in results]).astype(np.float16))
        pd.DataFrame([info for _, info in results]).assign(clip_id=meta.filename).to_csv(
            path.with_suffix(".csv"), index=False, lineterminator="\n")
        print(f"copy {c} -> {path}", flush=True)


def copy_stats(k, cfg):
    from .materialize import array_stats
    return pd.DataFrame([{"copy": c, **array_stats(np.load(copy_path(c, cfg)))} for c in range(k)])


def snr_histogram(cfg, n=2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..data.esc50 import load_esc50
    wavs, _ = load_esc50()
    augmenter = Augmenter(cfg)
    infos = [augmenter(wavs[i % len(wavs)], np.random.default_rng([cfg["seed"], i]))[1] for i in range(n)]
    snrs = [i["snr_db"] for i in infos if i["snr_db"] is not None]
    reverbed = sum(i["rir_path"] is not None for i in infos)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(snrs, bins=20, range=tuple(cfg["augment"]["snr_db"]), color="#2a78d6", edgecolor="white", linewidth=1.5)
    ax.set_xlabel("target SNR (dB)")
    ax.set_ylabel("clips")
    ax.set_title(f"Augmentation: {len(snrs)} of {n} draws got noise, {reverbed} got reverb\n"
                 f"SNR range {min(snrs):.1f} to {max(snrs):.1f} dB", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = results_dir() / "figures" / "augment_snr_hist.png"
    fig.savefig(out, dpi=150)
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int)
    ap.add_argument("--hist", action="store_true")
    ap.add_argument("--verify", action="store_true", help="compare the copies with the reference statistics")
    ap.add_argument("--save-reference", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if args.hist:
        snr_histogram(cfg)
    if args.copies:
        write_copies(args.copies, cfg)
        if args.verify or args.save_reference:
            from .materialize import save_reference, verify
            table = copy_stats(args.copies, cfg)
            if args.verify:
                verify(table, REFERENCE, keys=("copy",))
            if args.save_reference:
                save_reference(table, REFERENCE, keys=("copy",))


if __name__ == "__main__":
    main()
