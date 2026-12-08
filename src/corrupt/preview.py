"""Figure + listening samples: one clip at every corruption level.

    python -m src.corrupt.preview [--clip FILENAME]
"""
import argparse

import librosa
import librosa.display
import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import apply
from .assets import Assets
from ..data.esc50 import load_esc50
from ..utils import ROOT, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", help="ESC-50 filename in fold 1 (default: first siren)")
    args = ap.parse_args()
    cfg = load_config()
    wavs, meta = load_esc50()
    clips = dict(zip(meta.filename, wavs))
    name = args.clip or meta[(meta.fold == 1) & (meta.category == "siren")].filename.iloc[0]
    man = pd.read_csv(ROOT / "manifests" / "test_manifest_fold1.csv", dtype={"level": str})
    rows = man[man.clip_id == name].to_dict("records")
    assets = Assets(clips)

    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 1.5 * len(rows)))
    listen = ROOT / "results" / "figures" / "samples"
    listen.mkdir(parents=True, exist_ok=True)
    wanted = {("clean", "none"), ("noise", "-5"), ("reverb", "long"), ("clip", "0.08"), ("overlap", "0")}
    sr = cfg["sample_rate"]
    for (ax_w, ax_s), row in zip(axes, rows):
        x = apply(clips[name], row, assets)
        title = f"{row['kind']} {row['level']}"
        ax_w.plot(np.arange(len(x)) / sr, x, lw=0.4)
        ax_w.set_ylim(-1, 1)
        ax_w.set_title(title, fontsize=9)
        mel = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=cfg["logmel"]["n_fft"],
                                             hop_length=cfg["logmel"]["hop"], n_mels=cfg["logmel"]["n_mels"])
        librosa.display.specshow(librosa.power_to_db(mel, ref=1.0, top_db=None), sr=sr,
                                 hop_length=cfg["logmel"]["hop"], ax=ax_s, vmin=-60, vmax=30, cmap="magma")
        if (row["kind"], row["level"]) in wanted:
            sf.write(listen / f"{row['kind']}_{row['level']}.wav", x, sr)
    fig.tight_layout()
    out = ROOT / "results" / "figures" / "corruption_panel.png"
    fig.savefig(out, dpi=90)
    print("clip:", name, "->", out)


if __name__ == "__main__":
    main()
