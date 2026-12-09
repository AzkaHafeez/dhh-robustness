"""Day-1 check for the pretrained PANNs CNN14 (D8): do the weights load, and do predictions make sense?

    python -m src.models.check_panns --ckpt "C:/Users/<you>/models/Cnn14_16k_mAP=0.438.pth"
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from .panns_ft import AUDIOSET_CLASSES, Cnn14_16k, load_pretrained, replace_head
from ..data.esc50 import load_esc50
from ..utils import ROOT

EXPECT = {   # ESC-50 class -> AudioSet label fragments that would count as sensible
    "siren": ["siren", "emergency vehicle", "ambulance", "police car", "fire engine"],
    "dog": ["dog", "bark", "bow-wow", "animal", "pets"],
    "clock_alarm": ["alarm", "beep", "buzzer", "clock", "bell"],
    "car_horn": ["car", "horn", "honk", "vehicle", "toot"],
    "crying_baby": ["baby cry", "crying", "infant", "baby"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DHH_PANNS_CKPT",
                    str(ROOT / "results" / "checkpoints" / "Cnn14_16k_mAP=0.438.pth")))
    args = ap.parse_args()

    labels = pd.read_csv(ROOT / "configs" / "audioset_class_labels.csv").display_name.tolist()
    assert len(labels) == AUDIOSET_CLASSES
    model, missing, unexpected = load_pretrained(args.ckpt)
    print(f"missing keys: {missing}\nunexpected keys: {unexpected}")
    ok = not missing and not unexpected

    wavs, meta = load_esc50()
    for cls, words in EXPECT.items():
        clips = meta[(meta.fold == 1) & (meta.category == cls)].index[:2]
        for i in clips:
            with torch.no_grad():
                out = model(torch.from_numpy(wavs[i:i + 1]))
            p = out["clipwise_output"][0].numpy()
            top = np.argsort(p)[::-1][:5]
            names = [labels[j] for j in top]
            hit = any(w in n.lower() for n in names for w in words)
            ok &= hit
            print(f"{'ok  ' if hit else 'FAIL'} {cls:12s} {meta.filename[i]}: "
                  + ", ".join(f"{labels[j]} {p[j]:.2f}" for j in top))
            assert out["embedding"].shape == (1, 2048)

    head = replace_head(model, 50)
    assert head(torch.from_numpy(wavs[:2]))["clipwise_output"].shape == (2, 50)
    print("\nPASS" if ok else "\nCHECK FAILED - see lines above")


if __name__ == "__main__":
    main()
