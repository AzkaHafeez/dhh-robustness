"""Frozen PANNs CNN14 embeddings (2048-d): the M4 fallback named in the proposal (D3).

    python -m src.features.panns --clean --pretrained path/to/Cnn14_16k_mAP=0.438.pth
"""
import argparse
import os
from functools import lru_cache

import numpy as np
import torch

from ..data.esc50 import load_esc50
from ..eval.io import save_npy
from ..models.panns_ft import load_pretrained
from ..utils import results_dir


def default_checkpoint():
    return os.environ.get("DHH_PANNS_CKPT", str(results_dir() / "checkpoints" / "Cnn14_16k_mAP=0.438.pth"))


@lru_cache(maxsize=1)
def load_model(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, missing, unexpected = load_pretrained(path, device)
    assert not missing and not unexpected, f"pretrained weights did not load: {missing} {unexpected}"
    return model, device


@torch.no_grad()
def embed(wavs, path=None, batch=16):
    model, device = load_model(path or default_checkpoint())
    return np.concatenate([
        model(torch.from_numpy(np.array(wavs[i:i + batch], np.float32)).to(device))["embedding"].cpu().numpy()
        for i in range(0, len(wavs), batch)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", required=True)
    ap.add_argument("--pretrained", default=default_checkpoint())
    args = ap.parse_args()
    wavs, _ = load_esc50()
    out = results_dir() / "features" / "panns" / "clean.npy"
    save_npy(out, embed(wavs, args.pretrained))
    print("clean PANNs embeddings ->", out)


if __name__ == "__main__":
    main()
