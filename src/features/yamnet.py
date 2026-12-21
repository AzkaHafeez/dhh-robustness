"""Frozen YAMNet embeddings for M3 (TensorFlow; run in its own Kaggle notebook).

    python -m src.features.yamnet --check                              # label sanity check (40 clips)
    python -m src.features.yamnet --clean                              # all 2000 clean clips
    python -m src.features.yamnet --folds 1-5 --kinds clean,noise      # the materialised test sets
    python -m src.features.yamnet --folds 1-5 --kinds all --source denoised
    python -m src.features.yamnet --augmented 3                        # offline augmented copies (M3 aug)
    python -m src.features.yamnet --real-world                         # third-party real-world clips
"""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data.esc50 import load_esc50
from ..data.manifest import conditions
from ..eval.io import save_npy
from ..eval.run_grid import feature_path, load_audio_set
from ..utils import parse_folds, results_dir

URL = "https://tfhub.dev/google/yamnet/1"
EXPECT = {"siren": ["siren", "emergency vehicle", "ambulance", "police", "fire engine"],
          "dog": ["dog", "bark", "bow-wow", "animal", "pets"],
          "clock_alarm": ["alarm", "beep", "buzzer", "clock", "bell"],
          "car_horn": ["car", "horn", "honk", "vehicle", "toot"],
          "crying_baby": ["crying", "baby", "infant"]}


@lru_cache(maxsize=1)
def load_yamnet():
    import tensorflow_hub as hub
    return hub.load(URL)


def embed(wavs):
    """(N, 80000) at 16 kHz in [-1, 1] -> (N, 1024): frame embeddings mean-pooled per clip."""
    model = load_yamnet()
    return np.stack([model(np.asarray(w, np.float32))[1].numpy().mean(axis=0) for w in wavs])


def check(min_rate=0.5):
    """Sensible AudioSet labels? All fold-1 clips of five classes (8 each): one odd recording does not
    decide it, while a wrong sample rate or broken input still fails every class."""
    model = load_yamnet()
    names = pd.read_csv(model.class_map_path().numpy().decode("utf-8")).display_name.tolist()
    wavs, meta = load_esc50()
    ok = True
    for cls, words in EXPECT.items():
        hits = []
        for i in meta[(meta.fold == 1) & (meta.category == cls)].index:
            scores = model(np.asarray(wavs[i], np.float32))[0].numpy().mean(axis=0)
            top = [names[j] for j in np.argsort(scores)[::-1][:5]]
            hits.append(any(w in n.lower() for n in top for w in words))
            if not hits[-1]:
                print(f"     miss {meta.filename[i]}: {', '.join(top)}")
        passed = np.mean(hits) >= min_rate
        ok &= passed
        print("ok  " if passed else "FAIL", f"{cls:12s} {sum(hits)}/{len(hits)} clips with a matching top-5 label")
    print("YAMNet PASS" if ok else "YAMNet CHECK FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--folds", nargs="+")
    ap.add_argument("--kinds", default="clean,noise", help='comma list, or "all"')
    ap.add_argument("--source", default="corrupted", choices=["corrupted", "denoised"])
    ap.add_argument("--augmented", type=int, metavar="K", help="the K offline augmented copies (condition b)")
    ap.add_argument("--real-world", action="store_true", help="the openly licensed third-party clips, plain and denoised")
    args = ap.parse_args()
    if args.check:
        check()
    if args.clean:
        wavs, _ = load_esc50()
        save_npy(results_dir() / "features" / "yamnet" / "clean.npy", embed(wavs))
        print("clean embeddings done", flush=True)
    if args.augmented:
        from ..corrupt.augment import load_copies
        for c, wavs in enumerate(load_copies(args.augmented)):
            path = results_dir() / "features" / "yamnet" / f"aug{c}.npy"
            if not path.exists():
                save_npy(path, embed(np.asarray(wavs, np.float32)))
            print(f"augmented copy {c} embeddings done", flush=True)
    if args.real_world:
        from ..eval.run_grid import real_world_feature_path, real_world_audio
        for source in ("corrupted", "denoised"):
            save_npy(real_world_feature_path("yamnet", source), embed(real_world_audio(source)))
            print(f"real-world embeddings ({source}) done", flush=True)
    for fold in parse_folds(args.folds) if args.folds else []:
        for kind, level in conditions(args.kinds.split(",")):
            path = feature_path("yamnet", args.source, fold, kind, level)
            if not path.exists():
                save_npy(path, embed(load_audio_set(args.source, fold, kind, level)))
            print(f"fold{fold} {kind}_{level}", flush=True)


if __name__ == "__main__":
    main()
