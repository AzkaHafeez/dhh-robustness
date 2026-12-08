"""Write the frozen test manifests: one row per (clip, kind, level) for each fold.

Pairing: a clip keeps the same noise segment across all SNR levels and the same interferer
across all overlap levels, so only the level changes along each curve.

    python -m src.corrupt.build_manifests [--force]
"""
import argparse

import numpy as np
import pandas as pd
import soundfile as sf

from ..utils import ROOT, data_dir, load_config

COLUMNS = ["clip_id", "fold", "label", "kind", "level", "noise_path", "noise_offset",
           "rir_path", "interferer_id", "seed"]


def build_fold(fold, meta, noise_test, rir_test, cfg):
    seed = cfg["seed"] + fold
    rng = np.random.default_rng(seed)
    test = meta[meta.fold == fold].sort_values("filename")
    rirs = {b: sorted(rir_test[rir_test.rt60_bin == b].path) for b in cfg["grid"]["reverb"]}
    rows = []
    for clip in test.itertuples():
        base = {"clip_id": clip.filename, "fold": fold, "label": clip.target, "seed": seed}
        noise = noise_test.iloc[rng.integers(len(noise_test))]
        offset = int(rng.integers(noise.n_samples - cfg["clip_len"]))
        others = test[test.target != clip.target].filename.to_numpy()
        interferer = others[rng.integers(len(others))]

        rows.append({**base, "kind": "clean", "level": "none"})
        for level in cfg["grid"]["noise"]:
            rows.append({**base, "kind": "noise", "level": level,
                         "noise_path": noise.path, "noise_offset": offset})
        for level in cfg["grid"]["reverb"]:
            rir = rirs[level][rng.integers(len(rirs[level]))]
            rows.append({**base, "kind": "reverb", "level": level, "rir_path": rir})
        for level in cfg["grid"]["clip"]:
            rows.append({**base, "kind": "clip", "level": level})
        for level in cfg["grid"]["overlap"]:
            rows.append({**base, "kind": "overlap", "level": level, "interferer_id": interferer})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["noise_offset"] = df["noise_offset"].astype("Int64")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite frozen manifests")
    args = ap.parse_args()
    cfg = load_config()
    out = ROOT / "manifests"
    existing = list(out.glob("test_manifest_fold*.csv"))
    if existing and not args.force:
        raise SystemExit("Test manifests already exist and are frozen. Use --force to rebuild.")

    meta = pd.read_csv(data_dir(cfg) / "esc50" / "meta" / "esc50.csv")
    noise_test = pd.read_csv(out / "noise_test.csv")
    noise_test["n_samples"] = [sf.info(str(data_dir(cfg) / p)).frames for p in noise_test.path]
    rir_test = pd.read_csv(out / "rir_test.csv")
    for fold in range(1, 6):
        df = build_fold(fold, meta, noise_test, rir_test, cfg)
        df.to_csv(out / f"test_manifest_fold{fold}.csv", index=False, lineterminator="\n")
        print(f"fold {fold}: {len(df)} rows")


if __name__ == "__main__":
    main()
