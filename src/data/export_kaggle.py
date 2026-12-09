"""Copy only the files the code needs into one folder to upload as a Kaggle dataset.

    python -m src.data.export_kaggle --out C:/Users/<you>/kaggle_upload/dhh-data
"""
import argparse
import shutil

import pandas as pd

from ..utils import ROOT, data_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = __import__("pathlib").Path(ap.parse_args().out)
    root = data_dir()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    files = ["esc50/meta/esc50.csv", "processed/esc50_16k.npy", "processed/esc50_index.csv"]
    for name in ("noise_train", "noise_test", "rir_train", "rir_test"):
        files += pd.read_csv(ROOT / "manifests" / f"{name}.csv").path.tolist()
    files = sorted(set(files))
    for rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{len(files)} files, {size / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
