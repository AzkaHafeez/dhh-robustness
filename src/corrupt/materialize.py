"""Generate the corrupted test sets once from the frozen manifests (A2.2).

    python -m src.corrupt.materialize --folds 1-5 --kinds all       # all 16 conditions (about 5 GB)
    python -m src.corrupt.materialize ... --save-reference   # on the reference machine
    python -m src.corrupt.materialize ... --verify           # anywhere else (e.g. Kaggle)

Writes <data>/corrupted/fold{k}/{kind}_{level}.npy: (400, 80000) float16 in manifest order, plus index.csv.
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import apply
from .assets import Assets
from ..data.esc50 import load_meta
from ..data.manifest import condition_rows, conditions, load_manifest
from ..eval.io import save_npy
from ..utils import ROOT, data_dir, parse_folds

REFERENCE = ROOT / "results" / "logs" / "materialize_stats.csv"


def out_path(fold, kind, level, source="corrupted"):
    return data_dir() / source / f"fold{fold}" / f"{kind}_{level}.npy"


def materialize_one(fold, kind, level):
    path = out_path(fold, kind, level)
    if path.exists():
        return 0
    wavs = np.load(data_dir() / "processed" / "esc50_16k.npy", mmap_mode="r")
    clips = {name: wavs[i] for i, name in enumerate(load_meta().filename)}
    assets = Assets(clips)
    rows = condition_rows(load_manifest(fold), kind, level)
    out = np.stack([apply(clips[r["clip_id"]], r, assets) for r in rows.to_dict("records")])
    assert out.shape == (400, 80000) and np.isfinite(out).all() and np.abs(out).max() <= 1.0
    save_npy(path, out.astype(np.float16))
    return 1


def array_stats(x):
    x = np.asarray(x, np.float32)
    return {"mean_abs": float(np.abs(x).mean()), "rms": float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))),
            "max": float(np.abs(x).max())}


def stats(fold, kind, level, source="corrupted"):
    return {"fold": fold, "kind": kind, "level": level, **array_stats(np.load(out_path(fold, kind, level, source)))}


def write_index(fold):
    rows = condition_rows(load_manifest(fold), "clean", "none")
    rows[["clip_id", "label"]].to_csv(out_path(fold, "clean", "none").parent / "index.csv",
                                      index=False, lineterminator="\n")


def verify(table, reference=REFERENCE, keys=("fold", "kind", "level")):
    """Audio generated here matches the statistics saved on the reference machine (same code, same data)."""
    keys = list(keys)
    ref = pd.read_csv(reference, dtype={"level": str})
    both = table.merge(ref, on=keys, suffixes=("", "_ref"), how="left")
    assert not both.rms_ref.isna().any(), f"some files have no reference statistics in {reference.name}"
    for col in ("mean_abs", "rms", "max"):
        bad = both[~np.isclose(both[col], both[col + "_ref"], rtol=2e-3, atol=1e-4)]
        assert bad.empty, f"{col} differs from the reference:\n{bad}"
    print(f"verified: {len(both)} files match {reference.name}")


def save_reference(table, reference, keys=("fold", "kind", "level")):
    """Write (or extend) a reference-statistics file; rows for files not in `table` are kept."""
    keys = list(keys)
    if reference.exists():
        old = pd.read_csv(reference, dtype={"level": str})
        merged = old.merge(table[keys], on=keys, how="left", indicator=True)
        table = pd.concat([old[(merged["_merge"] == "left_only").to_numpy()], table])
    table.to_csv(reference, index=False, lineterminator="\n")
    print("reference statistics ->", reference)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    ap.add_argument("--kinds", default="clean,noise")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--save-reference", action="store_true")
    args = ap.parse_args()

    folds, conds = parse_folds(args.folds), conditions(args.kinds.split(","))
    jobs = [(f, k, v) for f in folds for k, v in conds]
    made = sum(Parallel(n_jobs=args.jobs)(delayed(materialize_one)(*j) for j in jobs))
    for f in folds:
        (data_dir() / "corrupted" / f"fold{f}").mkdir(parents=True, exist_ok=True)
        write_index(f)
    print(f"{made} files written, {len(jobs) - made} already there -> {data_dir() / 'corrupted'}")

    if args.verify or args.save_reference:
        table = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(stats)(*j) for j in jobs))
        if args.verify:
            verify(table)
        if args.save_reference:
            save_reference(table, REFERENCE)


if __name__ == "__main__":
    main()
