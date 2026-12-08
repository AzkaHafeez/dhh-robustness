"""Sanity checks on the prepared data. Run on every machine:  python -m src.data.check_data"""
import numpy as np
import pandas as pd
import soundfile as sf

from .esc50 import load_esc50
from ..utils import ROOT, data_dir, load_config


def main():
    cfg, root = load_config(), data_dir()
    wavs, meta = load_esc50()
    assert wavs.shape == (2000, cfg["clip_len"]), wavs.shape
    assert wavs.dtype == np.float32 and np.isfinite(wavs).all() and np.abs(wavs).max() <= 1
    assert (meta.fold.value_counts() == 400).all() and meta.fold.nunique() == 5
    assert (meta.target.value_counts() == 40).all() and meta.target.nunique() == 50
    # Four Freesound sources appear in two folds under *different* labels (hen/rooster, clock
    # tick/alarm). That is part of the official folds; the same source+class never spans folds.
    assert meta.groupby(["src_file", "target"]).fold.nunique().max() == 1
    assert set(cfg["critical_classes"]) <= set(meta.category)

    lists = {n: pd.read_csv(ROOT / "manifests" / f"{n}.csv")
             for n in ("noise_train", "noise_test", "rir_train", "rir_test")}
    for name, df in lists.items():
        assert len(df) > 0, f"{name} is empty"
        missing = [p for p in df.path if not (root / p).is_file()]
        assert not missing, f"{name}: {len(missing)} files missing, e.g. {missing[0]}"
    assert not set(lists["noise_train"].path) & set(lists["noise_test"].path)
    assert not set(lists["rir_train"].path) & set(lists["rir_test"].path)
    assert set(lists["rir_test"].rt60_bin) == set(cfg["grid"]["reverb"])
    for p in list(lists["noise_test"].path) + list(lists["noise_train"].path[::100]):
        assert sf.info(str(root / p)).samplerate == cfg["sample_rate"], p

    print("all data checks passed")
    for name, df in lists.items():
        print(f"  {name}: {len(df)}")
    print("  noise_train by type:", lists["noise_train"].type.value_counts().to_dict())
    print("  rir_test by bin:", lists["rir_test"].rt60_bin.value_counts().to_dict())


if __name__ == "__main__":
    main()
