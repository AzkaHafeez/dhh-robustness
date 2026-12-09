import numpy as np
import pandas as pd
import pytest

from src.utils import ROOT

M = ROOT / "manifests"


def test_train_and_test_corpora_are_disjoint():
    if not (M / "test_manifest_fold5.csv").exists():
        pytest.skip("manifests not built")
    noise_train, rir_train = set(pd.read_csv(M / "noise_train.csv").path), set(pd.read_csv(M / "rir_train.csv").path)
    assert all(p.startswith(("musan/", "processed/babble/")) for p in noise_train)
    assert all(p.startswith("slr28/simulated_rirs/") for p in rir_train)
    for fold in range(1, 6):
        man = pd.read_csv(M / f"test_manifest_fold{fold}.csv", dtype={"level": str})
        assert len(man) == 6400 and (man.fold == fold).all()
        noise, rir = man.noise_path.dropna(), man.rir_path.dropna()
        assert noise.str.startswith("demand/").all() and not set(noise) & noise_train
        assert rir.str.startswith("slr28/real_rirs").all() and not set(rir) & rir_train
        labels = dict(zip(man.clip_id, man.label))
        for r in man[man.kind == "overlap"].itertuples():
            assert r.interferer_id in labels, "interferer must come from the same fold"
            assert labels[r.interferer_id] != r.label


def test_validation_files_never_contain_test_fold_clips():
    """Temperature is fitted on these files (D1), so they must not touch the test fold."""
    files = sorted((ROOT / "results" / "val").glob("*_f*.npz"))
    if not files:
        pytest.skip("no validation predictions yet")
    folds = {f: set(pd.read_csv(M / f"test_manifest_fold{f}.csv", usecols=["clip_id"]).clip_id)
             for f in range(1, 6)}
    for path in files:
        fold = int(path.stem.rsplit("_f", 1)[1])
        assert not set(np.load(path)["clip_id"]) & folds[fold], path.name
