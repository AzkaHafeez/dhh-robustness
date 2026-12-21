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


def test_augmented_copies_use_training_sources_only():
    """Offline copies for M1/M3 (condition b): MUSAN/babble noise and simulated RIRs only, never DEMAND or measured."""
    from src.utils import data_dir
    files = sorted((data_dir() / "augmented").glob("esc50_aug*.csv"))
    if not files:
        pytest.skip("augmented copies not written")
    noise_train, rir_train = set(pd.read_csv(M / "noise_train.csv").path), set(pd.read_csv(M / "rir_train.csv").path)
    for f in files:
        info = pd.read_csv(f)
        assert len(info) == 2000
        assert set(info.noise_path.dropna()) <= noise_train, f.name
        assert set(info.rir_path.dropna()) <= rir_train, f.name
        snr = info.snr_db.dropna()
        assert snr.between(0, 20).all()


def test_real_world_clips_are_not_esc50_source_recordings():
    """ESC-50 clips are cut from Freesound recordings (src_file = Freesound id); the real-world check must not reuse one."""
    from src.data.esc50 import load_meta
    sources = ROOT / "real_world" / "SOURCES.csv"
    try:
        meta = load_meta()
    except FileNotFoundError:
        pytest.skip("ESC-50 metadata not downloaded")
    ids = pd.read_csv(sources).source_url.str.extract(r"freesound\.org/s/(\d+)")[0]
    assert ids.notna().all(), "every real-world clip should have a Freesound id"
    esc = set(meta.src_file.astype(str).str.lstrip("0"))
    assert not set(ids) & esc
