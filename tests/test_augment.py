import numpy as np
import pandas as pd
import pytest

from src.corrupt.augment import Augmenter, WavDataset, train_sources
from src.corrupt.noise import active_rms, noise_gain, rms
from src.utils import ROOT, data_dir, load_config


@pytest.fixture(scope="module")
def augmenter():
    noise, rirs = train_sources()
    if not ((data_dir() / noise[0]).is_file() and (data_dir() / rirs[0]).is_file()):
        pytest.skip("training noise / RIRs not on this machine")
    return Augmenter(seed=1, noise_pool=40, rir_pool=20)


def clip(i):
    return (np.random.default_rng(i).standard_normal(80000) * 0.05).astype(np.float32)


def test_snrs_span_the_range_and_probabilities_hold(augmenter):
    infos = [augmenter(clip(0), np.random.default_rng(i))[1] for i in range(300)]
    snr = np.array([i["snr_db"] for i in infos if i["snr_db"] is not None])
    assert snr.min() >= 0 and snr.max() <= 20 and snr.min() < 2 and snr.max() > 18
    assert 0.72 < len(snr) / 300 < 0.88                                   # p_noise = 0.8
    assert 0.40 < np.mean([i["rir_path"] is not None for i in infos]) < 0.60   # p_rev = 0.5


def test_realised_snr_matches_target(augmenter, monkeypatch):
    monkeypatch.setattr(augmenter, "p_rev", 0.0)
    monkeypatch.setattr(augmenter, "p_noise", 1.0)
    for i in range(20):
        sig = clip(i)
        x, info = augmenter(sig, np.random.default_rng(i))
        assert np.abs(x).max() < 1.0                      # quiet signal: the peak limiter did not act
        added = x.astype(np.float64) - sig
        assert abs(20 * np.log10(active_rms(sig) / rms(added)) - info["snr_db"]) < 0.1


def test_same_seed_same_output(augmenter):
    a, ia = augmenter(clip(3), np.random.default_rng(7))
    b, ib = augmenter(clip(3), np.random.default_rng(7))
    assert np.array_equal(a, b) and ia == ib and a.dtype == np.float32


def test_dataset_changes_with_epoch(augmenter):
    ds = WavDataset(np.stack([clip(0), clip(1)]), [4, 5], [1], augmenter, seed=2)
    seen = []
    for epoch in range(6):
        ds.epoch = epoch
        x, y = ds[0]
        assert y == 5 and len(x) == 80000
        assert np.array_equal(x.numpy(), ds[0][0].numpy())
        seen.append(x.numpy())
    assert any(not np.array_equal(seen[0], s) for s in seen[1:])


def test_test_corpora_are_rejected():
    cfg = load_config()
    demand = pd.read_csv(ROOT / "manifests" / "noise_test.csv").path.tolist()
    measured = pd.read_csv(ROOT / "manifests" / "rir_test.csv").path.tolist()
    noise, rirs = train_sources()
    with pytest.raises(ValueError):
        Augmenter(cfg, noise_paths=demand, rir_paths=rirs)
    with pytest.raises(ValueError):
        Augmenter(cfg, noise_paths=noise, rir_paths=measured)
    assert not set(noise) & set(demand) and not set(rirs) & set(measured)
