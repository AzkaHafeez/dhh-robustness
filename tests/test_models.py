import numpy as np
import pytest
import torch

from src.models.cnn import CNN, CNNPredictor, WaveCNN
from src.models.panns_ft import PannsPredictor, PannsTransfer
from src.train.loop import fit
from src.train.train_svm import fit_svm
from src.train.train_yamnet_head import fit_head


def toy_features(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    return rng.standard_normal((n, 6)) + y[:, None], y


@pytest.mark.parametrize("fit_model", ["svm", "head"])
def test_scaler_and_classifier_ignore_test_rows(fit_model):
    X, y = toy_features()
    tr, va, te = np.arange(120), np.arange(120, 160), np.arange(160, 200)
    poisoned = X.copy()
    poisoned[te] = 1e6
    fitted = [fit_svm(Z, y, tr, va, 0) if fit_model == "svm" else fit_head(Z, y, tr, va, [0.1, 1.0])
              for Z in (X, poisoned)]
    (s1, c1), (s2, c2) = (f[:2] for f in fitted)
    assert np.array_equal(s1.mean_, s2.mean_)
    assert np.allclose(c1.predict_proba(s1.transform(X[va])), c2.predict_proba(s2.transform(X[va])))


def test_deep_predictors_return_log_softmax():
    wavs = (np.random.default_rng(0).standard_normal((2, 80000)) * 0.1).astype(np.float32)
    for predictor in (CNNPredictor(CNN()), PannsPredictor(PannsTransfer())):
        probs, logprobs = predictor.predict(wavs)
        assert probs.shape == logprobs.shape == (2, 50)
        assert np.allclose(np.exp(logprobs).sum(1), 1, atol=1e-5)
        assert np.allclose(np.exp(logprobs), probs, atol=1e-5)


@pytest.mark.parametrize("schedule", [None, "cosine"])
def test_loop_saves_loadable_checkpoint_and_resumes(tmp_path, schedule):
    wavs = (np.random.default_rng(0).standard_normal((12, 80000)) * 0.1).astype(np.float32)
    labels = np.arange(12) % 2
    kw = dict(lr=1e-3, patience=5, batch=4, seed=1, schedule=schedule, device="cpu", ckpt=tmp_path / "m.pt",
              last=tmp_path / "m.last", log=tmp_path / "log.csv", state_of=lambda m: m.cnn.state_dict())
    tr, va = np.arange(8), np.arange(8, 12)
    fit(WaveCNN(), wavs, labels, tr, va, epochs=1, **kw)
    val_lp, _ = fit(WaveCNN(), wavs, labels, tr, va, epochs=2, **kw)
    assert val_lp.shape == (4, 50)
    assert len((tmp_path / "log.csv").read_text().splitlines()) == 3   # header, epoch 1, resumed epoch 2
    assert torch.load(tmp_path / "m.last", weights_only=False)["epoch"] == 2
    lrs = [float(line.split(",")[-1]) for line in (tmp_path / "log.csv").read_text().splitlines()[1:]]
    assert lrs[1] < lrs[0] if schedule else lrs[1] == lrs[0]
    saved = CNNPredictor.load(tmp_path / "m.pt")
    assert np.allclose(saved.predict_logprob(wavs[va]), val_lp, atol=1e-4)
