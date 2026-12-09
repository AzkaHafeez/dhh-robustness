import numpy as np
import pytest

from src.corrupt.materialize import out_path
from src.eval.check_preds import check
from src.eval.metrics import clean_baselines, collect
from src.eval.run_grid import run
from src.models.base import Predictor


class Constant(Predictor):
    def _proba(self, wavs):
        p = np.full((len(wavs), 50), 0.002)
        p[:, 3] = 0.902
        return p


def test_skip_and_regenerate(tmp_path, monkeypatch):
    if not out_path(1, "noise", "0").exists():
        pytest.skip("test sets not materialised")
    monkeypatch.setenv("DHH_RESULTS_DIR", str(tmp_path))
    args = (["m2"], "clean", [1], ["clean", "noise"])

    def load(*_):
        return Constant()

    assert run(*args, loader=load) == (6, 0)
    assert run(*args, loader=load) == (0, 6)
    (tmp_path / "preds" / "m2_clean" / "fold1" / "noise_0.npz").unlink()
    assert check(*args)[:2] == (5, 6)
    assert run(*args, loader=load) == (1, 5)
    ok, expected, problems, _ = check(*args)
    assert (ok, expected, problems) == (6, 6, [])

    table = collect(tmp_path / "preds", [3], 0.5)
    assert len(table) == 6 * 6 and set(table.level) == {"none", "20", "10", "5", "0", "-5"}
    acc = table[(table.kind == "clean") & (table.metric == "accuracy")].value.iloc[0]
    assert acc == pytest.approx(0.02)                    # one class of 50 always predicted
    assert clean_baselines(table).accuracy_mean.iloc[0] == pytest.approx(0.02)
