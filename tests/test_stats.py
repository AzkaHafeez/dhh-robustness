import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

from src.eval.io import save_preds
from src.eval.stats import (alert_rates, auc_over_snr, auc_table, compare, holm, mcnemar_exact,
                            planned_comparisons, wilcoxon_exact)


def test_mcnemar_known_value():
    # a right / b wrong on 1 clip, b right / a wrong on 9: exact two-sided p = 2 * P(X <= 1), X ~ Bin(10, 0.5)
    a = np.array([1] * 1 + [0] * 9 + [1] * 20, bool)
    b = np.array([0] * 1 + [1] * 9 + [1] * 20, bool)
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (1, 9)
    assert p == pytest.approx(2 * (1 + 10) / 2 ** 10)


def test_mcnemar_no_discordant_clips():
    x = np.array([1, 0, 1], bool)
    assert mcnemar_exact(x, x) == (0, 0, 1.0)


def test_holm():
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.03, 0.06, 0.06 (monotone), back in input order
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_wilcoxon_exact_matches_scipy_without_ties():
    x = np.array([0.70, 0.72, 0.68, 0.75, 0.71])
    y = x + np.array([0.03, -0.01, 0.05, 0.02, 0.04])
    p, n = wilcoxon_exact(x, y)
    assert n == 5
    assert p == pytest.approx(wilcoxon(y - x, method="exact").pvalue)


def test_wilcoxon_floor_with_five_folds():
    p, _ = wilcoxon_exact([0, 0, 0, 0, 0], [0.01, 0.02, 0.03, 0.04, 0.05])
    assert p == pytest.approx(0.0625)          # the smallest possible two-sided p with n = 5 (D7)
    p, n = wilcoxon_exact([0, 0, 0, 0, 0], [0.01, 0.01, 0.01, 0.01, 0.01])   # tied ranks: still exact
    assert p == pytest.approx(0.0625) and n == 5
    assert wilcoxon_exact([1, 2], [1, 2]) == (1.0, 0)


def test_auc_of_constant_and_linear_curves():
    assert auc_over_snr({s: 0.6 for s in (-5, 0, 5, 10, 20)}) == pytest.approx(0.6)
    # linear in SNR: the area mean equals the value at the midpoint of -5..20 dB
    assert auc_over_snr({s: 0.5 + 0.01 * s for s in (-5, 0, 5, 10, 20)}) == pytest.approx(0.5 + 0.01 * 7.5)


def test_auc_table_skips_clean_input():
    rows = [{"model": "m9", "cond": "clean", "fold": f, "kind": "noise", "level": str(s), "metric": "accuracy",
             "value": 0.4} for f in (1, 2) for s in (-5, 0, 5, 10, 20)]
    rows += [{"model": "m9", "cond": "clean", "fold": 1, "kind": "clean", "level": "none", "metric": "accuracy",
              "value": 1.0}]
    t = auc_table(pd.DataFrame(rows), metrics=("accuracy",))
    assert t.auc_mean.iloc[0] == pytest.approx(0.4) and t.n_folds.iloc[0] == 2


def test_alert_rates():
    critical = [0]
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.8, 0.2], [0.3, 0.7]])
    y = np.array([0, 0, 1, 1])        # two critical clips, two quiet ones
    fa, recall = alert_rates(probs, y, critical, tau=0.5)
    assert fa == pytest.approx(0.5)    # clip 3 fires as class 0 with p 0.8
    assert recall == pytest.approx(0.5)  # clip 1 fires correctly, clip 2 does not


def test_planned_family_has_28_tests():
    comps = planned_comparisons()
    assert len(comps) == 28 and len(set(comps)) == 28


def _write(tmp_path, name, probs, y, ids):
    save_preds(tmp_path / name / "fold1" / "noise_0.npz", probs, y, ids)


def test_compare_pairs_by_clip_and_refuses_unmatched_clips(tmp_path):
    y = np.array([0, 1, 1, 0])
    right = np.eye(2, dtype=np.float32)[y]
    wrong = np.eye(2, dtype=np.float32)[1 - y]
    _write(tmp_path, "m9_clean", np.stack([right[0], wrong[1], wrong[2], right[3]]), y, ["a", "b", "c", "d"])
    _write(tmp_path, "m9_aug", right, y, ["a", "b", "c", "d"])
    r = compare(tmp_path, ("m9", "clean"), ("m9", "aug"), "noise", "0", folds=[1])
    assert (r["acc_a"], r["acc_b"], r["only_a_correct"], r["only_b_correct"]) == (0.5, 1.0, 0, 2)
    _write(tmp_path, "m9_denoise", right, y, ["a", "b", "d", "c"])
    with pytest.raises(ValueError):
        compare(tmp_path, ("m9", "clean"), ("m9", "denoise"), "noise", "0", folds=[1])
