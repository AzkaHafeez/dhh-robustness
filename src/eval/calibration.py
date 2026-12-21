"""Temperature scaling and expected calibration error (T10, RQ3).

The temperature is fitted on validation log-probs only (D1), never on the test fold.

    python -m src.eval.calibration     # -> results/metrics/calibration.csv, results/tables/temperatures.csv

One T per (model, condition, fold). The augmented models use their own (clean) validation set; the
denoise condition reuses the clean model's T, since it is the same model. M1's log-probs are the log of
its Platt-scaled probabilities.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

T_BOUNDS = (0.05, 20.0)


def nll(logprobs, y, T=1.0):
    lp = log_softmax(np.asarray(logprobs, np.float64) / T, axis=1)
    return float(-lp[np.arange(len(y)), np.asarray(y)].mean())


def fit_temperature(logprobs, y, bounds=T_BOUNDS):
    """T that minimises the NLL of softmax(logprobs / T)."""
    res = minimize_scalar(lambda T: nll(logprobs, y, T), bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature(logprobs, T):
    return softmax(np.asarray(logprobs, np.float64) / T, axis=1)


def reliability_curve(probs, y, n_bins=15):
    """Equal-width confidence bins -> (accuracy, mean confidence, count) per bin (NaN if empty)."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    which = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    count = np.bincount(which, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        acc = np.bincount(which, weights=correct, minlength=n_bins) / count
        mean_conf = np.bincount(which, weights=conf, minlength=n_bins) / count
    return acc, mean_conf, count


def ece(probs, y, n_bins=15):
    acc, conf, count = reliability_curve(probs, y, n_bins)
    used = count > 0
    return float(np.sum(count[used] * np.abs(acc[used] - conf[used])) / count.sum())


def checkpoint_cond(cond):
    """Which trained model, and so which validation file, a test condition uses."""
    return "clean" if cond == "denoise" else cond


def temperatures(val_dir, pairs):
    """{(model, cond, fold): (T, val NLL before, val NLL after)} for every (model, cond, fold) in pairs."""
    out = {}
    for model, cond, fold in sorted(set(pairs)):
        path = val_dir / f"{model}_{checkpoint_cond(cond)}_f{fold}.npz"
        if not path.exists():
            raise SystemExit(f"missing validation predictions {path}")
        d = np.load(path)
        T = fit_temperature(d["logprobs"], d["y"])
        out[(model, cond, fold)] = (T, nll(d["logprobs"], d["y"]), nll(d["logprobs"], d["y"], T))
    return out


def load_temperatures(calibration_csv):
    """{(model, cond, fold): T} at full precision, from calibration.csv (temperatures.csv is rounded for reading)."""
    t = pd.read_csv(calibration_csv, usecols=["model", "cond", "fold", "T"]).drop_duplicates(["model", "cond", "fold"])
    return {(m, c, int(f)): float(T) for m, c, f, T in zip(t.model, t.cond, t.fold, t["T"])}


def calibration_table(preds_dir, val_dir, critical, tau, n_bins=15):
    """Every test prediction file: ECE, NLL and false-alarm rate before and after temperature scaling."""
    from .metrics import false_alarm_rate
    files = [p for p in sorted(preds_dir.glob("*_*/fold*/*.npz"))
             if not p.name.endswith(".tmp.npz") and p.stem != "real_world"]
    keys = [(*p.parent.parent.name.rsplit("_", 1), int(p.parent.name[4:])) for p in files]
    temps = temperatures(val_dir, keys)
    rows = []
    for path, (model, cond, fold) in zip(files, keys):
        d = np.load(path)
        lp, y, probs = d["logprobs"], d["y"], d["probs"]
        T = temps[(model, cond, fold)][0]
        scaled = apply_temperature(lp, T)
        kind, level = path.stem.split("_", 1)
        rows.append({"model": model, "cond": cond, "fold": fold, "kind": kind, "level": level, "T": T,
                     "ece_before": ece(probs, y, n_bins), "ece_after": ece(scaled, y, n_bins),
                     "nll_before": nll(lp, y), "nll_after": nll(lp, y, T),
                     "false_alarm_before": false_alarm_rate(probs, y, critical, tau),
                     "false_alarm_after": false_alarm_rate(scaled, y, critical, tau)})
    temp_rows = [{"model": m, "cond": c, "fold": f, "T": t, "val_nll_before": b, "val_nll_after": a}
                 for (m, c, f), (t, b, a) in sorted(temps.items())]
    return pd.DataFrame(rows), pd.DataFrame(temp_rows)


def main():
    from ..data.esc50 import critical_ids, load_meta
    from ..utils import load_config, results_dir
    cfg = load_config()
    table, temps = calibration_table(results_dir() / "preds", results_dir() / "val",
                                     critical_ids(load_meta(), cfg), cfg["tau"])
    assert len(table), "no prediction files found"
    table.to_csv(results_dir() / "metrics" / "calibration.csv", index=False, lineterminator="\n")
    temps.to_csv(results_dir() / "tables" / "temperatures.csv", index=False, lineterminator="\n",
                 float_format="%.4f")
    summary = (table.groupby(["model", "cond"])[["T", "ece_before", "ece_after", "false_alarm_before",
                                                 "false_alarm_after"]].mean())
    print(f"calibration.csv: {len(table)} prediction files")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
