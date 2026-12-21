"""CPU latency per clip (A4.2, O3). Protocol fixed in decisions.md (Week 4) before measuring.

    python -m src.eval.latency --models m1 m2 m4 denoise     # main environment (PyTorch)
    python -m src.eval.latency --models m3                    # TensorFlow environment (requirements-tf.txt)

One CPU thread, batch 1, 10 warm-up clips, then 100 timed clips from the fold-1 clean test set. A clip is timed
from the 5 s waveform to the 50 class probabilities, so feature extraction (MFCC, log-mel, YAMNet) is included.
The denoiser is timed on its own. Rows are added to (or replaced in) results/tables/latency.csv by model, so the
two environments can write to the same table; each row records the CPU and library versions it ran with.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_var] = "1"           # before numpy / torch / tensorflow are imported

import argparse
import platform
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

N_WARMUP, N_TIMED, CKPT_FOLD = 10, 100, 1
WHAT = {"m1": "MFCC (120-d) + SVM, scikit-learn", "m2": "log-mel + 4-block CNN, PyTorch",
        "m3": "YAMNet embedding + logistic regression, TensorFlow + scikit-learn",
        "m4": "PANNs CNN14 fine-tuned, PyTorch", "denoise": "noisereduce spectral gate (non-stationary)"}


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def lib_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def one_thread_torch():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:              # already set in this process
        pass


def build(model):
    """-> (function wav (80000,) -> probabilities (50,), the libraries it depends on)."""
    from ..eval.run_grid import checkpoint_path
    from ..utils import load_config
    cfg = load_config()
    if model == "m1":
        from ..features.mfcc import mfcc_vector
        from ..models.svm import SVMPredictor
        p = SVMPredictor.load(checkpoint_path("m1", "clean", CKPT_FOLD))
        return (lambda w: p.predict_features(mfcc_vector(w, cfg["sample_rate"], cfg["mfcc"])[None])[0][0],
                ["scikit-learn", "librosa"])
    if model == "m3":
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        from ..models.yamnet_head import HeadPredictor
        p = HeadPredictor.load(checkpoint_path("m3", "clean", CKPT_FOLD))
        return (lambda w: p.predict(w[None])[0][0]), ["tensorflow", "tensorflow-hub", "scikit-learn"]
    if model in ("m2", "m4"):
        one_thread_torch()
        from ..eval.run_grid import load_predictor
        p = load_predictor(model, "clean", CKPT_FOLD, device="cpu")
        return (lambda w: p.predict(w[None])[0][0]), ["torch", "torchaudio"]
    if model == "denoise":
        from ..denoise.spectral_gate import denoise
        return denoise, ["noisereduce"]
    raise ValueError(model)


def measure(fn, clips, n_warmup=N_WARMUP, n_timed=N_TIMED):
    """Warm up on clips [n_timed, n_timed + n_warmup), then time clips [0, n_timed) one at a time (ms)."""
    for w in clips[n_timed:n_timed + n_warmup]:
        fn(w)
    times = []
    for w in clips[:n_timed]:
        t0 = time.perf_counter()
        fn(w)
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


def summary(times):
    q25, q50, q75 = np.percentile(times, [25, 50, 75])
    return {"median_ms": q50, "q25_ms": q25, "q75_ms": q75, "iqr_ms": q75 - q25, "mean_ms": times.mean(),
            "max_ms": times.max()}


def test_clips(n):
    from ..corrupt.materialize import out_path
    return np.load(out_path(CKPT_FOLD, "clean", "none"))[:n].astype(np.float32)


def upsert(path, rows):
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old.model.isin(df.model)], df])
    order = {m: i for i, m in enumerate(WHAT)}
    df = df.sort_values("model", key=lambda s: s.map(order))
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.2f")


def main():
    from ..utils import results_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=list(WHAT))
    args = ap.parse_args()
    clips = test_clips(N_WARMUP + N_TIMED)
    cpu = cpu_name()
    rows = []
    for model in args.models:
        fn, libs = build(model)
        out = fn(clips[0])
        if model != "denoise":
            assert out.shape == (50,) and abs(float(out.sum()) - 1) < 1e-3, out.shape
        times = measure(fn, clips)
        row = {"model": model, "what": WHAT[model], **summary(times), "n_warmup": N_WARMUP, "n_timed": len(times),
               "threads": 1, "batch": 1, "checkpoint": f"{model}_clean_f{CKPT_FOLD}" if model != "denoise" else "",
               "cpu": cpu, "python": platform.python_version(),
               "libraries": "; ".join(f"{lib} {lib_version(lib)}" for lib in ["numpy", *libs])}
        rows.append(row)
        print(f"{model}: median {row['median_ms']:.1f} ms, IQR {row['q25_ms']:.1f}-{row['q75_ms']:.1f} ms "
              f"({len(times)} clips, {cpu})", flush=True)
    path = results_dir() / "tables" / "latency.csv"
    upsert(path, rows)
    print("->", path)


if __name__ == "__main__":
    main()
