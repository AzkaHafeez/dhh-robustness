"""Prepare data (T2): resample ESC-50 to 16 kHz, build babble, write noise and RIR lists.

    python -m src.data.prepare_data
"""
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from ..corrupt.noise import limit_peak, rms
from ..corrupt.reverb import estimate_rt60
from ..utils import ROOT, data_dir, fix_length, load_audio, load_config


def rel(path, root):
    return path.relative_to(root).as_posix()


def write_list(df, name):
    df.to_csv(ROOT / "manifests" / name, index=False, lineterminator="\n")
    print(f"{name}: {len(df)} entries")


def prepare_esc50(cfg, root):
    meta = pd.read_csv(root / "esc50" / "meta" / "esc50.csv")
    wavs = Parallel(n_jobs=-1)(
        delayed(load_audio)(root / "esc50" / "audio" / f, cfg["sample_rate"]) for f in meta.filename)
    wavs = np.stack([limit_peak(fix_length(w, cfg["clip_len"])) for w in wavs])
    out = root / "processed"
    out.mkdir(exist_ok=True)
    np.save(out / "esc50_16k.npy", wavs)
    meta.to_csv(out / "esc50_index.csv", index=False)
    print("ESC-50:", wavs.shape)


def build_babble(cfg, root):
    speech = sorted((root / "musan" / "speech").rglob("*.wav"))
    if not speech:
        print("WARNING: no musan/speech files, skipping babble")
        return []
    c, sr = cfg["babble"], cfg["sample_rate"]
    n = c["seconds"] * sr
    rng = np.random.default_rng(cfg["seed"])
    out = root / "processed" / "babble"
    out.mkdir(parents=True, exist_ok=True)
    frames = [sf.info(str(p)).frames for p in speech]
    paths = []
    for i in range(c["n_files"]):
        mix = np.zeros(n, np.float32)
        k = rng.integers(c["talkers"][0], c["talkers"][1] + 1)
        for j in rng.choice(len(speech), size=k, replace=False):
            start = int(rng.integers(max(frames[j] - n, 1)))
            seg = fix_length(load_audio(speech[j], sr, start=start, frames=n), n)
            if rms(seg) > 0:
                mix += (seg * (0.05 / rms(seg))).astype(np.float32)
        path = out / f"babble_{i:03d}.wav"
        sf.write(path, limit_peak(mix), sr)
        paths.append(path)
    return paths


def noise_lists(cfg, root):
    train = [{"path": rel(p, root), "type": t}
             for t in ("noise", "music") for p in sorted((root / "musan" / t).rglob("*.wav"))]
    train += [{"path": rel(p, root), "type": "babble"} for p in build_babble(cfg, root)]
    write_list(pd.DataFrame(train), "noise_train.csv")
    test = [{"path": rel(p, root), "environment": p.parent.name}
            for p in sorted((root / "demand").rglob("ch01.wav"), key=lambda p: p.parent.name)]
    write_list(pd.DataFrame(test), "noise_test.csv")


def read_rir_list(path):
    """SLR28 rir_list lines end with 'RIRS_NOISES/<relative path>'."""
    return ["slr28/" + line.split()[-1].split("RIRS_NOISES/")[1]
            for line in path.read_text().splitlines() if line.strip()]


def rir_lists(cfg, root):
    rng = np.random.default_rng(cfg["seed"])
    train = []
    for r in ("smallroom", "mediumroom", "largeroom"):    # 20,000 per size is far more than needed
        paths = read_rir_list(root / "slr28" / "simulated_rirs" / r / "rir_list")
        keep = rng.choice(len(paths), size=cfg["rir_train_per_size"], replace=False)
        train += [paths[i] for i in sorted(keep)]
    write_list(pd.DataFrame({"path": train}), "rir_train.csv")

    test = read_rir_list(root / "slr28" / "real_rirs_isotropic_noises" / "rir_list")
    sr = cfg["sample_rate"]
    rt = Parallel(n_jobs=-1)(delayed(lambda p: estimate_rt60(load_audio(root / p, sr), sr))(p) for p in test)
    df = pd.DataFrame({"path": test, "rt60": np.round(rt, 3)})
    b = cfg["rt60_bins"]
    n_all = len(df)
    df = df[df.rt60 >= b["min"]].copy()     # drops anechoic / unfittable responses
    df["rt60_bin"] = np.where(df.rt60 < b["short_max"], "short",
                              np.where(df.rt60 <= b["medium_max"], "medium", "long"))
    print(f"measured RIRs: kept {len(df)}/{n_all}", df.rt60_bin.value_counts().to_dict())
    write_list(df, "rir_test.csv")


def main():
    cfg = load_config()
    root = data_dir(cfg)
    prepare_esc50(cfg, root)
    noise_lists(cfg, root)
    rir_lists(cfg, root)


if __name__ == "__main__":
    main()
