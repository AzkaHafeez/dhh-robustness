"""Pack everything the demo needs into demo/assets/, so it runs without data/ or results/ (K4.1).

    python demo/build_assets.py                 # -> demo/assets/ (about 20 MB)
    python demo/build_assets.py --space DIR     # also a self-contained folder to upload as a Hugging Face Space

Contents (all derived from files already in the project; nothing is retrained):
- m2_clean_f1.pt, m2_aug_f1.pt   the fold-1 M2 checkpoints (condition a and b)
- temps.json                     their temperatures, as fitted on validation (results/metrics/calibration.csv)
- classes.json                   the 50 ESC-50 class names in label order and the 7 critical classes
- rir_{short,medium,long}.wav    one measured SLR28 response per RT60 bin (the median-RT60 one of the bin)
- noise_{ENV}.wav                20 s of DEMAND channel 1 per environment, 16 kHz, 16-bit
- examples/*.wav                 5 s of five CC0 clips from real_world/ (the loudest window, as in the evaluation)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.data.esc50 import class_names, load_meta  # noqa: E402
from src.data.real_world import loudest_window  # noqa: E402
from src.eval.calibration import load_temperatures  # noqa: E402
from src.utils import data_dir, load_audio, load_config, results_dir  # noqa: E402

ASSETS = HERE / "assets"
SR, N = 16000, 80000
NOISE_SECONDS = 20
ENVIRONMENTS = ["DKITCHEN", "DLIVING", "DWASHING", "OHALLWAY", "OMEETING", "OOFFICE", "PSTATION", "SPSQUARE",
                "STRAFFIC"]
EXAMPLES = ["siren_01.wav", "car_horn_01.wav", "door_wood_knock_01.wav", "dog_01.wav", "keyboard_typing_01.wav"]
MODELS = ["m2_clean_f1", "m2_aug_f1"]      # CNN14 (325 MB) is read from results/checkpoints/ and never packed


def write_wav(path, x):
    sf.write(str(path), np.asarray(x, np.float32), SR, subtype="PCM_16")


def build():
    cfg = load_config()
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "examples").mkdir(exist_ok=True)

    temps = load_temperatures(results_dir() / "metrics" / "calibration.csv")
    for tag in MODELS:
        shutil.copy2(results_dir() / "checkpoints" / f"{tag}.pt", ASSETS / f"{tag}.pt")
    json.dump({tag: temps[("m2", tag.split("_")[1], 1)] for tag in MODELS}, open(ASSETS / "temps.json", "w"),
              indent=1)
    json.dump({"classes": class_names(load_meta()), "critical": cfg["critical_classes"], "tau": cfg["tau"]},
              open(ASSETS / "classes.json", "w"), indent=1)

    rirs = pd.read_csv(ROOT / "manifests" / "rir_test.csv").dropna(subset=["rt60_bin"])
    chosen = []
    for b in ("short", "medium", "long"):
        g = rirs[rirs.rt60_bin == b].sort_values("rt60")
        row = g.iloc[len(g) // 2]
        write_wav(ASSETS / f"rir_{b}.wav", load_audio(data_dir() / row.path, SR))
        chosen.append({"bin": b, "file": row.path, "rt60_s": round(float(row.rt60), 3)})

    demand = pd.read_csv(ROOT / "manifests" / "noise_test.csv").set_index("environment").path   # frozen test list
    for env in ENVIRONMENTS:
        path = data_dir() / demand[env]
        frames = sf.info(str(path)).frames
        start = int(np.random.default_rng(cfg["seed"]).integers(frames - NOISE_SECONDS * SR))
        write_wav(ASSETS / f"noise_{env}.wav", load_audio(path, SR, start=start, frames=NOISE_SECONDS * SR))

    sources = pd.read_csv(ROOT / "real_world" / "SOURCES.csv").set_index("file")
    examples = []
    for name in EXAMPLES:
        src = sources.loc[name]
        assert str(src.licence).startswith("CC0"), f"{name} is not CC0: {src.licence}"
        x = load_audio(ROOT / "real_world" / "clips" / name, SR)
        write_wav(ASSETS / "examples" / name, loudest_window(x, N))
        examples.append({"file": name, "title": src.title, "author": src.author, "source_url": src.source_url,
                         "licence": src.licence})
    json.dump({"rirs": chosen, "examples": examples, "demand_start_seed": cfg["seed"],
               "noise_seconds": NOISE_SECONDS}, open(ASSETS / "manifest.json", "w"), indent=1)
    size = sum(f.stat().st_size for f in ASSETS.rglob("*") if f.is_file())
    print(f"-> {ASSETS} ({size / 1e6:.1f} MB)")


def space(out):
    """The demo alone, without the website. A flat folder: app.py at the top, assets/, src/ (imports are lazy, so torch-free parts stay unused), configs/default.yaml."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("app.py", "ui.py", "spectrogram.py", "requirements.txt", "README.md", "ATTRIBUTION.md",
                 "static/css/tokens.css", "static/css/demo.css"):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, out / name)
    shutil.copytree(HERE / "static" / "fonts", out / "static" / "fonts")
    shutil.copytree(ASSETS, out / "assets")
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))   # a few hundred KB
    (out / "configs").mkdir()
    shutil.copy2(ROOT / "configs" / "default.yaml", out / "configs" / "default.yaml")
    print("-> Space folder", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", help="also write a self-contained Space folder here")
    args = ap.parse_args()
    build()
    if args.space:
        space(args.space)


if __name__ == "__main__":
    main()
