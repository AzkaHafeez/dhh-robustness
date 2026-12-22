"""Everything the website shows, computed from the project's own files (nothing on the pages is typed by hand).

    python demo/build_assets.py          # first: models, noise, example clips
    python demo/build_site_data.py       # -> demo/static/data/{site,deck}.json and demo/static/audio/*.wav

Needs the full repository (results/preds, results/tables). The output is small and kept in git, so the landing page
and the presentation work on a fresh clone. Contents of site.json:
- summary   the numbers of the talk (report/slides/slide_data.py)
- clips     the 280 critical-sound test clips: caught ("1") or missed ("0") per model and noise level, pooled over the
            five folds. One string per level: 7 classes x 40 clips, class by class in the order of `classes`
- dog       the example bark (CC0) in street traffic: outline, energy in six frequency bands, and what each small CNN hears
Contents of deck.json, used by the presentation only:
- tiles     one ESC-50 clip of each critical sound as a small log-mel spectrogram (base64, one byte per pixel)
- damage    the bark after each kind of damage, as an outline
- counts    how many noise files, rooms and places the manifests list
- control   the equal-training check of the small CNN
"""
import base64
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import app  # noqa: E402  (demo/app.py: the same damage chain and models as the live demo)
from src.corrupt.noise import noise_gain  # noqa: E402
from src.eval.calibration import apply_temperature  # noqa: E402

LEVELS = {"clean": "clean_none", "20": "noise_20", "10": "noise_10", "5": "noise_5", "0": "noise_0", "-5": "noise_-5"}
RUNS = ["m2_clean", "m2_aug", "m4_clean", "m4_aug"]
EXAMPLE, PLACE = "dog_01.wav", "street traffic"
BANDS, STEPS, BINS = 6, 160, 400


def talk_numbers():
    spec = importlib.util.spec_from_file_location("slide_data", ROOT / "report" / "slides" / "slide_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.collect()


def caught(run, level):
    """-> (true class, clip id, caught or not) of every critical-sound clip."""
    files = [np.load(ROOT / "results" / "preds" / run / f"fold{k}" / f"{LEVELS[level]}.npz") for k in range(1, 6)]
    y, ids = (np.concatenate([f[k] for f in files]) for k in ("y", "clip_id"))
    pred = np.concatenate([f["probs"].argmax(1) for f in files])
    names, critical, _ = app.labels()
    keep = np.isin(y, [names.index(c) for c in critical])
    return y[keep], ids[keep], (pred == y)[keep]


def clip_grid():
    names, critical, _ = app.labels()
    hits, order = {}, None
    for run in RUNS:
        hits[run] = {}
        for level in LEVELS:
            y, ids, ok = caught(run, level)
            if order is None:
                order = ids
            assert list(ids) == list(order), "prediction files list the clips in different orders"
            hits[run][level] = ok
    # within a class, the clips the small clean-trained CNN holds on to longest come first
    strength = sum(h.astype(int) for h in hits["m2_clean"].values()) * 100 + sum(
        h.astype(int) for run in RUNS for h in hits[run].values())
    index = []
    for c in critical:
        rows = np.flatnonzero(y == names.index(c))
        assert len(rows) == 40, c
        index += list(rows[np.argsort(-strength[rows], kind="stable")])
    return {"classes": [c.replace("_wood", "").replace("_", " ") for c in critical], "per_class": 40,
            "caught": {run: {lv: "".join("1" if x else "0" for x in h[index]) for lv, h in by.items()}
                       for run, by in hits.items()}}, [str(order[i]) for i in index[::40]]


def outline(x):
    """Lowest and highest sample in each of BINS slices: the waveform as drawn."""
    parts = np.array_split(x, BINS)
    return [[round(float(p.min()), 3) for p in parts], [round(float(p.max()), 3) for p in parts]]


def bark_share(clean, level):
    """How far the bark itself is scaled down in the mixture (the mixer keeps the peak at or below 1)."""
    if level == "clean":
        return 1.0
    noise = app.demand_noise(app.ENVIRONMENTS[PLACE], 0)                # seed 0, as app.corrupt uses
    return round(1 / max(1.0, float(np.abs(clean + noise_gain(clean, noise, float(level)) * noise).max())), 4)


def bands(x):
    """Energy over time in BANDS frequency bands, 0 to 1 (-45 to 25 dB), low to high, smoothed over about 0.1 s."""
    import librosa
    from scipy.ndimage import gaussian_filter1d
    lm = app.CFG["logmel"]
    mel = librosa.feature.melspectrogram(y=x, sr=app.SR, n_fft=lm["n_fft"], hop_length=lm["hop"], n_mels=lm["n_mels"])
    out = []
    for block in np.array_split(mel, BANDS):
        db = gaussian_filter1d(librosa.power_to_db(block.mean(axis=0), top_db=None), 4)
        db = np.interp(np.linspace(0, len(db) - 1, STEPS), np.arange(len(db)), db)
        out.append([round(float(v), 3) for v in np.clip((db + 45) / 70, 0, 1)])
    return out


def example():
    names, critical, tau = app.labels()
    clean = app.to_clip(str(app.ASSETS / "examples" / EXAMPLE))
    audio = HERE / "static" / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    out = {"clip": EXAMPLE, "place": PLACE, "levels": {}}
    for level in LEVELS:
        x = clean if level == "clean" else app.corrupt(clean, PLACE, float(level))[0]
        heard = {}
        for run in ("m2_clean", "m2_aug"):
            model, T, tag = app.load_model(f"{run}_f1")
            assert tag == f"{run}_f1", f"missing checkpoint {run}_f1: run python demo/build_assets.py"
            p = apply_temperature(model.predict(x[None])[1], T)[0]
            i = int(p.argmax())
            heard[run] = {"label": names[i].replace("_", " "), "p": round(float(p[i]), 4),
                          "right": names[i] == "dog", "alert": bool(names[i] in critical and p[i] >= tau)}
        out["levels"][level] = {"outline": outline(x), "bark": bark_share(clean, level), "bands": bands(x), "heard": heard}
        if level in ("clean", "10", "0"):
            sf.write(str(audio / f"dog_{level}.wav"), x, app.SR, subtype="PCM_16")
    return out


def tile(x, rows=48, cols=120):
    """A log-mel spectrogram as rows x cols bytes, high frequencies first, 60 dB range below the clip's loudest point."""
    import librosa
    lm = app.CFG["logmel"]
    mel = librosa.feature.melspectrogram(y=x, sr=app.SR, n_fft=lm["n_fft"], hop_length=lm["hop"], n_mels=rows)
    db = librosa.power_to_db(np.stack([b.mean(axis=1) for b in np.array_split(mel, cols, axis=1)], axis=1), ref=np.max, top_db=60)
    return base64.b64encode(np.round((db[::-1] + 60) / 60 * 255).astype(np.uint8).tobytes()).decode()


def deck(tile_ids):
    from src.corrupt.overlap import overlap
    from src.data.esc50 import load_esc50
    wavs, meta = load_esc50()
    row = {f: i for i, f in enumerate(meta.filename)}
    _, critical, _ = app.labels()
    tiles = [{"name": c.replace("_wood", "").replace("_", " "), "clip": f, "rows": 48, "cols": 120,
              "pixels": tile(np.asarray(wavs[row[f]], np.float32))} for c, f in zip(critical, tile_ids)]

    bark = app.to_clip(str(app.ASSETS / "examples" / EXAMPLE))
    horn = app.to_clip(str(app.ASSETS / "examples" / "car_horn_01.wav"))
    damage = {"clean": bark, "noise": app.corrupt(bark, PLACE, 0)[0], "reverb": app.corrupt(bark, add_noise=False, reverb="long")[0],
              "clip": app.corrupt(bark, add_noise=False, clipping="0.08")[0], "overlap": overlap(bark, horn, 0)}

    manifest = {n: pd.read_csv(ROOT / "manifests" / f"{n}.csv") for n in ("noise_train", "noise_test", "rir_train", "rir_test")}
    counts = {k: int(v) for k, v in manifest["noise_train"]["type"].value_counts().items()}
    counts |= {"places": len(manifest["noise_test"]), "rooms_train": len(manifest["rir_train"]), "rooms_test": len(manifest["rir_test"])}

    tables = ROOT / "results" / "tables"
    s = pd.read_csv(tables / "condition_summary.csv", dtype={"level": str}).set_index(["model", "cond", "kind", "level"])
    inputs = {"clean": ("clean", "none"), "0": ("noise", "0"), "-5": ("noise", "-5")}
    control = {c: {k: round(100 * float(s.loc[("m2", c, *kl), "accuracy_mean"]), 1) for k, kl in inputs.items()}
               for c in ("clean", "clean120", "aug")}
    st = pd.read_csv(tables / "stats.csv", dtype={"level": str})
    for name, family, other in (("gain", "main", "clean"), ("fair_gain", "m2_control", "clean120")):
        t = st[(st.family == family) & (st.model_a == "m2") & (st.cond_a == other) & (st.model_b == "m2") & (st.cond_b == "aug")]
        control[name] = {r.level: round(100 * r.diff_b_minus_a, 1) for r in t.itertuples() if r.kind == "noise"}
    return {"tiles": tiles, "damage": {k: outline(x) for k, x in damage.items()}, "counts": counts, "control": control}


def write(name, data):
    dest = HERE / "static" / "data" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {dest} ({dest.stat().st_size / 1e3:.0f} kB)")


def main():
    grid, tile_ids = clip_grid()
    data = {"summary": talk_numbers(), "clips": grid, "dog": example()}
    write("site.json", data)
    extra = deck(tile_ids)
    write("deck.json", extra)
    print({t["name"]: t["clip"] for t in extra["tiles"]}, extra["counts"], extra["control"], sep="\n")
    for run, by in data["clips"]["caught"].items():
        print(run, {lv: s.count("1") for lv, s in by.items()})
    for lv, d in data["dog"]["levels"].items():
        print(lv, {r: f"{h['label']} {h['p']:.0%} alert={h['alert']}" for r, h in d["heard"].items()})


if __name__ == "__main__":
    main()
