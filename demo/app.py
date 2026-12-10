"""Gradio demo (T11, O4): upload a clip, add unseen noise with a slider, watch the spectrogram and the prediction.

    python demo/app.py            # local, http://127.0.0.1:7860

Week 3 skeleton: one light model (M2 log-mel CNN, augmented, fold 1; falls back to the clean model).
The confidence shown is temperature-scaled with T fitted on that model's validation split (RQ3).
A research prototype, not a safety device.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.corrupt import add_noise_snr  # noqa: E402
from src.data.real_world import loudest_window  # noqa: E402
from src.eval.calibration import apply_temperature, fit_temperature  # noqa: E402
from src.utils import data_dir, load_audio, load_config, results_dir  # noqa: E402

SR, N = 16000, 80000
CFG = load_config()
ENVIRONMENTS = {"kitchen": "DKITCHEN", "living room": "DLIVING", "laundry": "DWASHING", "hallway": "OHALLWAY",
                "meeting room": "OMEETING", "office": "OOFFICE", "train station": "PSTATION",
                "public square": "SPSQUARE", "street traffic": "STRAFFIC"}
CANDIDATES = ["m2_aug_f1", "m2_clean_f1"]   # first one that exists


@lru_cache(maxsize=1)
def class_names():
    from src.data.esc50 import class_names as names, load_meta
    return names(load_meta())


@lru_cache(maxsize=1)
def load_model():
    """-> (predictor, temperature, tag)."""
    from src.models.cnn import CNNPredictor
    for tag in CANDIDATES:
        ckpt = results_dir() / "checkpoints" / f"{tag}.pt"
        if ckpt.exists():
            val = results_dir() / "val" / f"{tag}.npz"
            T = 1.0
            if val.exists():
                d = np.load(val)
                T = fit_temperature(d["logprobs"], d["y"])
            return CNNPredictor.load(ckpt, name=tag), T, tag
    raise SystemExit(f"no M2 checkpoint in {results_dir() / 'checkpoints'} ({', '.join(CANDIDATES)})")


def to_clip(audio):
    """Gradio (sr, int or float array) or a file path -> 5 s at 16 kHz mono float32 in [-1, 1]."""
    if isinstance(audio, (str, Path)):
        x = load_audio(audio, SR)
    else:
        sr, x = audio
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.integer):
            x = x / float(np.iinfo(x.dtype).max)
        x = x.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    peak = np.abs(x).max() if len(x) else 0.0
    if peak > 1:
        x = x / peak
    return loudest_window(x, N).astype(np.float32)


def demand_noise(environment, seed, length=N):
    """A fixed segment of one DEMAND recording (unseen in training); the same seed gives the same segment."""
    import soundfile as sf
    path = data_dir() / "demand" / f"{environment}_16k" / environment / "ch01.wav"
    frames = sf.info(str(path)).frames
    start = int(np.random.default_rng(seed).integers(frames - length))
    return load_audio(path, SR, start=start, frames=length)


def logmel_figure(x, title):
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lm = CFG["logmel"]
    mel = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=lm["n_fft"], hop_length=lm["hop"], n_mels=lm["n_mels"])
    fig, ax = plt.subplots(figsize=(6, 2.6))
    librosa.display.specshow(librosa.power_to_db(mel, ref=1.0, top_db=None), sr=SR, hop_length=lm["hop"],
                             x_axis="time", y_axis="mel", ax=ax, vmin=-60, vmax=30, cmap="magma")
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    plt.close(fig)
    return fig


def alert_text(top, tau=CFG["tau"]):
    """Alert card (D2): fires when the top-1 class is critical and its calibrated probability >= tau."""
    name, p = top[0]
    critical = name in CFG["critical_classes"]
    label = name.replace("_", " ")
    if critical and p >= tau:
        return f"### ALERT: {label} detected\ncritical sound, calibrated confidence {p:.0%}"
    if critical:
        return f"### No alert\npossible {label}, but confidence {p:.0%} is below the alert threshold {tau:.0%}"
    return f"### No alert\nmost likely: {label} ({p:.0%}), not a critical sound"


def process(audio, environment="street traffic", snr_db=0.0, add_noise=True, seed=0, model=None):
    """-> (before figure, after figure, (sr, corrupted audio), {class: probability} top 5, alert markdown)."""
    if audio is None:
        raise ValueError("upload or record a clip first")
    predictor, T, tag = model or load_model()
    clean = to_clip(audio)
    x = clean
    if add_noise:
        x = add_noise_snr(clean, demand_noise(ENVIRONMENTS[environment], seed), float(snr_db))
    probs = apply_temperature(predictor.predict(x[None])[1], T)[0]
    names = class_names()
    order = np.argsort(probs)[::-1][:5]
    top = [(names[i], float(probs[i])) for i in order]
    where = f"+ {environment} noise at {snr_db:g} dB SNR" if add_noise else "no noise added"
    return (logmel_figure(clean, "input (5 s, 16 kHz)"), logmel_figure(x, where), (SR, x),
            {n.replace("_", " "): p for n, p in top}, alert_text(top) + f"\n\n<sub>model {tag}, T = {T:.2f}</sub>")


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Hearing the Alarm in the Noise") as ui:
        gr.Markdown("# Hearing the Alarm in the Noise\nUpload or record a sound, add real background noise that "
                    "the model never heard in training, and watch the spectrogram and the prediction change. "
                    "*A research prototype, not a safety device.*")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="sound (first 5 s used)")
                environment = gr.Dropdown(list(ENVIRONMENTS), value="street traffic", label="background noise (DEMAND)")
                add_noise = gr.Checkbox(value=True, label="add noise")
                snr = gr.Slider(-5, 20, value=0, step=5, label="signal-to-noise ratio (dB): lower is noisier")
                run = gr.Button("Classify", variant="primary")
            with gr.Column():
                alert = gr.Markdown()
                label = gr.Label(num_top_classes=5, label="top 5 (calibrated)")
                heard = gr.Audio(label="what the model hears", type="numpy")
        with gr.Row():
            before, after = gr.Plot(label="before"), gr.Plot(label="after")
        inputs = [audio, environment, snr, add_noise]
        outputs = [before, after, heard, label, alert]
        run.click(process, inputs, outputs)
        for control in (environment, snr, add_noise):
            control.change(lambda *a: process(*a) if a[0] is not None else gr.skip(), inputs, outputs)
    return ui


if __name__ == "__main__":
    build_ui().launch()
