"""Gradio demo (T11, O4): upload a clip, damage it the way the benchmark does, watch the spectrogram and prediction.

    python demo/app.py                 # local, http://127.0.0.1:7860
    python demo/app.py --share         # plus a temporary public Gradio link (about 72 h, no account needed)

Model: the M2 log-mel CNN (fold 1), clean-trained (condition a) or trained with noise + reverb augmentation
(condition b). The confidence is temperature-scaled with T fitted on that model's validation split (RQ3).
Damage is applied in the order a real recording gets it: room reverberation (measured responses, unseen in
training), background noise (DEMAND, unseen in training), microphone clipping, then the optional denoiser
(condition c). Everything comes from demo/assets/ (python demo/build_assets.py); in the full repository it
falls back to data/ and results/. A research prototype, not a safety device.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent      # Space folder (flat) or the repository
ASSETS = HERE / "assets"
sys.path.insert(0, str(ROOT))

from src.corrupt import add_noise_snr, add_reverb, hard_clip  # noqa: E402
from src.data.real_world import loudest_window  # noqa: E402
from src.eval.calibration import apply_temperature, fit_temperature  # noqa: E402
from src.utils import data_dir, load_audio, load_config, results_dir  # noqa: E402

SR, N = 16000, 80000
CFG = load_config()
ENVIRONMENTS = {"kitchen": "DKITCHEN", "living room": "DLIVING", "laundry": "DWASHING", "hallway": "OHALLWAY",
                "meeting room": "OMEETING", "office": "OOFFICE", "train station": "PSTATION",
                "public square": "SPSQUARE", "street traffic": "STRAFFIC"}
MODELS = {"M2 CNN, trained with noise + reverb (b)": "m2_aug_f1", "M2 CNN, clean-trained (a)": "m2_clean_f1"}
REVERB = ["none", "short", "medium", "long"]
CLIPPING = ["none", "0.5", "0.3", "0.15", "0.08"]


def asset(name):
    path = ASSETS / name
    return path if path.exists() else None


@lru_cache(maxsize=1)
def labels():
    """-> (50 class names in label order, critical class names, tau)."""
    if asset("classes.json"):
        d = json.loads(asset("classes.json").read_text())
        return d["classes"], d["critical"], d["tau"]
    from src.data.esc50 import class_names, load_meta
    return class_names(load_meta()), CFG["critical_classes"], CFG["tau"]


def class_names():
    return labels()[0]


@lru_cache(maxsize=2)
def load_model(tag="m2_aug_f1"):
    """-> (predictor, temperature, tag). Falls back to the clean model if the augmented one is absent."""
    from src.models.cnn import CNNPredictor
    for t in (tag, "m2_clean_f1"):
        ckpt = asset(f"{t}.pt") or results_dir() / "checkpoints" / f"{t}.pt"
        if not ckpt.exists():
            continue
        T = 1.0
        if asset("temps.json"):
            T = json.loads(asset("temps.json").read_text()).get(t, 1.0)
        elif (results_dir() / "val" / f"{t}.npz").exists():
            d = np.load(results_dir() / "val" / f"{t}.npz")
            T = fit_temperature(d["logprobs"], d["y"])
        return CNNPredictor.load(ckpt, name=t), T, t
    raise SystemExit(f"no M2 checkpoint in {ASSETS} or {results_dir() / 'checkpoints'}: run demo/build_assets.py")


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
    path = asset(f"noise_{environment}.wav")
    if path is None:                    # full repository: the test-noise file listed in the frozen manifest
        import pandas as pd
        demand = pd.read_csv(ROOT / "manifests" / "noise_test.csv").set_index("environment").path
        path = data_dir() / demand[environment]
    frames = sf.info(str(path)).frames
    start = int(np.random.default_rng(seed).integers(frames - length))
    return load_audio(path, SR, start=start, frames=length)


@lru_cache(maxsize=3)
def room_response(rt60_bin):
    """One measured SLR28 response of the bin (unseen in training): the median-RT60 one."""
    if asset(f"rir_{rt60_bin}.wav"):
        return load_audio(asset(f"rir_{rt60_bin}.wav"), SR)
    import pandas as pd
    rirs = pd.read_csv(ROOT / "manifests" / "rir_test.csv")
    g = rirs[rirs.rt60_bin == rt60_bin].sort_values("rt60")
    return load_audio(data_dir() / g.iloc[len(g) // 2].path, SR)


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


def alert_text(top, tau=None):
    """Alert card (D2): fires when the top-1 class is critical and its calibrated probability >= tau."""
    _, critical_classes, default_tau = labels()
    tau = default_tau if tau is None else tau
    name, p = top[0]
    critical = name in critical_classes
    label = name.replace("_", " ")
    note = ("\n\n<sub>clock alarm stands in for fire and smoke alarms, which ESC-50 does not contain</sub>"
            if name == "clock_alarm" else "")
    if critical and p >= tau:
        return f"### ALERT: {label} detected\ncritical sound, calibrated confidence {p:.0%}{note}"
    if critical:
        return (f"### No alert\npossible {label}, but confidence {p:.0%} is below the alert threshold "
                f"{tau:.0%}{note}")
    return f"### No alert\nmost likely: {label} ({p:.0%}), not a critical sound"


def corrupt(clean, environment="street traffic", snr_db=0.0, add_noise=True, reverb="none", clipping="none",
            denoise=False, seed=0):
    """-> (damaged clip, description). Order: reverb -> noise -> clipping -> denoiser."""
    x, steps = clean, []
    if reverb != "none":
        x = add_reverb(x, room_response(reverb))
        steps.append(f"{reverb} reverb")
    if add_noise:
        x = add_noise_snr(x, demand_noise(ENVIRONMENTS[environment], seed), float(snr_db))
        steps.append(f"{environment} noise at {float(snr_db):g} dB SNR")
    if clipping != "none":
        x = hard_clip(x, float(clipping))
        steps.append(f"clipped at {clipping} of peak")
    if denoise:
        from src.denoise.spectral_gate import denoise as gate
        x = gate(x, SR)
        steps.append("denoised")
    return np.asarray(x, np.float32), (" + ".join(steps) if steps else "unchanged")


def process(audio, environment="street traffic", snr_db=0.0, add_noise=True, seed=0, model=None,
            reverb="none", clipping="none", denoise=False, model_name=None):
    """-> (before figure, after figure, (sr, damaged audio), {class: probability} top 5, alert markdown)."""
    if audio is None:
        raise ValueError("upload or record a clip first")
    predictor, T, tag = model or load_model(MODELS.get(model_name, "m2_aug_f1"))
    clean = to_clip(audio)
    x, what = corrupt(clean, environment, snr_db, add_noise, reverb, clipping, denoise, seed)
    probs = apply_temperature(predictor.predict(x[None])[1], T)[0]
    names = class_names()
    order = np.argsort(probs)[::-1][:5]
    top = [(names[i], float(probs[i])) for i in order]
    return (logmel_figure(clean, "input (5 s, 16 kHz)"), logmel_figure(x, what), (SR, x),
            {n.replace("_", " "): p for n, p in top}, alert_text(top) + f"\n\n<sub>model {tag}, T = {T:.2f}</sub>")


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Hearing the Alarm in the Noise") as ui:
        gr.Markdown("# Hearing the Alarm in the Noise\nUpload or record a sound, then add the kinds of damage a phone "
                    "hears in real life: room echo, background noise the model never heard in training, and "
                    "microphone clipping. Watch the spectrogram and the prediction change. "
                    "*A research prototype, not a safety device.*")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="sound (loudest 5 s used)")
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="model")
                with gr.Row():
                    add_noise = gr.Checkbox(value=True, label="add noise")
                    environment = gr.Dropdown(list(ENVIRONMENTS), value="street traffic",
                                              label="background noise (DEMAND)")
                snr = gr.Slider(-5, 20, value=0, step=5, label="signal-to-noise ratio (dB): lower is noisier")
                with gr.Row():
                    reverb = gr.Dropdown(REVERB, value="none", label="room reverberation (RT60 bin)")
                    clipping = gr.Dropdown(CLIPPING, value="none", label="clipping (fraction of peak)")
                denoise = gr.Checkbox(value=False, label="denoiser first (spectral gating)")
                run = gr.Button("Classify", variant="primary")
            with gr.Column():
                alert = gr.Markdown()
                label = gr.Label(num_top_classes=5, label="top 5 (calibrated)")
                heard = gr.Audio(label="what the model hears", type="numpy")
        with gr.Row():
            before, after = gr.Plot(label="before"), gr.Plot(label="after")
        examples = sorted((ASSETS / "examples").glob("*.wav")) if (ASSETS / "examples").is_dir() else []
        if examples:
            gr.Examples([[str(p)] for p in examples], inputs=[audio], label="example clips (CC0, see ATTRIBUTION.md)")

        def ui_process(audio, model_name, environment, snr_db, add_noise, reverb, clipping, denoise):
            return process(audio, environment, snr_db, add_noise, reverb=reverb, clipping=clipping,
                           denoise=denoise, model_name=model_name)

        inputs = [audio, model, environment, snr, add_noise, reverb, clipping, denoise]
        outputs = [before, after, heard, label, alert]
        run.click(ui_process, inputs, outputs)
        for control in (model, environment, snr, add_noise, reverb, clipping, denoise):
            control.change(lambda *a: ui_process(*a) if a[0] is not None else gr.skip(), inputs, outputs)
    return ui


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="temporary public link through Gradio's share servers")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    build_ui().launch(share=args.share, server_port=args.port)
