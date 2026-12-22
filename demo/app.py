"""Project website and live demo (T11, O4).

    python demo/app.py                 # the whole site, http://127.0.0.1:7860
    python demo/app.py --share         # the Gradio demo alone, plus a temporary public link (about 72 h, no account)

/ is the landing page, /presentation the talk (both hand-written pages in demo/web/), /demo the Gradio demo (ui.py):
upload a clip, damage it the way the benchmark does, watch the alert, the prediction and the spectrogram.

Models (all fold 1): the M2 log-mel CNN, clean-trained (condition a) or trained with noise + reverb augmentation
(condition b), and the recommended M4 (PANNs CNN14, condition b) when its 325 MB checkpoint is in results/checkpoints/.
The confidence is temperature-scaled with T fitted on that model's validation split (RQ3).
Damage is applied in the order a real recording gets it: room reverberation (measured responses, unseen in
training), background noise (DEMAND, unseen in training), microphone clipping, then the optional denoiser
(condition c). Everything comes from demo/assets/ (python demo/build_assets.py); in the full repository it
falls back to data/ and results/. A research prototype, not a safety device.
"""
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent      # Space folder (flat) or the repository
ASSETS = HERE / "assets"
sys.path[:0] = [str(ROOT), str(HERE)]

from src.corrupt import add_noise_snr, add_reverb, hard_clip  # noqa: E402
from src.data.real_world import loudest_window  # noqa: E402
from src.eval.calibration import apply_temperature, fit_temperature  # noqa: E402
from src.utils import data_dir, load_audio, load_config, results_dir  # noqa: E402

SR, N = 16000, 80000
CFG = load_config()
ENVIRONMENTS = {"kitchen": "DKITCHEN", "living room": "DLIVING", "laundry": "DWASHING", "hallway": "OHALLWAY",
                "meeting room": "OMEETING", "office": "OOFFICE", "train station": "PSTATION",
                "public square": "SPSQUARE", "street traffic": "STRAFFIC"}
MODELS = {"Small CNN, trained on clean clips": "m2_clean_f1", "Small CNN, trained with noise": "m2_aug_f1",
          "CNN14, trained with noise (recommended)": "m4_aug_f1"}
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


SETUP = "Demo files are missing. In the project folder run: python demo/build_assets.py"
_loading = threading.Lock()


def checkpoint(tag):
    path = asset(f"{tag}.pt") or results_dir() / "checkpoints" / f"{tag}.pt"
    return path if path.exists() else None


def available_models():
    """The names in MODELS that can run here: the checkpoint exists, and for CNN14 also torchlibrosa."""
    from importlib.util import find_spec
    return [name for name, tag in MODELS.items()
            if checkpoint(tag) and (tag.startswith("m2") or find_spec("torchlibrosa"))]


@lru_cache(maxsize=len(MODELS))
def _load_model(tag):
    path = checkpoint(tag)
    if path is None:
        raise FileNotFoundError(SETUP)
    temps = json.loads(asset("temps.json").read_text()) if asset("temps.json") else {}
    val = results_dir() / "val" / f"{tag}.npz"
    if tag in temps:
        T = temps[tag]
    elif val.exists():
        d = np.load(val)
        T = fit_temperature(d["logprobs"], d["y"])
    else:
        raise FileNotFoundError(SETUP)
    if tag.startswith("m4"):
        from src.models.panns_ft import PannsPredictor as Predictor
    else:
        from src.models.cnn import CNNPredictor as Predictor
    return Predictor.load(path, name=tag), T, tag


def load_model(tag="m2_aug_f1"):
    """-> (predictor, temperature, tag). Loaded once; a second caller waits instead of loading it again."""
    with _loading:
        return _load_model(tag)


def warm_up():
    """Loads every model and runs it once, so that the first click in a talk is as fast as the others."""
    x = np.random.default_rng(0).normal(0, .1, N).astype(np.float32)
    for name in available_models():
        process((SR, x), model_name=name)
    from spectrogram import mel_db
    mel_db(x, SR, CFG["logmel"])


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


def decide(top, tau=None):
    """The alert rule (D2): it fires when the top-1 class is critical and its calibrated probability >= tau."""
    _, critical, default_tau = labels()
    name, p = top[0]
    tau = default_tau if tau is None else tau
    return {"sound": name, "p": p, "tau": tau, "critical": name in critical, "fires": name in critical and p >= tau}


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
    """Runs one model on a clip before and after the damage.

    -> clean, heard     the two 5-second clips (16 kHz)
       before, after    calibrated probabilities of the 50 classes for each
       top              the five likeliest classes after the damage, [(name, probability)]
       alert            what decide() says about them
       what, tag, T     description of the damage, model and temperature
    """
    if audio is None:
        raise ValueError("Upload or record a sound first.")
    predictor, T, tag = model or load_model(MODELS.get(model_name, "m2_aug_f1"))
    clean = to_clip(audio)
    if not np.any(clean):
        raise ValueError("This recording is silent. Check the microphone, or choose an example.")
    heard, what = corrupt(clean, environment, snr_db, add_noise, reverb, clipping, denoise, seed)
    before, after = (dict(zip(class_names(), map(float, p)))
                     for p in apply_temperature(predictor.predict(np.stack([clean, heard]))[1], T))
    top = sorted(after.items(), key=lambda kv: -kv[1])[:5]
    return {"clean": clean, "heard": heard, "before": before, "after": after, "top": top, "alert": decide(top),
            "what": what, "tag": tag, "T": T}


def build_ui(site=False):
    """The Gradio page and its look. site: part of the website, so it links back to the other pages."""
    import ui
    return ui.build(SimpleNamespace(**globals()), site)


def create_app(port=7860):
    """The full site: two static pages, their assets, and the Gradio demo mounted at /demo."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")      # the site must work offline
    import gradio as gr
    import ui
    from fastapi import FastAPI
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    site = FastAPI(title="Hearing the Alarm in the Noise", docs_url=None, redoc_url=None, openapi_url=None)

    class Fresh(StaticFiles):
        """no-cache: the browser asks whether a file changed, so an edit shows up on a normal reload."""
        def file_response(self, *args, **kwargs):
            response = super().file_response(*args, **kwargs)
            response.headers["Cache-Control"] = "no-cache"
            return response

    site.mount("/static", Fresh(directory=HERE / "static"), name="static")

    def page(name):
        return lambda: FileResponse(HERE / "web" / name, headers={"Cache-Control": "no-cache"})

    for route, name in {"/": "index.html", "/presentation": "presentation.html"}.items():
        site.add_api_route(route, page(name), methods=["GET", "HEAD"])
    site.add_api_route("/favicon.ico", lambda: FileResponse(HERE / "static" / "favicon.svg", media_type="image/svg+xml"))
    site.add_api_route("/manifest.json", lambda: {"name": "Hearing the Alarm in the Noise", "icons": [
        {"src": "/static/favicon.svg", "type": "image/svg+xml", "sizes": "any"}]})      # Gradio's page asks for it here
    # root_path: without it Gradio 6.33 leaves /demo out of the audio URLs its events return, and the players stay empty
    return gr.mount_gradio_app(site, build_ui(site=True), path="/demo", root_path="/demo", server_name="127.0.0.1",
                               server_port=port, footer_links=[], run_history=False, ssr_mode=False, **ui.look())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true",
                    help="the demo alone, with a temporary public link through Gradio's share servers")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if args.share or os.environ.get("SPACE_ID"):        # a public link or a Hugging Face Space: just the demo
        import ui
        build_ui().launch(share=args.share, server_port=args.port, footer_links=[], **ui.look())
        return
    import uvicorn
    port = args.port or 7860
    site = create_app(port)
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Hearing the Alarm in the Noise: http://127.0.0.1:{port}   (Ctrl+C to stop)", flush=True)
    uvicorn.run(site, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
