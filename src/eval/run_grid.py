"""Run any model over the test grid and save every prediction (A2.3). Existing files are skipped.

    python -m src.eval.run_grid --models m1 m3 --cond clean --folds 1-5 --kinds clean,noise

Writes results/preds/{model}_{cond}/fold{k}/{kind}_{level}.npz. This is the only writer of test predictions.
"""
import argparse

import numpy as np

from ..corrupt.materialize import out_path as audio_path
from ..data.manifest import condition_rows, conditions, load_manifest
from ..utils import parse_folds, results_dir
from .io import save_npy, save_preds

# condition -> (which checkpoint, which test audio)
CONDS = {"clean": ("clean", "corrupted"), "aug": ("aug", "corrupted"), "denoise": ("clean", "denoised")}
MODELS = {"m1": ".joblib", "m2": ".pt", "m3": ".joblib", "m4": ".pt", "m4frozen": ".joblib"}


def checkpoint_path(model, ckpt_cond, fold):
    return results_dir() / "checkpoints" / f"{model}_{ckpt_cond}_f{fold}{MODELS[model]}"


def load_predictor(model, cond, fold, device="cpu"):
    path = checkpoint_path(model, CONDS[cond][0], fold)
    if model == "m1":
        from ..models.svm import SVMPredictor
        return SVMPredictor.load(path)
    if model in ("m3", "m4frozen"):
        from ..models.yamnet_head import HeadPredictor
        return HeadPredictor.load(path)
    if model == "m2":
        from ..models.cnn import CNNPredictor
        return CNNPredictor.load(path, device=device)
    from ..models.panns_ft import PannsPredictor
    return PannsPredictor.load(path, device=device)


def feature_path(key, source, fold, kind, level):
    folder = key if source == "corrupted" else f"{key}_{source}"
    return results_dir() / "features" / folder / f"fold{fold}" / f"{kind}_{level}.npy"


def load_audio_set(source, fold, kind, level):
    path = audio_path(fold, kind, level, source)
    if not path.exists():
        raise SystemExit(f"missing test audio {path}\nrun: python -m src.corrupt.materialize")
    return np.load(path).astype(np.float32)


def predict_condition(predictor, source, fold, kind, level):
    if predictor.features_key is None:
        return predictor.predict(load_audio_set(source, fold, kind, level))
    cache = feature_path(predictor.features_key, source, fold, kind, level)
    if cache.exists():
        features = np.load(cache)
    else:
        features = predictor.features(load_audio_set(source, fold, kind, level))
        save_npy(cache, features)
    return predictor.predict_features(features)


def run(models, cond, folds, kinds, overwrite=False, device="cpu", loader=load_predictor):
    made = skipped = 0
    for model in models:
        for fold in folds:
            manifest, predictor = load_manifest(fold), None
            for kind, level in conditions(kinds):
                out = results_dir() / "preds" / f"{model}_{cond}" / f"fold{fold}" / f"{kind}_{level}.npz"
                if out.exists() and not overwrite:
                    skipped += 1
                    continue
                predictor = predictor or loader(model, cond, fold, device)
                rows = condition_rows(manifest, kind, level)
                probs, logprobs = predict_condition(predictor, CONDS[cond][1], fold, kind, level)
                save_preds(out, probs, rows.label.to_numpy(), rows.clip_id.to_numpy(), logprobs)
                made += 1
                acc = float((probs.argmax(1) == rows.label.to_numpy()).mean())
                print(f"{model}_{cond} fold{fold} {kind}_{level}: accuracy {acc:.3f}", flush=True)
    return made, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODELS))
    ap.add_argument("--cond", default="clean", choices=list(CONDS))
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    ap.add_argument("--kinds", default="clean,noise")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", help="default: cuda if available")
    args = ap.parse_args()
    device = args.device
    if device is None and set(args.models) & {"m2", "m4"}:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    made, skipped = run(args.models, args.cond, parse_folds(args.folds), args.kinds.split(","),
                        args.overwrite, device or "cpu")
    print(f"{made} prediction files written, {skipped} skipped")


if __name__ == "__main__":
    main()
