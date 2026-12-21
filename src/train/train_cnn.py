"""Train M2 (T5): log-mel CNN through the shared training loop.

    python -m src.train.train_cnn --overfit32          # debug check
    python -m src.train.train_cnn --folds 1-5
    python -m src.train.train_cnn --folds 1-5 --cond aug --epochs 120
    python -m src.train.train_cnn --folds 1-5 --cond clean120 --epochs 120   # Week 4 control: clean audio, 120 epochs

`clean120` is the M2 schedule control (decisions.md, Week 4): clean audio with the 120-epoch schedule of the
augmented run, so the augmentation gain can be separated from the longer schedule. It is not one of the 12 pairs.
"""
import argparse

import numpy as np
import torch
from torch import nn

from ..data.esc50 import critical_ids, load_esc50
from ..features.logmel import LogMel
from ..models.cnn import CNN, WaveCNN
from ..utils import load_config, parse_folds
from .common import done, run_fold
from .loop import DEVICE


@torch.no_grad()
def predict(model, X, batch=64):
    model.eval()
    return torch.cat([model(X[i:i + batch].to(DEVICE)).softmax(1).cpu()
                      for i in range(0, len(X), batch)]).numpy()


def run_epoch(model, X, y, opt, batch):
    model.train()
    total, correct = 0.0, 0
    for idx in torch.randperm(len(X)).split(batch):
        if len(idx) < 2:
            continue
        xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
        opt.zero_grad()
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out = model(xb)
            loss = nn.functional.cross_entropy(out, yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
        correct += (out.argmax(1) == yb).sum().item()
    return total / len(X), correct / len(X)


def overfit32(model, X, y):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.drop.p = 0.0
    for epoch in range(1, 61):
        loss, acc = run_epoch(model, X, y, opt, 16)
        eval_acc = (predict(model, X).argmax(1) == y.numpy()).mean()
        if epoch % 5 == 0 or eval_acc == 1.0:
            print(f"epoch {epoch}: loss {loss:.3f} train {acc:.2f} eval {eval_acc:.2f}", flush=True)
        if eval_acc == 1.0:
            print("PASS: model memorised 32 clips")
            return
    print("FAIL: could not overfit 32 clips")


def logmels(wavs, cfg):
    logmel = LogMel(cfg)
    with torch.no_grad():
        return torch.cat([logmel(torch.from_numpy(np.array(wavs[i:i + 100]))) for i in range(0, len(wavs), 100)])


def main():
    cfg = load_config()
    hp = dict(cfg["cnn"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["1"])
    ap.add_argument("--cond", default="clean", choices=["clean", "aug", "clean120"])
    ap.add_argument("--epochs", type=int, default=hp["epochs"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, help="smoke test: use only this many clips per split")
    ap.add_argument("--overfit32", action="store_true")
    args = ap.parse_args()
    hp["epochs"] = args.epochs
    if args.cond == "clean120" and args.epochs != 120:
        raise SystemExit("--cond clean120 is the 120-epoch control: pass --epochs 120")
    wavs, meta = load_esc50()
    critical = critical_ids(meta, cfg)

    if args.overfit32:
        torch.manual_seed(cfg["seed"])
        idx = np.random.default_rng(0).choice(len(wavs), 32, replace=False)
        X, y = logmels(wavs[idx], cfg), torch.from_numpy(meta.target.to_numpy()[idx]).long()
        model = CNN().to(DEVICE)
        model.set_norm(X.to(DEVICE))
        overfit32(model, X, y)
        return

    def build(tr, seed):
        torch.manual_seed(seed)
        model = WaveCNN()
        model.cnn.set_norm(logmels(wavs[tr], cfg))   # per-mel statistics from the training clips only
        return model

    for fold in parse_folds(args.folds):
        if done("m2", args.cond, fold):
            print(f"m2_{args.cond}_f{fold} already trained, skipping")
            continue
        run_fold("m2", args.cond, fold, build, wavs, meta, critical, cfg, hp, workers=args.workers,
                 limit=args.limit, state_of=lambda m: m.cnn.state_dict())


if __name__ == "__main__":
    main()
