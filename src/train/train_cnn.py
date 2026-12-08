"""Train M2 on clean audio (T5).

    python -m src.train.train_cnn --overfit32          # debug check
    python -m src.train.train_cnn --folds 1            # one fold
    python -m src.train.train_cnn --folds 1 2 3 4 5
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.esc50 import critical_ids, load_esc50, split_indices
from ..eval.io import save_preds
from ..eval.metrics import summarise
from ..features.logmel import LogMel
from ..models.cnn import CNN
from ..utils import ROOT, load_config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--overfit32", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    wavs, meta = load_esc50()
    labels = meta.target.to_numpy()
    critical = critical_ids(meta, cfg)
    logmel = LogMel(cfg)
    with torch.no_grad():   # computed once; 2000 x 1 x 64 x 251
        X = torch.cat([logmel(torch.from_numpy(wavs[i:i + 100])) for i in range(0, len(wavs), 100)])
    y = torch.from_numpy(labels).long()

    if args.overfit32:
        torch.manual_seed(cfg["seed"])
        idx = torch.from_numpy(np.random.default_rng(0).choice(len(X), 32, replace=False))
        model = CNN().to(DEVICE)
        model.set_norm(X[idx].to(DEVICE))
        overfit32(model, X[idx], y[idx])
        return

    for fold in args.folds:
        torch.manual_seed(cfg["seed"] + fold)
        tr, va, te = split_indices(meta, fold, cfg)
        model = CNN().to(DEVICE)
        model.set_norm(X[tr].to(DEVICE))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_acc, best_state, stale, log = -1.0, None, 0, []
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            loss, acc = run_epoch(model, X[tr], y[tr], opt, args.batch)
            val_acc = float((predict(model, X[va]).argmax(1) == labels[va]).mean())
            log.append({"epoch": epoch, "loss": loss, "train_acc": acc, "val_acc": val_acc,
                        "seconds": time.time() - t0})
            print(f"fold {fold} epoch {epoch}: loss {loss:.3f} train {acc:.3f} val {val_acc:.3f} "
                  f"({log[-1]['seconds']:.0f}s)", flush=True)
            pd.DataFrame(log).to_csv(ROOT / "results" / "logs" / f"m2_clean_f{fold}.csv", index=False)
            if val_acc > best_acc:
                best_acc, best_state, stale = val_acc, copy.deepcopy(model.state_dict()), 0
                torch.save(best_state, ROOT / "results" / "checkpoints" / f"m2_clean_f{fold}.pt")
            else:
                stale += 1
                if stale >= args.patience:
                    break

        model.load_state_dict(best_state)
        pv, pt = predict(model, X[va]), predict(model, X[te])
        save_preds(ROOT / "results" / "val" / f"m2_clean_f{fold}.npz", pv, labels[va], meta.filename[va])
        save_preds(ROOT / "results" / "preds" / "m2_clean" / f"fold{fold}" / "clean_none.npz",
                   pt, labels[te], meta.filename[te])
        row = {"fold": fold, "val_accuracy": best_acc, **summarise(pt, labels[te], critical, cfg["tau"])}
        print(row)
        path = ROOT / "results" / "metrics" / "m2_clean.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["fold"])
        pd.concat([old[old.fold != fold], pd.DataFrame([row])]).sort_values("fold").to_csv(path, index=False)


if __name__ == "__main__":
    main()
