"""Training loop shared by M2 and M4: waveform batches in, early stopping on validation accuracy.

Resumable: `last` holds model, optimiser, scaler and history after every epoch (Kaggle's 12 h limit).
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..corrupt.augment import WavDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict_logprobs(model, wavs, indices, batch=64, device=DEVICE):
    model.eval()
    out = [model(torch.from_numpy(np.array(wavs[indices[i:i + batch]], np.float32)).to(device)).float()
           .log_softmax(1).cpu() for i in range(0, len(indices), batch)]
    return torch.cat(out).numpy()


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(model, wavs, labels, tr, va, *, lr, epochs, patience, batch, seed, ckpt, last, log,
        augmenter=None, workers=0, device=DEVICE, schedule=None, state_of=lambda m: m.state_dict(), tag=""):
    """Train `model` (waveforms -> logits). Returns (validation log-probs, best validation accuracy)
    and leaves the best weights loaded. `state_of` picks what is written to `ckpt`.
    schedule="cosine" lowers the learning rate from `lr` towards zero over `epochs`.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    assert schedule in (None, "cosine"), schedule
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if schedule else None
    data = WavDataset(wavs, labels, tr, augmenter, seed)
    history, best_acc, best_state, stale, start = [], -1.0, None, 0, 1
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        if sched:
            sched.load_state_dict(s["sched"])
        history, best_acc, best_state, stale, start = (s["history"], s["best_acc"], s["best_state"],
                                                       s["stale"], s["epoch"] + 1)
        print(f"{tag} resuming from epoch {start}", flush=True)

    for epoch in range(start, epochs + 1):
        if stale >= patience:
            break
        t0 = time.time()
        torch.manual_seed(seed * 1000 + epoch)
        data.epoch = epoch
        loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True, num_workers=workers,
                                             drop_last=len(data) % batch == 1)   # BatchNorm needs >= 2
        model.train()
        total = correct = seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                out = model(xb)
                loss = nn.functional.cross_entropy(out, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            seen += len(yb)
        val_acc = float((predict_logprobs(model, wavs, va, device=device).argmax(1) == labels[va]).mean())
        history.append({"epoch": epoch, "loss": total / seen, "train_acc": correct / seen,
                        "val_acc": val_acc, "seconds": time.time() - t0, "lr": opt.param_groups[0]["lr"]})
        if sched:
            sched.step()
        h = history[-1]
        print(f"{tag} epoch {epoch}: loss {h['loss']:.3f} train {h['train_acc']:.3f} "
              f"val {val_acc:.3f} ({h['seconds']:.0f}s)", flush=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(log, index=False, lineterminator="\n")
        if val_acc > best_acc:
            best_acc, stale = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            atomic_save(state_of(model), ckpt)
        else:
            stale += 1
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                     "sched": sched.state_dict() if sched else None, "history": history, "best_acc": best_acc, "best_state": best_state,
                     "stale": stale, "epoch": epoch}, last)

    model.load_state_dict(best_state)
    return predict_logprobs(model, wavs, va, device=device), best_acc
