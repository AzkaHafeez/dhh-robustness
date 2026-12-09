"""Train M4 (K2.3): fine-tune PANNs CNN14 (16 kHz) on ESC-50.

    python -m src.train.train_panns --folds 1-5 --pretrained path/to/Cnn14_16k_mAP=0.438.pth

If a fold ends below --stop-below, the remaining folds are not started (debug first).
"""
import argparse

import torch

from ..data.esc50 import critical_ids, load_esc50
from ..features.panns import default_checkpoint
from ..models.panns_ft import PannsTransfer, load_pretrained
from ..utils import load_config, parse_folds
from .common import done, run_fold


def main():
    cfg = load_config()
    hp = dict(cfg["panns"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["1"])
    ap.add_argument("--cond", default="clean", choices=["clean", "aug"])
    ap.add_argument("--pretrained", default=default_checkpoint())
    ap.add_argument("--epochs", type=int, default=hp["epochs"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, help="smoke test: use only this many clips per split")
    ap.add_argument("--stop-below", type=float, default=0.0)
    args = ap.parse_args()
    hp["epochs"] = args.epochs
    wavs, meta = load_esc50()
    critical = critical_ids(meta, cfg)

    def build(tr, seed):
        torch.manual_seed(seed)
        base, missing, unexpected = load_pretrained(args.pretrained)
        assert not missing and not unexpected, f"pretrained weights did not load: {missing} {unexpected}"
        return PannsTransfer(base)

    for fold in parse_folds(args.folds):
        if done("m4", args.cond, fold):
            print(f"m4_{args.cond}_f{fold} already trained, skipping")
            continue
        row = run_fold("m4", args.cond, fold, build, wavs, meta, critical, cfg, hp,
                       workers=args.workers, limit=args.limit)
        if row["accuracy"] < args.stop_below:
            raise SystemExit(f"fold {fold} accuracy {row['accuracy']:.3f} < {args.stop_below}: "
                             "check sample rate, input scaling and weight loading before continuing")


if __name__ == "__main__":
    main()
