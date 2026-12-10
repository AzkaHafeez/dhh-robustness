"""Read the frozen test manifests."""
import pandas as pd

from ..utils import ROOT, load_config

KINDS = ["clean", "noise", "reverb", "clip", "overlap"]


def conditions(kinds=None, cfg=None):
    """[(kind, level), ...] for the requested corruption kinds ("all" or None: all 16 conditions)."""
    cfg = cfg or load_config()
    kinds = KINDS if not kinds or list(kinds) == ["all"] else kinds
    unknown = set(kinds) - set(KINDS)
    assert not unknown, f"unknown kinds: {unknown}"
    return [(k, level) for k in kinds for level in (["none"] if k == "clean" else cfg["grid"][k])]


def load_manifest(fold):
    return pd.read_csv(ROOT / "manifests" / f"test_manifest_fold{fold}.csv", dtype={"level": str})


def condition_rows(manifest, kind, level):
    """The 400 rows of one test condition, in the (fixed) order every saved array uses."""
    rows = manifest[(manifest.kind == kind) & (manifest.level == level)]
    assert len(rows) == 400, f"{kind} {level}: {len(rows)} rows"
    return rows
