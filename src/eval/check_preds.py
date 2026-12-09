"""Count and validate the saved predictions.

    python -m src.eval.check_preds --models m1 m2 m3 m4 --cond clean --kinds clean,noise
"""
import argparse
import sys

import numpy as np

from ..data.manifest import condition_rows, conditions, load_manifest
from ..utils import parse_folds, results_dir


def check(models, cond, folds, kinds):
    """-> (n_ok, n_expected, problems, {model: set of commits})."""
    manifests = {f: load_manifest(f) for f in folds}
    ok, expected, problems, commits = 0, 0, [], {}
    for model in models:
        for fold in folds:
            for kind, level in conditions(kinds):
                expected += 1
                rel = f"{model}_{cond}/fold{fold}/{kind}_{level}.npz"
                path = results_dir() / "preds" / rel
                if not path.exists():
                    problems.append(f"missing: {rel}")
                    continue
                d = np.load(path)
                rows = condition_rows(manifests[fold], kind, level)
                good = (d["probs"].shape == d["logprobs"].shape == (400, 50)
                        and np.array_equal(d["y"], rows.label.to_numpy())
                        and np.array_equal(d["clip_id"], rows.clip_id.to_numpy().astype(str))
                        and np.isfinite(d["logprobs"]).all()
                        and np.allclose(d["probs"].sum(axis=1), 1, atol=1e-4))
                if not good:
                    problems.append(f"invalid: {rel}")
                    continue
                ok += 1
                commits.setdefault(model, set()).add(str(d["git_commit"]))
    return ok, expected, problems, commits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["m1", "m2", "m3", "m4"])
    ap.add_argument("--cond", default="clean")
    ap.add_argument("--folds", nargs="+", default=["1-5"])
    ap.add_argument("--kinds", default="clean,noise")
    ap.add_argument("--out", help="also write the report to this file")
    args = ap.parse_args()
    ok, expected, problems, commits = check(args.models, args.cond, parse_folds(args.folds),
                                            args.kinds.split(","))
    lines = [f"models={args.models} cond={args.cond} folds={args.folds} kinds={args.kinds}",
             f"prediction files: {ok}/{expected}"]
    for model, c in sorted(commits.items()):
        note = "" if len(c) == 1 else "   WARNING: mixed code versions"
        lines.append(f"  {model}: commit(s) {', '.join(sorted(c))}{note}")
    lines += problems
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit(0 if ok == expected else 1)


if __name__ == "__main__":
    main()
