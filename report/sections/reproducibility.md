# Reproducibility

**Code and versions.** Everything is in the public repository github.com/AzkaHafeez/dhh-robustness. Each milestone has a git tag; the numbers in this report come from tag `v1.0-results`.

| Tag | Content |
|---|---|
| `v0.1-week1` | data preparation, corruption engine, frozen test manifests |
| `v0.2-baselines` … `v0.2.2-m2` | clean training of M1–M4, test-set cache, calibration code |
| `v0.3-week3`, `v0.3-experiments` | conditions (b) and (c), all 16 test conditions, 960 prediction files |
| `v0.3.1-realworld` | real-world check on 38 third-party clips |
| `v0.4-control` | Week 4 plan written before any Week 4 number, M2 120-epoch control |
| `v1.0-results` | frozen results: statistics, latency, final tables and figures |

**Environment.** Python 3.10. CPU work uses the pinned `requirements.txt`; YAMNet (M3) needs TensorFlow, which runs in a separate environment (`requirements-tf.txt`) so the PyTorch pins are not disturbed. GPU training (M2, M4) ran on Kaggle T4 notebooks in `notebooks/`, which clone the repository at a tag and attach the prepared data as a private Kaggle dataset. The global seed is 2026 (`configs/default.yaml`); corruption parameters are fixed in the test manifests, so every model sees the same corrupted clips.

**Data.** ESC-50 [9], MUSAN [18], SLR28 [13] and DEMAND [19] are public and free for academic use; `data/README.md` lists where each is downloaded from, its licence and the folder it goes in. The real-world clips are listed with URL, author and licence in `real_world/SOURCES.csv`.

**Run order.** The README gives every command in order. In short:

1. `src.data.prepare_data`, `src.corrupt.build_manifests`, `src.corrupt.materialize`: data and the frozen test grid;
2. training scripts in `src/train/` (M1 and the M3 head on CPU, M2 and M4 on GPU) for conditions (a) and (b), and `src.denoise.spectral_gate` for the condition (c) test audio;
3. `src.eval.run_grid` and `src.eval.check_preds`: 960 prediction files, each with its git commit;
4. `src.eval.metrics`, `src.eval.calibration`, `src.eval.stats`, `src.eval.real_world`, `src.eval.latency`: every CSV under `results/`;
5. `src.eval.plots` and `src.eval.tables_md`: every figure and table in this report, generated from those CSVs.

Checkpoints, features and prediction files are not in git (the 960 prediction files take 0.14 GB); all metrics computed from them are. A fresh clone given only the prediction files regenerates `clean_baselines.csv` exactly (checked before tag `v1.0`). `pytest tests` runs the unit tests, including checks that the validation split shares no source recording with training, that test noise and rooms never occur in training, and that no real-world clip is an ESC-50 source recording.

**Decisions.** Every design choice and every change of plan, with its date and reason, is recorded in `decisions.md`; the statistical comparisons were fixed there before they were computed.
