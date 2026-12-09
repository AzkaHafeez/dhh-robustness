# Hearing the Alarm in the Noise

Robustness of environmental sound classifiers for deaf and hard-of-hearing alerts.
CS-245 Machine Learning, SEECS-NUST. Azka Hafeez and Khadija Iftikhar.

This is a research prototype, not a safety device.

## Setup
```
python -m venv <somewhere outside OneDrive>/dhh        # Python 3.10
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Datasets go in `data/` (see `data/README.md`). Set `DHH_DATA_DIR` to use another folder.

## Run order (from the repository root)

### Data and test manifests
```
python -m src.data.prepare_data          # 16 kHz ESC-50, babble, noise/RIR lists
python -m src.data.check_data
python -m src.corrupt.build_manifests    # frozen: refuses to overwrite without --force
python -m src.corrupt.preview            # results/figures/corruption_panel.png
python -m src.corrupt.materialize --folds 1-5 --kinds clean,noise   # data/corrupted/ (about 2 GB)
python -m src.corrupt.augment --hist     # condition (b) sampler check
pytest tests
```

### Training (clean condition)
```
python -m src.train.train_svm                                  # M1, CPU
python -m src.train.train_cnn --folds 1-5                      # M2, GPU (notebooks/week2_gpu.ipynb)
python -m src.features.yamnet --check --clean --folds 1-5      # M3 embeddings, TensorFlow (week2_yamnet.ipynb)
python -m src.train.train_yamnet_head                          # M3 head, CPU
python -m src.train.train_panns --folds 1-5 --pretrained <Cnn14_16k_mAP=0.438.pth>   # M4, GPU
python -m src.features.panns --clean --pretrained <same file>  # frozen-PANNs fallback for M4
python -m src.train.train_yamnet_head --features panns
```

### Evaluation
```
python -m src.eval.run_grid --models m1 m2 m3 m4 --cond clean --folds 1-5 --kinds clean,noise
python -m src.eval.check_preds --models m1 m2 m3 m4 --cond clean --kinds clean,noise    # 120 files
python -m src.eval.metrics     # results/metrics/all_metrics.csv, results/tables/clean_baselines.csv
python -m src.eval.plots       # results/figures/snr_clean.png
```
`run_grid` skips predictions that already exist, so after copying checkpoints and predictions into
`results/`, the last two commands rebuild every table and figure.

## Kaggle notes
- Notebooks in `notebooks/` only call `src/`. Attach the private dataset `dhh-data`, turn internet on,
  and pick a **T4** GPU (current PyTorch does not run on the P100).
- Push from the command line with
  `kaggle kernels push -p <folder with notebook + kernel-metadata.json> --accelerator NvidiaTeslaT4`.
- Do not `pip install -r requirements.txt` there; Kaggle's own packages are used, except
  `torchlibrosa` and `scikit-learn==1.7.2` (so the validation split matches the local one).
- TensorFlow (YAMNet) and PyTorch run in separate notebooks.
- Checkpoints, predictions and features are not in git.

Settings are in `configs/default.yaml`, choices in `decisions.md`.
