# Hearing the Alarm in the Noise

Robustness of environmental sound classifiers for deaf and hard-of-hearing alerts.
CS-245 Machine Learning, SEECS-NUST. Azka Hafeez and Khadija Iftikhar.

This is a research prototype, not a safety device.

## Setup
```
python -m venv <somewhere outside OneDrive>/dhh
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Datasets go in `data/` (see `data/README.md`).

## Run order (from the repository root)
```
python -m src.data.prepare_data          # 16 kHz ESC-50, babble, noise/RIR lists
python -m src.data.check_data
python -m src.corrupt.build_manifests    # frozen: refuses to overwrite without --force
python -m src.corrupt.preview            # results/figures/corruption_panel.png
pytest tests
python -m src.train.train_svm            # M1, 5 folds
python -m src.train.train_cnn --overfit32
python -m src.train.train_cnn --folds 1
```
Settings are in `configs/default.yaml`, choices in `decisions.md`.
