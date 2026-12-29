# Hearing the Alarm in the Noise

Robustness of environmental sound classifiers for deaf and hard-of-hearing alerts.
CS-245 Machine Learning, SEECS-NUST. Azka Hafeez and Khadija Iftikhar.

This is a research prototype, not a safety device.

## Project Overview

This project investigates how environmental sound classification models perform under challenging acoustic conditions, with a focus on important auditory alerts for deaf and hard-of-hearing individuals.

The study compares four machine learning models:

| Model | Architecture |
|---|---|
| M1 | Support Vector Machine (SVM) |
| M2 | Convolutional Neural Network (CNN) |
| M3 | Pre-trained YAMNet with a classification head |
| M4 | Pre-trained PANNs (Cnn14) |

The models are evaluated under three experimental conditions:

- **Clean:** Training on clean audio without robustness interventions.
- **Augmented:** Training with corrupted audio to improve robustness.
- **Denoised:** Applying spectral gating to test audio before classification.

The evaluation examines the effects of background noise, reverberation, clipping and overlapping sounds, alongside false alarms, model calibration and inference latency.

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

### Week 3: conditions (b) and (c), reverb/clipping/overlap, calibration
```
python -m src.corrupt.materialize --folds 1-5 --kinds all              # all 16 test conditions (about 5 GB)
python -m src.denoise.spectral_gate --folds 1-5 --kinds all            # condition (c) test audio, data/denoised/
python -m src.denoise.spectral_gate --listen                           # denoised alarms + figure
python -m src.corrupt.augment --copies 3                               # offline copies for M1 / M3 (condition b)
python -m src.train.train_svm --cond aug                               # M1 aug, CPU
python -m src.train.train_cnn --folds 1-5 --cond aug --epochs 120          # M2 aug, GPU (notebooks/week3_m2_long.ipynb; the 60-epoch run failed the validation gate, see decisions.md)
python -m src.train.train_panns --folds 1-5 --cond aug --pretrained <Cnn14_16k_mAP=0.438.pth>   # M4 aug, GPU
python -m src.features.yamnet --folds 1-5 --kinds reverb,clip,overlap  # TensorFlow (week3_yamnet.ipynb)
python -m src.features.yamnet --folds 1-5 --kinds all --source denoised
python -m src.features.yamnet --augmented 3
python -m src.train.train_yamnet_head --cond aug                       # M3 aug, CPU
python -m src.eval.run_grid --models m1 m2 m3 m4 --conds clean aug denoise --kinds all
python -m src.eval.check_preds --out results/logs/check_preds_week3.txt   # 960 files
python -m src.eval.metrics       # + condition_summary.csv, sanity_week3.csv, completeness report
python -m src.eval.calibration   # results/metrics/calibration.csv, results/tables/temperatures.csv
python -m src.eval.plots         # all figures in results/figures/
```
On Kaggle, add `--verify` to `materialize`, `spectral_gate` and `augment --copies 3` to confirm that the
regenerated audio matches the reference statistics in `results/logs/`.

### Real-world check
The clips in `real_world/clips/` are openly licensed third-party recordings (Freesound via FSD50K, not self-recorded; provenance and licences in `real_world/SOURCES.csv`). Each is described in `real_world/labels.csv`
(`file,category,room,noise,notes`; `category` is an ESC-50 class name, anything else counts only as a
possible false alarm). Then:
```
python -m src.data.real_world                          # -> data/real_world/clips.npy
python -m src.denoise.spectral_gate --real-world
python -m src.features.yamnet --real-world             # TensorFlow
python -m src.eval.run_grid --models m1 m2 m3 m4 --conds clean aug denoise --real-world
python -m src.eval.real_world                          # results/tables/real_world.csv
```

### Week 4: control run, statistics, latency, report
```
python -m src.train.train_cnn --folds 1-5 --cond clean120 --epochs 120   # M2 control: clean audio, 120 epochs, GPU (notebooks/week4_m2_control.ipynb)
python -m src.eval.run_grid --models m2 --conds clean120 --kinds all     # 80 control prediction files
python -m src.eval.check_preds --models m2 --conds clean120 --kinds all
python -m src.eval.metrics && python -m src.eval.calibration             # the 12 pairs are unchanged; the control adds rows
python -m src.eval.stats          # results/tables/{auc_snr,false_alarm,stats}.csv: 28 planned tests + the control family
python -m src.eval.latency --models m1 m2 m4 denoise                      # one thread, batch 1; run alone, not in parallel
<tf-venv>/Scripts/python -m src.eval.latency --models m3                  # YAMNet needs TensorFlow: pip install -r requirements-tf.txt
python -m src.eval.plots          # + tau_sweep.png, auc_snr.png
python -m src.eval.tables_md      # report/tables/*.md, generated from the CSVs
npm install --prefix report       # once: the docx package
python report/build_report.py     # report/report.md and report/report.docx (Word fills in the contents page)
python report/slides/slide_data.py && node report/slides/build_deck.js   # report/slides/final.pptx (needs pptxgenjs; see the header of build_deck.js)
```

### Website and demo
```
pip install -r demo/requirements.txt
python demo/build_assets.py                            # demo/assets/ (16 MB): two M2 checkpoints, DEMAND excerpts, room responses, CC0 examples
python demo/build_site_data.py                         # demo/static/data/ (in git): the numbers and charts of the pages
python demo/app.py                                     # http://127.0.0.1:7860: landing page, /presentation and /demo; works offline
python demo/app.py --share                             # the demo alone, plus a temporary public Gradio link (about 72 h, no account)
python demo/build_assets.py --space <dir>              # a self-contained folder to upload as a Hugging Face Space (see demo/README.md)
```
Install steps for Windows, Mac and Linux, and the keys for the talk: `demo/README.md`.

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
