# Decisions (Day 1 kickoff)

Roadmap defaults adopted unless noted.

| # | Topic | Decision |
|---|---|---|
| D1 | Validation split | 10% of each training set, stratified and grouped by `src_file`; used for early stopping, SVM/LR tuning and temperature fitting |
| D2 | Alert threshold | Alert if top-1 is critical and p >= 0.5. False-alarm rate = share of non-critical clips that fire. Also sweep 0.3-0.9 |
| D3 | M3 | YAMNet embeddings + logistic regression; cache frozen PANNs embeddings as the M4 fallback |
| D4 | Critical classes | crying_baby, door_wood_knock, siren, car_horn, glass_breaking, clock_alarm, dog |
| D5 | Reverberation | Train: simulated SLR28. Test: measured SLR28. RT60 by Schroeder integration (T20); short < 0.3 s, medium 0.3-0.7 s, long > 0.7 s. Responses with RT60 < 0.1 s (anechoic) are excluded |
| D6 | Overlap scoring | Interferer from the same test fold, different class. Top-1 accuracy (primary), top-3 recall (secondary) |
| D7 | Statistics | McNemar on pooled per-clip predictions with Holm correction (main); Wilcoxon over folds with the n=5 caveat |
| D8 | Sample rate | 16 kHz mono everywhere; PANNs Cnn14_16k |
| D9 | Real-world clips | ESC-50 classes only; owner Azka, recorded together |
| D10 | Deadline / report format | **OPEN** - confirm with instructor |

## Implementation choices
- Signal RMS for SNR and overlap is measured on non-silent frames (within -40 dB of the loudest frame).
- If a mixture exceeds |1.0|, the whole mixture is scaled down (SNR unchanged).
- RIRs are trimmed to the direct-path peak, so reverb adds no time shift.
- Each clip keeps one noise segment across all SNR levels and one interferer across all overlap levels.
- DEMAND: 9 environments (DKITCHEN, DLIVING, DWASHING, OHALLWAY, OMEETING, OOFFICE, PSTATION, SPSQUARE, STRAFFIC), channel 1.
- RT60 estimation truncates each measured response at its noise floor; responses with under 30 dB of decay range are excluded.
- ESC-50 quirk: 4 Freesound sources appear in two official folds under different labels (hen/rooster, clock_tick/clock_alarm). Official folds are kept.
- Training noise: MUSAN noise + music + babble (3-5 MUSAN speech files summed).

## Pretrained models (Day-1 check, 9 Dec 2026)
- PANNs `Cnn14_16k_mAP=0.438.pth` from https://zenodo.org/record/3987831 (358,668,570 bytes). Loads with zero missing/unexpected keys; sensible AudioSet top-5 for siren, dog, alarm clock, car horn, crying baby (`python -m src.models.check_panns`).
- Model code copied from audioset_tagging_cnn (MIT) into `src/models/panns_ft.py`; AudioSet labels in `configs/audioset_class_labels.csv`. The checkpoint stays out of git (`*.pth` ignored).
- YAMNet runs in a Kaggle notebook only (TensorFlow): `notebooks/model_checks.ipynb`.

## Week 2 choices
- Test predictions come only from `run_grid`, on the float16 audio materialised from the frozen manifests. Training scripts write checkpoints, validation predictions and their own metrics.
- Saved log-probs: log-softmax for M2 and M4; log of the model probabilities for M1 (Platt-scaled) and M3.
- Augmentation (condition b): reverb with p = 0.5, then noise with p = 0.8 at SNR ~ U(0, 20) dB. The proposal fixes only the SNR range. Pool of 1,000 MUSAN segments and 600 simulated RIRs per seed.
- M2 moved to a training loop shared with M4 (features computed per batch). All five folds retrained; the Week 1 fold-1 result was 79.25%.
- M3: logistic regression on mean-pooled YAMNet embeddings, C chosen from {0.01, 0.1, 1, 10} on validation.
- M4: all CNN14 layers trainable, new linear head on the 2048-d embedding, PANNs' SpecAugment kept. Adam 1e-4, batch 32, up to 30 epochs, patience 6.
- Week 2 evaluates clean and noise only; reverb, clipping and overlap run in Week 3 (T9).

## Week 2 results (clean training, 5 folds; M2 at tag v0.2.2-m2, M1 and M4 at v0.2-baselines)
| Model | Clean accuracy | Critical recall | Accuracy at -5 dB |
|---|---|---|---|
| M1 MFCC+SVM | 45.9 ± 4.3% | 56.8% | 15.9% |
| M2 log-mel CNN | 78.8 ± 2.1% | 85.7% | 38.6% |
| M3 YAMNet + LR | 83.7 ± 2.2% | 90.7% | 45.4% |
| M4 CNN14 fine-tuned | 93.2 ± 1.9% | 97.9% | 69.8% |

- M4 is close to the published 94.7%, so the fallback is not needed. Frozen PANNs + LR (the fallback) gives 91.7%.
- YAMNet check: the single crying-baby clip used first (1-187207-A-20) is heard as speech/rooster. The check now uses all fold-1 clips of five classes (38/40 recognised, crying baby 7/8). `v0.2.1-yamnet` differs from `v0.2-baselines` only in that check.
- Checkpoints are in the outputs of the private Kaggle notebooks `dhh-week2-m2` (M2) and `dhh-week2-gpu` (M4; its M2 files are superseded).

## M2 recipe change (before any augmented training)
- M2 now uses a cosine learning-rate schedule from 1e-3 over 60 epochs with no early stop; the checkpoint with the best validation accuracy is still kept. Reason: with a constant rate, validation accuracy moved 3-6 points between late epochs, which would blur the clean-versus-augmented comparison.
- The choice was made from training and validation curves, applies to both M2 conditions, and the new result is kept whatever it scores. The earlier M2 numbers (73.0%) are superseded.
- Outcome: clean accuracy 73.0 ± 4.4% -> 78.8 ± 2.1%; late-epoch validation swing 3-6 points -> 1-2 points. Critical recall at -5 dB went from 30.0% to 28.6%.

## Week 3 choices (before any condition b/c test result)
- Test audio: all 16 conditions are now materialised (reverb, clipping and overlap were left from A2.2). The reference statistics in `results/logs/materialize_stats.csv` cover all 80 files; the 30 clean/noise rows are unchanged.
- Condition (b), M1 and M3: 3 offline augmented copies per clip (same sampler and settings as M2/M4), shared by both models so their augmentation arms see identical audio. The roadmap's 2 copies for M1 is unified to 3. Training uses the clean training clips plus the copies of those clips only; validation stays clean. Reference statistics: `results/logs/augment_stats.csv`.
- Condition (b), M2 and M4: on-the-fly augmentation in the training loop, same hyperparameters as condition (a) (M2 cosine schedule over 60 epochs; M4 Adam 1e-4, patience 6).
- Condition (c): noisereduce 3.0.3, `stationary=False`, all other parameters at library defaults (recorded by `src.denoise.spectral_gate.settings()`). Applied once to every test clip, clean included, and shared by all models; peak-limited like the mixtures. Reference statistics: `results/logs/denoise_stats.csv`.
- Temperature scaling: one T per (model, condition, fold), fitted on that model's clean validation predictions. The denoise condition reuses the clean model's T (same model). M1 uses the log of its Platt probabilities.
- Augmentation sanity gate is checked on validation accuracy before the test grid is run; augmentation is not re-tuned on test results.
- Real-world clips: each fold's checkpoint predicts every clip (`fold{k}/real_world.npz`); results are the mean over folds and are reported apart from ESC-50. Clips of non-ESC-50 classes (e.g. doorbell) get label -1 and only enter the false-alarm rate. A 5 s window with the most energy is taken from longer recordings.
- Demo: M2 augmented (fold 1), temperature-scaled with its validation T; falls back to M2 clean while the augmented checkpoint is absent. Alert card fires when the top-1 class is critical and its calibrated probability is at least τ.
- `m4frozen` (frozen PANNs + LR) stays a Week 2 fallback figure only; it is not one of the 12 pairs.
- Metric count: `all_metrics.csv` holds 6 metrics per prediction file, so the complete 12-pair grid is 960 × 6 = 5,760 rows.
