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

## Week 2 results (clean training, 5 folds, tag v0.2-baselines)
| Model | Clean accuracy | Critical recall | Accuracy at -5 dB |
|---|---|---|---|
| M1 MFCC+SVM | 45.9 ± 4.3% | 56.8% | 15.9% |
| M2 log-mel CNN | 73.0 ± 4.4% | 83.9% | 33.7% |
| M3 YAMNet + LR | 83.7 ± 2.2% | 90.7% | 45.4% |
| M4 CNN14 fine-tuned | 93.2 ± 1.9% | 97.9% | 69.8% |

- M4 is close to the published 94.7%, so the fallback is not needed. Frozen PANNs + LR (the fallback) gives 91.7%.
- M2: fold 1 is 74.3% against 79.3% in Week 1. The two training curves agree up to epoch 40; Week 1 reached its best checkpoint at epoch 53, the new run stopped at 52. Validation accuracy (about 160 clips) swings several points between epochs, so early stopping is noisy. Settings were left unchanged, because tuning after seeing test scores would bias the benchmark.
- YAMNet check: the single crying-baby clip used first (1-187207-A-20) is heard as speech/rooster. The check now uses all fold-1 clips of five classes (38/40 recognised, crying baby 7/8). `v0.2.1-yamnet` differs from `v0.2-baselines` only in that check.
- Week 2 checkpoints for M2 and M4 are in the output of the private Kaggle notebook `dhh-week2-gpu`.

## M2 recipe change (before any augmented training)
- M2 now uses a cosine learning-rate schedule from 1e-3 over 60 epochs with no early stop; the checkpoint with the best validation accuracy is still kept. Reason: with a constant rate, validation accuracy moved 3-6 points between late epochs, which would blur the clean-versus-augmented comparison.
- The choice was made from training and validation curves, applies to both M2 conditions, and the new result is kept whatever it scores. The earlier M2 numbers (73.0%) are superseded.
