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
| D9 | Real-world clips | ESC-50 classes only (plus non-ESC distractors for false alarms), owner Azka. **Changed 22 Dec 2026:** openly licensed third-party recordings (Freesound via FSD50K, licences in `real_world/SOURCES.csv`), not self-recorded, so they are in-the-wild clips from other people's microphones and rooms, not our campus rooms |
| D10 | Deadline / report format | Report as a Word document (`report/report.docx`, built from `report/sections/`), slides as `report/slides/final.pptx`. **Deadline still to be confirmed with the instructor**; the plan assumes Sun 3 Jan 2027 |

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

## M2 augmented: schedule change after a failed validation gate (before any metrics or figures were built)
- First run (60 epochs, same as clean): validation accuracy 0.746 against 0.822 clean (-7.6 points), outside the 3-point gate. The learning curves showed it had not converged (train accuracy 0.76 at epoch 60, validation still rising), unlike the clean run (train 0.99). The decision to retrain was taken from the validation gap and curves. The test predictions of that run had already been written in the same Kaggle notebook and were not used to tune anything else.
- Second run: same augmentation, `--epochs 120` (cosine over 120, best epoch on validation, patience unchanged), notebook `dhh-week3-m2-long`, code at v0.3-week3. Validation 0.833 vs 0.822 clean (+1.1), test-clean 0.798 vs 0.788 (+1.1). This is the run used everywhere.
- **Caveat for the report:** the M2 augmented arm was trained for twice as many epochs as the M2 clean arm (120 vs 60). Part of the augmented gain on M2 could come from the longer schedule rather than augmentation itself. The clean arm was not re-run at 120 epochs (its validation accuracy had plateaued by epoch ~55). M1, M3 and M4 arms use identical budgets in both conditions.
- The first run's metrics and learning curves are kept in `results/archive/m2_aug_60ep/`.

## Week 3 results (960/960 prediction files, 5,760 metric rows, no missing cells; tag v0.3-experiments)
Mean accuracy over 5 folds.

| | clean test | aug test | denoise test | aug - clean (val) | gate |
|---|---|---|---|---|---|
| M1 | 0.459 | 0.469 | 0.127 | +2.0 | pass |
| M2 | 0.788 | 0.798 | 0.377 | +1.1 | pass (after retrain) |
| M3 | 0.837 | 0.845 | 0.341 | -1.3 | pass |
| M4 | 0.932 | 0.915 | 0.615 | -2.3 | pass (within 3) |

- **RQ2, augmentation:** helps at every unseen DEMAND noise level for all four models. At 0 dB: M1 0.219→0.265, M2 0.504→0.582, M3 0.568→0.641, M4 0.797→0.840; at -5 dB M4 0.698→0.764. Largest gains on reverberation (M2 long RT60 0.529→0.676, M4 0.740→0.826). Clipping is unchanged or slightly worse at the heaviest level (M2 0.576→0.526 at 0.08), so noise+reverb augmentation does not transfer to clipping.
- **RQ2, denoiser first:** worst arm for every model on every condition, including clean input (M4 0.932→0.615, M2 0.788→0.377). The gate treats non-stationary background and many ESC-50 classes alike: texture classes are erased (M4 clean-input recall: train 0.98→0.00, rain 0.95→0.00, sea waves 0.95→0.00, footsteps 0.78→0.00), while transients survive (crow, cat, rooster, knock unchanged). Median RMS falls to 0.44 of the original. Denoiser also removes the steady tonal clock alarm, even from clean input; the siren survives. Denoising before classification is therefore not a free preprocessing step; it needs a classifier trained on denoised audio to be fair, which was out of scope (condition c uses the clean checkpoint by design).
- **Critical classes under noise (clean training):** M1 glass breaking falls to 0 recall at any noise level. M4 keeps critical recall 0.81 at 0 dB; M2 and M3 fall to 0.42 and 0.48. Critical recall is helped most by augmentation (M2 0 dB: 0.42→0.58).
- **Calibration:** temperatures are below 1 for M1, M3 and M4 (T 0.61-0.73 clean-trained), i.e. the models are under-confident on clean validation. On clean test input scaling lowers ECE for M1 (0.191→0.074), M3 (0.108→0.051) and the aug models, but on noisy test input (0 dB) ECE after scaling is *worse* than before for M1, M3 and M4 clean (e.g. M3 0.113→0.162, M4 0.054→0.074): a temperature fitted on clean validation does not transfer under distribution shift. The denoise condition is the worst calibrated (ECE 0.10-0.36).
- Mixed code versions reported by `check_preds` for the clean pairs are the Week 2 files (319b292, fd803e0, d63b4b6) next to the Week 3 additions (95c51b3). Model and prediction code did not change between them.

## T13 (FSD50K extra sounds): dropped (22 Dec 2026)
All Week 3 milestone boxes were ticked, so the roadmap's gate allowed T13, but it is optional and first in the cut-scope order. Decision: drop it and spend the time on the report. The real-world check already includes FSD50K doorbell clips as false-alarm distractors.

## Real-world check (38 third-party clips, 60 prediction files)
Results are in `results/tables/real_world.csv`. M4 > M3 > M2 > M1 as on ESC-50 (clean accuracy 0.897 / 0.764 / 0.661 / 0.315); the denoiser is the worst arm for every model; augmentation shows no consistent gain (M2 and M4 slightly lower, M1 and M3 slightly higher, all within a clip or two). One clip is worth 3.0 points of accuracy, 3.6 of critical recall and 10 of false-alarm rate. Missed by all clean-trained models: crying_baby_01 and rain_01. Only false alarms: doorbell_02 (M4, M2) and occasionally doorbell_01 and music_01. No clip was dropped or relabelled after seeing results.

## Week 4 (planned 22 Dec 2026, before any Week 4 number was computed)
Week 3 results (above) were already known when this was written. The comparison family is the one the roadmap
listed on 6 Dec (p. 21), fixed here before `stats.py` existed, so it is not chosen from the results.

- **Statistics (D7).** Exact McNemar test (binomial on the discordant clips) on the 2,000 clips pooled over the five
  test folds, paired by `clip_id`; Holm correction over one family of 28 planned comparisons:
  - within each model, (a) clean vs (b) augmentation and (a) clean vs (c) denoiser, on DEMAND noise at 0 and -5 dB
    (4 models x 2 x 2 = 16);
  - across models under (a), all 6 model pairs on clean test input and on 0 dB noise (12).
  Wilcoxon signed-rank over the 5 fold accuracies is reported next to each, with the caveat that with n = 5 the
  smallest possible two-sided p is 0.0625. No other comparison is tested; anything else in the report is descriptive.
- **AUC vs SNR.** Trapezoidal area under accuracy (and critical recall) over SNR = -5, 0, 5, 10, 20 dB, divided by
  25 dB, per (model, condition, fold); mean +- SD over folds. Clean input is not part of the curve.
- **False alarms.** At tau = 0.5 (D2), before and after temperature scaling. tau sweep 0.3-0.9 in steps of 0.1 on
  clean input and on 0 dB noise. Added measure (not in the proposal): alert recall = share of critical clips for
  which the alert fires for the correct class (top-1 is the true critical class with probability >= tau).
- **Latency (O3).** One CPU thread, batch 1, 10 warm-up runs, then 100 timed fold-1 clean test clips; median and
  IQR per clip in ms, feature extraction included; the denoiser timed on its own. M3 runs in a separate
  TensorFlow venv on the same machine (TensorFlow is not in the main environment).
- **M2 schedule control (`m2_clean120`).** The M2 augmented arm was trained for 120 epochs and the clean arm for 60
  (see above). A control run trains M2 on clean audio with the 120-epoch cosine schedule (everything else
  unchanged), evaluated on all 16 test conditions. It is an ablation: the 12 pairs, their numbers and the Holm family
  above do not change. Its comparisons (m2_clean120 vs m2_aug and vs m2_clean, on clean input, 0 and -5 dB; 6 tests)
  form a separate Holm family. The result is reported whichever way it goes.
- **Freeze.** Once the control run, statistics, latency and figures are in, the results are tagged `v1.0-results`.
  After that a bug is fixed only if it changes a headline number, and the fix is noted in the report.

## Week 4 results (22 Dec 2026, frozen at `v1.0-results`)
- **Reproduction.** Re-running `metrics`, `calibration` and `stats` after adding the control left every existing
  row byte-identical; the files only gained the control's rows (`all_metrics.csv` +480, `calibration.csv` +80,
  `condition_summary.csv` +16, `temperatures.csv` +5; the 12-pair grid is still 5,760 rows). The reliability figures
  changed in a few low-count bins because plots and stats now read T at full precision from `calibration.csv`
  instead of the 4-decimal `temperatures.csv` (one clip's false alarm differed before); no ECE value changed.
- **Statistics.** All 28 planned comparisons are significant after Holm (largest adjusted p 0.0018); Wilcoxon gives
  0.0625 everywhere (all five folds agree) except M2 clean vs aug at -5 dB (4/5 folds, 0.125).
- **M2 control.** 120-epoch clean M2: validation 84.7%, test 80.5% clean, 51.8% at 0 dB, 40.6% at -5 dB.
  vs aug: -0.7 clean (Holm 0.47), +6.5 at 0 dB (Holm < 0.0001, 5/5 folds), +2.6 at -5 dB (Holm 0.045, 3/5 folds).
  vs 60-epoch clean: +1.8 clean (Holm 0.027), +1.4 at 0 dB (Holm 0.095), +2.0 at -5 dB (Holm 0.015).
  So most of M2's augmentation gain at 0 dB is augmentation; about half of the -5 dB gain is the longer schedule.
  The 12 pairs keep the runs as trained; the report states the control next to them.
- **Latency** (Intel Core Ultra 7 155H, 1 thread, median per 5 s clip): M1 3.4 ms, M2 18.9 ms, M3 40.2 ms
  (TensorFlow venv), M4 365.9 ms, denoiser 43.6 ms.
- **Real-world clips vs ESC-50.** None of the 38 Freesound ids is an ESC-50 source recording (`src_file`); now a test.
- **DEMAND licence.** The Zenodo record lists CC BY 4.0 (rights) and CC BY-SA 3.0 (description); the stricter
  CC BY-SA 3.0 is followed for the demo's DEMAND excerpts.
- **Demo assets.** PSTATION and SPSQUARE are stored without the `_16k` suffix; the Week 3 demo built their paths by
  hand and would have failed for those two environments. Paths now come from `manifests/noise_test.csv`.
- **Report.** Word, built by `report/build_report.py` from `report/sections/` and tables generated from the CSVs.
