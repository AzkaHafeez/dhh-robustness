# Abstract

Phone apps that alert deaf and hard-of-hearing people to alarms, sirens and knocks rely on environmental sound classifiers trained and tested on clean clips. We built a robustness benchmark to measure what happens when those clips are not clean. A corruption pipeline adds unseen real-world noise (DEMAND, −5 to 20 dB SNR), measured-room reverberation, clipping and overlapping sounds to ESC-50. Four classifiers (MFCC + SVM, a log-mel CNN, YAMNet embeddings with logistic regression, fine-tuned PANNs CNN14), each clean-trained, trained with noise and reverberation augmentation, or placed behind a spectral-gating denoiser, are tested on all 16 conditions over the five official folds. Fine-tuned CNN14 is the most robust: at 0 dB it still finds 80.7% of the seven safety-critical sounds, against 41.8 to 48.6% for the CNN and YAMNet models. Augmentation with different noise and rooms improves accuracy on unseen noise for every model (all eight planned tests significant after Holm correction), while the denoiser lowers clean-input accuracy by 32 to 50 points and is the worst option on every condition. Temperature scaling fitted on clean audio does not transfer to noisy audio, and at a fixed threshold the main alert error is the missed critical sound, not the false alarm. We recommend fine-tuned CNN14 with augmentation and no bolt-on denoiser, and release the code, results and an interactive demo.

# Introduction

About 430 million people need rehabilitation for disabling hearing loss [1]. For them a smoke alarm, a siren, a car horn or a knock at the door can pass unnoticed. Android and iOS now listen for such sounds and turn them into visual or vibration alerts [2, 3], and research prototypes such as SoundWatch do the same on a smartwatch [4]. The classifiers behind these tools learn from curated clips in which one sound dominates, while homes and streets add traffic, chatter, echo and cheap microphones.

**Problem statement.** Sound-alert tools for deaf and hard-of-hearing (DHH) people rely on environmental sound classifiers that score 85 to 98% on clean benchmarks [5, 6, 7], yet accuracy falls from 85.2% to 49.5% when real tram noise is added at 0 dB SNR [5], and DHH users in a field study judged mobile sound recognition "not there yet" [8]. No study reports how often safety-critical sounds are missed or falsely triggered under controlled noise, reverberation, clipping and overlap, so developers cannot tell which model or robustness technique to deploy, and users receive alerts of unknown reliability.

This project builds a **robustness benchmark, not a new classifier**. A corruption pipeline damages clean ESC-50 clips in controlled, repeatable ways; four classifiers, each under three training conditions, are scored on what matters for alerts: missed critical sounds, false alarms, and whether the displayed confidence can be trusted.

## Research questions

- **RQ1.** How fast does each model family lose accuracy and critical-class recall as SNR falls from 20 dB to −5 dB, and under reverberation, clipping and overlap?
- **RQ2.** Does noise augmentation or a denoising front-end recover more performance on *unseen* noise?
- **RQ3.** Are the models' confidence scores reliable enough to trigger an alert, and does temperature scaling correct them?

## Objectives and what was delivered

*Table 1. Objectives and what was delivered.*

| | Objective | Delivered |
|---|---|---|
| O1 | Corruption engine: RMS-based SNR mixing, room-impulse reverberation, clipping, two-sound overlap | All four corruptions with unit tests; five frozen test manifests (one per fold) |
| O2 | 4 models × 3 conditions on ESC-50 with the official 5-fold cross-validation | 12 model–condition pairs × 16 test conditions × 5 folds = 960 prediction files |
| O3 | Alert-focused evaluation: critical recall, false-alarm rate, calibration error, CPU latency | `all_metrics.csv`, `calibration.csv`, `stats.csv`, `latency.csv` and the tables in this report |
| O4 | Gradio demo: upload a clip, add noise with a slider, watch the spectrogram and prediction change | Demo with noise, reverberation, clipping and denoiser controls (Section "Interactive demo"); runs locally or through a temporary public Gradio link; not yet hosted on a permanent Space |

The system is a research prototype, not a safety device.

# Related work

The project brief names five approaches; Table 2 groups prior work by them, plus the DHH prototypes that motivate this study (condensed from the proposal).

*Table 2. Existing approaches and their limitations.*

| Approach | Representative work and reported result | Limitation |
|---|---|---|
| MFCC + SVM | Piczak: SVM 39.6%, random forest 44.3% on ESC-50; human listeners 81.3% [9] | Clean clips only; no robustness curve for hand-crafted features |
| Mel spectrogram + CNN | Salamon and Bello: 79% on UrbanSound8K with augmentation [10]; CNN10 85.2% on ESC-50 [5] | Trained and tested on clean folds; one controlled noise study |
| Transfer learning | PANNs CNN14: 94.7% fine-tuned, about 91% frozen [6]; AST 95.6% [7]; YAMNet small enough for phones [11] | No published noise, reverberation or clipping sweep; YAMNet scores uncalibrated across classes |
| Noise augmentation | Background-noise mixing, mixup, SpecAugment, room-impulse convolution [10, 12, 13] | Gains reported on clean test sets, rarely on unseen noise or at 0 dB |
| Denoising first | A denoiser trained jointly with a detector improves low-SNR detection [14]; bolt-on enhancement worsened speech recognition in all 40 tested settings [15] | Never tested on non-speech alert sounds |
| DHH prototypes | SoundWatch: 81.2% on 20 classes, 97.6% on 3 urgent sounds, 3.4 s watch latency [4]; field study: "not there yet" [8] | No controlled noise benchmark; no false-alarm or calibration figures |

Two patterns stand out. Clean accuracy has saturated near human level, so a new architecture would add little. Noise type also matters more than SNR alone: Wang et al.'s CNN lost 14 points to Gaussian noise at 0 dB but 36 points to tram noise at the same level [5], and zero-shot CLAP models lose 12 to 30 points at 0 dB [16].

**Gap.** No published study compares classical, CNN and pretrained classifiers, with and without noise augmentation and denoising, across one controlled corruption grid (an SNR sweep with held-out real noise, reverberation, clipping and overlap), on the sounds DHH users need, using alert-relevant metrics: critical-class recall, false-alarm rate and confidence calibration.

# Data and corruption protocol

## Data

All audio is processed as 16 kHz mono. ESC-50 clips are resampled from 44.1 kHz and fixed at 80,000 samples (5 s).

*Table 3. Datasets.*

| Dataset | Role | Used here | Licence |
|---|---|---|---|
| ESC-50 [9] | clean clips, 50 classes, official 5 folds | 2,000 clips | CC BY-NC 3.0 |
| MUSAN [18] | training noise only | 930 noise and 660 music files, plus 300 babble mixtures of 3 to 5 speech files | CC BY 4.0 |
| DEMAND [19] | test noise only | 9 environments, channel 1 | CC BY-SA 3.0 (the Zenodo record also lists CC BY 4.0) |
| OpenSLR SLR28 [13] | room impulse responses (RIRs) | 3,000 simulated (training), 243 measured (testing) | Apache 2.0 |

Seven ESC-50 classes are treated as safety-critical: crying baby, door knock, siren, car horn, glass breaking, clock alarm and dog. Clock alarm stands in for fire and smoke alarms, which ESC-50 does not contain.

The nine DEMAND environments are DKITCHEN, DLIVING, DWASHING, OHALLWAY, OMEETING, OOFFICE, PSTATION, SPSQUARE and STRAFFIC.

**Splits.** Only the official folds are used. For test fold *k*, the other four folds form the training set, of which about 10% is held out for validation, stratified by class and grouped by source recording. Validation data is used for hyperparameter choice, early stopping and temperature fitting; the test fold is never used for any of them.

**Unseen test conditions.** Training and testing draw noise from different corpora (MUSAN against DEMAND) and reverberation from different RIR sets (simulated against measured). Automated tests check that no test file appears in a training list and that the augmentation code refuses test files.

## Corruption protocol

Each clip of each test fold is evaluated in 16 conditions.

*Table 4. The test grid: 16 conditions applied to every test fold.*

| Corruption | Levels | Method |
|---|---|---|
| none | clean | unchanged |
| additive noise | 20, 10, 5, 0, −5 dB SNR | a DEMAND segment is scaled to the target signal-to-noise ratio and added |
| reverberation | short, medium, long | convolution with a measured RIR |
| clipping | 0.5, 0.3, 0.15, 0.08 of peak | hard clipping, without re-normalisation |
| overlap | +5, 0, −5 dB | a clip of another class from the same test fold is mixed in |

**Signal level.** Many ESC-50 clips contain long silences, so the whole-clip RMS would understate the level of the sound. The signal RMS in the SNR and overlap ratios is therefore computed over active frames (25 ms frames within 40 dB of the loudest frame).

**Peak limiting.** If a mixture exceeds full scale, the whole mixture is scaled down. This leaves the SNR unchanged and prevents the noise test from also adding clipping.

**Reverberation.** Each RIR is trimmed to its direct-path peak, so reverberation adds no time shift, and normalised to unit energy. The output is cut to the input length and matched to the input RMS. Reverberation time (RT60) is estimated by Schroeder backward integration with a T20 fit, after truncating the response at its noise floor. Responses with RT60 below 0.1 s or with less than 30 dB of decay range are excluded. The bins are short (below 0.3 s, 31 RIRs), medium (0.3 to 0.7 s, 109 RIRs) and long (above 0.7 s, 103 RIRs).

**Overlap.** The label of a mixture remains the label of the target clip. Top-1 accuracy is the primary score and top-3 recall the secondary one.

**Reproducibility.** Every random choice (noise file and offset, RIR, interfering clip) is written to a test manifest, one per fold, frozen before any evaluation. A clip keeps the same noise segment at all five SNR levels and the same interfering clip at all three overlap levels, so that only the level changes along each curve. The corrupted test audio is generated once from these manifests and shared by all models.

![One siren clip under every corruption level: waveform and log-mel spectrogram](figures/corruption_panel.png)

*Figure 1. One siren clip under every test condition, as waveform (left) and log-mel spectrogram (right).*

## Training-time augmentation (condition b)

Each training clip is convolved with a random simulated RIR with probability 0.5, then mixed with a random MUSAN segment with probability 0.8 at an SNR drawn uniformly from 0 to 20 dB. Validation audio stays clean. Clipping and overlap are never used in training, so they remain unseen corruption types for the augmented models.

For the two feature-based models (M1 and M3) the same sampler writes three augmented copies of every clip once, offline, and the model is trained on the clean training clips plus the three copies of each. Only copies of training clips are used; validation and test clips stay clean and unaugmented. Both models train on identical copies, so their augmentation arms are directly comparable. M2 and M4 draw a fresh augmentation for every clip in every epoch.

## Denoising front-end (condition c)

Condition (c) keeps the clean-trained models and inserts a spectral-gating denoiser in front of them at test time: noisereduce 3.0.3 in non-stationary mode with the library's default settings (n_fft 1024, smoothing time constant 2 s, frequency mask smoothing 500 Hz, time mask smoothing 50 ms). The proposal does not fix these values, so the defaults are used unchanged and recorded. Every test clip, clean ones included, is denoised once and the same denoised audio is given to all four models. If the denoised clip exceeds full scale it is scaled down, as for the noisy mixtures. Nothing is retrained, and the temperature used for calibration is the clean model's.

# Models and training

Four classifiers, ordered by cost, share one interface: a 5-second, 16 kHz waveform goes in, 50 class probabilities come out (`Predictor.predict` in `src/models/base.py`). The same code path therefore serves training-time validation, the test grid, the real-world clips, the latency measurement and the demo.

*Table 5. The four classifiers.*

| Model | Input | Classifier | Training |
|---|---|---|---|
| M1 MFCC + SVM | 20 MFCCs (n_fft 1024, hop 320) plus deltas and delta-deltas, mean and SD over time: 120-d | RBF SVM on standardised features; probabilities by Platt scaling | scikit-learn, CPU; C ∈ {1, 10, 100} and γ ∈ {scale, 0.01, 0.001} chosen on validation |
| M2 log-mel CNN | 64-band log-mel (n_fft 1024, hop 320; 64 × 251), normalised per band with training-fold statistics | Four blocks of [3×3 conv, batch norm, ReLU] × 2 and 2×2 average pooling (32, 64, 128, 256 channels), global average pooling, dropout 0.3, linear layer | From scratch; Adam, learning rate 10⁻³ with a cosine schedule over 60 epochs, batch 32, mixed precision; the epoch with the best validation accuracy is kept |
| M3 YAMNet + LR | YAMNet frame embeddings [11], mean-pooled to 1,024-d | Logistic regression on standardised embeddings | C ∈ {0.01, 0.1, 1, 10} chosen on validation, 2,000 iterations |
| M4 CNN14 fine-tuned | PANNs CNN14 16 kHz [6] (AudioSet checkpoint, mAP 0.438), its own log-mel front end | All layers trainable; new linear head on the 2,048-d embedding; PANNs' SpecAugment kept | Adam, learning rate 10⁻⁴, batch 32, up to 30 epochs, early stopping on validation (patience 6) |

The PANNs checkpoint loaded with no missing or unexpected keys and gave sensible AudioSet labels on ESC-50 clips before fine-tuning. The proposal's fallback for M4, frozen CNN14 embeddings with logistic regression, was also trained: it reaches 91.7% clean accuracy against 93.2% for fine-tuning, so the fallback was not needed and is not one of the 12 pairs. The deep models were trained on Kaggle T4 GPUs; M1 and the M3 head on a laptop CPU.

## Splits and validation

For each test fold *k* the model trains on the other four folds, minus about 10% held out for validation, stratified by class and grouped by ESC-50 source recording (D1). Validation accuracy alone is used for hyperparameters, early stopping and the epoch choice, and validation predictions alone for fitting the temperature (RQ3). The test fold is used only by the evaluation runner, which is the single writer of test predictions.

## Training conditions

- **(a) Clean training** on the clean ESC-50 audio.
- **(b) Augmentation.** Each training clip is convolved with a random simulated room response (probability 0.5), then mixed with a random MUSAN noise, music or babble segment (probability 0.8) at an SNR drawn uniformly from 0 to 20 dB. M2 and M4 draw a fresh augmentation per clip and epoch; M1 and M3 train on the clean clips plus three offline augmented copies of each, the same copies for both. Validation stays clean, and hyperparameters are the same as in (a).
- **(c) Denoiser first.** The clean-trained model from (a), with a spectral-gating denoiser applied to every test clip (Methods). Nothing is retrained.

Clipping and overlap never appear in training, so for the augmented models they are unseen corruption types, as the proposal designed.

## Training history of M2 (reported in full)

Two changes were made to M2 before any augmented result was looked at, and one after a failed sanity gate.

1. **Learning-rate schedule.** With a constant learning rate, validation accuracy of clean M2 swung 3 to 6 points between late epochs. M2 was moved to a cosine schedule over 60 epochs (both conditions), chosen from training and validation curves only. Clean test accuracy went from 73.0 ± 4.4% to 78.8 ± 2.1%; the earlier numbers are superseded.
2. **Augmented M2, first run (60 epochs).** Validation accuracy was 74.6% against 82.2% for clean M2, a 7.6-point gap that failed the 3-point sanity gate. The training curve had not converged (training accuracy 0.76 at epoch 60, validation still rising).
3. **Augmented M2, second run (120 epochs).** Same augmentation, cosine over 120 epochs: validation 83.3% (+1.1 over clean). This run is used throughout; the first run is archived in `results/archive/m2_aug_60ep/`.

Because the augmented M2 was trained for twice as many epochs as the clean M2, part of its gain could come from the longer schedule. A **control run** therefore trained M2 on clean audio with the same 120-epoch schedule (`m2_clean120`); its result is reported in Results ("M2 schedule control"). M1, M3 and M4 use identical budgets in both conditions.

## Sanity gates (before any test-grid result was used)

Each augmented model's validation accuracy had to stay within about 3 points of its clean-trained version (roadmap recommendation). All four pass (Table 6): M1 +2.0, M2 +1.1 (after the retrain), M3 −1.3, M4 −2.3 points.

*Table 6. Accuracy on clean input (%, mean over folds): validation and test, by training condition.*

| Model | Validation (a) | Validation (b) | Test (a) | Test (b) | Test (c) | (b) − (a), test | (c) − (a), test |
|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | 45.9 | 47.9 | 45.9 | 46.9 | 12.7 | +1.0 | −33.2 |
| M2 log-mel CNN | 82.2 | 83.3 | 78.8 | 79.8 | 37.7 | +1.1 | −41.0 |
| M3 YAMNet + LR | 85.4 | 84.1 | 83.7 | 84.5 | 34.1 | +0.8 | −49.6 |
| M4 CNN14 fine-tuned | 95.7 | 93.5 | 93.2 | 91.5 | 61.5 | −1.7 | −31.6 |

# Evaluation protocol

Every model–condition pair predicts all 16 test conditions of all 5 test folds (400 clips each): 12 × 16 × 5 = 960 prediction files, each storing probabilities, log-probabilities, labels, clip identifiers and the git commit of the code. All metrics, calibration results and statistics are computed from these files, so nothing is retrained to evaluate.

## Metrics

- **Accuracy and macro-F1** over the 50 classes.
- **Critical recall:** mean per-class recall over the 7 critical classes (crying baby, door knock, siren, car horn, glass breaking, clock alarm, dog; D4).
- **False-alarm rate (D2):** an alert fires when the top-1 class is critical and its probability is at least τ = 0.5. The false-alarm rate is the share of the 1,720 non-critical clips (43 classes × 40) that fire an alert.
- **Alert recall** (added in Week 4, not a proposal metric): the share of critical clips for which the alert fires *for the correct class*. It is the other side of the τ trade-off: a stricter τ lowers false alarms and alert recall together.
- **Top-3 recall** for overlap, where the interfering sound may legitimately win (D6).
- **Expected calibration error (ECE):** 15 equal-width confidence bins, top-1 confidence against top-1 accuracy.
- **Area under the accuracy-vs-SNR curve (AUC):** trapezoidal area over SNR = −5, 0, 5, 10, 20 dB divided by 25 dB, so it reads as the mean accuracy over the SNR range. The same is computed for critical recall.
- **CPU latency:** one thread, batch 1, 10 warm-up clips, then 100 timed fold-1 test clips; median and interquartile range per clip, feature extraction included; the denoiser timed on its own.

All results are means and standard deviations over the five folds.

## Temperature scaling (RQ3)

For each model, condition and fold, one temperature *T* minimises the negative log-likelihood of softmax(log *p* / *T*) on that fold's **validation** predictions (bounded search over 0.05 to 20) [20]. It is then applied unchanged to every test condition. M1's log-probabilities are the logs of its Platt-scaled probabilities. The denoise condition reuses the clean model's *T*, since it is the same model. The temperature is fitted on clean validation audio only, so the noisy test conditions also measure how well calibration survives a distribution shift.

## Statistical tests (D7)

The comparison family was fixed before any Week 4 number was computed (`decisions.md`, Week 4), following the roadmap's planned list:

- within each model, (a) clean training against (b) augmentation and against (c) the denoiser, on DEMAND noise at 0 and −5 dB (16 tests);
- across models under (a), all six model pairs on clean input and at 0 dB (12 tests).

Each comparison uses an **exact McNemar test** on the 2,000 clips pooled over the five folds, paired by clip (the two prediction files must list the same clips in the same order, which the code checks). The 28 p-values are corrected with **Holm's** step-down method. A **Wilcoxon signed-rank test** over the five fold accuracies is reported next to it, computed exactly by enumerating all 32 sign assignments. With n = 5 its smallest possible two-sided p is 0.0625, so it can never reach 0.05; it is reported because the proposal names it, not as the main test. The M2 schedule control forms a second, separate Holm family of six tests.

## Real-world check

38 openly licensed third-party recordings from Freesound (via FSD50K) replace the planned self-recorded campus clips (D9, changed 22 Dec 2026; licences in `real_world/SOURCES.csv`). 33 are ESC-50 classes (28 of them critical) and 5 are other sounds (two doorbells, speech, music, a microwave), which can only count as false alarms. None of them is a source recording of an ESC-50 clip (their Freesound ids were checked against ESC-50's `src_file`; `tests/test_no_leakage.py`). The loudest 5-second window of each is used. Every fold's model predicts every clip and the table reports the mean over the five folds. With so few clips one clip moves accuracy by 3.0 points, critical recall by 3.6 points and the false-alarm rate by 10 points (10 non-critical clips), so this is a sanity check, not a statistical result. No clip was dropped or relabelled after seeing results.

# Results

All numbers are means (± standard deviation where shown) over the five official ESC-50 folds and come from the files under `results/` at tag `v1.0-results`. Test noise (DEMAND) and test room responses (measured SLR28) were never seen in training.

## Clean baselines

*Table 7. Clean training, clean test input (`results/tables/clean_baselines.csv`).*

| Model | Accuracy (%) | Macro-F1 (%) | Critical recall (%) | False alarms at τ = 0.5 (%) | ECE |
|---|---|---|---|---|---|
| M1 MFCC + SVM | 45.9 ± 4.3 | 45.2 ± 3.9 | 56.8 ± 9.0 | 0.47 ± 0.60 | 0.191 |
| M2 log-mel CNN | 78.8 ± 2.1 | 77.9 ± 2.0 | 85.7 ± 3.6 | 0.99 ± 0.49 | 0.058 |
| M3 YAMNet + LR | 83.7 ± 2.2 | 83.5 ± 2.1 | 90.7 ± 5.0 | 0.58 ± 0.74 | 0.108 |
| M4 CNN14 fine-tuned | 93.2 ± 1.9 | 93.0 ± 1.9 | 97.9 ± 2.3 | 0.23 ± 0.24 | 0.035 |

The order matches the literature (Table 8): M1 at 45.9% is a little above Piczak's MFCC baselines (SVM 39.6%, random forest 44.3% [9]); M2 at 78.8%, from a small four-block CNN trained from scratch, is below the 85.2% reported for CNN10 [5]; and M4 at 93.2% is close to the published 94.7% for fine-tuned CNN14 [6]. On clean audio every model raises few false alarms (0.2% to 1.0% of non-critical clips), and the three stronger models find 86 to 98% of critical sounds.

## RQ1: how fast does performance fall?

### Additive noise

![Accuracy and critical recall against SNR, clean-trained models](../results/figures/snr_clean.png)

*Figure 2. Clean-trained models under unseen DEMAND noise.*

*Table 8. Accuracy (%) under DEMAND noise, with the area under the accuracy-vs-SNR curve (`auc_snr.csv`).*

| Model | Training | clean | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB | AUC (−5 to 20 dB) |
|---|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 45.9 | 40.8 | 34.3 | 28.4 | 21.9 | 15.9 | 30.1 ± 3.4 |
| M1 MFCC + SVM | (b) augmentation | 46.9 | 43.6 | 38.1 | 33.3 | 26.5 | 18.4 | 34.0 ± 4.9 |
| M1 MFCC + SVM | (c) denoiser | 12.7 | 10.0 | 7.2 | 6.5 | 5.3 | 4.2 | 6.9 ± 1.9 |
| M2 log-mel CNN | (a) clean | 78.8 | 73.2 | 66.3 | 60.1 | 50.4 | 38.6 | 60.5 ± 1.2 |
| M2 log-mel CNN | (b) augmentation | 79.8 | 77.8 | 74.1 | 68.5 | 58.2 | 43.3 | 67.5 ± 0.5 |
| M2 log-mel CNN | (c) denoiser | 37.7 | 35.8 | 31.1 | 27.3 | 23.2 | 18.4 | 28.4 ± 3.6 |
| M3 YAMNet + LR | (a) clean | 83.7 | 75.8 | 70.6 | 65.5 | 56.8 | 45.4 | 65.3 ± 2.6 |
| M3 YAMNet + LR | (b) augmentation | 84.5 | 80.2 | 76.3 | 72.0 | 64.0 | 52.2 | 71.4 ± 1.8 |
| M3 YAMNet + LR | (c) denoiser | 34.1 | 29.7 | 26.2 | 22.7 | 18.9 | 15.5 | 23.7 ± 1.1 |
| M4 CNN14 fine-tuned | (a) clean | 93.2 | 92.8 | 90.3 | 86.2 | 79.7 | 69.8 | 85.8 ± 2.3 |
| M4 CNN14 fine-tuned | (b) augmentation | 91.5 | 91.6 | 90.2 | 88.1 | 84.0 | 76.4 | 87.5 ± 1.4 |
| M4 CNN14 fine-tuned | (c) denoiser | 61.5 | 61.0 | 57.9 | 54.8 | 48.7 | 41.8 | 54.4 ± 2.3 |

*Table 9. Critical recall (%) under DEMAND noise.*

| Model | Training | clean | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB | AUC (−5 to 20 dB) |
|---|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 56.8 | 42.9 | 33.9 | 24.6 | 14.6 | 10.0 | 27.6 ± 3.1 |
| M1 MFCC + SVM | (b) augmentation | 66.4 | 52.9 | 46.1 | 42.1 | 30.4 | 17.1 | 40.6 ± 9.2 |
| M1 MFCC + SVM | (c) denoiser | 33.6 | 26.4 | 20.7 | 18.6 | 16.1 | 12.1 | 19.6 ± 4.8 |
| M2 log-mel CNN | (a) clean | 85.7 | 69.6 | 58.2 | 51.8 | 41.8 | 28.6 | 53.0 ± 3.7 |
| M2 log-mel CNN | (b) augmentation | 87.5 | 82.9 | 79.6 | 72.5 | 58.2 | 43.6 | 71.0 ± 4.5 |
| M2 log-mel CNN | (c) denoiser | 61.1 | 50.4 | 36.8 | 30.4 | 23.6 | 17.5 | 33.6 ± 7.4 |
| M3 YAMNet + LR | (a) clean | 90.7 | 70.7 | 63.6 | 58.2 | 48.6 | 36.8 | 58.2 ± 4.9 |
| M3 YAMNet + LR | (b) augmentation | 92.9 | 79.3 | 73.2 | 70.0 | 62.9 | 49.6 | 69.4 ± 2.6 |
| M3 YAMNet + LR | (c) denoiser | 59.3 | 42.5 | 33.6 | 25.0 | 18.2 | 12.1 | 28.4 ± 4.2 |
| M4 CNN14 fine-tuned | (a) clean | 97.9 | 96.8 | 92.1 | 87.1 | 80.7 | 71.1 | 87.7 ± 0.8 |
| M4 CNN14 fine-tuned | (b) augmentation | 97.1 | 97.5 | 95.4 | 93.6 | 88.6 | 82.5 | 92.8 ± 2.2 |
| M4 CNN14 fine-tuned | (c) denoiser | 81.4 | 78.9 | 74.3 | 70.0 | 61.8 | 53.6 | 69.8 ± 4.2 |

Every model loses accuracy steadily as SNR falls, and the gap between model families widens rather than closes. From clean input to −5 dB, clean-trained M1 falls from 45.9% to 15.9%, M2 from 78.8% to 38.6%, M3 from 83.7% to 45.4% and M4 from 93.2% to 69.8%. Averaged over the SNR range (AUC), M4 keeps 85.8% accuracy against 65.3% for M3, 60.5% for M2 and 30.1% for M1. Clean-trained M2 at 0 dB (50.4%) is close to the 49.5% Wang et al. report for a CNN at 0 dB of tram noise [5], although the noise recordings differ. At 0 dB, where the noise is as loud as the sound, M4 still finds 80.7% of critical sounds while M2 (41.8%) and M3 (48.6%) miss more than half; M1 finds 14.6%. Every cross-model difference under clean training is significant after Holm correction, on clean input and at 0 dB (Table 12).

![Recall of each critical class against SNR](../results/figures/critical_heatmap_clean.png)

*Figure 3. Recall of each critical class, clean training, pooled over folds.*

The critical classes do not degrade alike (Figure 3). Siren and car horn hold up best: at 0 dB clean-trained M4 still recognises 92% of each, and even M2 recognises 60% and 68%. Glass breaking and door knocks, short transients, suffer most: at 0 dB M2 finds 15% of glass breaking and M3 10% of door knocks, and M1 finds no glass breaking at any SNR, even 20 dB. For M4 the weakest critical classes at −5 dB are door knock (50%) and crying baby (52%).

### Reverberation, clipping and overlap

![Accuracy under reverberation, clipping and overlap](../results/figures/reverb_clip_overlap.png)

*Figure 4. Accuracy under measured-room reverberation, clipping and overlap, by training condition.*

*Table 10. Accuracy (%) under reverberation (RT60 bin), clipping (fraction of peak) and overlap (target-to-interferer ratio, dB).*

| Model | Training | rev short | rev medium | rev long | clip 0.5 | clip 0.3 | clip 0.15 | clip 0.08 | ovl 5 | ovl 0 | ovl −5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 38.8 | 37.4 | 32.8 | 43.5 | 41.8 | 36.2 | 30.8 | 22.2 | 17.4 | 11.9 |
| M1 MFCC + SVM | (b) augmentation | 40.0 | 38.0 | 35.2 | 45.1 | 42.6 | 37.4 | 31.9 | 25.6 | 19.4 | 13.4 |
| M1 MFCC + SVM | (c) denoiser | 12.4 | 12.6 | 11.3 | 11.7 | 10.5 | 9.6 | 9.0 | 5.3 | 4.5 | 4.0 |
| M2 log-mel CNN | (a) clean | 59.9 | 57.0 | 52.9 | 78.1 | 76.1 | 68.8 | 57.6 | 43.2 | 32.5 | 23.1 |
| M2 log-mel CNN | (b) augmentation | 72.2 | 69.8 | 67.6 | 79.3 | 77.7 | 67.4 | 52.6 | 53.0 | 36.8 | 22.3 |
| M2 log-mel CNN | (c) denoiser | 33.2 | 30.6 | 28.6 | 37.0 | 35.9 | 33.5 | 30.0 | 19.0 | 14.7 | 10.5 |
| M3 YAMNet + LR | (a) clean | 63.6 | 57.6 | 51.7 | 83.3 | 80.7 | 73.0 | 61.3 | 48.6 | 39.3 | 28.6 |
| M3 YAMNet + LR | (b) augmentation | 70.5 | 66.3 | 60.2 | 83.7 | 81.7 | 75.6 | 64.8 | 51.8 | 40.8 | 31.1 |
| M3 YAMNet + LR | (c) denoiser | 28.6 | 26.0 | 24.6 | 33.9 | 31.9 | 27.0 | 21.9 | 15.2 | 12.1 | 8.7 |
| M4 CNN14 fine-tuned | (a) clean | 83.0 | 78.8 | 74.1 | 93.2 | 91.2 | 86.5 | 78.8 | 58.7 | 46.4 | 32.9 |
| M4 CNN14 fine-tuned | (b) augmentation | 87.4 | 85.4 | 82.6 | 91.3 | 90.3 | 86.5 | 78.0 | 64.8 | 48.9 | 31.9 |
| M4 CNN14 fine-tuned | (c) denoiser | 55.4 | 45.5 | 43.6 | 60.6 | 58.2 | 53.8 | 48.4 | 36.4 | 28.1 | 19.8 |

- **Reverberation** costs every model accuracy, more as RT60 grows: from clean input to the long bin (RT60 > 0.7 s), clean-trained M2 drops from 78.8% to 52.9%, M3 from 83.7% to 51.7% and M4 from 93.2% to 74.1%.
- **Clipping** is mild down to 0.3 of the peak (M4 91.2%, M3 80.7%, M2 76.1%) and costs 14 to 22 points at 0.08 for the three stronger models (M4 78.8%, M3 61.3%, M2 57.6%).
- **Overlap** is the hardest corruption. With an interfering clip of another class at equal level (0 dB), even M4 labels only 46.4% of clips with the target class; at −5 dB, 32.9%. Top-3 recall (Table 11) shows the target is often still among the leading guesses (M4: 69.0% at 0 dB), so part of this "error" is the model hearing the louder or more salient sound, which an alert system could use by alerting on any critical class in the top few.

*Table 11. Overlap: top-1 accuracy and top-3 recall of the target class (%).*

| Model | Training | top-1, 5 dB | top-3, 5 dB | top-1, 0 dB | top-3, 0 dB | top-1, −5 dB | top-3, −5 dB |
|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 22.2 | 41.2 | 17.4 | 34.2 | 11.9 | 27.2 |
| M1 MFCC + SVM | (b) augmentation | 25.6 | 47.0 | 19.4 | 38.1 | 13.4 | 29.1 |
| M1 MFCC + SVM | (c) denoiser | 5.3 | 11.2 | 4.5 | 10.0 | 4.0 | 9.7 |
| M2 log-mel CNN | (a) clean | 43.2 | 63.2 | 32.5 | 52.4 | 23.1 | 40.4 |
| M2 log-mel CNN | (b) augmentation | 53.0 | 75.6 | 36.8 | 59.5 | 22.3 | 41.5 |
| M2 log-mel CNN | (c) denoiser | 19.0 | 34.0 | 14.7 | 27.9 | 10.5 | 21.9 |
| M3 YAMNet + LR | (a) clean | 48.6 | 66.5 | 39.3 | 56.3 | 28.6 | 46.6 |
| M3 YAMNet + LR | (b) augmentation | 51.8 | 69.6 | 40.8 | 59.5 | 31.1 | 47.6 |
| M3 YAMNet + LR | (c) denoiser | 15.2 | 28.4 | 12.1 | 23.7 | 8.7 | 18.4 |
| M4 CNN14 fine-tuned | (a) clean | 58.7 | 77.9 | 46.4 | 69.0 | 32.9 | 56.2 |
| M4 CNN14 fine-tuned | (b) augmentation | 64.8 | 82.8 | 48.9 | 72.7 | 31.9 | 57.1 |
| M4 CNN14 fine-tuned | (c) denoiser | 36.4 | 54.9 | 28.1 | 47.1 | 19.8 | 35.8 |

## RQ2: augmentation or denoising?

![Clean training against augmentation and the denoiser, per model](../results/figures/rq2_conditions.png)

*Figure 5. Accuracy and critical recall under DEMAND noise for the three training conditions.*

![Area under the accuracy and critical-recall curves over SNR](../results/figures/auc_snr.png)

*Figure 6. Area under the curve over SNR −5 to 20 dB, per model and training condition.*

**Augmentation helps on unseen noise, for every model.** With MUSAN noise and simulated rooms in training, accuracy on unseen DEMAND noise rises at every SNR level for M1, M2 and M3, and for M4 from 5 dB down (at 20 and 10 dB augmented M4 is 1.2 and 0.1 points lower). At 0 dB: M1 21.9% → 26.5%, M2 50.4% → 58.2%, M3 56.8% → 64.0%, M4 79.7% → 84.0%; at −5 dB M4 rises from 69.8% to 76.4%. All eight augmentation comparisons (four models, 0 and −5 dB) are significant after Holm correction (Table 12). The gain is larger for critical sounds than for accuracy overall: at 0 dB, critical recall rises from 41.8% to 58.2% for M2, from 48.6% to 62.9% for M3 and from 80.7% to 88.6% for M4 (Table 9). Augmentation costs little on clean input (Table 8, clean column: from −1.7 points for M4 to +1.05 for M2). It also helps on measured-room reverberation (long RT60: M2 52.9% → 67.6%, M4 74.1% → 82.6%), a room set it never saw. It does not transfer to clipping, which it never saw either: at the heaviest level (0.08) M2 drops from 57.6% to 52.6% and M4 is unchanged (78.8% → 78.0%). For overlap it helps at +5 dB (by 3 to 10 points) and is mixed at −5 dB (−1.0 to +2.5 points).

**The denoiser hurts, for every model and every condition, clean input included.** Spectral gating in front of the clean-trained models lowers clean-input accuracy by 32 to 50 points (M4 93.2% → 61.5%, M2 78.8% → 37.7%), and it is the worst arm on every one of the 16 test conditions. All eight denoiser comparisons are significant after Holm correction. The reason is visible per class: non-stationary spectral gating treats steady sound textures as background, so classes that *are* textures are erased (for M4 on clean input, recall of train, rain and sea waves falls from 95–98% to 0%, footsteps from 78% to 0%), while short transients survive (crow, cat, rooster and door knock barely change). Critical sounds lose recall on clean input as well (M4: 97.9% → 81.4% averaged over the seven classes; clock alarm 98% → 70%, siren 100% → 90%). The gate also lowers the median clip RMS to 0.44 of the original. In this design the classifier was never trained on denoised audio, which the proposal fixed deliberately; a classifier retrained on denoised audio might do better, and that was out of scope.

*Table 12. Planned comparisons: exact McNemar test on 2,000 pooled clips with Holm correction over the 28 tests, and exact Wilcoxon over the 5 folds (`results/tables/stats.csv`). B − A is in accuracy points.*

| A | B | Test input | Acc. A (%) | Acc. B (%) | B − A (pts) | Clips A only / B only | McNemar p | Holm p | Folds B better | Wilcoxon p (n = 5) |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 (a) clean | M1 (b) augmentation | noise 0 dB | 21.9 | 26.5 | +4.6 | 123 / 215 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M1 (b) augmentation | noise −5 dB | 15.9 | 18.4 | +2.5 | 99 / 149 | 0.0018 | 0.0018 | 5/5 | 0.0625 |
| M1 (a) clean | M1 (c) denoiser | noise 0 dB | 21.9 | 5.3 | −16.6 | 410 / 79 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M1 (a) clean | M1 (c) denoiser | noise −5 dB | 15.9 | 4.2 | −11.8 | 298 / 63 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M2 (a) clean | M2 (b) augmentation | noise 0 dB | 50.4 | 58.2 | +7.8 | 161 / 318 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 (a) clean | M2 (b) augmentation | noise −5 dB | 38.6 | 43.3 | +4.7 | 187 / 280 | < 0.0001 | < 0.0001 | 4/5 | 0.1250 |
| M2 (a) clean | M2 (c) denoiser | noise 0 dB | 50.4 | 23.2 | −27.2 | 717 / 173 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M2 (a) clean | M2 (c) denoiser | noise −5 dB | 38.6 | 18.4 | −20.2 | 576 / 172 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M3 (a) clean | M3 (b) augmentation | noise 0 dB | 56.8 | 64.0 | +7.3 | 69 / 215 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M3 (a) clean | M3 (b) augmentation | noise −5 dB | 45.4 | 52.2 | +6.9 | 75 / 212 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M3 (a) clean | M3 (c) denoiser | noise 0 dB | 56.8 | 18.9 | −37.9 | 868 / 110 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M3 (a) clean | M3 (c) denoiser | noise −5 dB | 45.4 | 15.5 | −29.9 | 707 / 109 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M4 (a) clean | M4 (b) augmentation | noise 0 dB | 79.7 | 84.0 | +4.3 | 63 / 149 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M4 (a) clean | M4 (b) augmentation | noise −5 dB | 69.8 | 76.4 | +6.7 | 79 / 212 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M4 (a) clean | M4 (c) denoiser | noise 0 dB | 79.7 | 48.7 | −31.0 | 710 / 90 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M4 (a) clean | M4 (c) denoiser | noise −5 dB | 69.8 | 41.8 | −28.0 | 673 / 113 | < 0.0001 | < 0.0001 | 0/5 | 0.0625 |
| M1 (a) clean | M2 (a) clean | clean input | 45.9 | 78.8 | +32.9 | 92 / 749 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M2 (a) clean | noise 0 dB | 21.9 | 50.4 | +28.5 | 102 / 672 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M3 (a) clean | clean input | 45.9 | 83.7 | +37.8 | 86 / 842 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M3 (a) clean | noise 0 dB | 21.9 | 56.8 | +34.8 | 94 / 791 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M4 (a) clean | clean input | 45.9 | 93.2 | +47.2 | 28 / 973 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M1 (a) clean | M4 (a) clean | noise 0 dB | 21.9 | 79.7 | +57.8 | 34 / 1190 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 (a) clean | M3 (a) clean | clean input | 78.8 | 83.7 | +5.0 | 169 / 268 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 (a) clean | M3 (a) clean | noise 0 dB | 50.4 | 56.8 | +6.3 | 193 / 320 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 (a) clean | M4 (a) clean | clean input | 78.8 | 93.2 | +14.4 | 54 / 342 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 (a) clean | M4 (a) clean | noise 0 dB | 50.4 | 79.7 | +29.3 | 65 / 651 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M3 (a) clean | M4 (a) clean | clean input | 83.7 | 93.2 | +9.4 | 62 / 251 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M3 (a) clean | M4 (a) clean | noise 0 dB | 56.8 | 79.7 | +22.9 | 72 / 531 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |

All 28 planned differences are significant after Holm correction (the largest Holm-adjusted p is 0.0018). The fold-level Wilcoxon test agrees in direction everywhere: in 27 of 28 comparisons all five folds point the same way (p = 0.0625, the smallest value possible with five folds), and in the remaining one, M2 with augmentation at −5 dB, four of five folds do (p = 0.125).

### M2 schedule control

The augmented M2 was trained for 120 epochs and the clean M2 for 60, so part of the augmentation gain could come from the longer schedule. The control run trains M2 on clean audio with the same 120-epoch schedule (Section 4). Its results form a separate Holm family of six planned comparisons, fixed in `decisions.md` before the run.

*Table 17. M2 schedule control: the three M2 runs (accuracy and critical recall in %, mean ± SD over folds).*

| Run | Epochs | Validation (%) | Accuracy clean (%) | Accuracy 0 dB (%) | Accuracy −5 dB (%) | Critical recall 0 dB (%) |
|---|---|---|---|---|---|---|
| (a) clean | 60 | 82.2 ± 5.2 | 78.8 ± 2.1 | 50.4 ± 0.9 | 38.6 ± 2.2 | 41.8 ± 6.4 |
| clean, 120 epochs (control) | 120 | 84.7 ± 5.0 | 80.5 ± 2.8 | 51.8 ± 2.8 | 40.6 ± 3.0 | 43.6 ± 6.0 |
| (b) augmentation | 120 | 83.3 ± 4.1 | 79.8 ± 1.3 | 58.2 ± 1.4 | 43.3 ± 1.2 | 58.2 ± 6.6 |

*Table 18. M2 schedule control: exact McNemar tests, Holm-corrected within the family of six, with the fold-level Wilcoxon test.*

| A | B | Test input | Acc. A (%) | Acc. B (%) | B − A (pts) | Clips A only / B only | McNemar p | Holm p | Folds B better | Wilcoxon p (n = 5) |
|---|---|---|---|---|---|---|---|---|---|---|
| M2 clean, 120 epochs (control) | M2 (b) augmentation | clean input | 80.5 | 79.8 | −0.7 | 171 / 157 | 0.4729 | 0.4729 | 2/5 | 0.7500 |
| M2 clean, 120 epochs (control) | M2 (b) augmentation | noise 0 dB | 51.8 | 58.2 | +6.5 | 179 / 308 | < 0.0001 | < 0.0001 | 5/5 | 0.0625 |
| M2 clean, 120 epochs (control) | M2 (b) augmentation | noise −5 dB | 40.6 | 43.3 | +2.6 | 202 / 255 | 0.0149 | 0.0447 | 3/5 | 0.3125 |
| M2 clean, 120 epochs (control) | M2 (a) clean | clean input | 80.5 | 78.8 | −1.8 | 97 / 62 | 0.0068 | 0.0273 | 0/5 | 0.0625 |
| M2 clean, 120 epochs (control) | M2 (a) clean | noise 0 dB | 51.8 | 50.4 | −1.4 | 107 / 79 | 0.0474 | 0.0949 | 2/5 | 0.4375 |
| M2 clean, 120 epochs (control) | M2 (a) clean | noise −5 dB | 40.6 | 38.6 | −2.0 | 107 / 67 | 0.0030 | 0.0150 | 1/5 | 0.1250 |

The longer schedule alone helps a little: the 120-epoch clean model gains 1.8 points on clean input (Holm p = 0.027) and 2.0 points at −5 dB (Holm p = 0.015), and 1.4 points at 0 dB, which is not significant (Holm p = 0.095). Against this equal-budget control, augmentation still adds 6.5 points at 0 dB (Holm p < 0.0001, better in all five folds) and 2.6 points at −5 dB (Holm p = 0.045, better in only three of five folds), and makes no significant difference on clean input (−0.7 points, Holm p = 0.47). So most of M2's augmentation gain at 0 dB (6.5 of 7.8 points) is due to augmentation, but at −5 dB about half of the 4.7-point gain in Table 12 comes from the longer schedule. Elsewhere in this section the M2 runs are compared as trained; this control is the fairer estimate of the augmentation effect for M2.

## RQ3: can the confidence be trusted?

![Reliability before and after temperature scaling, clean input](../results/figures/reliability_clean.png)

*Figure 7. Reliability diagrams on clean test input, before and after temperature scaling (pooled over folds).*

![Reliability before and after temperature scaling, 0 dB noise](../results/figures/reliability_noise0.png)

*Figure 8. The same at 0 dB DEMAND noise.*

*Table 13. Temperature (mean over folds) and ECE before → after temperature scaling.*

| Model | Training | T (mean of folds) | ECE clean: before → after | ECE 0 dB: before → after | ECE −5 dB: before → after |
|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 0.61 | 0.191 → 0.074 | 0.053 → 0.140 | 0.044 → 0.187 |
| M1 MFCC + SVM | (b) augmentation | 0.83 | 0.099 → 0.076 | 0.101 → 0.143 | 0.123 → 0.191 |
| M1 MFCC + SVM | (c) denoiser | 0.61 | 0.143 → 0.323 | 0.185 → 0.363 | 0.191 → 0.369 |
| M2 log-mel CNN | (a) clean | 0.99 | 0.058 → 0.060 | 0.144 → 0.151 | 0.220 → 0.223 |
| M2 log-mel CNN | (b) augmentation | 0.91 | 0.061 → 0.065 | 0.081 → 0.103 | 0.158 → 0.189 |
| M2 log-mel CNN | (c) denoiser | 0.99 | 0.248 → 0.251 | 0.363 → 0.366 | 0.399 → 0.401 |
| M3 YAMNet + LR | (a) clean | 0.72 | 0.108 → 0.051 | 0.113 → 0.162 | 0.137 → 0.231 |
| M3 YAMNet + LR | (b) augmentation | 0.62 | 0.131 → 0.064 | 0.099 → 0.088 | 0.071 → 0.135 |
| M3 YAMNet + LR | (c) denoiser | 0.72 | 0.198 → 0.315 | 0.342 → 0.470 | 0.369 → 0.499 |
| M4 CNN14 fine-tuned | (a) clean | 0.73 | 0.035 → 0.037 | 0.054 → 0.074 | 0.060 → 0.104 |
| M4 CNN14 fine-tuned | (b) augmentation | 0.66 | 0.056 → 0.044 | 0.075 → 0.049 | 0.078 → 0.065 |
| M4 CNN14 fine-tuned | (c) denoiser | 0.73 | 0.091 → 0.153 | 0.104 → 0.198 | 0.119 → 0.223 |

Three findings answer RQ3.

1. **On clean input the models are reasonably calibrated, and mostly *under*-confident.** Fitted temperatures are below 1 for M1, M3 and M4 (0.61 to 0.73 for the clean-trained models), meaning their probabilities should be sharper, and close to 1 for M2 (0.99). Temperature scaling lowers clean-input ECE where it was high (M1 0.191 → 0.074, M3 0.108 → 0.051) and leaves the already well-calibrated M2 and M4 about where they were (M4 0.035 → 0.037).
2. **A temperature fitted on clean validation audio does not transfer to noisy audio.** At 0 dB, scaling makes ECE *worse* for clean-trained M1 (0.053 → 0.140), M3 (0.113 → 0.162) and M4 (0.054 → 0.074), and slightly for M2 (0.144 → 0.151); at −5 dB more so (M3 0.137 → 0.231). Noise makes the models less accurate without making them proportionally less confident, and sharpening the probabilities on top of that over-states confidence further. Scaling helps under noise only for augmented models: M4 at 0 dB (0.075 → 0.049) and −5 dB (0.078 → 0.065), the lowest ECE after scaling of any pair at both levels, and M3 at 0 dB (0.099 → 0.088).
3. **The denoiser arm is the worst calibrated.** Before scaling its ECE is 0.09 to 0.40 and the highest of the three arms in every cell but one (M1 on clean input); after scaling it is the highest in every cell. Scaling makes it worse because the denoised audio is far from the clean validation audio the temperature came from.

### Alerts at τ = 0.5

*Table 14. False-alarm rate and alert recall at τ = 0.5 (%), before → after temperature scaling (`false_alarm.csv`).*

| Model | Training | False alarms clean (%) | Alert recall clean (%) | False alarms 0 dB (%) | Alert recall 0 dB (%) |
|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 0.47 → 2.27 | 21.1 → 42.1 | 0.06 → 0.93 | 2.1 → 6.1 |
| M1 MFCC + SVM | (b) augmentation | 1.22 → 2.15 | 31.4 → 38.6 | 0.41 → 0.70 | 10.7 → 15.0 |
| M1 MFCC + SVM | (c) denoiser | 1.10 → 5.47 | 13.6 → 23.2 | 1.45 → 6.22 | 5.0 → 8.9 |
| M2 log-mel CNN | (a) clean | 0.99 → 1.05 | 77.5 → 78.9 | 2.44 → 2.44 | 33.2 → 33.9 |
| M2 log-mel CNN | (b) augmentation | 1.51 → 1.57 | 77.5 → 78.9 | 1.92 → 2.15 | 48.2 → 50.0 |
| M2 log-mel CNN | (c) denoiser | 1.51 → 1.40 | 50.0 → 50.0 | 1.22 → 1.22 | 20.0 → 20.0 |
| M3 YAMNet + LR | (a) clean | 0.58 → 0.76 | 76.1 → 85.7 | 1.05 → 2.15 | 38.9 → 44.6 |
| M3 YAMNet + LR | (b) augmentation | 0.58 → 0.93 | 75.4 → 86.8 | 0.47 → 1.28 | 46.4 → 59.3 |
| M3 YAMNet + LR | (c) denoiser | 0.64 → 0.93 | 36.8 → 49.6 | 0.17 → 0.17 | 11.4 → 14.3 |
| M4 CNN14 fine-tuned | (a) clean | 0.23 → 0.35 | 96.4 → 96.8 | 0.41 → 0.47 | 75.7 → 77.5 |
| M4 CNN14 fine-tuned | (b) augmentation | 0.58 → 0.64 | 95.7 → 96.4 | 0.58 → 0.76 | 83.2 → 86.8 |
| M4 CNN14 fine-tuned | (c) denoiser | 1.63 → 2.15 | 78.6 → 80.0 | 1.05 → 1.74 | 52.5 → 57.9 |

![False-alarm rate and alert recall against the threshold τ](../results/figures/tau_sweep.png)

*Figure 9. False-alarm rate and alert recall against τ, clean-trained models, uncalibrated.*

False alarms are rare at τ = 0.5: at most 2.4% of non-critical clips for M2–M4 in any training condition, on clean input or at 0 dB (M1 with the denoiser and temperature scaling reaches 6.2%). The real alert-level risk is the opposite error. At 0 dB, clean-trained M2 and M3 fire the correct alert for only 33% and 39% of critical clips, and M4 for 76%; augmentation raises this to 48%, 46% and 83%. Lowering τ (Figure 9) buys alert recall at a small false-alarm cost: for clean-trained M4 at 0 dB, alert recall goes from 76% at τ = 0.5 to 80% at τ = 0.3 while false alarms stay below 1%. Because M1, M3 and M4 are under-confident on clean input, temperature scaling sharpens their probabilities, which at a fixed τ raises alert recall (by up to 13 points for M3) at a cost of at most 1.1 points of false alarms for M2–M4.

## Real-world check

*Table 15. 38 openly licensed third-party recordings, every pair, mean ± SD over the five fold models (`real_world.csv`).*

| Model | Training | Accuracy (%) | Critical recall (%) | False alarms (%) |
|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 31.5 ± 4.6 | 30.0 ± 4.1 | 0.0 ± 0.0 |
| M1 MFCC + SVM | (b) augmentation | 32.7 ± 2.5 | 33.6 ± 4.1 | 0.0 ± 0.0 |
| M1 MFCC + SVM | (c) denoiser | 26.7 ± 7.2 | 31.4 ± 8.5 | 0.0 ± 0.0 |
| M2 log-mel CNN | (a) clean | 66.1 ± 5.4 | 63.6 ± 6.4 | 10.0 ± 7.1 |
| M2 log-mel CNN | (b) augmentation | 61.8 ± 3.5 | 58.6 ± 4.1 | 4.0 ± 5.5 |
| M2 log-mel CNN | (c) denoiser | 35.8 ± 6.2 | 38.6 ± 6.9 | 0.0 ± 0.0 |
| M3 YAMNet + LR | (a) clean | 76.4 ± 2.5 | 75.7 ± 3.0 | 4.0 ± 5.5 |
| M3 YAMNet + LR | (b) augmentation | 79.4 ± 1.4 | 79.3 ± 1.6 | 0.0 ± 0.0 |
| M3 YAMNet + LR | (c) denoiser | 38.2 ± 1.7 | 41.4 ± 2.0 | 0.0 ± 0.0 |
| M4 CNN14 fine-tuned | (a) clean | 89.7 ± 3.5 | 91.4 ± 4.1 | 10.0 ± 0.0 |
| M4 CNN14 fine-tuned | (b) augmentation | 87.3 ± 2.5 | 89.3 ± 3.6 | 10.0 ± 0.0 |
| M4 CNN14 fine-tuned | (c) denoiser | 67.9 ± 4.6 | 75.0 ± 5.1 | 0.0 ± 0.0 |

The real-world clips reproduce the ESC-50 ranking: M4 (89.7% accuracy, clean training) > M3 (76.4%) > M2 (66.1%) > M1 (31.5%), and the denoiser is the worst arm for every model. Augmentation shows no consistent gain here (M3 +3.0 points, M1 +1.2, M2 −4.2, M4 −2.4); with one clip worth 3.0 points these differences are within one or two clips. Two clips are missed by every clean-trained model: a crying baby recorded on a subway train and a rain recording. The only false alarms are from one doorbell clip (M2 and M4) and occasionally a second doorbell and a music clip.

## Latency

*Table 16. CPU time per 5-second clip, one thread, batch 1, feature extraction included (`latency.csv`).*

| Model | Median (ms) | IQR (ms) | What is timed |
|---|---|---|---|
| M1 MFCC + SVM | 3.4 | 3.3–3.9 | MFCC (120-d) + SVM, scikit-learn |
| M2 log-mel CNN | 18.9 | 18.1–20.6 | log-mel + 4-block CNN, PyTorch |
| M3 YAMNet + LR | 40.2 | 38.5–43.1 | YAMNet embedding + logistic regression, TensorFlow + scikit-learn |
| M4 CNN14 fine-tuned | 365.9 | 359.0–374.7 | PANNs CNN14 fine-tuned, PyTorch |
| Denoiser (spectral gating) | 43.6 | 40.7–48.2 | noisereduce spectral gate (non-stationary) |

Every model classifies a 5-second clip much faster than real time on one laptop CPU thread (Intel Core Ultra 7 155H). M1 needs 3.4 ms, M2 18.9 ms and M3 40.2 ms; M4 needs 365.9 ms, about 9 times M3 and 19 times M2, which matters for a phone or watch. The denoiser adds 43.6 ms per clip. These are laptop timings with feature extraction included, not phone measurements.

# Interactive demo

The demo (objective O4) lets a non-expert hear and see what the benchmark measures. A user uploads or records a sound, damages it the way the test grid does, and watches the log-mel spectrogram, the top-5 classes and the alert decision change.

![Demo screenshot](figures/demo.png)

*Figure 10. The Gradio demo with the dog example at 0 dB of street-traffic noise. The clean-trained M2 (fold 1) hears a train (45%) and raises no alert; without the noise it hears a dog (95%), and the augmented M2 still hears a dog at 0 dB (95%).*

**Controls.** Damage is applied in the order a real recording receives it:

1. room reverberation: none, or one measured room response per RT60 bin (short 0.23 s, medium 0.46 s, long 0.87 s), all from the test set of rooms that training never used;
2. background noise from one of the nine DEMAND environments (also unseen in training), with an SNR slider from 20 to −5 dB in 5 dB steps; a seed picks the noise segment, so the same settings give the same result;
3. microphone clipping at 0.5, 0.3, 0.15 or 0.08 of the peak;
4. optionally, the spectral-gating denoiser of condition (c).

**Model and alert.** The demo runs M2 for fold 1, clean-trained (a) or trained with augmentation (b). Its probabilities are temperature-scaled with the temperature fitted on that model's validation split (T = 1.11 for (a), 0.97 for (b)). The alert card fires when the top-1 class is one of the seven critical classes and its calibrated probability is at least τ = 0.5, the same rule as Table 14. A note on the card says that the clock alarm stands in for smoke and fire alarms, which ESC-50 does not contain. Five example clips with a CC0 licence (siren, car horn, door knock, dog, keyboard typing) are built in.

**Why M2.** M2 needs 18.9 ms per clip on one CPU thread and its checkpoint is 4.8 MB; the M4 checkpoint is 325 MB and needs 365.9 ms per clip. The whole self-contained demo folder, with both M2 checkpoints, nine 20-second DEMAND excerpts, three room responses and the examples, is 16 MB and runs without the datasets or the results folder.

**Running it.** `python demo/build_assets.py` writes `demo/assets/`; `python demo/app.py` serves the demo at http://127.0.0.1:7860, and `--share` adds a temporary public Gradio link. `tests/test_demo.py` checks that the same input gives the same output, that every control runs, and that each example is processed in under 10 s on CPU. `demo/README.md` holds the card for a Hugging Face Space and `python demo/build_assets.py --space <dir>` writes a folder ready to upload.

**Licences.** The DEMAND excerpts are redistributed under CC BY-SA 3.0 (the Zenodo record also lists CC BY 4.0; the stricter one is followed), the SLR28 room responses under Apache 2.0, and the example clips are CC0. The models are trained on ESC-50, which is CC BY-NC, so the demo is for non-commercial use. All of this is listed in `demo/ATTRIBUTION.md`. The demo is a research prototype, not a safety device, and says so on its page.

# Discussion

## Answers to the research questions

**RQ1: how fast does each model family lose accuracy and critical recall?** All four families lose performance steadily from 20 dB down to −5 dB, and none is safe at 0 dB when trained on clean audio: M2 and M3 then miss more than half of the critical sounds, and M4 misses about one in five. The pretrained, fine-tuned M4 degrades most slowly (area under the accuracy curve 85.8% against 60.5 to 65.3% for M2 and M3), so the ranking on clean audio holds under noise and the gaps widen. Of the other corruptions, overlap with a second sound is the hardest; long reverberation costs M2–M4 more than the heaviest clipping, and clipping matters little down to 0.3 of the peak. Among the critical sounds, siren and car horn hold up best in noise, and glass breaking and door knocks are among the most easily lost.

**RQ2: augmentation or a denoising front-end?** Augmentation with one set of noises and rooms (MUSAN, simulated rooms) improves performance on a different set (DEMAND, measured rooms) for every model: critical recall rises at every SNR, accuracy at every SNR from 5 dB down, and all eight tested gains at 0 and −5 dB are significant after Holm correction. It costs at most 1.7 points on clean input, and it does not help against heavy clipping, which it never saw. The bolt-on spectral-gating denoiser does the opposite: it lowers accuracy for every model on every test condition, clean input included, because it treats the steady textures that define many classes as background. This agrees with the speech result that bolt-on enhancement can hurt a recogniser [15], and is now shown for non-speech alert sounds. It does not show that every denoiser hurts: a classifier trained on denoised audio, or a denoiser trained jointly with the classifier [14], was outside the planned design.

**RQ3: can the confidence be trusted?** On clean audio mostly yes, and temperature scaling helps where calibration was poor. Under noise, no: at 0 dB a temperature fitted on clean validation audio makes calibration worse for all four clean-trained models (only slightly for M2, whose temperature is close to 1), because noise lowers accuracy more than it lowers confidence. A displayed "94%" on a noisy recording is therefore not a 94% chance of being right. Scaling lowers ECE under noise only for augmented models: M4 at 0 and −5 dB, M3 at 0 dB. For alerts the larger problem is missed alerts rather than false ones: at τ = 0.5 false alarms stay at or below 2.4% for M2–M4, while alert recall at 0 dB is between 33% and 83% for M2–M4 trained clean or with augmentation.

## Recommendation

For a sound-alert application on a laptop-class CPU, the evidence supports **M4 (fine-tuned PANNs CNN14) trained with noise and reverberation augmentation**: of all 12 pairs it has the highest accuracy at 5, 0 and −5 dB and under every reverberation level, and elsewhere is within 1.9 points of the best pair (the clean-trained M4); it has the lowest ECE after temperature scaling at 0 and −5 dB, and the highest alert recall at 0 dB (83%). Its cost is 365.9 ms per 5-second clip on one CPU thread and a 325 MB checkpoint. Where that is too heavy, M3 (YAMNet head) or M2 trained with augmentation are the lighter choices, at a large loss in robustness (64.0% and 58.2% accuracy at 0 dB, against 84.0% for M4). In every case:

- train with noise and reverberation augmentation; it is cheap and helped on unseen noise and rooms;
- do not put a generic denoiser in front of a classifier that was not trained on its output;
- do not reuse a temperature fitted on clean audio for noisy input; report the confidence as uncalibrated under noise, or fit the temperature on noisy validation audio (a suggestion this study did not test);
- choose τ for alert recall: lowering it from 0.5 to 0.3 raised alert recall for clean-trained M4 at 0 dB from 76% to 80% while false alarms stayed below 1%.

None of these models is reliable enough to be the only way a deaf or hard-of-hearing person learns of a fire alarm. The results support them as a supplement to dedicated alerting devices, not a replacement.

## Limitations

- **Synthetic corruption.** Noise is mixed digitally at a set RMS ratio and reverberation is added by convolution. Real recordings also differ in microphone, distance and level. Held-out DEMAND noise, measured room responses and the real-world clips limit, but do not remove, this gap.
- **The data.** ESC-50 has 40 five-second clips per class, one label per clip, and no doorbell or smoke-alarm class: the clock alarm stands in for alarms, and the optional extension with FSD50K sounds (T13) was dropped.
- **Real-world check.** The proposal planned 20 to 30 self-recorded campus clips; the check instead uses 38 openly licensed Freesound recordings from other people's microphones (D9). Their labels come from FSD50K tags, uploader text and the spectrogram, not from listening. With one clip worth 3.0 accuracy points the check can confirm a ranking but cannot measure small differences.
- **One denoiser, not retrained.** Condition (c) tests one spectral-gating denoiser in front of the clean-trained model, as planned. A learned denoiser, or a classifier trained on denoised audio, might behave differently.
- **Statistics.** With five folds the Wilcoxon test cannot reach p < 0.0625, so the fold-level test can only confirm direction; significance rests on the McNemar tests on 2,000 pooled clips. Only the 28 planned comparisons were tested; other differences are descriptive.
- **M2 training budget.** The augmented M2 was trained twice as long as the clean M2. The equal-budget control (Tables 17 and 18) shows that most of the gain at 0 dB is due to augmentation, but about half of the gain at −5 dB comes from the longer schedule. M1, M3 and M4 had the same budget in both conditions.
- **Latency on a laptop.** Times were measured on one thread of a laptop CPU, not on a phone or watch, and do not include audio capture or windowing.
- **Demo.** The demo runs one fold's M2 model locally (a temporary public link is possible with `--share`); it has not been deployed to a permanent public Space.
- **Safety.** This is a research prototype, not a safety device. It was not tested with deaf or hard-of-hearing users.

# Conclusion

This project measured how four environmental sound classifiers, from MFCC + SVM to fine-tuned PANNs CNN14, hold up when the clean clips they learn from are replaced by the noisy, reverberant, clipped and overlapping audio that a sound-alert tool for deaf and hard-of-hearing people would hear. Across 12 model-condition pairs, 16 test conditions and five folds (960 prediction files), three results stand out. Clean-trained models of every family lose much of their accuracy and critical-sound recall at 0 dB, the pretrained, fine-tuned model least. Training with noise and simulated rooms improves performance on unseen noise and measured rooms for every model, whereas putting a generic spectral-gating denoiser in front of a classifier lowers accuracy everywhere. Confidence that is well calibrated on clean audio does not stay calibrated under noise, and temperature scaling fitted on clean data makes this worse; at a fixed threshold the dominant alert error is the missed critical sound, not the false alarm.

The recommended configuration is fine-tuned PANNs CNN14 trained with augmentation, with the threshold chosen for alert recall and no bolt-on denoiser. The code, the frozen corruption manifests, the per-fold metrics and the tables are public (github.com/AzkaHafeez/dhh-robustness), so the benchmark can be rerun on new models or remedies; the Gradio demo lets anyone hear the problem for themselves.

Future work: training a classifier on denoised audio or a jointly trained denoiser; fitting calibration on noisy validation data; adding doorbell and smoke-alarm classes from FSD50K; measuring latency on phones; and, most important, testing with deaf and hard-of-hearing users in their homes.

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

# References

[1] World Health Organization, "Deafness and hearing loss," fact sheet, 3 Mar. 2026. https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss

[2] Google, "Get notified about sounds with Sound Notifications," Android Accessibility Help. https://support.google.com/accessibility/android/answer/10092548

[3] AbilityNet, "How to use your device to detect sounds in iOS 14" (documents Apple's Sound Recognition and its emergency-use disclaimer). https://mcmw.abilitynet.org.uk/how-use-your-device-detect-sounds-ios-14-iphone-ipad-and-ipod-touch

[4] D. Jain, H. Ngo, P. Patel, S. Goodman, L. Findlater, J. Froehlich, "SoundWatch: Exploring smartwatch-based deep learning approaches to support sound awareness for deaf and hard of hearing users," in *Proc. ACM ASSETS*, 2020. doi:10.1145/3373625.3416991

[5] H. Wang, Y. Zou, D. Chong, W. Wang, "Environmental sound classification with parallel temporal-spectral attention," in *Proc. Interspeech*, 2020. arXiv:1912.06808

[6] Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, M. D. Plumbley, "PANNs: Large-scale pretrained audio neural networks for audio pattern recognition," *IEEE/ACM TASLP*, vol. 28, 2020. arXiv:1912.10211

[7] Y. Gong, Y.-A. Chung, J. Glass, "AST: Audio spectrogram transformer," in *Proc. Interspeech*, 2021. arXiv:2104.01778

[8] Z. Huang, S. Chhabria, D. Jain, "'Not there yet': Feasibility and challenges of mobile sound recognition to support deaf and hard-of-hearing people," in *Proc. ACM ASSETS*, 2023. doi:10.1145/3597638.3608431

[9] K. J. Piczak, "ESC: Dataset for environmental sound classification," in *Proc. ACM Multimedia*, 2015. doi:10.1145/2733373.2806390. Data: https://github.com/karolpiczak/ESC-50

[10] J. Salamon, J. P. Bello, "Deep convolutional neural networks and data augmentation for environmental sound classification," *IEEE Signal Processing Letters*, vol. 24, no. 3, pp. 279–283, 2017. doi:10.1109/LSP.2017.2657381

[11] Google / TensorFlow, "Sound classification with YAMNet" (model and model card). https://www.tensorflow.org/hub/tutorials/yamnet

[12] D. S. Park et al., "SpecAugment: A simple data augmentation method for automatic speech recognition," in *Proc. Interspeech*, 2019.

[13] T. Ko, V. Peddinti, D. Povey, M. L. Seltzer, S. Khudanpur, "A study on data augmentation of reverberant speech for robust speech recognition," in *Proc. IEEE ICASSP*, 2017. Data: https://www.openslr.org/28/

[14] J.-Y. Son, J.-H. Chang, "Attention-based joint training of noise suppression and sound event detection for noise-robust classification," *Sensors*, vol. 21, no. 20, art. 6718, 2021. https://www.mdpi.com/1424-8220/21/20/6718

[15] S. Chondhekar et al., "When de-noising hurts: A systematic study of speech enhancement effects on modern medical ASR systems," arXiv:2512.17562, 2025.

[16] T. Vo, S. Zaheer, C. Y. Park, "Drift-augmented scoring: Text-derived noise robustness for zero-shot audio-language classification," ICML Workshop on Machine Learning for Audio, 2026. arXiv:2606.04844

[17] E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra, "FSD50K: An open dataset of human-labeled sound events," *IEEE/ACM TASLP*, vol. 30, 2022. arXiv:2010.00475

[18] D. Snyder, G. Chen, D. Povey, "MUSAN: A music, speech, and noise corpus," arXiv:1510.08484, 2015.

[19] J. Thiemann, N. Ito, E. Vincent, "The diverse environments multi-channel acoustic noise database (DEMAND)," *J. Acoust. Soc. Am.*, 2013. doi:10.1121/1.4806631; data: doi:10.5281/zenodo.1227121

[20] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[21] Kaggle notebook GPU quota summaries (2026): https://fastero.com/blog/kaggle-notebooks; Colab Pro pricing: https://fastero.com/blog/google-colab-pro
