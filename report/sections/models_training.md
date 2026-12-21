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

<!-- table: sanity -->
