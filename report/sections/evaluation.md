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
