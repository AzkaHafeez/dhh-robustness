# Results

All numbers are means and standard deviations over the five official ESC-50 folds and come from
`results/metrics/all_metrics.csv` (tag `v1.0-results`). Test noise (DEMAND) and test room responses
(measured SLR28) were never seen in training.

## Clean baselines

Table: `results/tables/clean_baselines.csv`.

| Model | Accuracy | Macro-F1 | Critical recall | False-alarm rate | ECE |
|---|---|---|---|---|---|
| M1 MFCC + SVM | | | | | |
| M2 log-mel CNN | | | | | |
| M3 YAMNet + LR | | | | | |
| M4 CNN14 fine-tuned | | | | | |

## RQ1: how fast does performance fall?

### Additive noise
![Accuracy and critical recall against SNR, clean-trained models](../../results/figures/snr_clean.png)

*Area under the accuracy-vs-SNR curve per pair: `results/tables/auc_snr.csv` (Week 4).*

![Recall of each critical class against SNR](../../results/figures/critical_heatmap_clean.png)

Findings: _to write._

### Reverberation, clipping and overlap
![Accuracy under reverberation, clipping and overlap](../../results/figures/reverb_clip_overlap.png)

Findings: _to write._ Clipping and overlap were not used in any augmentation, so for the augmented models
they are unseen corruption types.

## RQ2: augmentation or denoising?

![Clean training against augmentation and the denoiser, per model](../../results/figures/rq2_conditions.png)

Sanity checks (`results/tables/sanity_week3.csv`): accuracy on clean input of each augmented model against its
clean-trained version, and of each model with and without the denoiser.

| Model | Clean training | Augmentation | Denoiser | Aug − clean | Denoiser − clean |
|---|---|---|---|---|---|
| M1 | | | | | |
| M2 | | | | | |
| M3 | | | | | |
| M4 | | | | | |

Significance: McNemar on the 2,000 pooled clips with Holm correction; Wilcoxon over folds (n = 5, smallest
possible two-sided p is 0.0625). `results/tables/stats.csv` (Week 4).

Findings: _to write._

## RQ3: can the confidence be trusted?

![Reliability before and after temperature scaling, clean input](../../results/figures/reliability_clean.png)
![Reliability before and after temperature scaling, 0 dB noise](../../results/figures/reliability_noise0.png)

ECE before and after temperature scaling for every test cell: `results/metrics/calibration.csv`;
temperatures per model, condition and fold: `results/tables/temperatures.csv`. The temperature is fitted on
clean validation audio only, so the noisy test conditions also measure calibration under distribution shift.

False-alarm rate at τ = 0.5 and the τ sweep: `results/tables/false_alarm.csv` (Week 4).

Findings: _to write._

## Real-world check

`results/tables/real_world.csv`: 38 openly licensed third-party clips (not self-recorded), every pair, mean over the five fold models.
A sanity check, not a statistical result.

## Latency

`results/tables/latency.csv` (Week 4): median and IQR per clip on one CPU thread, feature extraction
included; the denoiser timed separately.
