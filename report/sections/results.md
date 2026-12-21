# Results

All numbers are means (± standard deviation where shown) over the five official ESC-50 folds and come from the files under `results/` at tag `v1.0-results`. Test noise (DEMAND) and test room responses (measured SLR28) were never seen in training.

## Clean baselines

*Table 7. Clean training, clean test input (`results/tables/clean_baselines.csv`).*

<!-- table: clean_baselines -->

The order matches the literature (Table 8): M1 at 45.9% is a little above Piczak's MFCC baselines (SVM 39.6%, random forest 44.3% [9]); M2 at 78.8%, from a small four-block CNN trained from scratch, is below the 85.2% reported for CNN10 [5]; and M4 at 93.2% is close to the published 94.7% for fine-tuned CNN14 [6]. On clean audio every model raises few false alarms (0.2% to 1.0% of non-critical clips), and the three stronger models find 86 to 98% of critical sounds.

## RQ1: how fast does performance fall?

### Additive noise

![Accuracy and critical recall against SNR, clean-trained models](../../results/figures/snr_clean.png)

*Figure 2. Clean-trained models under unseen DEMAND noise.*

*Table 8. Accuracy (%) under DEMAND noise, with the area under the accuracy-vs-SNR curve (`auc_snr.csv`).*

<!-- table: noise_accuracy -->

*Table 9. Critical recall (%) under DEMAND noise.*

<!-- table: noise_critical_recall -->

Every model loses accuracy steadily as SNR falls, and the gap between model families widens rather than closes. From clean input to −5 dB, clean-trained M1 falls from 45.9% to 15.9%, M2 from 78.8% to 38.6%, M3 from 83.7% to 45.4% and M4 from 93.2% to 69.8%. Averaged over the SNR range (AUC), M4 keeps 85.8% accuracy against 65.3% for M3, 60.5% for M2 and 30.1% for M1. Clean-trained M2 at 0 dB (50.4%) is close to the 49.5% Wang et al. report for a CNN at 0 dB of tram noise [5], although the noise recordings differ. At 0 dB, where the noise is as loud as the sound, M4 still finds 80.7% of critical sounds while M2 (41.8%) and M3 (48.6%) miss more than half; M1 finds 14.6%. Every cross-model difference under clean training is significant after Holm correction, on clean input and at 0 dB (Table 12).

![Recall of each critical class against SNR](../../results/figures/critical_heatmap_clean.png)

*Figure 3. Recall of each critical class, clean training, pooled over folds.*

The critical classes do not degrade alike (Figure 3). Siren and car horn hold up best: at 0 dB clean-trained M4 still recognises 92% of each, and even M2 recognises 60% and 68%. Glass breaking and door knocks, short transients, suffer most: at 0 dB M2 finds 15% of glass breaking and M3 10% of door knocks, and M1 finds no glass breaking at any SNR, even 20 dB. For M4 the weakest critical classes at −5 dB are door knock (50%) and crying baby (52%).

### Reverberation, clipping and overlap

![Accuracy under reverberation, clipping and overlap](../../results/figures/reverb_clip_overlap.png)

*Figure 4. Accuracy under measured-room reverberation, clipping and overlap, by training condition.*

*Table 10. Accuracy (%) under reverberation (RT60 bin), clipping (fraction of peak) and overlap (target-to-interferer ratio, dB).*

<!-- table: other_accuracy -->

- **Reverberation** costs every model accuracy, more as RT60 grows: from clean input to the long bin (RT60 > 0.7 s), clean-trained M2 drops from 78.8% to 52.9%, M3 from 83.7% to 51.7% and M4 from 93.2% to 74.1%.
- **Clipping** is mild down to 0.3 of the peak (M4 91.2%, M3 80.7%, M2 76.1%) and costs 14 to 22 points at 0.08 for the three stronger models (M4 78.8%, M3 61.3%, M2 57.6%).
- **Overlap** is the hardest corruption. With an interfering clip of another class at equal level (0 dB), even M4 labels only 46.4% of clips with the target class; at −5 dB, 32.9%. Top-3 recall (Table 11) shows the target is often still among the leading guesses (M4: 69.0% at 0 dB), so part of this "error" is the model hearing the louder or more salient sound, which an alert system could use by alerting on any critical class in the top few.

*Table 11. Overlap: top-1 accuracy and top-3 recall of the target class (%).*

<!-- table: overlap_top3 -->

## RQ2: augmentation or denoising?

![Clean training against augmentation and the denoiser, per model](../../results/figures/rq2_conditions.png)

*Figure 5. Accuracy and critical recall under DEMAND noise for the three training conditions.*

![Area under the accuracy and critical-recall curves over SNR](../../results/figures/auc_snr.png)

*Figure 6. Area under the curve over SNR −5 to 20 dB, per model and training condition.*

**Augmentation helps on unseen noise, for every model.** With MUSAN noise and simulated rooms in training, accuracy on unseen DEMAND noise rises at every SNR level for M1, M2 and M3, and for M4 from 5 dB down (at 20 and 10 dB augmented M4 is 1.2 and 0.1 points lower). At 0 dB: M1 21.9% → 26.5%, M2 50.4% → 58.2%, M3 56.8% → 64.0%, M4 79.7% → 84.0%; at −5 dB M4 rises from 69.8% to 76.4%. All eight augmentation comparisons (four models, 0 and −5 dB) are significant after Holm correction (Table 12). The gain is larger for critical sounds than for accuracy overall: at 0 dB, critical recall rises from 41.8% to 58.2% for M2, from 48.6% to 62.9% for M3 and from 80.7% to 88.6% for M4 (Table 9). Augmentation costs little on clean input (Table 8, clean column: from −1.7 points for M4 to +1.05 for M2). It also helps on measured-room reverberation (long RT60: M2 52.9% → 67.6%, M4 74.1% → 82.6%), a room set it never saw. It does not transfer to clipping, which it never saw either: at the heaviest level (0.08) M2 drops from 57.6% to 52.6% and M4 is unchanged (78.8% → 78.0%). For overlap it helps at +5 dB (by 3 to 10 points) and is mixed at −5 dB (−1.0 to +2.5 points).

**The denoiser hurts, for every model and every condition, clean input included.** Spectral gating in front of the clean-trained models lowers clean-input accuracy by 32 to 50 points (M4 93.2% → 61.5%, M2 78.8% → 37.7%), and it is the worst arm on every one of the 16 test conditions. All eight denoiser comparisons are significant after Holm correction. The reason is visible per class: non-stationary spectral gating treats steady sound textures as background, so classes that *are* textures are erased (for M4 on clean input, recall of train, rain and sea waves falls from 95–98% to 0%, footsteps from 78% to 0%), while short transients survive (crow, cat, rooster and door knock barely change). Critical sounds lose recall on clean input as well (M4: 97.9% → 81.4% averaged over the seven classes; clock alarm 98% → 70%, siren 100% → 90%). The gate also lowers the median clip RMS to 0.44 of the original. In this design the classifier was never trained on denoised audio, which the proposal fixed deliberately; a classifier retrained on denoised audio might do better, and that was out of scope.

*Table 12. Planned comparisons: exact McNemar test on 2,000 pooled clips with Holm correction over the 28 tests, and exact Wilcoxon over the 5 folds (`results/tables/stats.csv`). B − A is in accuracy points.*

<!-- table: stats_main -->

All 28 planned differences are significant after Holm correction (the largest Holm-adjusted p is 0.0018). The fold-level Wilcoxon test agrees in direction everywhere: in 27 of 28 comparisons all five folds point the same way (p = 0.0625, the smallest value possible with five folds), and in the remaining one, M2 with augmentation at −5 dB, four of five folds do (p = 0.125).

### M2 schedule control

The augmented M2 was trained for 120 epochs and the clean M2 for 60, so part of the augmentation gain could come from the longer schedule. The control run trains M2 on clean audio with the same 120-epoch schedule (Section 4). Its results form a separate Holm family of six planned comparisons, fixed in `decisions.md` before the run.

*Table 17. M2 schedule control: the three M2 runs (accuracy and critical recall in %, mean ± SD over folds).*

<!-- table: m2_control -->

*Table 18. M2 schedule control: exact McNemar tests, Holm-corrected within the family of six, with the fold-level Wilcoxon test.*

<!-- table: stats_control -->

The longer schedule alone helps a little: the 120-epoch clean model gains 1.8 points on clean input (Holm p = 0.027) and 2.0 points at −5 dB (Holm p = 0.015), and 1.4 points at 0 dB, which is not significant (Holm p = 0.095). Against this equal-budget control, augmentation still adds 6.5 points at 0 dB (Holm p < 0.0001, better in all five folds) and 2.6 points at −5 dB (Holm p = 0.045, better in only three of five folds), and makes no significant difference on clean input (−0.7 points, Holm p = 0.47). So most of M2's augmentation gain at 0 dB (6.5 of 7.8 points) is due to augmentation, but at −5 dB about half of the 4.7-point gain in Table 12 comes from the longer schedule. Elsewhere in this section the M2 runs are compared as trained; this control is the fairer estimate of the augmentation effect for M2.

## RQ3: can the confidence be trusted?

![Reliability before and after temperature scaling, clean input](../../results/figures/reliability_clean.png)

*Figure 7. Reliability diagrams on clean test input, before and after temperature scaling (pooled over folds).*

![Reliability before and after temperature scaling, 0 dB noise](../../results/figures/reliability_noise0.png)

*Figure 8. The same at 0 dB DEMAND noise.*

*Table 13. Temperature (mean over folds) and ECE before → after temperature scaling.*

<!-- table: calibration -->

Three findings answer RQ3.

1. **On clean input the models are reasonably calibrated, and mostly *under*-confident.** Fitted temperatures are below 1 for M1, M3 and M4 (0.61 to 0.73 for the clean-trained models), meaning their probabilities should be sharper, and close to 1 for M2 (0.99). Temperature scaling lowers clean-input ECE where it was high (M1 0.191 → 0.074, M3 0.108 → 0.051) and leaves the already well-calibrated M2 and M4 about where they were (M4 0.035 → 0.037).
2. **A temperature fitted on clean validation audio does not transfer to noisy audio.** At 0 dB, scaling makes ECE *worse* for clean-trained M1 (0.053 → 0.140), M3 (0.113 → 0.162) and M4 (0.054 → 0.074), and slightly for M2 (0.144 → 0.151); at −5 dB more so (M3 0.137 → 0.231). Noise makes the models less accurate without making them proportionally less confident, and sharpening the probabilities on top of that over-states confidence further. Scaling helps under noise only for augmented models: M4 at 0 dB (0.075 → 0.049) and −5 dB (0.078 → 0.065), the lowest ECE after scaling of any pair at both levels, and M3 at 0 dB (0.099 → 0.088).
3. **The denoiser arm is the worst calibrated.** Before scaling its ECE is 0.09 to 0.40 and the highest of the three arms in every cell but one (M1 on clean input); after scaling it is the highest in every cell. Scaling makes it worse because the denoised audio is far from the clean validation audio the temperature came from.

### Alerts at τ = 0.5

*Table 14. False-alarm rate and alert recall at τ = 0.5 (%), before → after temperature scaling (`false_alarm.csv`).*

<!-- table: false_alarms -->

![False-alarm rate and alert recall against the threshold τ](../../results/figures/tau_sweep.png)

*Figure 9. False-alarm rate and alert recall against τ, clean-trained models, uncalibrated.*

False alarms are rare at τ = 0.5: at most 2.4% of non-critical clips for M2–M4 in any training condition, on clean input or at 0 dB (M1 with the denoiser and temperature scaling reaches 6.2%). The real alert-level risk is the opposite error. At 0 dB, clean-trained M2 and M3 fire the correct alert for only 33% and 39% of critical clips, and M4 for 76%; augmentation raises this to 48%, 46% and 83%. Lowering τ (Figure 9) buys alert recall at a small false-alarm cost: for clean-trained M4 at 0 dB, alert recall goes from 76% at τ = 0.5 to 80% at τ = 0.3 while false alarms stay below 1%. Because M1, M3 and M4 are under-confident on clean input, temperature scaling sharpens their probabilities, which at a fixed τ raises alert recall (by up to 13 points for M3) at a cost of at most 1.1 points of false alarms for M2–M4.

## Real-world check

*Table 15. 38 openly licensed third-party recordings, every pair, mean ± SD over the five fold models (`real_world.csv`).*

<!-- table: real_world -->

The real-world clips reproduce the ESC-50 ranking: M4 (89.7% accuracy, clean training) > M3 (76.4%) > M2 (66.1%) > M1 (31.5%), and the denoiser is the worst arm for every model. Augmentation shows no consistent gain here (M3 +3.0 points, M1 +1.2, M2 −4.2, M4 −2.4); with one clip worth 3.0 points these differences are within one or two clips. Two clips are missed by every clean-trained model: a crying baby recorded on a subway train and a rain recording. The only false alarms are from one doorbell clip (M2 and M4) and occasionally a second doorbell and a music clip.

## Latency

*Table 16. CPU time per 5-second clip, one thread, batch 1, feature extraction included (`latency.csv`).*

<!-- table: latency -->

Every model classifies a 5-second clip much faster than real time on one laptop CPU thread (Intel Core Ultra 7 155H). M1 needs 3.4 ms, M2 18.9 ms and M3 40.2 ms; M4 needs 365.9 ms, about 9 times M3 and 19 times M2, which matters for a phone or watch. The denoiser adds 43.6 ms per clip. These are laptop timings with feature extraction included, not phone measurements.
