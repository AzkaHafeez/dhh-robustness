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
