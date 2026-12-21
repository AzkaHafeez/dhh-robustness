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
