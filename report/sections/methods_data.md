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

![One siren clip under every corruption level: waveform and log-mel spectrogram](../figures/corruption_panel.png)

*Figure 1. One siren clip under every test condition, as waveform (left) and log-mel spectrogram (right).*

## Training-time augmentation (condition b)

Each training clip is convolved with a random simulated RIR with probability 0.5, then mixed with a random MUSAN segment with probability 0.8 at an SNR drawn uniformly from 0 to 20 dB. Validation audio stays clean. Clipping and overlap are never used in training, so they remain unseen corruption types for the augmented models.

For the two feature-based models (M1 and M3) the same sampler writes three augmented copies of every clip once, offline, and the model is trained on the clean training clips plus the three copies of each. Only copies of training clips are used; validation and test clips stay clean and unaugmented. Both models train on identical copies, so their augmentation arms are directly comparable. M2 and M4 draw a fresh augmentation for every clip in every epoch.

## Denoising front-end (condition c)

Condition (c) keeps the clean-trained models and inserts a spectral-gating denoiser in front of them at test time: noisereduce 3.0.3 in non-stationary mode with the library's default settings (n_fft 1024, smoothing time constant 2 s, frequency mask smoothing 500 Hz, time mask smoothing 50 ms). The proposal does not fix these values, so the defaults are used unchanged and recorded. Every test clip, clean ones included, is denoised once and the same denoised audio is given to all four models. If the denoised clip exceeds full scale it is scaled down, as for the noisy mixtures. Nothing is retrained, and the temperature used for calibration is the clean model's.
