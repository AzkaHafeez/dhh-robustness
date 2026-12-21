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
