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
