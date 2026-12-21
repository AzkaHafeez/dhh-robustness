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
