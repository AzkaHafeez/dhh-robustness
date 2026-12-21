| Model | Training | clean | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB | AUC (−5 to 20 dB) |
|---|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 45.9 | 40.8 | 34.3 | 28.4 | 21.9 | 15.9 | 30.1 ± 3.4 |
| M1 MFCC + SVM | (b) augmentation | 46.9 | 43.6 | 38.1 | 33.3 | 26.5 | 18.4 | 34.0 ± 4.9 |
| M1 MFCC + SVM | (c) denoiser | 12.7 | 10.0 | 7.2 | 6.5 | 5.3 | 4.2 | 6.9 ± 1.9 |
| M2 log-mel CNN | (a) clean | 78.8 | 73.2 | 66.3 | 60.1 | 50.4 | 38.6 | 60.5 ± 1.2 |
| M2 log-mel CNN | (b) augmentation | 79.8 | 77.8 | 74.1 | 68.5 | 58.2 | 43.3 | 67.5 ± 0.5 |
| M2 log-mel CNN | (c) denoiser | 37.7 | 35.8 | 31.1 | 27.3 | 23.2 | 18.4 | 28.4 ± 3.6 |
| M3 YAMNet + LR | (a) clean | 83.7 | 75.8 | 70.6 | 65.5 | 56.8 | 45.4 | 65.3 ± 2.6 |
| M3 YAMNet + LR | (b) augmentation | 84.5 | 80.2 | 76.3 | 72.0 | 64.0 | 52.2 | 71.4 ± 1.8 |
| M3 YAMNet + LR | (c) denoiser | 34.1 | 29.7 | 26.2 | 22.7 | 18.9 | 15.5 | 23.7 ± 1.1 |
| M4 CNN14 fine-tuned | (a) clean | 93.2 | 92.8 | 90.3 | 86.2 | 79.7 | 69.8 | 85.8 ± 2.3 |
| M4 CNN14 fine-tuned | (b) augmentation | 91.5 | 91.6 | 90.2 | 88.1 | 84.0 | 76.4 | 87.5 ± 1.4 |
| M4 CNN14 fine-tuned | (c) denoiser | 61.5 | 61.0 | 57.9 | 54.8 | 48.7 | 41.8 | 54.4 ± 2.3 |
