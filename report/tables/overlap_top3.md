| Model | Training | top-1, 5 dB | top-3, 5 dB | top-1, 0 dB | top-3, 0 dB | top-1, −5 dB | top-3, −5 dB |
|---|---|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 22.2 | 41.2 | 17.4 | 34.2 | 11.9 | 27.2 |
| M1 MFCC + SVM | (b) augmentation | 25.6 | 47.0 | 19.4 | 38.1 | 13.4 | 29.1 |
| M1 MFCC + SVM | (c) denoiser | 5.3 | 11.2 | 4.5 | 10.0 | 4.0 | 9.7 |
| M2 log-mel CNN | (a) clean | 43.2 | 63.2 | 32.5 | 52.4 | 23.1 | 40.4 |
| M2 log-mel CNN | (b) augmentation | 53.0 | 75.6 | 36.8 | 59.5 | 22.3 | 41.5 |
| M2 log-mel CNN | (c) denoiser | 19.0 | 34.0 | 14.7 | 27.9 | 10.5 | 21.9 |
| M3 YAMNet + LR | (a) clean | 48.6 | 66.5 | 39.3 | 56.3 | 28.6 | 46.6 |
| M3 YAMNet + LR | (b) augmentation | 51.8 | 69.6 | 40.8 | 59.5 | 31.1 | 47.6 |
| M3 YAMNet + LR | (c) denoiser | 15.2 | 28.4 | 12.1 | 23.7 | 8.7 | 18.4 |
| M4 CNN14 fine-tuned | (a) clean | 58.7 | 77.9 | 46.4 | 69.0 | 32.9 | 56.2 |
| M4 CNN14 fine-tuned | (b) augmentation | 64.8 | 82.8 | 48.9 | 72.7 | 31.9 | 57.1 |
| M4 CNN14 fine-tuned | (c) denoiser | 36.4 | 54.9 | 28.1 | 47.1 | 19.8 | 35.8 |
