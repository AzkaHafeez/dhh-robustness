| Model | Training | T (mean of folds) | ECE clean: before → after | ECE 0 dB: before → after | ECE −5 dB: before → after |
|---|---|---|---|---|---|
| M1 MFCC + SVM | (a) clean | 0.61 | 0.191 → 0.074 | 0.053 → 0.140 | 0.044 → 0.187 |
| M1 MFCC + SVM | (b) augmentation | 0.83 | 0.099 → 0.076 | 0.101 → 0.143 | 0.123 → 0.191 |
| M1 MFCC + SVM | (c) denoiser | 0.61 | 0.143 → 0.323 | 0.185 → 0.363 | 0.191 → 0.369 |
| M2 log-mel CNN | (a) clean | 0.99 | 0.058 → 0.060 | 0.144 → 0.151 | 0.220 → 0.223 |
| M2 log-mel CNN | (b) augmentation | 0.91 | 0.061 → 0.065 | 0.081 → 0.103 | 0.158 → 0.189 |
| M2 log-mel CNN | (c) denoiser | 0.99 | 0.248 → 0.251 | 0.363 → 0.366 | 0.399 → 0.401 |
| M3 YAMNet + LR | (a) clean | 0.72 | 0.108 → 0.051 | 0.113 → 0.162 | 0.137 → 0.231 |
| M3 YAMNet + LR | (b) augmentation | 0.62 | 0.131 → 0.064 | 0.099 → 0.088 | 0.071 → 0.135 |
| M3 YAMNet + LR | (c) denoiser | 0.72 | 0.198 → 0.315 | 0.342 → 0.470 | 0.369 → 0.499 |
| M4 CNN14 fine-tuned | (a) clean | 0.73 | 0.035 → 0.037 | 0.054 → 0.074 | 0.060 → 0.104 |
| M4 CNN14 fine-tuned | (b) augmentation | 0.66 | 0.056 → 0.044 | 0.075 → 0.049 | 0.078 → 0.065 |
| M4 CNN14 fine-tuned | (c) denoiser | 0.73 | 0.091 → 0.153 | 0.104 → 0.198 | 0.119 → 0.223 |
