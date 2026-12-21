| Model | Median (ms) | IQR (ms) | What is timed |
|---|---|---|---|
| M1 MFCC + SVM | 3.4 | 3.3–3.9 | MFCC (120-d) + SVM, scikit-learn |
| M2 log-mel CNN | 18.9 | 18.1–20.6 | log-mel + 4-block CNN, PyTorch |
| M3 YAMNet + LR | 40.2 | 38.5–43.1 | YAMNet embedding + logistic regression, TensorFlow + scikit-learn |
| M4 CNN14 fine-tuned | 365.9 | 359.0–374.7 | PANNs CNN14 fine-tuned, PyTorch |
| Denoiser (spectral gating) | 43.6 | 40.7–48.2 | noisereduce spectral gate (non-stationary) |
