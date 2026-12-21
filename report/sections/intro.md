# Introduction

About 430 million people need rehabilitation for disabling hearing loss [1]. For them a smoke alarm, a siren, a car horn or a knock at the door can pass unnoticed. Android and iOS now listen for such sounds and turn them into visual or vibration alerts [2, 3], and research prototypes such as SoundWatch do the same on a smartwatch [4]. The classifiers behind these tools learn from curated clips in which one sound dominates, while homes and streets add traffic, chatter, echo and cheap microphones.

**Problem statement.** Sound-alert tools for deaf and hard-of-hearing (DHH) people rely on environmental sound classifiers that score 85 to 98% on clean benchmarks [5, 6, 7], yet accuracy falls from 85.2% to 49.5% when real tram noise is added at 0 dB SNR [5], and DHH users in a field study judged mobile sound recognition "not there yet" [8]. No study reports how often safety-critical sounds are missed or falsely triggered under controlled noise, reverberation, clipping and overlap, so developers cannot tell which model or robustness technique to deploy, and users receive alerts of unknown reliability.

This project builds a **robustness benchmark, not a new classifier**. A corruption pipeline damages clean ESC-50 clips in controlled, repeatable ways; four classifiers, each under three training conditions, are scored on what matters for alerts: missed critical sounds, false alarms, and whether the displayed confidence can be trusted.

## Research questions

- **RQ1.** How fast does each model family lose accuracy and critical-class recall as SNR falls from 20 dB to −5 dB, and under reverberation, clipping and overlap?
- **RQ2.** Does noise augmentation or a denoising front-end recover more performance on *unseen* noise?
- **RQ3.** Are the models' confidence scores reliable enough to trigger an alert, and does temperature scaling correct them?

## Objectives and what was delivered

*Table 1. Objectives and what was delivered.*

| | Objective | Delivered |
|---|---|---|
| O1 | Corruption engine: RMS-based SNR mixing, room-impulse reverberation, clipping, two-sound overlap | All four corruptions with unit tests; five frozen test manifests (one per fold) |
| O2 | 4 models × 3 conditions on ESC-50 with the official 5-fold cross-validation | 12 model–condition pairs × 16 test conditions × 5 folds = 960 prediction files |
| O3 | Alert-focused evaluation: critical recall, false-alarm rate, calibration error, CPU latency | `all_metrics.csv`, `calibration.csv`, `stats.csv`, `latency.csv` and the tables in this report |
| O4 | Gradio demo: upload a clip, add noise with a slider, watch the spectrogram and prediction change | Demo with noise, reverberation, clipping and denoiser controls (Section "Interactive demo"); runs locally or through a temporary public Gradio link; not yet hosted on a permanent Space |

The system is a research prototype, not a safety device.
