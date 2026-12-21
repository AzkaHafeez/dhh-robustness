---
title: Hearing the Alarm in the Noise
emoji: 🔔
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-4.0
---

# Hearing the Alarm in the Noise: demo

CS-245 Machine Learning project, SEECS-NUST (Azka Hafeez, Khadija Iftikhar).
**A research prototype, not a safety device.**

Upload or record a sound (or pick an example clip), then damage it the way the benchmark does:

- **room reverberation**: a measured room response (short, medium or long RT60), never seen in training;
- **background noise**: one of 9 DEMAND environments at 20 to −5 dB SNR, never seen in training;
- **clipping**: hard clipping at 0.5 to 0.08 of the peak;
- **denoiser first**: noisereduce spectral gating, as in condition (c) of the report.

The model is the log-mel CNN (M2), either trained on clean audio (condition a) or with noise and reverberation
augmentation (condition b). Its confidence is temperature-scaled (T fitted on validation). The alert card fires
when the top class is one of the 7 critical classes and its calibrated probability is at least 50%.

Run locally from the repository root:
```
pip install -r demo/requirements.txt
python demo/build_assets.py        # once: packs models, noise, room responses and examples into demo/assets/
python demo/app.py                 # http://127.0.0.1:7860   (add --share for a temporary public link)
```
`python demo/build_assets.py --space <folder>` writes a self-contained folder that can be uploaded as a
Hugging Face Space. Sources and licences: `ATTRIBUTION.md`.
