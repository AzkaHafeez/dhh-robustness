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

# Hearing the Alarm in the Noise: website and demo

CS-245 Machine Learning project, SEECS-NUST (Azka Hafeez, Khadija Iftikhar).
**A research prototype, not a safety device.**

One command starts three pages on this computer:

| Address | Page |
|---|---|
| http://127.0.0.1:7860/ | landing page: the project in one scroll |
| http://127.0.0.1:7860/presentation | the talk: 15 slides and 3 backup slides |
| http://127.0.0.1:7860/demo | the live demo |

## Start it
The first two pages work on a fresh clone. The demo also needs `demo/assets/` (16 MB, not in git): copy that folder from
a computer that has it, or build it with `python demo/build_assets.py`, which needs `data/` and `results/checkpoints/`.
Run these in the repository root. Installing needs the internet; running does not.

Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\python -m pip install -r demo/requirements.txt
.venv\Scripts\python demo/app.py
```
Mac or Linux:
```
python3 -m venv .venv
.venv/bin/python -m pip install -r demo/requirements.txt
.venv/bin/python demo/app.py
```
Use Python 3.10, the version we tested. Wait about 15 seconds after starting: the models load in the background, so the
first click in the demo is then fast. Stop with Ctrl+C. If the port is taken, add `--port 7870`.

## Give the talk
| Key | Does |
|---|---|
| Right, Down, Space, Page Down, Enter, click | next step |
| Left, Up, Page Up, Backspace | previous step |
| Home, End | first slide, last slide |
| F | full screen |
| O or Esc | all slides; pick one to jump to it |

The address holds the slide and step (`/presentation#/11/2`), so reload, Back and the return from the demo keep the place.
If Windows animation effects are off, the pages show still versions; "Animation" in the menu turns motion on or off.

## The demo
Buttons 1 to 3 run the rehearsed story: a clean bark, the same bark in traffic, then the noise-trained model. They only
set the controls; the model runs live every time. Upload or record a sound (or pick an example clip), then damage it the way the benchmark does:

- **room reverberation**: a measured room response (short, medium or long RT60), never seen in training;
- **background noise**: one of 9 DEMAND environments at 20 to −5 dB SNR, never seen in training;
- **clipping**: hard clipping at 0.5 to 0.08 of the peak;
- **denoiser first**: noisereduce spectral gating, as in condition (c) of the report.

Models: the small log-mel CNN (M2) trained on clean clips (condition a) or with noise and reverberation (condition b), and
CNN14 (M4) trained with noise, the one we recommend. CNN14 is offered only if `results/checkpoints/m4_aug_f1.pt` (325 MB)
is there. Confidence is temperature-scaled (T fitted on clean validation clips), so it is not reliable in noise. The alert
card fires when the top class is one of the 7 critical classes and its probability is at least 50%.

## Other commands
```
python demo/app.py --share                    # the demo alone, with a temporary public link (needs the internet)
python demo/build_assets.py --space <folder>  # the demo alone, as a folder to upload as a Hugging Face Space
python demo/build_site_data.py                # after results change: rebuild the numbers and charts of the pages
```
Every figure on the pages comes from `static/data/`, which the last command computes from `results/`. Published figures
are cited where they appear. Sources and licences: `ATTRIBUTION.md`.
