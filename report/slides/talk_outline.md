# Talk outline (14 slides, about 16.5 minutes with the demo)

The roadmap sets no talk length, so confirm it with the instructor. To cut to 15 minutes, skip slide 9 (a backup for
questions) and shorten slide 6. Speaker notes with the numbers' sources are inside `final.pptx`.

| # | Slide | Message | Time |
|---|---|---|---|
| 1 | Title | A robustness benchmark for sound-alert classifiers | 0:30 |
| 2 | Alert apps are built on classifiers tested on clean clips | 85–98% clean, 49.5% at 0 dB, "not there yet"; the gap | 1:00 |
| 3 | A benchmark, not a new classifier | Pipeline and the three research questions | 1:15 |
| 4 | 4 models × 3 conditions, 16 test conditions | Design grid, 960 prediction files, unseen noise and rooms | 1:15 |
| 5 | RQ1: accuracy in noise | Everyone falls; M4 keeps 80.7% critical recall at 0 dB, M2/M3 under 50% | 1:30 |
| 6 | Overlap hurts most | Reverb, clipping, overlap | 1:00 |
| 7 | RQ2: augmentation helps, denoiser hurts | +4.3 to +7.8 points at 0 dB, all 8 tests significant | 1:30 |
| 8 | The denoiser erases background-like sounds | −32 to −50 points on clean input; textures to 0% | 1:15 |
| 9 | Fair check: equal training budget | M2 control: most of the 0 dB gain is augmentation (backup) | 0:45 |
| 10 | RQ3: calibration | Clean-fitted temperature breaks in noise | 1:15 |
| 11 | Missed alert, not false alarm | False alarms ≤ 2.4%; alert recall 33–83% at 0 dB | 1:00 |
| 12 | Real clips agree; latency | 38 real clips, M4 365.9 ms vs M2 18.9 ms | 1:00 |
| 13 | Live demo | Dog clip: clean, then 0 dB traffic, then the augmented model | 2:00 |
| 14 | Recommendation and limits | CNN14 + augmentation; not a safety device | 1:15 |

## Demo script (rehearse it; it takes under two minutes)
1. Before the talk: `python demo/app.py`, wait about 15 seconds, open http://127.0.0.1:7860/presentation (or /demo).
2. Button "1 Clean bark": dog 95%, the alert fires.
3. Button "2 Add traffic": street traffic at 0 dB; train 45%, no alert. Point at the two spectrograms.
4. Button "3 Noise-trained": same noise, the model trained with noise; dog 95% again.
5. Do not use the siren example live: all three models misread that clip, even without noise.
6. Fallback if audio or the browser fails: the screenshot on slide 13 of `final.pptx`.

## Talking from the website instead of `final.pptx`
The web deck at `/presentation` has the same content in 15 slides and 3 backups. The demo is slide 15; "Back to the
presentation" returns to the thank-you. Keys are in `demo/README.md`. The slide numbers in this file are those of `final.pptx`.

## Likely questions
- Why is the denoiser so bad? It removes steady textures, and the classifier never saw denoised audio (slide 8; limit stated).
- Is the augmentation gain just longer training? Slide 9: partly at −5 dB, mostly not at 0 dB.
- Why only five folds for Wilcoxon? Its smallest possible p is 0.0625; significance rests on McNemar over 2,000 clips.
- Real recordings? 38 third-party clips; a sanity check only (one clip is 3 points).
- Is it deployed? Locally, or via a temporary Gradio link; the Hugging Face Space is optional and not done.
