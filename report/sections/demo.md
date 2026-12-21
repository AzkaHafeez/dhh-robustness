# Interactive demo

The demo (objective O4) lets a non-expert hear and see what the benchmark measures. A user uploads or records a sound, damages it the way the test grid does, and watches the log-mel spectrogram, the top-5 classes and the alert decision change.

![Demo screenshot](../figures/demo.png)

*Figure 10. The Gradio demo with the dog example at 0 dB of street-traffic noise. The clean-trained M2 (fold 1) hears a train (45%) and raises no alert; without the noise it hears a dog (95%), and the augmented M2 still hears a dog at 0 dB (95%).*

**Controls.** Damage is applied in the order a real recording receives it:

1. room reverberation: none, or one measured room response per RT60 bin (short 0.23 s, medium 0.46 s, long 0.87 s), all from the test set of rooms that training never used;
2. background noise from one of the nine DEMAND environments (also unseen in training), with an SNR slider from 20 to −5 dB in 5 dB steps; a seed picks the noise segment, so the same settings give the same result;
3. microphone clipping at 0.5, 0.3, 0.15 or 0.08 of the peak;
4. optionally, the spectral-gating denoiser of condition (c).

**Model and alert.** The demo runs M2 for fold 1, clean-trained (a) or trained with augmentation (b). Its probabilities are temperature-scaled with the temperature fitted on that model's validation split (T = 1.11 for (a), 0.97 for (b)). The alert card fires when the top-1 class is one of the seven critical classes and its calibrated probability is at least τ = 0.5, the same rule as Table 14. A note on the card says that the clock alarm stands in for smoke and fire alarms, which ESC-50 does not contain. Five example clips with a CC0 licence (siren, car horn, door knock, dog, keyboard typing) are built in.

**Why M2.** M2 needs 18.9 ms per clip on one CPU thread and its checkpoint is 4.8 MB; the M4 checkpoint is 325 MB and needs 365.9 ms per clip. The whole self-contained demo folder, with both M2 checkpoints, nine 20-second DEMAND excerpts, three room responses and the examples, is 16 MB and runs without the datasets or the results folder.

**Running it.** `python demo/build_assets.py` writes `demo/assets/`; `python demo/app.py` serves the demo at http://127.0.0.1:7860, and `--share` adds a temporary public Gradio link. `tests/test_demo.py` checks that the same input gives the same output, that every control runs, and that each example is processed in under 10 s on CPU. `demo/README.md` holds the card for a Hugging Face Space and `python demo/build_assets.py --space <dir>` writes a folder ready to upload.

**Licences.** The DEMAND excerpts are redistributed under CC BY-SA 3.0 (the Zenodo record also lists CC BY 4.0; the stricter one is followed), the SLR28 room responses under Apache 2.0, and the example clips are CC0. The models are trained on ESC-50, which is CC BY-NC, so the demo is for non-commercial use. All of this is listed in `demo/ATTRIBUTION.md`. The demo is a research prototype, not a safety device, and says so on its page.
