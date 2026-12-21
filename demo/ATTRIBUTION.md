# Attribution for the files in `assets/`

## Background noise: DEMAND
`assets/noise_*.wav` are 20-second excerpts (channel 1, 16 kHz) of the DEMAND database:
J. Thiemann, N. Ito, E. Vincent, "DEMAND: a collection of multi-channel recordings of acoustic noise in diverse
environments", Zenodo, 2013, doi:10.5281/zenodo.1227121.
The Zenodo record lists Creative Commons Attribution 4.0 International under "Rights" and states in its
description that the audio is licensed under Creative Commons Attribution-ShareAlike 3.0 Unported. We follow the
stricter of the two: these excerpts are redistributed unchanged apart from cutting, under CC BY-SA 3.0
(https://creativecommons.org/licenses/by-sa/3.0/).

## Room impulse responses: OpenSLR SLR28
`assets/rir_*.wav` are three measured responses from the OpenSLR SLR28 "Room Impulse Response and Noise
Database" (https://www.openslr.org/28/), Apache License 2.0. Which files and their RT60 are listed in
`assets/manifest.json`.

## Example clips: Freesound (via FSD50K), CC0
5-second excerpts (the loudest window), resampled to 16 kHz. CC0 needs no attribution; the sources are listed anyway.

| File | Original title | Author | Source | Licence |
|---|---|---|---|---|
| siren_01.wav | ambulance passing on riverside.wav | 13GPanska_Kubinova_Karolina | https://freesound.org/s/378257/ | CC0 1.0 |
| car_horn_01.wav | 2000 Nissan Maxima Car Horn.wav | jmpeeples | https://freesound.org/s/331540/ | CC0 1.0 |
| door_wood_knock_01.wav | Door Knock with Traffic.wav | Walter_Odington | https://freesound.org/s/26781/ | CC0 1.0 |
| dog_01.wav | Dog barking in the street (Chile) | felix.blume | https://freesound.org/s/411664/ | CC0 1.0 |
| keyboard_typing_01.wav | Typing on keyboard.mp3 | DigPro120 | https://freesound.org/s/395239/ | CC0 1.0 |

## Models
`assets/m2_*_f1.pt` are trained on ESC-50 (K. J. Piczak, https://github.com/karolpiczak/ESC-50, CC BY-NC 3.0),
so they are for non-commercial use only.
