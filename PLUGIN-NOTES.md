# Glee Club by ECHOSCAPE

An in-key harmonizer that grows into a choir, for standalone MPCs (Gen1 32-bit and Gen2 64-bit, MPC Sample as Knob FX).

- **Harmony voice**: one smart voice that follows every note you play, bends and vibrato included. Set **Key**, **Scale** and **Interval** (3rd, 5th, 6th, octave, 10th... above or below) and it stays in key, like a guitar harmony pedal.
- **Choir**: turn **Blend** up and up to six singers join. **Style** writes their parts (Pop Backing, Gospel, Cathedral, Unison, Angels, Power 5ths, Thirds, Monks). Each singer gets its own detune, timing, vibrato, brightness and stage position (**Width**, **Depth**). **Vowel** (Oo / Ah / Ee), **Formant** and **Breath** make it sound sung.
- **Hold** freezes what the choir sings into a seamless pad.
- **Space** and **Shimmer**: a small stereo reverb with an octave-up shimmer.
- **Chords**: on chords or noisy parts the tracker can't follow, *Fixed Shift* moves everything by plain semitones, while *Hold Note* keeps the last good note.

16 presets: Nashville Thirds, Dual Lead Fifths, Sixths Below, Octave Up Shimmer, Pop Backing Vox, Gospel Stack, Cathedral Choir, Angel Ooh, Monk Drone, Unison Doubler, Power Fifth Wall, Slushwave Choir Pad, Hyperpop Helium Stack, PlugnB Air Stack, K-pop Group Unison, Hold Pad (tap HOLD).

## Built to run on an MPC

- Pitch tracking (YIN) runs on a 4x-downsampled copy of the input, updated every 256 samples.
- The voices are delay-line pitch shifters (no FFT, no allocation on the audio thread).
- One shared formant filter and one small 4-line reverb serve all the singers.
- In host_sim on a desktop it uses about 3 % of one core with six singers, shimmer and space all on.

## Screens

The skin uses ECHOSCAPE's own rubber-hose cartoon artwork. **STAGE** has the main knobs, the note you play and the harmony note as big cards, and the choir on its risers (one character per singer). **HARMONY**, **CHOIR** and **SOUND** hold everything else.

## Build

```
python3 skin/art.py                                   # redraw the artwork into assets/
python3 tools/build.py "plugins/Glee Club" --target all
```

https://www.thumpermusic.us/
