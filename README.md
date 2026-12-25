# Glee Club by ECHOSCAPE

Glee Club: an in-key harmonizer for guitar, vocals and leads that grows into a choir. One harmony voice follows every note, bend and vibrato (Key / Scale / Interval); Blend fades in up to six choir singers with their own voicing, detune, timing and stage position, vowel formants, breath, Hold pad, shimmer and space. Light enough for every standalone MPC.

![Glee Club](previews/GleeClub_STAGE.png)

| | |
|---|---|
| ![HARMONY](previews/GleeClub_HARMONY.png) | ![CHOIR](previews/GleeClub_CHOIR.png) |
| ![SOUND](previews/GleeClub_SOUND.png) |   |

## Downloads (version 1.0.0)

- [`ECHOSCAPE-Glee-Club-v1.0.0-MPC-Gen1.zip`](dist/ECHOSCAPE-Glee-Club-v1.0.0-MPC-Gen1.zip): MPC Live, Live II, One, One+, X, X SE, Key 61/37, Force (32-bit)
- [`ECHOSCAPE-Glee-Club-v1.0.0-MPC-Gen2.zip`](dist/ECHOSCAPE-Glee-Club-v1.0.0-MPC-Gen2.zip): MPC Live III, MPC XL and later (64-bit); effects also load on the MPC Sample

The same zips can be attached to a GitHub release.

## Install on the MPC

Needs MPC OS 3.10.1 or later with External Plugin Support turned on:
Preferences > Enhancements (Beta) > Enable Enhancements and External Plugin Support.

  1. Unzip.
  2. Copy the folder "ECHOSCAPE - VST - Glee Club" into a folder named "VST2 Plugins"
     at the top of your MPC's drive (internal drive, SD card or USB stick). Create the folder if needed.
  3. Restart the MPC, then load Glee Club as an insert effect on a track, a program or a send.

Each zip also has an INSTALL.txt.

## Source

Full MPC Plugin SDK project: `src/` (engine and plugin), `skin/` (artwork builder and the cartoon source art), `assets/` (drawn skin art), `ui.json`, `plugin.json`, plus the original notes in `PLUGIN-NOTES.md`. Build with `python3 tools/build.py "plugins/Glee Club" --target all` from the SDK.

*Screens above are rendered with the MPC Plugin SDK previewer; XY pads and live meters are drawn by the MPC itself.*

---
ECHOSCAPE · [thumpermusic.us](https://www.thumpermusic.us) · [Bandcamp](https://thumper1.bandcamp.com/) · [Ko-fi](https://ko-fi.com/jamiestarrmusic)
