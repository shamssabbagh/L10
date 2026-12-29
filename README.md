# Into the Light — Psychological Recovery

An individual beat-synchronized cinematic music video (L10 Classroom Assignment) built on Windows using Python (`uv`), `librosa`, and FFmpeg.

> **Watch the Final Video:** [`output/into_the_light_final.mp4`](output/into_the_light_final.mp4) (`1920x1080`, `30 FPS`, `120.000 s`, H.264 + AAC, `69.60 MB` / `66.38 MiB`)

---

## 1. Project Overview & Psychological Narrative

*Into the Light — Psychological Recovery* tells a respectful, wordless visual short story synchronized to an English song generated with **Tunolo AI**. Rather than relying on explanatory captions, the film uses visual storytelling, evolving color grading, and beat-aligned pacing to follow a young woman navigating depression, choosing to seek professional care, and gradually rebuilding hope, daily life, social connection, and inner peace.

### Creative Objectives
- Create a visually cohesive 120.000-second cinematic short film synchronized precisely to the song's musical structure and beat grid (`119.68 BPM`).
- Maintain protagonist and visual continuity across all six acts using carefully curated, watermark-free landscape footage.
- Align camera energy, color temperature, and transition style (slow dissolves → deliberate build → golden-hour hard beat cuts → serene dusk stillness) directly with the song's measured energy profile.
- Pair verified English lyric subtitles and minimalist animated opening/closing titles without cluttering the frame with didactic text overlays.

### Responsible Portrayal of Mental Health & Recovery
This project aims to portray depression and mental health care with dignity, realism, and sensitivity:
- Depression is shown through quiet exhaustion, isolation, insomnia, and emotional heaviness rather than sensationalized imagery.
- Seeking help is depicted as an active, courageous turning point involving **psychotherapy**, **psychiatric medical consultation**, **taking prescribed medication responsibly with water under medical supervision**, and **reflective self-care**.
- Recovery is explicitly framed as a **gradual, multi-step process** supported by professional treatment, daily routines, creative expression, movement, nature, and meaningful human connection — never implying that medication alone produces an instant or guaranteed cure.

---

## 2. Six-Act Cinematic Storyboard

Full shot-by-shot timecodes, beat anchors, and verified lyric cues are documented in [`storyboard/storyboard.md`](storyboard/storyboard.md).

| Act | Timecode | Duration | Musical Section | Visual Palette | Narrative Progression |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Act 1 — Depression** | `00:00.00 – 00:25.00` | `25.00 s` | Intro + Verse 1 (Pt. 1) | Deep desaturated midnight blue (`#0B1020`, `#1B263B`) | Rainy night window, exhaustion & insomnia in dark bedroom, opening title (`INTO THE LIGHT`), emotional isolation |
| **Act 2 — Recognizing the Struggle** | `00:25.00 – 00:42.00` | `17.00 s` | Verse 1 (Pt. 2) | Muted slate-indigo (`#24344D`, `#415A77`) | Quiet mirror reflection, deep contemplation, softening rain ripples as she decides to reach out for help |
| **Act 3 — Seeking Professional Help** | `00:42.00 – 01:00.00` | `18.00 s` | Pre-Chorus 1 | Grounded warm-neutral therapy light warming toward dawn | Matched psychotherapy sessions (`6144` → `6045`), psychiatrist writing prescription (`17540`), taking prescribed medication with water (`48203`), therapy journaling (`42655`), stepping toward dawn (`4629`) |
| **Act 4 — Recovery & Transformation** | `01:00.00 – 01:25.97` | `25.97 s` | Final Chorus | Warm golden morning sunlight (`#E07A2F`, `#F2B705`, `#FFF3D6`) | Opening bedroom curtains to sunrise (`23500`), sun breaking clouds (`26532`), quiet morning mug (`660`), painting on canvas (`43444`), walking outdoors in park (`4825`), soaring birds (`17978`) & alpine horizon (`4132`) |
| **Act 5 — Reconnecting with Life** | `01:25.97 – 01:48.47` | `22.50 s` | Climax Soar | Radiant golden-hour clarity (`#FFD166`, `#5FA8D3`, `#E76F51`) | Coffee with a close friend (`41813`), trail running (`7587`), genuine smile (`4859`), meadow joy (`25012`), friends celebrating at sunset (`37008`), coastal yoga balance (`33066`), calm sea sunset (`4119`) |
| **Act 6 — Inner Peace** | `01:48.47 – 02:00.00` | `11.53 s` | Outro | Serene dusk warmth & starlight (`#1E2A3A`, `#E8D5B7`) | Peaceful coastal reflection (`15017`, `4397`) and Milky Way night sky (`46119`) fading gently to black with closing title |

---

## 3. Music Source, Audio Editing & Beat Detection Methodology

### AI-Generated Music Source
- **Track Title:** *Into the Light* (English vocals)
- **Music Generation Platform:** **Tunolo AI**
- **Original Track Specs:** MP3, `48,000 Hz`, stereo, `192 kbps`, `208.798667 s` (`3:28.80`). The original downloaded MP3 is preserved unmodified outside the repository.
- **120.000-Second Sample-Exact Audio Edit (`scripts/edit_audio.py`):**
  - Preserves `1.0x` original playback speed, pitch, stereo channels, and `48,000 Hz` sample rate.
  - Exploits an exact **`80.0000 s`** (160-beat / 40-bar) harmonic and rhythmic lock between Chorus 1 (`01:04.59`) and Final Chorus (`02:24.59`, onset correlation `0.9444`, 4-second chroma similarity `0.9868`).
  - **Segment 1:** `00:04.59 → 01:05.25` (`60.660 s` = `2,911,680` samples) + **Segment 2:** `02:25.25 → 03:24.63` (`59.380 s` = `2,850,240` samples), joined with a **`40 ms`** (`1,920`-sample) cosine/sine equal-power crossfade inside a natural vocal breath dip, plus `0.50 s` half-cosine fade-in and `1.50 s` half-cosine fade-out.
  - **Master Output (`audio/song.wav`, gitignored):** Lossless `48,000 Hz` 16-bit PCM stereo WAV containing **exact `5,760,000` samples/channel** (`120.000000 s`, peak `-0.56 dBFS`, zero clipping).

### Beat Detection & Synchronization (`scripts/analyze_beats.py`)
- Analyzed `audio/song.wav` at native `48,000 Hz` (`hop_length=256`, `5.33 ms` frame resolution) with `librosa`, detecting **`119.68 BPM`**, **`236` beats**, **`61` section-anchored downbeats**, **`56` strong beats** (normalized onset threshold `0.38`), and **`18` 4-bar phrase anchors**.
- Computed harmonic/percussive separation (HPSS), total/percussive/vocal-band (`300–3500 Hz`) RMS curves, spectral centroid brightness, and a pure-`numpy` beat-synced Foote checkerboard structural novelty curve.
- Exported machine-readable grids to [`analysis/beats.json`](analysis/beats.json) and [`analysis/beats.csv`](analysis/beats.csv), and generated three `200 DPI` diagnostic charts:
  - [`analysis/charts/waveform_beats.png`](analysis/charts/waveform_beats.png)
  - [`analysis/charts/energy_structure.png`](analysis/charts/energy_structure.png)
  - [`analysis/charts/tempo_phrases.png`](analysis/charts/tempo_phrases.png)
- All 31 shot boundaries in `scripts/build_video.py` map directly from `analysis/beats.json` to integer `30 FPS` frames summing to exactly **`3,600` frames (`120.000 s`)**, with transitions (`fade`, `fadewhite`, hard beat cuts) synchronized to exact downbeats and phrase anchors.

---

## 4. Footage Sources, Licenses & Attribution

- **Clip Count:** `31` unique, watermark-free `1280x720` landscape cinema clips (`100%` visually audited).
- **Source & License:** All clips are sourced from **Mixkit** under the [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree), which permits incorporating clips into finished educational, personal, and commercial video projects.
- **License Compliance & Repository Hygiene:** Standalone raw stock clips (`footage/clips/*.mp4`) and raw audio (`audio/`) are excluded from Git tracking via `.gitignore` and can be recovered automatically via `scripts/fetch_footage.py` (subject to Mixkit's license terms). Only the finished edited video (`output/into_the_light_final.mp4`) is committed.
- **Complete Clip-by-Clip Attribution:** See [`footage/ATTRIBUTION.md`](footage/ATTRIBUTION.md) and [`footage/manifest.json`](footage/manifest.json).

---

## 5. Technical Architecture & Project Structure

```text
L10/
├── .gitignore                      # Excludes .venv/, build/, raw clips, raw audio; tracks final MP4
├── pyproject.toml                  # uv project definition (Python >=3.14,<3.15)
├── uv.lock                         # Reproducible Python dependency lockfile
├── README.md                       # Project documentation
├── AI_USAGE_LOG.md                 # Chronological AI usage & token log (factual only)
├── analysis/
│   ├── beats.json                  # Machine-readable beat, downbeat, strong-beat & energy data
│   ├── beats.csv                   # Tabular beat timeline (236 rows)
│   └── charts/
│       ├── waveform_beats.png      # Waveform, beat grid & 50-70s splice zoom
│       ├── energy_structure.png    # Total/vocal/percussive RMS, onsets & structural novelty
│       └── tempo_phrases.png       # Tempo continuity & section energy breakdown
├── footage/
│   ├── ATTRIBUTION.md              # Full clip-by-clip Mixkit attribution & license log (31 clips)
│   ├── manifest.json               # Machine-readable clip metadata
│   └── clips/                      # (gitignored) 31 local MP4 clips recovered by fetch_footage.py
├── audio/                          # (gitignored) song.wav (master) & song.mp3 (listening copy)
├── storyboard/
│   ├── storyboard.md               # Complete 6-act, 31-shot storyboard & verified lyric map
│   └── subtitles.ass               # Styled ASS animated titles & verified English lyric subtitles
├── scripts/
│   ├── edit_audio.py               # Reproducible 120.000s lossless WAV master renderer
│   ├── analyze_beats.py            # Beat/energy analysis, JSON/CSV export & chart generator
│   ├── fetch_footage.py            # Mixkit 31-clip downloader & FFprobe verifier
│   └── build_video.py              # One-command Full HD video build pipeline
└── output/
    └── into_the_light_final.mp4    # Final playable Full HD music video (69.60 MB)
```

---

## 6. Verified Environment, Installation & One-Command Rebuild

### Verified Windows Toolchain
- **Python:** `3.14.5` (official PSF 64-bit, `OpenSSL 3.0.20`)
- **uv:** `0.13.9` (`numpy 2.5.5`, `scipy 1.18.1`, `librosa 1.1.0`, `soundfile 0.14.0`, `matplotlib 3.11.2`)
- **Git (MinGit):** `2.56.1.windows.2`
- **FFmpeg & FFprobe:** `9.1-full_build` (gyan.dev, with `libx264`, `aac`, `libass`)
- **yt-dlp:** `2026.12.12`

### Setup & One-Command Final Video Rebuild
```powershell
# 1. Create virtual environment and install locked dependencies (first-time setup)
uv sync

# 2. (Optional, if rebuilding audio/song.wav from the original Tunolo AI MP3)
.\.venv\Scripts\python.exe scripts\edit_audio.py --source path\to\Into_The_Light.mp3

# 3. (Optional, if regenerating analysis/beats.json, beats.csv, and charts)
.\.venv\Scripts\python.exe scripts\analyze_beats.py

# 4. One-command rebuild of the complete Full HD 120.000s final video
#    (automatically verifies/fetches any missing Mixkit clips, updates attribution & subtitles,
#     grades all 31 beat-locked shots across 6 acts, and renders output/into_the_light_final.mp4)
.\.venv\Scripts\python.exe scripts\build_video.py
```

---

## 7. Technical Verification Results (`output/into_the_light_final.mp4`)

Verified after a complete clean rebuild from scratch:

| Verification Check | Result | Measured Value |
| :--- | :---: | :--- |
| **Container & File Size** | **Pass** | MP4 (`+faststart`), **`69,600,246 bytes`** (`69.60 MB` / `66.38 MiB` — well under GitHub's `100 MiB` limit) |
| **Video Stream** | **Pass** | `H.264 (High, L4.1)`, `yuv420p`, **`1920x1080`**, **`30/1 fps`**, **`3,600` frames**, **`120.000000 s`** exact (`4.38 Mbps`) |
| **Audio Stream** | **Pass** | `AAC (LC)`, **`48,000 Hz`**, stereo (`2 ch`), **`256.0 kbps`**, **`120.000000 s`** exact |
| **Audio Master Integrity** | **Pass** | `audio/song.wav` SHA-256 unchanged (`E06AEE4FCF396EA6EA594351A16B104919D043B04662180378DC12543327FBF4`) |
| **Audio-Video Sync** | **Pass** | Cross-correlation vs `audio/song.wav`: **`+0.00 ms` lag** at `15.0 s` (`r=0.99999`), `60.0 s` (`r=0.99977`), and `105.0 s` (`r=0.99993`) |
| **Black-Frame Detection** | **Pass** | `blackdetect` detected only intentional opening (`0.00–0.10 s`) and closing (`119.37–119.97 s`) fades; zero mid-video black frames |
| **Visual & Subtitle Audit** | **Pass** | Visually verified rendered frames across all 6 acts: crisp animated opening & closing titles, verified English subtitles, respectful clinical/recovery portrayal, zero watermarks |

---

## 8. Notes on Assignment Starter Package
Official classroom starter files and `check_env.py` were not present in the workspace and were therefore neither executed nor fabricated. All toolchain, audio, beat-sync, and video verifications were performed directly using FFprobe, FFmpeg, Python, `librosa`, and visual frame inspection.
