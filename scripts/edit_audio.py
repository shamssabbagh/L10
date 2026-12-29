"""Render the approved 120.000-second Plan A edit of 'Into The Light'.

Source (read-only, preserved untouched):
    Pass --source <path>, set L10_SOURCE_MP3, or place 'Into The Light.mp3' in ~/Downloads/.

Approved Plan A parameters:
    - Segment 1: 00:04.59 to 01:05.25 (60.660 s = 2,911,680 samples @ 48 kHz)
    - Segment 2: 02:25.25 to 03:24.63 (59.380 s = 2,850,240 samples @ 48 kHz)
    - Splice:    40 ms (1,920 samples) equal-power cosine/sine crossfade
    - Fade-in:   0.50 s (24,000 samples) smooth half-cosine ramp
    - Fade-out:  1.50 s (72,000 samples) smooth half-cosine ramp
    - Output:    audio/song.wav (48,000 Hz, stereo, 16-bit PCM, exact 5,760,000 samples/channel = 120.000 s)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import numpy as np
import soundfile as sf

OUT_WAV = Path(__file__).resolve().parent.parent / "audio" / "song.wav"

TARGET_SR = 48000
SEG1_START_S = 4.59
SEG1_END_S = 65.25
SEG2_START_S = 145.25
SEG2_END_S = 204.63
XFADE_S = 0.040
FADE_IN_S = 0.50
FADE_OUT_S = 1.50
EXPECTED_SAMPLES = 5_760_000  # 120.000 s * 48,000 Hz


def resolve_source(cli_source: str | None) -> Path:
    if cli_source:
        return Path(cli_source)
    env_src = os.environ.get("L10_SOURCE_MP3")
    if env_src:
        return Path(env_src)
    return Path.home() / "Downloads" / "Into The Light.mp3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 120.000s lossless WAV master for Into the Light.")
    parser.add_argument("--source", help="Path to original Tunolo AI MP3 file.")
    args = parser.parse_args()
    source_mp3 = resolve_source(args.source)
    if not source_mp3.exists():
        raise FileNotFoundError(f"Original source MP3 not found: {source_mp3}")

    audio, sr = sf.read(source_mp3, dtype="float64", always_2d=True)
    if sr != TARGET_SR:
        raise RuntimeError(f"Expected {TARGET_SR} Hz source, got {sr} Hz")
    if audio.shape[1] != 2:
        raise RuntimeError(f"Expected stereo source, got {audio.shape[1]} channels")

    s1_start = round(SEG1_START_S * sr)
    s1_end = round(SEG1_END_S * sr)
    s2_start = round(SEG2_START_S * sr)
    s2_end = round(SEG2_END_S * sr)
    xfade_n = round(XFADE_S * sr)
    fade_in_n = round(FADE_IN_S * sr)
    fade_out_n = round(FADE_OUT_S * sr)

    seg1 = audio[s1_start:s1_end].copy()
    seg2 = audio[s2_start:s2_end].copy()

    # Equal-power crossfade (cos^2 + sin^2 = 1)
    theta = np.linspace(0.0, np.pi / 2.0, xfade_n, endpoint=False, dtype=np.float64)[:, None]
    overlap = seg1[-xfade_n:] * np.cos(theta) + seg2[:xfade_n] * np.sin(theta)
    edited = np.vstack([seg1[:-xfade_n], overlap, seg2[xfade_n:]])

    if edited.shape[0] != EXPECTED_SAMPLES:
        raise RuntimeError(f"Sample count mismatch: got {edited.shape[0]}, expected {EXPECTED_SAMPLES}")

    # Smooth half-cosine fade-in (0.50 s) and fade-out (1.50 s)
    in_env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_n, dtype=np.float64)))[:, None]
    out_env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_n, dtype=np.float64)))[:, None]
    edited[:fade_in_n] *= in_env
    edited[-fade_out_n:] *= out_env

    peak_before_clip = float(np.max(np.abs(edited)))
    edited = np.clip(edited, -1.0, 1.0)

    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUT_WAV, edited, sr, subtype="PCM_16", format="WAV")

    print(f"Source:    {source_mp3.name} ({audio.shape[0]:,} samples/ch, {sr} Hz, {audio.shape[1]} ch)")
    print(f"Seg 1:     {SEG1_START_S:.2f}s - {SEG1_END_S:.2f}s ({len(seg1):,} samples)")
    print(f"Seg 2:     {SEG2_START_S:.2f}s - {SEG2_END_S:.2f}s ({len(seg2):,} samples)")
    print(f"Crossfade: {XFADE_S*1000:.1f} ms ({xfade_n:,} samples) equal-power at {((len(seg1)-xfade_n)/sr):.3f}s - {(len(seg1)/sr):.3f}s")
    print(f"Output:    {OUT_WAV}")
    print(f"Samples:   {edited.shape[0]:,} samples/ch ({edited.shape[0] / sr:.6f} s)")
    print(f"Peak:      {peak_before_clip:.6f} ({20 * np.log10(peak_before_clip + 1e-12):.2f} dBFS)")


if __name__ == "__main__":
    main()
