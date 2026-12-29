"""Beat detection, musical structure analysis, export (JSON/CSV), and chart generation.

Master reference (read-only):
    audio/song.wav (48,000 Hz, stereo, 5,760,000 samples/ch = 120.000000 s)

Outputs:
    analysis/beats.json
    analysis/beats.csv
    analysis/charts/waveform_beats.png
    analysis/charts/energy_structure.png
    analysis/charts/tempo_phrases.png
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
AUDIO_WAV = ROOT / "audio" / "song.wav"
OUT_DIR = ROOT / "analysis"
CHARTS_DIR = OUT_DIR / "charts"

SPLICE_START_S = 60.620
SPLICE_END_S = 60.660

# Musical sections & 5-act emotional arc anchored to detected librosa beats & listening map
SECTIONS = [
    {
        "id": "intro",
        "name": "Intro",
        "act": "Act I — Darkness and Loneliness",
        "start_sec": 0.000,
        "end_sec": 12.005,
        "anchor_beat": 0,
        "color": "#1B263B",
        "accent": "#5C7699",
    },
    {
        "id": "verse_1",
        "name": "Verse 1",
        "act": "Act I — Darkness and Loneliness",
        "start_sec": 12.005,
        "end_sec": 42.000,
        "anchor_beat": 20,
        "color": "#24344D",
        "accent": "#6E8CB2",
    },
    {
        "id": "pre_chorus_1",
        "name": "Pre-Chorus 1",
        "act": "Act II — Searching for Hope",
        "start_sec": 42.000,
        "end_sec": 60.000,
        "anchor_beat": 84,
        "color": "#4A3F55",
        "accent": "#B589D6",
    },
    {
        "id": "final_chorus",
        "name": "Final Chorus",
        "act": "Act III — Emotional Transformation",
        "start_sec": 60.000,
        "end_sec": 85.957,
        "anchor_beat": 122,
        "color": "#8C4A27",
        "accent": "#F29F3D",
    },
    {
        "id": "climax_soar",
        "name": "Climax Soar",
        "act": "Act IV — Freedom and Liberation",
        "start_sec": 85.957,
        "end_sec": 108.469,
        "anchor_beat": 174,
        "color": "#B37A22",
        "accent": "#FFD166",
    },
    {
        "id": "outro",
        "name": "Outro",
        "act": "Act V — Inner Peace",
        "start_sec": 108.469,
        "end_sec": 120.000,
        "anchor_beat": 219,
        "color": "#2B4C59",
        "accent": "#8ECAE6",
    },
]


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:06.3f}"


def section_for_time(t: float) -> dict:
    for sec in SECTIONS:
        if sec["start_sec"] <= t < sec["end_sec"]:
            return sec
    return SECTIONS[-1]


def classify_energy(rms_db: float) -> str:
    if rms_db >= -5.0:
        return "peak"
    if rms_db >= -10.0:
        return "high"
    if rms_db >= -18.0:
        return "medium"
    if rms_db >= -28.0:
        return "low"
    return "very_low"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load master WAV (read-only)
    y_st, sr = sf.read(AUDIO_WAV, dtype="float64", always_2d=True)
    y = np.mean(y_st, axis=1)
    n_samples = y_st.shape[0]
    duration = n_samples / sr
    hop = 256  # 5.333 ms at 48 kHz
    eps = 1e-10

    # 2. High-resolution beat tracking
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop)
    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    tempo_bpm = float(np.asarray(tempo_raw).reshape(-1)[0])
    ibis = np.diff(beat_times)
    med_ibi = float(np.median(ibis))
    mean_ibi = float(np.mean(ibis))
    std_ibi = float(np.std(ibis))

    # 3. Harmonic/percussive, RMS, vocal-band (300-3500 Hz), and spectral centroid at 22050 Hz
    sr22 = 22050
    hop22 = 512
    y22 = librosa.resample(y, orig_sr=sr, target_sr=sr22)
    y_harm, y_perc = librosa.effects.hpss(y22)

    rms_tot = librosa.feature.rms(y=y22, hop_length=hop22)[0]
    rms_harm = librosa.feature.rms(y=y_harm, hop_length=hop22)[0]
    rms_perc = librosa.feature.rms(y=y_perc, hop_length=hop22)[0]
    centroid = librosa.feature.spectral_centroid(y=y22, sr=sr22, hop_length=hop22)[0]
    times22 = librosa.frames_to_time(np.arange(len(rms_tot)), sr=sr22, hop_length=hop22)

    S_harm = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=hop22))
    freqs = librosa.fft_frequencies(sr=sr22, n_fft=2048)
    voc_mask = (freqs >= 300) & (freqs <= 3500)
    rms_voc = np.sqrt(np.mean(S_harm[voc_mask, :] ** 2, axis=0))

    rms_db = 20.0 * np.log10(rms_tot / (np.max(rms_tot) + eps) + eps)
    harm_db = 20.0 * np.log10(rms_harm / (np.max(rms_harm) + eps) + eps)
    perc_db = 20.0 * np.log10(rms_perc / (np.max(rms_perc) + eps) + eps)
    voc_db = 20.0 * np.log10(rms_voc / (np.max(rms_voc) + eps) + eps)

    # 4. Pure-numpy Foote 4-bar checkerboard structural novelty (avoids blocked sklearn DLL)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr22, hop_length=hop22)
    mfcc = librosa.feature.mfcc(y=y22, sr=sr22, n_mfcc=13, hop_length=hop22)
    beat_frames22 = librosa.time_to_frames(beat_times, sr=sr22, hop_length=hop22)
    chroma_sync = librosa.util.sync(chroma, beat_frames22, aggregate=np.median)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames22, aggregate=np.median)

    def norm_cols(m: np.ndarray) -> np.ndarray:
        return m / (np.linalg.norm(m, axis=0, keepdims=True) + eps)

    feat = norm_cols(
        np.vstack(
            [
                norm_cols(chroma_sync),
                0.5 * norm_cols(mfcc_sync - np.mean(mfcc_sync, axis=1, keepdims=True)),
            ]
        )
    )
    ssm = feat.T @ feat
    L = 12  # 3-bar half-kernel
    g = np.exp(-0.5 * (np.linspace(-2, 2, 2 * L) ** 2))
    K = np.outer(g, g)
    K[:L, L:] *= -1
    K[L:, :L] *= -1
    novelty = np.zeros(ssm.shape[0])
    for i in range(L, ssm.shape[0] - L):
        novelty[i] = float(np.sum(ssm[i - L : i + L, i - L : i + L] * K))
    novelty_norm = novelty / (np.max(novelty) + eps)

    novelty_beats = novelty_norm[1 : len(beat_times) + 1]
    novelty_peaks = []
    for i in range(L, len(novelty_beats) - L):
        if novelty_beats[i] == np.max(novelty_beats[i - 8 : i + 9]) and novelty_beats[i] >= 0.40:
            bt = float(beat_times[i])
            novelty_peaks.append(
                {
                    "beat_index": int(i),
                    "time_sec": round(bt, 3),
                    "time_mmss": fmt_mmss(bt),
                    "novelty_score": round(float(novelty_beats[i]), 3),
                }
            )

    # 5. Per-beat feature aggregation, section-anchored downbeats, strong beats & phrases
    onset_norm = onset_env / (np.max(onset_env) + eps)
    beat_onsets = []
    for bf in beat_frames:
        lo = max(0, int(bf) - 4)
        hi = min(len(onset_norm), int(bf) + 5)
        beat_onsets.append(float(np.max(onset_norm[lo:hi])))
    beat_onsets_arr = np.array(beat_onsets)
    strong_onset_thresh = float(np.percentile(beat_onsets_arr, 75))

    beats_records = []
    bar_counter = 0
    prev_sec_id = None

    for i, bt in enumerate(beat_times):
        bt_f = float(bt)
        sec = section_for_time(bt_f)
        if sec["id"] != prev_sec_id:
            prev_sec_id = sec["id"]
        rel_beat = i - sec["anchor_beat"]
        beat_in_bar = (rel_beat % 4) + 1
        is_downbeat = beat_in_bar == 1
        if is_downbeat:
            bar_counter += 1
        is_phrase_start = is_downbeat and (rel_beat % 16 == 0)

        ibi = float(beat_times[i] - beat_times[i - 1]) if i > 0 else med_ibi
        local_bpm = 60.0 / ibi if ibi > 0 else tempo_bpm

        idx22 = int(np.argmin(np.abs(times22 - bt_f)))
        lo22 = max(0, idx22 - 2)
        hi22 = min(len(rms_db), idx22 + 3)
        b_rms = float(np.mean(rms_db[lo22:hi22]))
        b_harm = float(np.mean(harm_db[lo22:hi22]))
        b_perc = float(np.mean(perc_db[lo22:hi22]))
        b_voc = float(np.mean(voc_db[lo22:hi22]))
        b_cent = float(np.mean(centroid[lo22:hi22]))
        b_onset = float(beat_onsets_arr[i])

        # Strong beat: high onset impact in active sections OR energetic downbeat
        is_strong = bool(
            (b_onset >= strong_onset_thresh and b_rms >= -18.0)
            or (is_downbeat and b_perc >= -18.0 and b_onset >= 0.25)
        )

        beats_records.append(
            {
                "beat_index": int(i),
                "time_sec": round(bt_f, 4),
                "time_mmss": fmt_mmss(bt_f),
                "bar_number": int(bar_counter),
                "beat_in_bar": int(beat_in_bar),
                "is_downbeat": bool(is_downbeat),
                "is_phrase_start": bool(is_phrase_start),
                "is_strong_beat": is_strong,
                "ibi_sec": round(ibi, 4),
                "local_bpm": round(local_bpm, 2),
                "onset_strength": round(b_onset, 4),
                "rms_db": round(b_rms, 2),
                "harmonic_db": round(b_harm, 2),
                "percussive_db": round(b_perc, 2),
                "vocal_db": round(b_voc, 2),
                "spectral_centroid_hz": round(b_cent, 1),
                "energy_level": classify_energy(b_rms),
                "section_id": sec["id"],
                "section_name": sec["name"],
                "emotional_act": sec["act"],
            }
        )

    # 6. Section summaries & major energy transitions
    section_summaries = []
    for sec in SECTIONS:
        s_beats = [b for b in beats_records if b["section_id"] == sec["id"]]
        m = (times22 >= sec["start_sec"]) & (times22 < sec["end_sec"])
        section_summaries.append(
            {
                "id": sec["id"],
                "name": sec["name"],
                "emotional_act": sec["act"],
                "start_sec": round(sec["start_sec"], 3),
                "end_sec": round(sec["end_sec"], 3),
                "duration_sec": round(sec["end_sec"] - sec["start_sec"], 3),
                "start_mmss": fmt_mmss(sec["start_sec"]),
                "end_mmss": fmt_mmss(sec["end_sec"]),
                "beat_count": len(s_beats),
                "downbeat_count": sum(1 for b in s_beats if b["is_downbeat"]),
                "strong_beat_count": sum(1 for b in s_beats if b["is_strong_beat"]),
                "mean_rms_db": round(float(np.mean(rms_db[m])), 2),
                "peak_rms_db": round(float(np.max(rms_db[m])), 2),
                "mean_percussive_db": round(float(np.mean(perc_db[m])), 2),
                "mean_vocal_db": round(float(np.mean(voc_db[m])), 2),
                "mean_centroid_hz": round(float(np.mean(centroid[m])), 1),
            }
        )

    # Energy transitions (delta RMS between adjacent 2-second windows >= 5 dB)
    energy_changes = []
    for t in range(2, 119, 2):
        m_prev = (times22 >= t - 2) & (times22 < t)
        m_next = (times22 >= t) & (times22 < t + 2)
        d_rms = float(np.mean(rms_db[m_next]) - np.mean(rms_db[m_prev]))
        if abs(d_rms) >= 5.5:
            nearest_b = int(np.argmin(np.abs(beat_times - t)))
            energy_changes.append(
                {
                    "time_sec": round(float(beat_times[nearest_b]), 3),
                    "time_mmss": fmt_mmss(float(beat_times[nearest_b])),
                    "nearest_beat": nearest_b,
                    "delta_rms_db": round(d_rms, 2),
                    "direction": "surge" if d_rms > 0 else "drop",
                }
            )

    downbeats = [b for b in beats_records if b["is_downbeat"]]
    strong_beats = [b for b in beats_records if b["is_strong_beat"]]
    phrase_starts = [b for b in beats_records if b["is_phrase_start"]]

    # 7. Export analysis/beats.json
    payload = {
        "metadata": {
            "project": "Into the Light (L10 Beat-Synced Video Editing)",
            "audio_file": "audio/song.wav",
            "sample_rate_hz": int(sr),
            "channels": int(y_st.shape[1]),
            "samples_per_channel": int(n_samples),
            "duration_sec": round(duration, 6),
            "analysis_hop_length": hop,
            "frame_resolution_ms": round(hop / sr * 1000.0, 3),
            "splice_window_sec": [SPLICE_START_S, SPLICE_END_S],
        },
        "tempo": {
            "global_bpm_librosa": round(tempo_bpm, 2),
            "median_ibi_sec": round(med_ibi, 4),
            "median_ibi_bpm": round(60.0 / med_ibi, 2),
            "mean_ibi_sec": round(mean_ibi, 4),
            "std_ibi_sec": round(std_ibi, 4),
            "total_beats": len(beats_records),
            "total_downbeats": len(downbeats),
            "total_strong_beats": len(strong_beats),
            "total_phrase_boundaries": len(phrase_starts),
            "strong_beat_onset_threshold": round(strong_onset_thresh, 4),
        },
        "sections": section_summaries,
        "structural_novelty_peaks": novelty_peaks,
        "major_energy_changes": energy_changes,
        "phrase_boundaries": [
            {
                "beat_index": b["beat_index"],
                "bar_number": b["bar_number"],
                "time_sec": b["time_sec"],
                "time_mmss": b["time_mmss"],
                "section_name": b["section_name"],
                "rms_db": b["rms_db"],
            }
            for b in phrase_starts
        ],
        "downbeat_times_sec": [b["time_sec"] for b in downbeats],
        "strong_beat_times_sec": [b["time_sec"] for b in strong_beats],
        "beats": beats_records,
    }

    json_path = OUT_DIR / "beats.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 8. Export analysis/beats.csv
    csv_path = OUT_DIR / "beats.csv"
    fieldnames = [
        "beat_index",
        "time_sec",
        "time_mmss",
        "bar_number",
        "beat_in_bar",
        "is_downbeat",
        "is_phrase_start",
        "is_strong_beat",
        "ibi_sec",
        "local_bpm",
        "onset_strength",
        "rms_db",
        "harmonic_db",
        "percussive_db",
        "vocal_db",
        "spectral_centroid_hz",
        "energy_level",
        "section_id",
        "section_name",
        "emotional_act",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(beats_records)

    # 9. Generate publication-quality dark-theme charts
    plt.rcParams.update(
        {
            "figure.facecolor": "#0E1117",
            "axes.facecolor": "#151A23",
            "axes.edgecolor": "#2D3748",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#E2E8F0",
            "xtick.color": "#A0AEC0",
            "ytick.color": "#A0AEC0",
            "grid.color": "#263042",
            "grid.alpha": 0.55,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
        }
    )

    def add_section_bands(ax, show_labels: bool = True, label_y: float = 0.94) -> None:
        for sec in SECTIONS:
            ax.axvspan(sec["start_sec"], sec["end_sec"], color=sec["color"], alpha=0.28, zorder=0)
            if sec["start_sec"] > 0:
                ax.axvline(sec["start_sec"], color=sec["accent"], ls="--", lw=0.9, alpha=0.75, zorder=2)
            if show_labels:
                mid = 0.5 * (sec["start_sec"] + sec["end_sec"])
                ax.text(
                    mid,
                    label_y,
                    sec["name"],
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8.5,
                    fontweight="bold",
                    color=sec["accent"],
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0E1117", ec="none", alpha=0.72),
                    zorder=6,
                )

    # --- Chart 1: Waveform, Beats, Downbeats & Strong Beats ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 7.6), gridspec_kw={"height_ratios": [1.7, 1.0]}, dpi=200
    )
    fig.suptitle(
        "Into the Light (120.00 s Master) — Waveform, Beat Grid & Section Map",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    # Downsample waveform envelope for clean fast plotting (min/max per 10ms bin)
    bin_n = int(sr * 0.01)
    n_bins = len(y) // bin_n
    y_bins = y[: n_bins * bin_n].reshape(n_bins, bin_n)
    t_env = np.arange(n_bins) * 0.01
    y_min = np.min(y_bins, axis=1)
    y_max = np.max(y_bins, axis=1)

    add_section_bands(ax1, show_labels=True, label_y=0.97)
    ax1.fill_between(t_env, y_min, y_max, color="#63B3ED", alpha=0.72, lw=0, label="Audio Waveform (mono mix)", zorder=3)
    for b in beats_records:
        if b["is_downbeat"]:
            ax1.axvline(b["time_sec"], color="#FFD166", lw=0.75, alpha=0.55, zorder=4)
        else:
            ax1.axvline(b["time_sec"], color="#CBD5E0", lw=0.35, alpha=0.20, zorder=3)
    strong_t = [b["time_sec"] for b in strong_beats]
    ax1.scatter(
        strong_t,
        [0.92] * len(strong_t),
        marker="v",
        s=18,
        color="#FF6B6B",
        alpha=0.9,
        zorder=5,
        label=f"Strong Beats (n={len(strong_beats)})",
    )
    ax1.axvspan(SPLICE_START_S, SPLICE_END_S, color="#38B2AC", alpha=0.95, zorder=6)
    ax1.annotate(
        "40 ms Splice (60.62-60.66 s)",
        xy=(60.64, -0.78),
        xytext=(66.0, -0.94),
        color="#4FD1C5",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#0E1117", ec="#38B2AC", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#4FD1C5", lw=1.1),
        zorder=7,
    )
    ax1.set_xlim(0, 120)
    ax1.set_ylim(-1.05, 1.12)
    ax1.set_ylabel("Amplitude")
    ax1.set_xticks(np.arange(0, 121, 10))
    ax1.grid(True, axis="x")
    handles1 = [
        Patch(facecolor="#63B3ED", alpha=0.72, label="Waveform"),
        plt.Line2D([0], [0], color="#FFD166", lw=1.2, label=f"Downbeats (n={len(downbeats)})"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#FF6B6B", markeredgecolor="#FF6B6B", lw=0, markersize=6, label=f"Strong Beats (n={len(strong_beats)})"),
        Patch(facecolor="#38B2AC", label="40 ms Equal-Power Splice"),
    ]
    ax1.legend(handles=handles1, loc="lower left", ncol=4, framealpha=0.85, facecolor="#0E1117")

    # Zoomed 20-second detail around the Chorus Entry & Splice (50s - 70s)
    z0, z1 = 50.0, 70.0
    zm = (t_env >= z0) & (t_env <= z1)
    ax2.axvspan(50.0, 60.0, color="#4A3F55", alpha=0.28)
    ax2.axvspan(60.0, 70.0, color="#8C4A27", alpha=0.28)
    ax2.fill_between(t_env[zm], y_min[zm], y_max[zm], color="#90CDF4", alpha=0.78, lw=0, zorder=3)
    for b in beats_records:
        if z0 <= b["time_sec"] <= z1:
            if b["is_downbeat"]:
                ax2.axvline(b["time_sec"], color="#FFD166", lw=1.25, alpha=0.85, zorder=4)
                ax2.text(
                    b["time_sec"] + 0.08,
                    0.88,
                    f"Bar {b['bar_number']}",
                    fontsize=7.5,
                    color="#FFD166",
                    rotation=0,
                    zorder=6,
                )
            else:
                ax2.axvline(b["time_sec"], color="#E2E8F0", lw=0.45, alpha=0.35, zorder=3)
    ax2.axvspan(SPLICE_START_S, SPLICE_END_S, color="#38B2AC", alpha=0.9, zorder=5)
    ax2.axvline(60.000, color="#F6AD55", ls="--", lw=1.3, zorder=5)
    ax2.text(60.08, -0.92, "Chorus Downbeat (60.000 s) | 40 ms Splice (60.620-60.660 s)", fontsize=8.5, color="#4FD1C5", fontweight="bold")
    ax2.set_xlim(z0, z1)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Amplitude\n(Zoom 50-70 s)")
    ax2.set_xticks(np.arange(50, 71, 2))
    ax2.grid(True, axis="x")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "waveform_beats.png", dpi=200)
    plt.close(fig)

    # --- Chart 2: Musical Energy, Onset Strength & Brightness ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 9.2), sharex=True, dpi=200)
    fig.suptitle(
        "Into the Light — Musical Energy Profile, Percussive Impact & Structural Brightness",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    # Smooth curves slightly (~0.35s moving average) for visual readability
    win = 15
    kern = np.ones(win) / win
    rms_sm = np.convolve(rms_db, kern, mode="same")
    perc_sm = np.convolve(perc_db, kern, mode="same")
    voc_sm = np.convolve(voc_db, kern, mode="same")
    cent_sm = np.convolve(centroid, kern, mode="same")

    add_section_bands(ax1, show_labels=True, label_y=0.97)
    ax1.plot(times22, rms_sm, color="#63B3ED", lw=1.8, label="Total RMS Energy (dB)", zorder=4)
    ax1.plot(times22, voc_sm, color="#F6AD55", lw=1.4, alpha=0.92, label="Vocal-Band Harmonic 300-3500 Hz (dB)", zorder=4)
    ax1.plot(times22, perc_sm, color="#FC8181", lw=1.2, alpha=0.85, label="Percussive Energy (dB)", zorder=3)
    ax1.set_ylim(-55, 4)
    ax1.set_ylabel("Level (dB rel. peak)")
    ax1.grid(True)
    ax1.legend(loc="lower left", ncol=3, framealpha=0.85, facecolor="#0E1117")

    add_section_bands(ax2, show_labels=False)
    ax2.plot(onset_times, onset_norm, color="#9AE6B4", lw=0.85, alpha=0.8, label="Normalized Onset Strength", zorder=3)
    ax2.axhline(strong_onset_thresh, color="#FF6B6B", ls=":", lw=1.1, label=f"Strong-Beat Threshold ({strong_onset_thresh:.2f})", zorder=4)
    ax2.scatter(
        [b["time_sec"] for b in strong_beats],
        [b["onset_strength"] for b in strong_beats],
        s=18,
        color="#FF6B6B",
        zorder=5,
        label=f"Strong Beats (n={len(strong_beats)})",
    )
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Onset Strength")
    ax2.grid(True)
    ax2.legend(loc="upper left", ncol=3, framealpha=0.85, facecolor="#0E1117")

    add_section_bands(ax3, show_labels=False)
    ax3.plot(times22, cent_sm, color="#B794F4", lw=1.5, label="Spectral Centroid / Brightness (Hz)", zorder=3)
    ax3_r = ax3.twinx()
    ax3_r.plot(beat_times[: len(novelty_beats)], novelty_beats, color="#FFD166", lw=1.2, alpha=0.85, ls="-", label="Structural Novelty (Foote)", zorder=4)
    ax3_r.set_ylabel("Structural Novelty", color="#FFD166")
    ax3_r.tick_params(axis="y", colors="#FFD166")
    ax3_r.set_ylim(0, 1.15)
    ax3.set_xlim(0, 120)
    ax3.set_xlabel("Time (seconds)")
    ax3.set_ylabel("Centroid (Hz)", color="#B794F4")
    ax3.set_xticks(np.arange(0, 121, 10))
    ax3.grid(True)
    h3a, l3a = ax3.get_legend_handles_labels()
    h3b, l3b = ax3_r.get_legend_handles_labels()
    ax3.legend(h3a + h3b, l3a + l3b, loc="upper left", ncol=2, framealpha=0.85, facecolor="#0E1117")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(CHARTS_DIR / "energy_structure.png", dpi=200)
    plt.close(fig)

    # --- Chart 3: Local Tempo Stability & Section Summary ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 7.2), gridspec_kw={"height_ratios": [1.25, 1.0]}, dpi=200
    )
    fig.suptitle(
        f"Into the Light — Tempo Continuity ({tempo_bpm:.2f} BPM) & Section Energy Breakdown",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    add_section_bands(ax1, show_labels=True, label_y=0.97)
    bt_plot = [b["time_sec"] for b in beats_records[1:]]
    bpm_plot = [b["local_bpm"] for b in beats_records[1:]]
    ax1.plot(bt_plot, bpm_plot, color="#63B3ED", lw=1.2, alpha=0.88, marker="o", markersize=2.5, label="Beat-to-Beat Local BPM", zorder=4)
    ax1.axhline(tempo_bpm, color="#FFD166", ls="--", lw=1.3, label=f"Global Tempo ({tempo_bpm:.2f} BPM)", zorder=5)
    ax1.axvspan(SPLICE_START_S, SPLICE_END_S, color="#38B2AC", alpha=0.95, zorder=6)
    ax1.annotate(
        "Splice (60.62-60.66 s)\nIBI: 0.480s -> 0.475s -> 0.501s",
        xy=(60.64, 125.0),
        xytext=(63.5, 134.5),
        color="#4FD1C5",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#0E1117", ec="#38B2AC", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#4FD1C5", lw=1.1),
        zorder=7,
    )
    ax1.set_xlim(0, 120)
    ax1.set_ylim(95, 150)
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Local Tempo (BPM)")
    ax1.set_xticks(np.arange(0, 121, 10))
    ax1.grid(True)
    ax1.legend(loc="lower left", ncol=2, framealpha=0.85, facecolor="#0E1117")

    # Section summary bar chart (mean RMS level shifted above -45 dB floor + strong-beat density)
    sec_names = [s["name"] for s in section_summaries]
    x_pos = np.arange(len(sec_names))
    mean_rms_vals = [s["mean_rms_db"] for s in section_summaries]
    mean_perc_vals = [s["mean_percussive_db"] for s in section_summaries]
    sb_density = [s["strong_beat_count"] / max(s["duration_sec"], 1e-6) for s in section_summaries]

    w = 0.34
    bars1 = ax2.bar(x_pos - w / 2, [v + 45 for v in mean_rms_vals], width=w, color="#63B3ED", alpha=0.85, label="Mean Total RMS (dB above -45 dB floor)")
    bars2 = ax2.bar(x_pos + w / 2, [v + 45 for v in mean_perc_vals], width=w, color="#FC8181", alpha=0.82, label="Mean Percussive RMS (dB above -45 dB floor)")
    for b_bar, raw_v in zip(bars1, mean_rms_vals):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, b_bar.get_height() + 0.6, f"{raw_v:.1f} dB", ha="center", va="bottom", fontsize=8, color="#90CDF4")
    for b_bar, raw_v in zip(bars2, mean_perc_vals):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, max(b_bar.get_height(), 0.5) + 0.6, f"{raw_v:.1f} dB", ha="center", va="bottom", fontsize=8, color="#FEB2B2")

    ax2_r = ax2.twinx()
    ax2_r.plot(x_pos, sb_density, color="#FFD166", marker="D", markersize=6, lw=1.8, label="Strong Beats / Second")
    ax2_r.set_ylabel("Strong Beats / Second", color="#FFD166")
    ax2_r.tick_params(axis="y", colors="#FFD166")
    ax2_r.set_ylim(0, max(sb_density) * 1.35 + 0.2)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s['name']}\n({s['duration_sec']:.1f}s, {s['beat_count']} beats)" for s in section_summaries])
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Relative Energy Height\n(RMS dB + 45)")
    ax2.grid(True, axis="y")
    h2a, l2a = ax2.get_legend_handles_labels()
    h2b, l2b = ax2_r.get_legend_handles_labels()
    ax2.legend(h2a + h2b, l2a + l2b, loc="upper left", ncol=3, framealpha=0.90, facecolor="#0E1117")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "tempo_phrases.png", dpi=200)
    plt.close(fig)

    print("=== BEAT ANALYSIS & EXPORT COMPLETE ===")
    print(f"JSON:   {json_path} ({json_path.stat().st_size:,} bytes)")
    print(f"CSV:    {csv_path} ({csv_path.stat().st_size:,} bytes, {len(beats_records)} rows)")
    print(f"Charts: waveform_beats.png, energy_structure.png, tempo_phrases.png")
    print(f"Tempo:  {tempo_bpm:.2f} BPM | Beats: {len(beats_records)} | Downbeats: {len(downbeats)} | Strong beats: {len(strong_beats)} | Phrases: {len(phrase_starts)}")
    print("\n=== SECTIONS ===")
    for s in section_summaries:
        print(f"  {s['name']:14s} | {s['start_mmss']} - {s['end_mmss']} ({s['duration_sec']:5.2f}s) | beats={s['beat_count']:2d}, downbeats={s['downbeat_count']:2d}, strong={s['strong_beat_count']:2d} | RMS={s['mean_rms_db']:6.2f}dB, perc={s['mean_percussive_db']:6.2f}dB")
    print("\n=== PHRASE BOUNDARIES (4-bar / 16-beat anchors) ===")
    for p in payload["phrase_boundaries"]:
        print(f"  Bar {p['bar_number']:2d} | beat {p['beat_index']:3d} | {p['time_mmss']} ({p['time_sec']:7.3f}s) | {p['section_name']:14s} | RMS={p['rms_db']:6.2f}dB")
    print("\n=== MAJOR ENERGY CHANGES (>=5.5 dB / 2s) ===")
    for e in energy_changes:
        print(f"  {e['time_mmss']} (beat {e['nearest_beat']:3d}) | {e['direction']:5s} {e['delta_rms_db']:+6.2f} dB")


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TEMP", ".")) / "mpl_l10"))
    main()
