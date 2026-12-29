r"""One-command reproducible Full HD (1920x1080, 30 FPS) build script for Into the Light — Psychological Recovery.

Reads:
    audio/song.wav          (untouched 120.000 s lossless PCM master)
    analysis/beats.json     (236 detected librosa beats)
    footage/clips/*.mp4     (31 licensed Mixkit landscape clips; auto-fetched if missing)

Outputs:
    footage/manifest.json
    footage/ATTRIBUTION.md
    storyboard/subtitles.ass
    output/into_the_light_final.mp4  (1920x1080, 30 FPS, H.264 + AAC, 120.000 s, <95 MB GitHub-compatible)

Usage:
    .\.venv\Scripts\python.exe scripts\build_video.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_footage import ensure_clips_and_manifest  # noqa: E402

AUDIO_WAV = ROOT / "audio" / "song.wav"
BEATS_JSON = ROOT / "analysis" / "beats.json"
SUBTITLES_ASS = ROOT / "storyboard" / "subtitles.ass"
BUILD_DIR = ROOT / "build"
SHOTS_DIR = BUILD_DIR / "shots"
ACTS_DIR = BUILD_DIR / "acts"
OUTPUT_MP4 = ROOT / "output" / "into_the_light_final.mp4"

FPS = 30
TOTAL_FRAMES = 3600  # 120.000 s exact at 30 fps

# 6-Act cinematic color grading progression (Depression -> Inner Peace)
ACT_GRADES = {
    1: (
        "eq=brightness=-0.07:contrast=1.10:saturation=0.52,"
        "colorbalance=rs=-0.10:gs=-0.03:bs=0.14:rm=-0.08:bm=0.10:rh=-0.04:bh=0.06,"
        "vignette=PI/4.2"
    ),
    2: (
        "eq=brightness=-0.04:contrast=1.08:saturation=0.72,"
        "colorbalance=rs=-0.06:gs=-0.02:bs=0.09:rm=-0.03:bm=0.06:rh=0.02:bh=0.02,"
        "vignette=PI/4.8"
    ),
    3: (
        "eq=brightness=-0.01:contrast=1.06:saturation=0.92,"
        "colorbalance=rs=0.00:gs=0.00:bs=0.02:rm=0.02:gm=0.01:bm=0.00:rh=0.05:gh=0.02:bh=-0.02,"
        "vignette=PI/5.5"
    ),
    4: (
        "eq=brightness=0.02:contrast=1.10:saturation=1.16,"
        "colorbalance=rs=0.05:gs=0.02:bs=-0.04:rm=0.06:gm=0.03:bm=-0.05:rh=0.10:gh=0.05:bh=-0.06,"
        "vignette=PI/6.0"
    ),
    5: (
        "eq=brightness=0.03:contrast=1.10:saturation=1.20,"
        "colorbalance=rs=0.04:gs=0.02:bs=-0.03:rm=0.05:gm=0.03:bm=-0.03:rh=0.10:gh=0.06:bh=-0.04,"
        "vignette=PI/6.5"
    ),
    6: (
        "eq=brightness=-0.02:contrast=1.07:saturation=0.94,"
        "colorbalance=rs=-0.02:gs=0.00:bs=0.05:rm=0.02:bm=0.03:rh=0.07:gh=0.04:bh=-0.02,"
        "vignette=PI/4.6"
    ),
}

# 31 beat-locked shots across 6 Acts: (shot_id, act_num, end_beat_or_None, seek_s, trans_type, x_frames)
SHOT_PLAN = [
    # Act 1 — Depression (00:00.00 -> 00:25.00)
    ("S01", 1, 4, 2.0, "fade", 18),
    ("S02", 1, 13, 1.0, "fade", 21),
    ("S03", 1, 20, 1.0, "fade", 18),
    ("S04", 1, 36, 2.0, "fade", 18),
    ("S05", 1, 48, 4.0, "fade", 18),
    # Act 2 — Recognizing the struggle (00:25.00 -> 00:42.00)
    ("S06", 2, 64, 2.0, "fade", 18),
    ("S07", 2, 76, 2.0, "fade", 15),
    ("S08", 2, 84, 1.0, "fade", 12),
    # Act 3 — Seeking professional help (00:42.00 -> 01:00.00)
    ("S09", 3, 91, 3.0, "fade", 8),
    ("S10", 3, 99, 2.0, "fade", 8),
    ("S11", 3, 106, 3.0, "fade", 8),
    ("S12", 3, 113, 12.2, "fade", 8),
    ("S13", 3, 118, 1.5, "fade", 6),
    ("S14", 3, 122, 1.0, "fadewhite", 6),
    # Act 4 — Recovery and transformation (01:00.00 -> 01:25.97)
    ("S15", 4, 130, 1.2, "cut", 0),
    ("S16", 4, 138, 2.0, "cut", 0),
    ("S17", 4, 146, 3.0, "cut", 0),
    ("S18", 4, 154, 3.0, "fadewhite", 6),
    ("S19", 4, 162, 1.5, "cut", 0),
    ("S20", 4, 170, 3.0, "cut", 0),
    ("S21", 4, 174, 2.0, "cut", 0),
    # Act 5 — Reconnecting with life (01:25.97 -> 01:48.47)
    ("S22", 5, 182, 1.0, "cut", 0),
    ("S23a", 5, 186, 4.0, "cut", 0),
    ("S23b", 5, 190, 2.0, "cut", 0),
    ("S24", 5, 198, 3.0, "cut", 0),
    ("S25", 5, 206, 2.0, "cut", 0),
    ("S26", 5, 214, 1.0, "cut", 0),
    ("S27", 5, 219, 1.5, "fade", 24),
    # Act 6 — Inner peace (01:48.47 -> 02:00.00)
    ("S28", 6, 228, 2.0, "fade", 24),
    ("S29", 6, 233, 1.5, "fade", 30),
    ("S30", 6, None, 1.0, "none", 0),
]

# Verified English lyric timestamps on audio/song.wav
LYRIC_CUES = [
    (12.80, 16.30, "Lost inside a silent night"),
    (20.80, 25.20, "Searching for a spark of light"),
    (28.80, 33.00, "Carrying the weight of yesterday"),
    (34.80, 40.00, "Wondering if the pain will fade away"),
    (42.80, 46.30, "With every breath I find my way"),
    (46.80, 50.00, "Through the darkness, through the rain"),
    (50.80, 54.00, "Something deep inside of me"),
    (54.80, 59.20, "Whispers who I still could be"),
    (59.40, 64.10, "I rise, I rise into the light"),
    (64.80, 68.00, "Breaking through the longest night"),
    (68.80, 72.30, "Every heartbeat sets me free"),
    (72.80, 76.00, "Becoming who I'm meant to—"),
    (76.40, 80.20, "With open arms and fearless eyes"),
    (80.50, 85.60, "I spread my wings beneath the sky"),
    (106.90, 110.20, "And when the darkness comes again"),
    (110.70, 114.70, "I'll find the light I hold within"),
]


def fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs == 100:
        cs = 0
        s += 1
        if s == 60:
            s = 0
            m += 1
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_ass_subtitles(path: Path) -> None:
    header = """[Script Info]
Title: Into the Light — Psychological Recovery (L10 Beat-Synced Music Video)
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: OpeningTitle,Segoe UI,90,&H00E1F5FF,&H00FFFFFF,&H70101828,&H90000000,0,0,0,0,100,100,10,0,1,1.6,3.0,5,80,80,0,1
Style: OpeningSub,Segoe UI,28,&H007DC9F2,&H00FFFFFF,&H80101828,&H90000000,0,0,0,0,100,100,6,0,1,1.2,2.0,5,80,80,0,1
Style: ClosingTitle,Segoe UI,76,&H00E1F5FF,&H00FFFFFF,&H70101828,&H90000000,0,0,0,0,100,100,10,0,1,1.5,2.5,5,80,80,0,1
Style: ClosingCredit,Segoe UI,24,&H00B7D5E8,&H00FFFFFF,&H80101828,&H90000000,0,0,0,0,100,100,3,0,1,1.0,1.8,5,80,80,0,1
Style: Lyric,Segoe UI,46,&H00FCFAF8,&H00FFFFFF,&H600B1020,&H90000000,0,0,0,0,100,100,1.5,0,1,2.0,2.5,2,120,120,76,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = [
        (
            "Dialogue: 2,0:00:08.50,0:00:11.85,OpeningTitle,,0,0,0,,"
            "{\\an5\\pos(960,505)\\fad(750,650)\\fsp8\\t(0,3200,\\fsp20)}INTO THE LIGHT"
        ),
        (
            "Dialogue: 2,0:00:09.15,0:00:11.75,OpeningSub,,0,0,0,,"
            "{\\an5\\pos(960,590)\\fad(650,550)\\fsp5\\t(0,2500,\\fsp9)}A SHORT FILM ABOUT HEALING & HOPE"
        ),
    ]
    for start_s, end_s, text in LYRIC_CUES:
        events.append(
            f"Dialogue: 1,{fmt_ass_time(start_s)},{fmt_ass_time(end_s)},Lyric,,0,0,0,,"
            f"{{\\fad(220,220)}}{text}"
        )
    events.extend(
        [
            (
                "Dialogue: 2,0:01:55.20,0:01:59.50,ClosingTitle,,0,0,0,,"
                "{\\an5\\pos(960,495)\\fad(850,1000)\\fsp10\\t(0,3800,\\fsp18)}INTO THE LIGHT"
            ),
            (
                "Dialogue: 2,0:01:55.80,0:01:59.40,ClosingCredit,,0,0,0,,"
                "{\\an5\\pos(960,575)\\fad(750,950)}L10 Beat-Synced Music Video  •  Music: Tunolo AI  •  Footage: Mixkit Free License"
            ),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def run_ffmpeg(args: list[str], label: str) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed during {label}:\n{proc.stderr}")


def chain_clips_with_xfade(
    clip_paths: list[Path],
    nominal_frames: list[int],
    transitions: list[tuple[str, int]],
    out_path: Path,
    label: str,
) -> None:
    if len(clip_paths) == 1:
        run_ffmpeg(["-i", str(clip_paths[0]), "-c", "copy", str(out_path)], label)
        return

    args: list[str] = []
    for p in clip_paths:
        args.extend(["-i", str(p)])

    filters = [f"[{i}:v]settb=1/{FPS},fps={FPS},format=yuv420p[v{i}]" for i in range(len(clip_paths))]
    cur = "v0"
    cum_frames = nominal_frames[0]
    for i in range(len(clip_paths) - 1):
        trans_type, x_frames = transitions[i]
        nxt = f"v{i + 1}"
        out_tag = f"m{i + 1}"
        if x_frames > 0 and trans_type not in ("cut", "none"):
            offset_s = cum_frames / FPS
            dur_s = x_frames / FPS
            filters.append(
                f"[{cur}][{nxt}]xfade=transition={trans_type}:duration={dur_s:.6f}:offset={offset_s:.6f},settb=1/{FPS}[{out_tag}]"
            )
        else:
            filters.append(f"[{cur}][{nxt}]concat=n=2:v=1:a=0,settb=1/{FPS}[{out_tag}]")
        cur = out_tag
        cum_frames += nominal_frames[i + 1]

    args.extend(
        [
            "-filter_complex", ";".join(filters),
            "-map", f"[{cur}]",
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            str(out_path),
        ]
    )
    run_ffmpeg(args, label)


def main() -> None:
    if not AUDIO_WAV.exists():
        raise FileNotFoundError(f"Master audio missing: {AUDIO_WAV}. Run scripts/edit_audio.py first.")
    if not BEATS_JSON.exists():
        raise FileNotFoundError(f"Beat map missing: {BEATS_JSON}. Run scripts/analyze_beats.py first.")

    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    ACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MP4.parent.mkdir(parents=True, exist_ok=True)

    beats_data = json.loads(BEATS_JSON.read_text(encoding="utf-8"))
    beats = {b["beat_index"]: b["time_sec"] for b in beats_data["beats"]}

    # 1. Verify (or fetch) all 31 clips & update manifest.json / ATTRIBUTION.md / subtitles.ass
    manifest = ensure_clips_and_manifest()
    write_ass_subtitles(SUBTITLES_ASS)
    print(f"[1/4] Verified {len(manifest)} clips, updated manifest.json, ATTRIBUTION.md, and subtitles.ass")

    # 2. Compute exact frame-locked shot boundaries (summing to 3,600 frames = 120.000 s)
    shots_spec = []
    start_frame = 0
    for shot_id, act_num, end_beat, seek_s, trans_type, x_frames in SHOT_PLAN:
        end_frame = TOTAL_FRAMES if end_beat is None else int(round(beats[end_beat] * FPS))
        nom_frames = end_frame - start_frame
        if nom_frames <= 0:
            raise RuntimeError(f"Invalid duration for {shot_id}: {nom_frames}")
        render_frames = nom_frames + x_frames
        m = manifest[shot_id]
        max_seek = max(0.0, m["duration_sec"] - (render_frames / FPS) - 0.25)
        safe_seek = min(seek_s, max_seek)
        shots_spec.append(
            {
                "shot_id": shot_id,
                "act": act_num,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "nom_frames": nom_frames,
                "render_frames": render_frames,
                "trans_type": trans_type,
                "x_frames": x_frames,
                "src_path": ROOT / m["local_file"],
                "seek_s": safe_seek,
                "out_path": SHOTS_DIR / f"{shot_id}.mp4",
            }
        )
        start_frame = end_frame

    assert start_frame == TOTAL_FRAMES, f"Timeline mismatch: {start_frame} != {TOTAL_FRAMES}"

    print(f"[2/4] Rendering {len(shots_spec)} graded 1920x1080@30fps shots (6 Acts)...")
    for s in shots_spec:
        vf = (
            "scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,"
            "crop=1920:1080,setsar=1,"
            f"fps={FPS},"
            "unsharp=5:5:0.45:3:3:0.0,"
            f"{ACT_GRADES[s['act']]}"
        )
        args = [
            "-ss", f"{s['seek_s']:.3f}",
            "-i", str(s["src_path"]),
            "-vf", vf,
            "-frames:v", str(s["render_frames"]),
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            str(s["out_path"]),
        ]
        run_ffmpeg(args, f"shot {s['shot_id']}")
        print(
            f"  {s['shot_id']:4s} (Act {s['act']}) | {s['start_frame']/FPS:6.2f}s -> {s['end_frame']/FPS:6.2f}s "
            f"| nom={s['nom_frames']:3d}f (+{s['x_frames']:2d}f {s['trans_type']:9s}) | seek={s['seek_s']:.2f}s"
        )

    # 3. Assemble 6 Act sub-reels
    print("[3/4] Assembling 6 Act reels with beat-synchronized transitions...")
    act_paths, act_nom_frames, act_transitions = [], [], []
    for act_num in range(1, 7):
        group = [s for s in shots_spec if s["act"] == act_num]
        act_out = ACTS_DIR / f"act{act_num}.mp4"
        internal_trans = [(g["trans_type"], g["x_frames"]) for g in group[:-1]]
        chain_clips_with_xfade(
            [g["out_path"] for g in group],
            [g["nom_frames"] for g in group],
            internal_trans,
            act_out,
            f"Act {act_num}",
        )
        act_paths.append(act_out)
        act_nom_frames.append(sum(g["nom_frames"] for g in group))
        act_transitions.append((group[-1]["trans_type"], group[-1]["x_frames"]))
        print(f"  Act {act_num}: {len(group)} shots -> {act_nom_frames[-1]} nominal frames ({act_nom_frames[-1]/FPS:.3f}s)")

    # 4. Stitch 6 Acts + burn titles/subtitles + opening/closing fades + mux untouched audio/song.wav
    #    CRF 20 + maxrate 5.6 Mbps guarantees high visual quality while staying comfortably < 95 MB for GitHub.
    print("[4/4] Stitching final 120.000s GitHub-optimized Full HD master -> output/into_the_light_final.mp4...")
    stitched_raw = BUILD_DIR / "video_stitched_raw.mp4"
    chain_clips_with_xfade(act_paths, act_nom_frames, act_transitions[:-1], stitched_raw, "Stitch 6 Acts")

    ass_escaped = str(SUBTITLES_ASS).replace("\\", "/").replace(":", "\\:")
    final_vf = (
        f"subtitles='{ass_escaped}',"
        "fade=t=in:st=0:d=0.50,"
        "fade=t=out:st=118.50:d=1.50"
    )
    final_args = [
        "-i", str(stitched_raw),
        "-i", str(AUDIO_WAV),
        "-vf", final_vf,
        "-map", "0:v:0", "-map", "1:a:0",
        "-frames:v", str(TOTAL_FRAMES),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-maxrate", "5600k", "-bufsize", "11200k",
        "-profile:v", "high", "-level", "4.1",
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest",
        str(OUTPUT_MP4),
    ]
    run_ffmpeg(final_args, "Final Full HD Encode")
    size_mb = OUTPUT_MP4.stat().st_size / 1e6
    print(f"\n[DONE] Final video ready: {OUTPUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
