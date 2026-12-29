"""Download and verify all 31 Mixkit Free Stock Video clips for Into the Light — Psychological Recovery.

License: Mixkit Stock Video Free License (https://mixkit.co/license/#videoFree)
Outputs:
    footage/clips/<shot>_<id>.mp4  (gitignored raw footage)
    footage/manifest.json          (tracked metadata)
    footage/ATTRIBUTION.md         (tracked attribution & license log)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "footage" / "clips"
MANIFEST_PATH = ROOT / "footage" / "manifest.json"
ATTR_PATH = ROOT / "footage" / "ATTRIBUTION.md"

HEADERS = {"User-Agent": "L10-Classroom-Project/1.0 (Educational Beat-Synced Video Assignment)"}
LICENSE_NAME = "Mixkit Stock Video Free License"
LICENSE_URL = "https://mixkit.co/license/#videoFree"

ACT_NAMES = {
    1: "Act 1 — Depression",
    2: "Act 2 — Recognizing the Struggle",
    3: "Act 3 — Seeking Professional Help",
    4: "Act 4 — Recovery and Transformation",
    5: "Act 5 — Reconnecting with Life",
    6: "Act 6 — Inner Peace",
}

# 31 unique landscape clips (S01..S30, with S23 split into S23a/S23b on strong downbeat b186)
CLIPS_CATALOG = [
    ("S01", 1, "2846", "Window On A Rainy Day", "https://mixkit.co/free-stock-video/window-on-a-rainy-day-2846/"),
    ("S02", 1, "45984", "Woman Lying In Bed Looking At Her Phone", "https://mixkit.co/free-stock-video/woman-lying-in-bed-looking-at-her-phone-in-the-45984/"),
    ("S03", 1, "28342", "Slow Aerial Tour Through A Mist Covered Forest", "https://mixkit.co/free-stock-video/slow-aerial-tour-through-a-mist-covered-forest-28342/"),
    ("S04", 1, "46708", "Crying And Depressed Woman Lonely At Home", "https://mixkit.co/free-stock-video/crying-and-depressed-woman-lonely-at-home-46708/"),
    ("S05", 1, "51394", "Woman With Insomnia Lying In Her Bed Trying To Sleep", "https://mixkit.co/free-stock-video/woman-with-insomnia-lying-in-her-bed-trying-to-sleep-51394/"),
    ("S06", 2, "42733", "Woman Getting Ready In Front Of A Mirror", "https://mixkit.co/free-stock-video/woman-getting-ready-in-front-of-a-mirror-42733/"),
    ("S07", 2, "28729", "Thoughtful Woman With Glasses", "https://mixkit.co/free-stock-video/thoughtful-woman-with-glasses-28729/"),
    ("S08", 2, "18312", "Rain Falling On The Water Of A Lake", "https://mixkit.co/free-stock-video/rain-falling-on-the-water-of-a-lake-seen-up-18312/"),
    ("S09", 3, "6144", "Woman In A Therapy Session", "https://mixkit.co/free-stock-video/woman-in-a-therapy-session-6144/"),
    ("S10", 3, "6045", "Woman Speaking To A Psychologist", "https://mixkit.co/free-stock-video/woman-speaking-to-a-psychologist-6045/"),
    ("S11", 3, "17540", "Doctor Writing Prescription", "https://mixkit.co/free-stock-video/doctor-writing-prescription-17540/"),
    ("S12", 3, "48203", "Young Woman Taking Pills", "https://mixkit.co/free-stock-video/young-woman-taking-pills-48203/"),
    ("S13", 3, "42655", "A Woman Writing In Her Spiral Notebook", "https://mixkit.co/free-stock-video/a-woman-writing-in-her-spiral-notebook-42655/"),
    ("S14", 3, "4629", "Backlit Woman Walking At Sunset", "https://mixkit.co/free-stock-video/backlit-woman-walking-at-sunset-4629/"),
    ("S15", 4, "23500", "Woman Opening The Curtains", "https://mixkit.co/free-stock-video/woman-opening-the-curtains-23500/"),
    ("S16", 4, "26532", "Sunrise Shining Through Thick Clouds", "https://mixkit.co/free-stock-video/sunrise-shining-through-thick-clouds-26532/"),
    ("S17", 4, "660", "Woman Sipping From A Mug At Home", "https://mixkit.co/free-stock-video/woman-sipping-from-a-mug-at-home-660/"),
    ("S18", 4, "43444", "Artist Painting On A Canvas", "https://mixkit.co/free-stock-video/artist-painting-painting-on-a-canvas-43444/"),
    ("S19", 4, "4825", "Girl From The Front Walking Through A Park", "https://mixkit.co/free-stock-video/girl-from-the-front-walking-through-a-park-4825/"),
    ("S20", 4, "17978", "Flock Of Seagulls In The Sky", "https://mixkit.co/free-stock-video/flock-of-seagulls-in-the-sky-17978/"),
    ("S21", 4, "4132", "Mountainous Area In The Alps", "https://mixkit.co/free-stock-video/mountainous-area-in-the-alps-4132/"),
    ("S22", 5, "41813", "Date Between Two Girl Friends In A Coffee Shop", "https://mixkit.co/free-stock-video/date-between-two-girl-friends-in-a-coffee-shop-41813/"),
    ("S23a", 5, "7587", "Woman Out For A Run", "https://mixkit.co/free-stock-video/woman-out-for-a-run-7587/"),
    ("S23b", 5, "4859", "Portrait Of A Happy Smiling Woman", "https://mixkit.co/free-stock-video/portrait-of-a-happy-smiling-woman-4859/"),
    ("S24", 5, "25012", "Woman With Bouquet Spinning In The Hill", "https://mixkit.co/free-stock-video/woman-with-bouquet-spinning-in-the-hill-25012/"),
    ("S25", 5, "37008", "Friends Enjoying Sunset On The Seashore", "https://mixkit.co/free-stock-video/friends-enjoying-sunset-on-the-seashore-37008/"),
    ("S26", 5, "33066", "Woman Doing Yoga By The Sea At Sunset", "https://mixkit.co/free-stock-video/woman-doing-yoga-by-the-sea-at-sunset-33066/"),
    ("S27", 5, "4119", "Stunning Sunset Seen From The Sea", "https://mixkit.co/free-stock-video/stunning-sunset-seen-from-the-sea-4119/"),
    ("S28", 6, "15017", "Woman Meditating At The Coast", "https://mixkit.co/free-stock-video/woman-meditating-at-the-coast-15017/"),
    ("S29", 6, "4397", "The Silhouette Of A Woman At Sunrise", "https://mixkit.co/free-stock-video/the-silhouette-of-a-woman-at-sunrise-4397/"),
    ("S30", 6, "46119", "Starry Night In The Desert", "https://mixkit.co/free-stock-video/starry-night-in-the-desert-46119/"),
]


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,codec_name,duration",
        "-show_entries", "format=duration,size", "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    return {
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "codec": st.get("codec_name", ""),
        "fps": st.get("r_frame_rate", ""),
        "duration_sec": round(float(fmt.get("duration") or st.get("duration") or 0.0), 3),
        "size_bytes": int(fmt.get("size", 0)),
    }


def ensure_clips_and_manifest() -> dict[str, dict]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    lookup = {}
    for shot_id, act_num, vid, title, page_url in CLIPS_CATALOG:
        mp4_url = f"https://assets.mixkit.co/videos/{vid}/{vid}-720.mp4"
        dest = CLIPS_DIR / f"{shot_id}_{vid}.mp4"
        if not dest.exists() or dest.stat().st_size < 10_000:
            r = requests.get(mp4_url, headers=HEADERS, timeout=30, stream=True)
            if r.status_code != 200:
                raise RuntimeError(f"Failed downloading {shot_id} ({vid}): HTTP {r.status_code}")
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

        info = probe_video(dest)
        rec = {
            "shot": shot_id,
            "act": ACT_NAMES[act_num],
            "provider": "Mixkit",
            "clip_id": vid,
            "title": title,
            "page_url": page_url,
            "download_url": mp4_url,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
            "local_file": f"footage/clips/{dest.name}",
            **info,
        }
        records.append(rec)
        lookup[shot_id] = rec

    MANIFEST_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
    lines = [
        "# Footage Attribution & License Log — *Into the Light: Psychological Recovery*",
        "",
        f"All **{len(records)} unique landscape clips** used in `output/into_the_light_final.mp4` were legally sourced from **Mixkit** under the "
        f"[{LICENSE_NAME}]({LICENSE_URL}) (permits embedding clips inside finished educational, personal, and commercial video projects; standalone raw clips are excluded from Git tracking via `.gitignore`).",
        "",
        "| Shot | Act | Clip Title | Mixkit ID | Resolution | Duration | License | Source URL |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in records:
        lines.append(
            f"| **{r['shot']}** | {r['act']} | {r['title']} | `{r['clip_id']}` | "
            f"`{r['width']}x{r['height']}` | `{r['duration_sec']:.2f} s` | {r['license']} | [Mixkit Page]({r['page_url']}) |"
        )
    ATTR_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lookup


if __name__ == "__main__":
    clips = ensure_clips_and_manifest()
    print(f"Verified {len(clips)} clips in {CLIPS_DIR}")
    print(f"Updated {MANIFEST_PATH} and {ATTR_PATH}")
