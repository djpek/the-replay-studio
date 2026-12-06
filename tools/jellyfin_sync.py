#!/usr/bin/env python3
"""Put finished renders where Jellyfin sees them.

  tools/jellyfin_sync.py [render_dir ...]     (default: every render)

Hard-links (no extra disk space; falls back to copying across filesystems)
each render's video(s) and photo into

  ~/Videos/LMU Replay Studio/Videos/<Track>/<Track> <session> <date time>[ - telemetry].mp4
  ~/Videos/LMU Replay Studio/Photos/<Track>/<Track> <session> <date time>.png

~/Videos is a Jellyfin library already. LMU_JELLYFIN_DIR changes the target.
Claude's test renders (headless_*) are skipped. Safe to run again: existing
links are left alone.
"""
import datetime
import json
import os
import re
import shutil
import sys

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RENDERS = os.path.join(REPO, "renders")
DEST = os.environ.get("LMU_JELLYFIN_DIR", os.path.expanduser("~/Videos/LMU Replay Studio"))


def link(src, dst):
    if os.path.exists(dst):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return True


def names(d):
    """(track, title) for a render folder."""
    base = os.path.basename(os.path.normpath(d))
    m = re.match(r"^(photo_)?(.+?)_(\d{9,})$", base)
    raw, stamp = (m.group(2), int(m.group(3))) if m else (base, int(os.path.getmtime(d)))
    when = datetime.datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H-%M-%S")
    session = raw.replace("_", " ")
    track = None
    try:
        replay = json.load(open(os.path.join(d, "shot.json"))).get("replay", "")
        session = re.sub(r"\.vcr$", "", replay, flags=re.I) or session
    except (OSError, ValueError):
        pass
    # "Fuji Speedway P1 21" -> track "Fuji Speedway"
    mm = re.match(r"^(.*?)\s+([PQRW][A-Z]?\d*\s+\d+)$", session)
    track = mm.group(1) if mm else session
    return track.strip(), f"{session} {when}"


def sync_one(d):
    base = os.path.basename(os.path.normpath(d))
    if base.startswith("headless_") or not os.path.isdir(d):
        return 0
    track, title = names(d)
    n = 0
    for f, sub, suffix in (("video.mp4", "Videos", ""), ("video_telemetry.mp4", "Videos", " - telemetry"),
                           ("photo.png", "Photos", "")):
        src = os.path.join(d, f)
        if os.path.isfile(src) and os.path.getsize(src) > 0:
            ext = os.path.splitext(f)[1]
            n += link(src, os.path.join(DEST, sub, track, f"{title}{suffix}{ext}"))
    return n


def main():
    dirs = sys.argv[1:] or sorted(os.path.join(RENDERS, x) for x in os.listdir(RENDERS))
    total = sum(sync_one(d) for d in dirs)
    print(f"jellyfin: {total} new file(s) in {DEST}")


if __name__ == "__main__":
    main()
