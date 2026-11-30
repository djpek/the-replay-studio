#!/usr/bin/env python3
"""Video of a cancelled (or crashed) render: the frames finished so far.

  tools/partial_video.py <render dir>

Uses the frames rendered in a row from the first (f_00001.png, f_00002.png,
...), makes the engine audio for just that stretch (a trimmed copy of the
shot) and writes <render dir>/video_partial.mp4. Prints STUDIO_VIDEO <path>.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def trimmed_shot(shot, n):
    s = dict(shot)
    s["frame_count"] = n
    if isinstance(s.get("camera"), list):
        s["camera"] = s["camera"][:n]
    cars = []
    for c in s.get("cars", []):
        c = dict(c)
        for k in ("frames", "engine", "brake", "hide_helmet"):
            if isinstance(c.get(k), list):
                c[k] = c[k][:n]
        if isinstance(c.get("hands"), dict) and isinstance(c["hands"].get("steer"), list):
            c["hands"] = dict(c["hands"], steer=c["hands"]["steer"][:n])
        cars.append(c)
    s["cars"] = cars
    return s


def main():
    out = os.path.abspath(sys.argv[1])
    frames = os.path.join(out, "frames")
    n = 0
    while os.path.exists(os.path.join(frames, f"f_{n + 1:05d}.png")):
        n += 1
    if n < 2:
        print("STUDIO_ERROR not enough frames rendered for a video", flush=True)
        return 1
    shot = json.load(open(os.path.join(out, "shot.json")))
    fps = shot.get("fps", 60)
    part = os.path.join(out, "shot_partial.json")
    json.dump(trimmed_shot(shot, n), open(part, "w"))
    audio = os.path.join(out, "engine_partial.wav")
    try:
        subprocess.run(["python3", os.path.join(HERE, "engine_audio.py"), part, audio], timeout=900)
    except Exception as e:  # noqa: BLE001
        print(f"engine audio failed: {e}", flush=True)
    video = os.path.join(out, "video_partial.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", os.path.join(frames, "f_%05d.png")]
    if os.path.exists(audio):
        cmd += ["-i", audio, "-c:a", "aac", "-b:a", "256k", "-shortest"]
    cmd += ["-frames:v", str(n), "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", video]
    if subprocess.run(cmd).returncode != 0:
        print("STUDIO_ERROR ffmpeg failed (frames are in the frames/ folder)", flush=True)
        return 1
    print(f"partial video: {n} frames ({n / fps:.1f} s) -> {video}", flush=True)
    print(f"STUDIO_VIDEO {video}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
