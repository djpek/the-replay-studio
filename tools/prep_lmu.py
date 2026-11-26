#!/usr/bin/env python3
"""Hook the extracted LMU game assets (~/lmu-analysis) up to the studio.

  tools/prep_lmu.py [--index-only] [replay.Vcr ...]     (default: all replays)

Writes models/lmu/index.json:
  tracks:   location -> {glb, blend}            (game coordinates: no transform)
  vehicles: VEHICLE  -> {glb, blend, car, exact} (exact = this livery's own model;
            otherwise another livery of the same car)
and, for the replays given, small live-view copies (textures <= 1024 px):
  models/lmu/tracks/<location>.lite.glb, models/lmu/cars/<livery>.lite.glb
The originals in ~/lmu-analysis are only read, never written.
"""
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "models", "lmu")
LMU = os.path.expanduser(os.environ.get("LMU_ASSETS", "~/lmu-analysis"))
VEH = os.path.join(LMU, "batch_output", "Vehicles")
TRK = os.path.join(LMU, "mas_extractor", "test_results", "car_mas", "run_008", "full_tracks")
REPLAYS = os.path.expanduser("~/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/Replays")
VCRDUMP = os.path.join(REPO, "target", "release", "vcrdump")


def read_veh(path):
    text = open(path, errors="replace").read()

    def kv(k):
        m = re.search(rf'^\s*{k}\s*=\s*"?([^"\r\n/]*)', text, re.M | re.I)
        return m.group(1).strip() if m else ""
    return kv


def build_index():
    vehicles = {}
    for car in sorted(os.listdir(VEH)) if os.path.isdir(VEH) else []:
        cdir = os.path.join(VEH, car)
        glbs = {os.path.splitext(f)[0].lower(): os.path.join(cdir, "GLB", f)
                for f in os.listdir(os.path.join(cdir, "GLB")) if f.lower().endswith(".glb")} \
            if os.path.isdir(os.path.join(cdir, "GLB")) else {}
        if not glbs:
            continue
        # fallback for liveries without their own model: the generic user livery
        # (397_..), else the first one
        generic = sorted(glbs, key=lambda s: (not s.startswith("397_"), s))[0]
        for dp, _, fs in os.walk(os.path.join(cdir, "Extracted")):
            for f in fs:
                if not f.lower().endswith(".veh"):
                    continue
                stem = os.path.splitext(f)[0]
                key = stem.lower()
                use = key if key in glbs else generic
                glb = glbs[use]
                blend = os.path.join(cdir, "Models", os.path.basename(glb)[:-4] + ".blend")
                vehicles[stem.upper()] = {
                    "car": car, "livery": os.path.basename(glb)[:-4], "glb": glb,
                    "blend": blend if os.path.exists(blend) else None, "exact": use == key,
                }
    tracks = {}
    for loc in sorted(os.listdir(TRK)) if os.path.isdir(TRK) else []:
        g = sorted(glob.glob(os.path.join(TRK, loc, "*_full_textured.glb")))
        if not g:
            continue
        b = g[0][:-4] + ".blend"
        tracks[loc.upper()] = {"location": loc, "glb": g[0], "blend": b if os.path.exists(b) else None}
    return {"vehicles": vehicles, "tracks": tracks}


def replay_info(path):
    out = subprocess.run([VCRDUMP, path], capture_output=True, text=True).stdout
    vehs = []
    for line in out.splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+#\S+\s+.*?\s{2,}.*?\s{2,}(\S+)\s+samples", line)
        if m:
            vehs.append(m.group(1))
    d = open(path, "rb").read()
    i = d.index(b"IRSR")
    off = int.from_bytes(d[i + 8:i + 12], "little")
    s = [x.decode() for x in re.findall(rb"[ -~]{4,}", d[off:off + 4000])]
    loc = None
    for k, x in enumerate(s):
        if x.lower().endswith(".scn") and k + 2 < len(s):
            loc = s[k + 2]
            break
    return loc, vehs


LITE_VERSION = 2  # bump to rebuild all live-view copies


def shrink(src, dst, mx):
    stamp = dst + ".v"
    fresh = os.path.exists(stamp) and open(stamp).read().strip() == str(LITE_VERSION)
    if fresh and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return False
    tmp = dst + ".part"
    r = subprocess.run([sys.executable, os.path.join(HERE, "shrink_glb.py"), "--strip", "--max", str(mx), src, tmp])
    if r.returncode == 0:
        os.replace(tmp, dst)
        open(stamp, "w").write(str(LITE_VERSION))
        return True
    if os.path.exists(tmp):
        os.remove(tmp)
    print(f"  shrink failed: {src}", flush=True)
    return False


def main():
    args = sys.argv[1:]
    index_only = "--index-only" in args
    args = [a for a in args if a != "--index-only"]
    os.makedirs(os.path.join(OUT, "cars"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tracks"), exist_ok=True)
    idx = build_index()
    json.dump(idx, open(os.path.join(OUT, "index.json"), "w"), indent=1)
    print(f"index: {len(idx['vehicles'])} liveries, {len(idx['tracks'])} tracks", flush=True)
    if index_only:
        return
    files = args or sorted(glob.glob(os.path.join(REPLAYS, "*.Vcr")))
    want_tracks, want_cars = set(), set()
    for f in files:
        try:
            loc, vehs = replay_info(f)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {os.path.basename(f)}: {e}")
            continue
        if loc and loc.upper() in idx["tracks"]:
            want_tracks.add(loc.upper())
        for v in vehs:
            e = idx["vehicles"].get(v.upper())
            if e:
                want_cars.add(e["livery"] + "|" + e["glb"])
    print(f"{len(files)} replays -> {len(want_tracks)} tracks, {len(want_cars)} car models", flush=True)
    for n, t in enumerate(sorted(want_tracks), 1):
        e = idx["tracks"][t]
        dst = os.path.join(OUT, "tracks", e["location"] + ".lite.glb")
        print(f"[track {n}/{len(want_tracks)}] {e['location']}", flush=True)
        shrink(e["glb"], dst, 1024)
    for n, c in enumerate(sorted(want_cars), 1):
        livery, glb = c.split("|", 1)
        dst = os.path.join(OUT, "cars", livery + ".lite.glb")
        if shrink(glb, dst, 512):
            print(f"[car {n}/{len(want_cars)}] {livery}", flush=True)


if __name__ == "__main__":
    main()
