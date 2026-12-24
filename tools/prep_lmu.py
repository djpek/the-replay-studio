#!/usr/bin/env python3
"""Hook the extracted LMU game assets (~/lmu-analysis) up to the studio.

  tools/prep_lmu.py [--index-only] [replay.Vcr ...]     (default: all replays)

Cars come as one base model per .gen plus one livery folder per .veh
(Vehicles/<car>/Base/<gen>/, Vehicles/<car>/Liveries/<veh>/livery.json).

Writes models/lmu/index.json:
  tracks:   LOCATION -> {location, glb, blend}           (game coordinates: no transform)
  vehicles: VEH ID   -> {car, base, base_glb, base_blend, livery_json, default_livery_json}
and live-view copies for the replays given:
  models/lmu/tracks/<location>.lite.glb          textures <= 1024 px
  models/lmu/bases/<car>__<gen>.lite.glb          one per base model, textures <= 1024 px
  models/lmu/liveries/<veh>/livery.json + *.jpg/png   only the textures that differ
                                                  from the base, <= 1024 px
The originals in ~/lmu-analysis are only read, never written.
"""
import glob
import json
import os
import re
import subprocess
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "models", "lmu")
LMU = os.path.expanduser(os.environ.get("LMU_ASSETS", "~/lmu-analysis"))
VEH = os.path.join(LMU, "batch_output", "Vehicles")
TRK = os.path.join(LMU, "mas_extractor", "test_results", "car_mas", "run_008", "full_tracks")
REPLAYS = os.path.expanduser("~/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/Replays")
VCRDUMP = os.path.join(REPO, "target", "release", "vcrdump")
LITE_VERSION = 4  # bump to rebuild all live-view copies
TEX_MAX = 1024  # livery textures for the live view (on the card as BC7, tools/fast_live.py: what 512 px took before)
ROLES = ("base_color", "normal", "metal_rough", "ao", "emissive")


def build_index():
    vehicles = {}
    for lj in sorted(glob.glob(os.path.join(VEH, "*", "Liveries", "*", "livery.json"))):
        try:
            d = json.load(open(lj))
        except Exception as e:  # noqa: BLE001
            print(f"  bad {lj}: {e}")
            continue
        ldir = os.path.dirname(lj)
        bm = d.get("base_model", {})
        glb = os.path.normpath(os.path.join(ldir, bm.get("glb", "")))
        blend = os.path.normpath(os.path.join(ldir, bm.get("blend", "")))
        if not os.path.isfile(glb):
            continue
        car = d.get("vehicle") or lj.split(os.sep)[-4]
        gen = os.path.splitext(bm.get("gen", os.path.basename(glb)))[0]
        base_dir = os.path.dirname(glb)
        default = None
        bj = os.path.join(base_dir, "base.json")
        if os.path.exists(bj):
            dl = json.load(open(bj)).get("default_livery")
            p = os.path.join(VEH, car, "Liveries", dl or "", "livery.json")
            default = p if dl and os.path.exists(p) else None
        vehicles[os.path.basename(ldir).upper()] = {
            "car": car, "base": f"{car}__{gen}", "base_glb": glb,
            "base_blend": blend if os.path.isfile(blend) else None,
            "livery_json": lj, "default_livery_json": default,
        }
    # team liveries per base model: stand-ins for plain player-livery cars (397_..)
    team = {}
    for k, e in vehicles.items():
        if not k.startswith("397"):
            team.setdefault(e["base"], []).append(k)
    for k, e in vehicles.items():
        e["team_liveries"] = sorted(team.get(e["base"], []))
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


def fresh(dst, src):
    stamp = dst + ".v"
    return (os.path.exists(stamp) and open(stamp).read().strip() == str(LITE_VERSION)
            and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src))


def mark(dst):
    open(dst + ".v", "w").write(str(LITE_VERSION))


def shrink(src, dst, mx):
    if "/tracks/" in dst and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return False
    if fresh(dst, src) or (dst.endswith(".lite.glb") and "/tracks/" in dst and os.path.exists(dst)
                           and os.path.exists(dst + ".v") and os.path.getmtime(dst) >= os.path.getmtime(src)):
        return False
    tmp = dst + ".part"
    r = subprocess.run([sys.executable, os.path.join(HERE, "shrink_glb.py"), "--strip", "--max", str(mx), src, tmp])
    if r.returncode == 0:
        os.replace(tmp, dst)
        mark(dst)
        return True
    if os.path.exists(tmp):
        os.remove(tmp)
    print(f"  shrink failed: {src}", flush=True)
    return False


def make_livery(veh, e):
    """Small live-view livery: the textures that differ from the base, shrunk,
    plus what to show/hide. Returns True if (re)written."""
    lj = e["livery_json"]
    d_out = os.path.join(OUT, "liveries", veh)
    dst = os.path.join(d_out, "livery.json")
    stamp = f"{LITE_VERSION} {TEX_MAX}"
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(lj) and os.path.exists(dst + ".v") \
            and open(dst + ".v").read().strip() == stamp:
        return False
    d = json.load(open(lj))
    ldir = os.path.dirname(lj)
    os.makedirs(d_out, exist_ok=True)
    mats = {}
    for mname, m in (d.get("materials") or {}).items():
        for role, t in (m.get("textures") or {}).items():
            if role not in ROLES or t.get("same_as_base", True) or not t.get("file"):
                continue
            src = os.path.join(ldir, t["file"])
            if not os.path.exists(src):
                continue
            stem = os.path.splitext(os.path.basename(src))[0]
            try:
                im = Image.open(src)
                im.load()
                if max(im.size) > TEX_MAX:
                    k = TEX_MAX / max(im.size)
                    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
                alpha = im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 250
                if alpha:
                    name = stem + ".png"
                    im.convert("RGBA").save(os.path.join(d_out, name), "PNG", optimize=True)
                else:
                    name = stem + ".jpg"
                    im.convert("RGB").save(os.path.join(d_out, name), "JPEG", quality=90)
            except Exception as ex:  # noqa: BLE001
                print(f"  {veh}: {src}: {ex}")
                continue
            mats.setdefault(mname, {})[role] = name
    json.dump({"base": e["base"], "show": d.get("show_meshes", []), "hide": d.get("hide_meshes", []),
               "materials": mats, "team": d.get("team"), "number": d.get("number")},
              open(dst, "w"), indent=0)
    open(dst + ".v", "w").write(stamp)
    return True


def main():
    args = sys.argv[1:]
    index_only = "--index-only" in args
    args = [a for a in args if a != "--index-only"]
    for sub in ("tracks", "bases", "liveries"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    idx = build_index()
    json.dump(idx, open(os.path.join(OUT, "index.json"), "w"), indent=1)
    bases = {e["base"] for e in idx["vehicles"].values()}
    print(f"index: {len(idx['vehicles'])} liveries on {len(bases)} base models, {len(idx['tracks'])} tracks", flush=True)
    if index_only:
        return
    files = args or sorted(glob.glob(os.path.join(REPLAYS, "*.Vcr")))
    want_tracks, want_vehs = set(), set()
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
                want_vehs.add(v.upper())
                if v.upper().startswith("397"):
                    want_vehs.update(e["team_liveries"])
    want_bases = {idx["vehicles"][v]["base"]: idx["vehicles"][v]["base_glb"] for v in want_vehs}
    print(f"{len(files)} replays -> {len(want_tracks)} tracks, {len(want_bases)} base models, "
          f"{len(want_vehs)} liveries", flush=True)
    for n, t in enumerate(sorted(want_tracks), 1):
        e = idx["tracks"][t]
        if shrink(e["glb"], os.path.join(OUT, "tracks", e["location"] + ".lite.glb"), 1024):
            print(f"[track {n}/{len(want_tracks)}] {e['location']}", flush=True)
    for n, (b, glb) in enumerate(sorted(want_bases.items()), 1):
        if shrink(glb, os.path.join(OUT, "bases", b + ".lite.glb"), 512):
            print(f"[base {n}/{len(want_bases)}] {b}", flush=True)
    done = 0
    for v in sorted(want_vehs):
        done += make_livery(v, idx["vehicles"][v])
    print(f"liveries written: {done}", flush=True)


if __name__ == "__main__":
    main()
