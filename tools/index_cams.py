#!/usr/bin/env python3
"""Collect each car's onboard cameras from the extracted game files into
models/lmu/cams.json:  { "<car folder>": {"eye": [x,y,z], "views": [
    {"name": "Roof", "pos": [x,y,z], "ori": [pitch,yaw,roll], "fov": vfov}, ...]} }

Sources (per car, in Vehicles/<car>/Extracted/<ver>/files/):
  *_cockpitinfo.ini  Eyepoint=(left, up, back)   driver's eye, car frame
  *.cam              LocalCam=NAME // comment { Fov=(h, v) PositionOffset=(..) OrientationOffset=(..) }
Positions are rFactor's car frame (x = left, y = up, z = backwards); the
cockpit view sits at Eyepoint, every other camera's offset is relative to
CameraTarget (also in cockpitinfo). The studio converts them.
"""
import glob
import json
import os
import re

import places

VEH = os.path.join(places.assets(), "batch_output/Vehicles")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "cams.json")
WANT = ("COCKPIT", "NOSECAM", "TVCOCKPIT")


def vec(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", s)]


def parse_cam(text):
    out = []
    for m in re.finditer(r"LocalCam\s*=\s*(\w+)([^\n{]*)\s*\{(.*?)\n\s*\}", text, re.S):
        name, comment, body = m.group(1), m.group(2), m.group(3)
        if not (name in WANT or name.startswith("ONBOARD")):
            continue
        get = lambda k: next((vec(l.split("=", 1)[1]) for l in body.splitlines() if l.strip().startswith(k + "=")), None)
        fov, pos, ori = get("Fov"), get("PositionOffset"), get("OrientationOffset")
        inc = next((l.split("=", 1)[1].strip().upper() for l in body.splitlines() if l.strip().startswith("InCockpit=")), None)
        label = comment.replace("//", "").strip() or name.title()
        out.append({"id": name, "name": label[:28], "pos": (pos or [0, 0, 0])[:3],
                    "ori": (ori or [0, 0, 0])[:3], "fov": (fov or [0, 50])[1] if fov and len(fov) > 1 else 50.0,
                    "in_cockpit": None if inc is None else inc.startswith("TRUE")})
    return out


def main():
    res = {}
    for car in sorted(os.listdir(VEH)):
        files = [f for f in sorted(glob.glob(os.path.join(VEH, car, "Extracted", "*", "files")))
                 if glob.glob(os.path.join(f, "*.cam"))]
        if not files:
            continue
        fdir = files[-1]
        cams = sorted(glob.glob(os.path.join(fdir, "*.cam")))
        info = sorted(glob.glob(os.path.join(fdir, "*cockpitinfo*.ini")))
        if not cams:
            continue
        eye = [0.3, 0.8, 0.0]
        target = None
        vib = None
        if info:
            for line in open(info[0], errors="ignore"):
                l = line.strip().lower()
                if l.startswith("cockpitvibrationmag"):
                    v = vec(line.split("=", 1)[1].split("//")[0])
                    if v:
                        vib = v[0]
                for key in ("eyepoint", "cameratarget"):
                    if l.startswith(key):
                        v = vec(line.split("=", 1)[1].split("//")[0])
                        if len(v) >= 3:
                            if key == "eyepoint":
                                eye = v[:3]
                            else:
                                target = v[:3]
        views = parse_cam(open(cams[0], errors="ignore").read())
        if views:
            # Eyepoint is for the cockpit view only; CameraTarget is "the base
            # for all other views" (onboard / bumper / roof cams)
            res[car] = {"eye": eye, "target": target, "vib": vib, "views": views}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"{len(res)} cars -> {OUT}")


if __name__ == "__main__":
    main()
