#!/usr/bin/env python3
"""models/lmu/susp.json: how each car model stands and steers, for the wheels' real travel out of the replays.

  still   where the replays' travel numbers (1/2048 m) are for a car of that model standing on its springs (median of all
          cars in all replays, front and rear)
  run     the same at a typical moment of a lap
  rest    how far the model's wheels have to move (m, + = up) to stand like that: the model's zero plane is the floor's
          reference plane, so a tyre's lowest point belongs at -(ride height). Ride heights are the player's own setups'
          (UserData/player/Settings), else the usual ones of the class
  camber  degrees, front and rear, from the same setups
  lock    [half the steering wheel's range, the front wheels' angle there], degrees
usage: susp_table.py <vcrdump --susp lines> <floors.json>"""
import collections, glob, json, os, re, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.expanduser("~/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/player/Settings")
idx = json.load(open(os.path.join(REPO, "models/lmu/index.json")))["vehicles"]
floors = json.load(open(sys.argv[2]))
G = collections.defaultdict(list)
for line in open(sys.argv[1]):
    d = json.loads(line)
    e = idx.get(d["vehicle"].upper())
    if e and max(map(abs, d["still"])) < 200:
        s, m = d["still"], d["mid"]
        G[e["car"]].append(((s[0] + s[1]) / 2, (s[2] + s[3]) / 2, (m[0] + m[1]) / 2, (m[2] + m[3]) / 2))
NAMES = {"Alpine_A424": "Alpine_A424_2024", "AstonMartin_Valkyrie": "Aston_Martin_Valkyrie_2025", "Cadillac_V_lmdh": "Cadillac_V-lmdh_2023",
         "McLaren_720S_LMGT3_Evo": "McLaren_720sGT3Evo_2023", "Oreca_07": "Oreca_07_ELMS_2023", "Ferrari_296_LMGT3": "Ferrari_296GT3_2023",
         "Ferrari_499P": "Ferrari_499P_2023", "Lamborghini_Huracan": "Lamborghini_Huracan_GT3_2024", "Porsche_911_GT3_R": "911GT3R_2024",
         "Genesis_GMR001": "Genesis_GMR001_2026", "Toyota_GR010": "Toyota_GR10_2023"}
P = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(S + "/**/*.svm", recursive=True):
    t = open(f, errors="ignore").read()
    m = re.search(r'VehicleClassSetting="?([^"\n]+)', t)
    car = next((v for k, v in NAMES.items() if m and k in m[1]), None)
    if not car:
        continue
    sec = dict(re.findall(r"\[(FRONTLEFT|REARLEFT)\](.*?)(?=\n\[|\Z)", t, re.S))
    for key, name in (("RideHeightSetting", "ride"), ("CamberSetting", "camber")):
        v = [re.search(key + r"=-?\d+//\s*(-?[\d.]+)", sec.get(k, "")) for k in ("FRONTLEFT", "REARLEFT")]
        if all(v):
            P[car][name].append([float(x[1]) for x in v])
    s = re.search(r"SteerLockSetting=\d+//\s*(\d+)\s*(?:deg)?\s*\(([\d.]+)", t)
    if s:
        P[car]["lock"].append([float(s[1]) / 2, float(s[2])])
out = {}
for car, fl in floors.items():
    gt = bool(re.search(r"GT3|GTE|911|992|RSR|Vantage|C8R|488|Camaro|Mustang", car))
    med = lambda k, d: np.median(np.array(P[car][k]), 0) if P[car][k] else np.array(d)
    ride = med("ride", [5.2, 7.3] if gt else [4.8, 6.7]) / 100
    bot = np.array([fl["f"][2], fl["r"][2]])
    if car.startswith("McLaren_720s"):
        # (fitted by eye before: 6 mm over the setup in front so the tyre clears the arch)
        rest = np.array([0.0331 - 0.0565, 0.0527 - 0.070])
    elif bot.max() > -0.02 or bot.min() < -0.1:
        rest = np.zeros(2)                                    # its zero is somewhere else: as it was modelled
    else:
        rest = np.clip(-ride - bot, -0.03, 0.02)
    a = np.array(G[car]) if len(G[car]) >= 3 else np.array([[-36, -68, -19, -44]] if gt else [[-40, -70, -20, -40]])
    a = np.median(a, 0)
    out[car] = {"still": a[:2].round(1).tolist(), "run": a[2:].round(1).tolist(), "rest": rest.round(4).tolist(), "bottom": bot.round(4).tolist(),
                "camber": med("camber", [-2.0, -1.8] if gt else [-1.2, -1.0]).round(2).tolist(),
                "lock": med("lock", [250, 17.5] if gt else [195, 15.0]).round(1).tolist()}
    print(f"{car:32} cars {len(G[car]):4d} setups {len(P[car]['ride']):3d} ride {ride.round(3)} {out[car]}")
json.dump(out, open(os.path.join(REPO, "models/lmu/susp.json"), "w"), indent=1)
