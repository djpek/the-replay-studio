#!/usr/bin/env python3
"""Match an LMU replay to the game's own telemetry of the player's car and export
it for the studio / renders.

LMU writes UserData/Telemetry/<Track>_<P|Q|R>_<time>.duckdb: one table per
channel, either sampled at a fixed rate (value column(s), with "GPS Time" as the
clock) or as change events (ts, value). Both run on session time, the same clock
as the replay, so the two line up directly.

  python3 tools/telemetry.py <replay.Vcr> <track name> <session P|Q|R> <t0> <t1>
     -> models/telemetry/<replay stem>.json  (or exits 1 when nothing matches)

Output (10 Hz): {"file", "driver", "car", "t": [...], "<channel>": [...], ...,
 "settings": {tc, tc_cut, tc_slip, abs, bias, ...}, "laps": [[t, laptime], ...]}
"""
import glob, json, os, re, sys
import duckdb

LMU = os.path.expanduser("~/.steam/debian-installation/steamapps/common/Le Mans Ultimate")
TEL = os.path.join(LMU, "UserData", "Telemetry")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HZ = 10.0

# sampled channels -> output names (multi-value = per wheel FL FR RL RR)
SAMPLED = {
    "Engine RPM": "rpm", "Throttle Pos": "throttle", "Brake Pos": "brake", "Steering Pos": "steer",
    "Clutch Pos": "clutch", "Ground Speed": "speed", "Fuel Level": "fuel", "Virtual Energy": "ve",
    "SoC": "soc", "Engine Water Temp": "water", "Engine Oil Temp": "oil", "Lap Dist": "lapdist",
    "Current LapTime": "cur", "Time Behind Next": "gap", "Turbo Boost Pressure": "boost",
    "TyresTempCentre": "tyre", "TyresTempLeft": "tyre_in", "TyresTempRight": "tyre_out",
    "TyresCarcassTemp": "tyre_carcass", "TyresPressure": "tp", "Brakes Temp": "bt", "Tyres Wear": "wear",
    "G Force Lat": "glat", "G Force Long": "glong", "G Force Vert": "gvert", "Regen Rate": "regen",
}
EVENTS = {
    "Gear": "gear", "TCLevel": "tc", "TCCut": "tc_cut", "TCSlipAngle": "tc_slip", "ABSLevel": "abs",
    "Brake Bias Rear": "bias_rear", "Brake Migration": "bmig", "FuelMixtureMap": "map", "Lap": "lap",
    "Headlights State": "headlights", "In Pits": "in_pits", "Speed Limiter": "limiter", "TC": "tc_active",
    "ABS": "abs_active", "Last Sector1": "last_s1", "Last Sector2": "last_s2", "Best LapTime": "best",
    # track water on the racing line (%), drives the wet look and the spray
    "Minimum Path Wetness": "wetness", "OffpathWetness": "offpath_wet",
    # cloud darkness (%): the sky
    "CloudDarkness": "clouds",
}


def meta(con):
    return dict(con.execute('select * from "metadata"').fetchall())


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def candidates(track, session):
    out = []
    for f in glob.glob(os.path.join(TEL, "*.duckdb")):
        b = os.path.basename(f)
        m = re.match(r"(.+)_([PQRW])_(.+)\.duckdb$", b)
        if not m:
            continue
        if norm(m.group(1)) != norm(track):
            continue
        if session and m.group(2) != session[0].upper():
            continue
        out.append(f)
    return out


def clock(con):
    return [r[0] for r in con.execute('select value from "GPS Time"').fetchall()]


def resample(con, table, n_rows, gps, grid):
    """A sampled channel (any rate) onto the 10 Hz grid by nearest sample."""
    cols = [c[0] for c in con.execute(f'describe "{table}"').fetchall() if c[0] != "ts"]
    rows = con.execute(f'select {",".join(chr(34)+c+chr(34) for c in cols)} from "{table}"').fetchall()
    if not rows:
        return None
    # channel rate = rows over the clock span
    t0, t1 = gps[0], gps[-1]
    span = max(1e-6, t1 - t0)
    out = []
    for t in grid:
        i = int(round((t - t0) / span * (len(rows) - 1)))
        i = max(0, min(len(rows) - 1, i))
        r = rows[i]
        out.append([round(float(v), 3) for v in r] if len(r) > 1 else round(float(r[0]), 3))
    return out


def events(con, table, grid):
    rows = con.execute(f'select ts, value from "{table}" order by ts').fetchall()
    if not rows:
        return None
    out, j = [], 0
    for t in grid:
        while j + 1 < len(rows) and rows[j + 1][0] <= t:
            j += 1
        out.append(round(float(rows[j][1]), 4) if rows[j][0] <= t or j == 0 else None)
    return out


def export(f, t0, t1, dest):
    con = duckdb.connect(f, read_only=True)
    md = meta(con)
    tabs = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    gps = clock(con)
    lo, hi = max(t0, gps[0]), min(t1, gps[-1])
    if hi - lo < 5:
        return False
    grid = [round(lo + i / HZ, 3) for i in range(int((hi - lo) * HZ) + 1)]
    out = {"file": os.path.basename(f), "driver": md.get("DriverName", ""), "car": md.get("CarName", ""),
           "class": md.get("CarClass", ""), "hz": HZ, "t": grid,
           # the session's weather and time of day (SessionTime at the first sample)
           "weather": md.get("WeatherConditions", ""), "session_time": md.get("SessionTime", ""),
           "session_time_at": round(float(gps[0]), 3)}
    for tab, name in {**SAMPLED, **EVENTS}.items():
        if tab not in tabs:
            continue
        has_ts = "ts" in [c[0] for c in con.execute(f'describe "{tab}"').fetchall()]
        v = events(con, tab, grid) if has_ts else resample(con, tab, None, gps, grid)
        if v is not None:
            out[name] = v
    # lap times from the Lap counter + Lap Time channel at each change
    laps = []
    if "Lap" in tabs and "Lap Time" in tabs:
        chg = con.execute('select ts, value from "Lap" order by ts').fetchall()
        lt = con.execute('select ts, value from "Lap Time" order by ts').fetchall() if \
            "ts" in [c[0] for c in con.execute('describe "Lap Time"').fetchall()] else []
        for ts, v in lt:
            if v and v > 0:
                laps.append([round(ts, 3), round(float(v), 3)])
    out["laps"] = laps
    try:
        setup = json.loads(md.get("CarSetup", "{}"))
        gg = setup.get("gearGraph", {})
        out["gears"] = gg.get("numForwardGears")
        out["rev_limit"] = max(gg.get("kiloRPM", [0]) or [0]) * 1000
    except Exception:
        pass
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(out, open(dest, "w"), separators=(",", ":"))
    return True


def main():
    replay = sys.argv[1]
    if len(sys.argv) >= 6:
        track, session, t0, t1 = sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    else:  # "<Track> P1 46.Vcr" -> track, session letter; whole session
        m = re.match(r"(.+?) ([PQRW])\d* \d+$", os.path.splitext(os.path.basename(replay))[0])
        if not m:
            print("can't tell track/session from the file name")
            sys.exit(1)
        track, session, t0, t1 = m.group(1), m.group(2), 0.0, 1e9
    import datetime
    rp = replay if os.path.isabs(replay) else os.path.join(LMU, "UserData", replay)
    saved = os.path.getmtime(rp) if os.path.exists(rp) else None
    best = None
    for f in candidates(track, session):
        try:
            con = duckdb.connect(f, read_only=True)
            gps = clock(con)
            md = meta(con)
            con.close()
        except Exception:
            continue
        if not gps:
            continue
        overlap = min(t1, gps[-1]) - max(t0, gps[0])
        if overlap <= 5:
            continue
        # the replay is saved when the session ends: it must fall inside the
        # recording's real-time window (start .. start + length + slack)
        score = overlap
        if saved is not None:
            try:
                start = datetime.datetime.strptime(md["RecordingTime"], "%Y-%m-%dT%H_%M_%SZ").replace(
                    tzinfo=datetime.timezone.utc).timestamp()
                h, m_, s_ = (int(x) for x in md.get("SessionTime", "0:0:0").split(":"))
                end = start + h * 3600 + m_ * 60 + s_
                if not (start - 600 <= saved <= end + 3 * 3600):
                    continue
                score = overlap - abs(saved - end) / 3600.0
            except Exception:
                pass
        if best is None or score > best[0]:
            best = (score, f)
    if not best:
        print("no matching telemetry")
        sys.exit(1)
    stem = os.path.splitext(os.path.basename(replay))[0]
    dest = os.path.join(ROOT, "models", "telemetry", stem + ".json")
    if export(best[1], t0, t1, dest):
        print(f"telemetry: {os.path.basename(best[1])} -> {dest}")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
