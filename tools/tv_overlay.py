#!/usr/bin/env python3
"""LMU's own official broadcast overlay (WEC timing tower, driver box) over a rendered replay.

The game's overlay page (Bin/UI/overlays/overlays.html in the user's own install) normally asks the
running game for the standings. This stands in for the game: it answers with the replay's race data
(race_timing.py) at each frame's time, and Chromium draws the overlay with a transparent background.

  tv_overlay.py RENDER_DIR                 video.mp4 -> video_wec.mp4 (sound kept)
  tv_overlay.py --race RACE.json --map MAP.json OUT_DIR    just the pictures; MAP: [[number, replay time], ...]
"""
import argparse, asyncio, base64, bisect, http, re, json, mimetypes, os, signal, subprocess, sys, tempfile, time, urllib.parse, urllib.request
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import websockets

UI = Path.home() / ".steam/debian-installation/steamapps/common/Le Mans Ultimate/Bin/UI"
PORT = 6397
MAKERS = (("mclaren", "McLaren"), ("corvette", "Corvette"), ("lamborghini", "Lamborghini"), ("lexus", "Lexus"), ("bmw", "BMW"), ("porsche", "Porsche"),
          ("ferrari", "Ferrari"), ("mercedes", "Mercedes-AMG"), ("aston", "Aston Martin"), ("ford", "Ford"))
log = lambda *a: print(*a, flush=True)
missing = set()


def ui_file(rel):
    """The game's UI files (their folders are part of the file name on Linux)."""
    parts = rel.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        p = UI.joinpath(*parts[:i - 1], "\\".join(parts[i - 1:]))
        if p.is_file():
            return p
    return None


class Web(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.unquote(self.path.split("?")[0])
        if path == "/webdata/overlays/state":
            return self.reply(json.dumps(Web.state).encode())
        if path == "/rest/options/display":
            return self.reply(b'{"GAMEOPT_kph":{"currentValue":1}}')
        if path == "/navigation/state":
            return self.reply(b'{"state":{}}')
        if path == "/rest/multiplayer/teams":
            return self.reply(b'{"drivers":{},"teams":{}}')
        if path.startswith("/rest/"):
            return self.reply(b"[]")
        f = ui_file(path)
        if f:
            return self.reply(f.read_bytes(), mimetypes.guess_type(f.name.replace("\\", "/"))[0] or "application/octet-stream")
        if path not in missing:
            missing.add(path)
            log("not in the game's UI:", path)
        self.reply(b"", code=404)

    do_POST = do_PUT = do_GET


def show(tower=True, driver=None, intervals=True, session="RACE1"):
    on = lambda s, e=True: {"enabled": e, "show": s}
    return {
        "leagueName": "FIA WORLD ENDURANCE CHAMPIONSHIP", "leagueLogoType": "wec", "leagueLogoUrl": "", "eventType": session, "speedUnit": "kmh",
        "primaryOverlays": {"checkeredFlag": False, "fullCourseYellow": False, "greenFlag": False, "redFlag": False, "safetyCar": False, "tower": tower, "yellowFlag": False},
        "towerDataOverlays": {"championshipStandingsAll": False, "championshipStandingsTop": False, "driver": True, "gaps": not intervals, "gridProgress": False,
                              "intervals": intervals, "pitStops": False, "team": False, "virtualEnergy": False},
        "uiGaps": on(not intervals), "uiIntervals": on(intervals),
        "lowerThirdOverlays": {k: on(k == "driverId" and driver is not None) for k in ("announcer", "carId", "comparison", "driverId", "event", "information", "qualifying")},
        "selectedDriverId": driver, "selectedClassFilter": "Mixed", "visibleClasses": list(CLASSES),
    }


def tv_name(n):
    """The page shows the last word (3 letters in the tower): "craig s" would come out as "S"."""
    n = re.sub(r"#\d+$", "", n).strip()
    w = n.split()
    return " ".join([w[-1]] + w[:-1]) if len(w) > 1 and len(w[-1].strip(".")) == 1 else n


CLASSES = ("Hyper", "LMP2_ELMS", "LMP2", "LMP3", "GTE", "GT3")


class Race:
    def __init__(self, T):
        self.T = T
        self.times = [r[0] for r in T["rows"]]
        self.shown = {}

    def settle(self, k0, k1):
        """The rows k0..k1 as a TV tower shows them: two cars swap once the new order has held for about a
        second (side by side they would flicker), and the gaps change every 1.2 s so they can be read."""
        rows, hold, cur = self.T["rows"], 3, None
        for k in range(k0, k1 + 1):
            real = {c[0]: i for i, c in enumerate(rows[k][1])}
            if cur is None:
                cur = [c[0] for c in rows[k][1]]
            cur = [c for c in cur if c in real] + [c for c in real if c not in cur]
            soon = [{c[0]: i for i, c in enumerate(rows[min(j, len(rows) - 1)][1])} for j in range(k, k + hold + 1)]
            moved = True
            while moved:
                moved = False
                for i in range(len(cur) - 1):
                    a, b = cur[i], cur[i + 1]
                    if all(q.get(b, 99) < q.get(a, 99) for q in soon):
                        cur[i], cur[i + 1] = b, a
                        moved = True
            g = {c[0]: c for c in rows[k - (k - k0) % 3][1]}
            now = {c[0]: c for c in rows[k][1]}
            kg = k - (k - k0) % 3
            ahead = {b[0]: a[0] for a, b in zip(rows[kg][1], rows[kg][1][1:])}
            line = []
            for i, c in enumerate(cur):
                v = list(g.get(c, now[c])[:3]) + now[c][3:]
                if i and ahead.get(c) != cur[i - 1] and cur[i - 1] in g and c in g:    # held order: the gap between these two
                    v[2] = abs(v[1] - g[cur[i - 1]][1])
                v[2] = max(v[2], 0.021) if i else 0.0
                line.append(v)
            self.shown[k] = line

    def key(self, t):
        return max(0, bisect.bisect_right(self.times, t) - 1)

    def at(self, t):
        T = self.T
        k = self.key(t)
        rows = self.shown.get(k) or T["rows"][k][1]
        cars, n_class, first, last = [], {}, {}, {}
        for pos, (cid, g, it, lap, gl, nl, pit, *best) in enumerate(rows, 1):
            c = T["cars"][str(cid)]
            cls = c["class"] if c["class"] in CLASSES else "GT3"
            first.setdefault(cls, (g, gl))
            g0, l0 = first[cls]
            if cls in last and last[cls][2] != pos - 1:          # the car ahead in the class, not on the road
                it, nl = max(0.021, g - last[cls][0]), max(0, gl - last[cls][1])
            last[cls] = (g, gl, pos)
            n_class[cls] = n_class.get(cls, 0) + 1
            name = tv_name(c["name"])
            team = re.sub(r"#\d+$", "", c["team"])
            cars.append({
                "slotID": cid, "position": pos, "classPosition": n_class[cls], "driverName": name, "fullTeamName": c["car"] if team in ("", name) else team, "carNumber": c["number"],
                "carClass": cls, "vehicleName": c["car"], "vehicleFilename": "", "manufacturerName": next((n for k, n in MAKERS if k in c["car"].lower()), c["car"].split()[0]),
                "carImageUrl": "data:,", "driverImageUrl": "data:,", "timeBehindLeader": g, "timeBehindClassLeader": max(0, g - g0), "timeBehindNext": it,
                "lapsBehindLeader": gl, "lapsBehindClassLeader": max(0, gl - l0), "lapsBehindNext": nl, "qualification": c["grid"], "lapsCompleted": max(0, lap - 1),
                "bestLapTime": best[0] if best else 0, "lastLapTime": 0, "pitting": bool(pit), "pitstops": 0, "finishStatus": "FSTAT_NONE", "flag": "GREEN", "sector": "SECTOR1", "timeIntoLap": 1,
                "countLapFlag": "COUNT_LAP_AND_TIME", "veFraction": 0.9, "inGarageStall": False, "status": "NONE", "hasFocus": False, "carVelocity": {"velocity": 0}})
        info = {"session": T.get("session", "RACE1"), "trackName": T["venue"], "currentEventTime": max(0.0, t - T["green"]), "endEventTime": T["race_seconds"] or 7200, "gamePhase": 5,
                "maximumLaps": T["race_laps"] or 2147483647, "numberOfVehicles": len(cars), "raceCompletion": {"timeCompletion": 0.0}, "sectorFlag": ["NONE"] * 3,
                "yellowFlagState": "NONE", "lapNumber": rows[0][3] if rows else 0}
        return info, cars


async def chromium(size):
    d = tempfile.mkdtemp(prefix="ovl_", dir=Path.home() / ".cache")
    p = subprocess.Popen(["chromium", "--headless=new", "--no-first-run", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", f"--window-size={size[0]},{size[1]}",
                          "--remote-debugging-port=9333", "--remote-allow-origins=*", f"--user-data-dir={d}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
            return p, d, next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
        except Exception:
            await asyncio.sleep(0.25)
    raise SystemExit("chromium did not start")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="render folder, or the output folder with --map")
    ap.add_argument("--race", help="race.json from race_timing.py (made from the replay if not given)")
    ap.add_argument("--map")
    ap.add_argument("--focus", type=int, help="car id for the driver box (default: the car the camera follows)")
    ap.add_argument("--no-driver", action="store_true", help="tower only")
    ap.add_argument("--fps", type=float, default=30.0, help="with --map")
    ap.add_argument("--box", type=float, default=7.0, help="seconds the driver box stays in (0 = always)")
    ap.add_argument("--still", type=float, help="one test picture at this replay time (s)")
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    keys, out = [], d
    if a.map:
        T = json.load(open(a.race))
        todo = [(f"o_{n:05d}", float(t)) for n, t in json.load(open(a.map))]
    else:
        shot = json.load(open(d / "shot.json"))
        race = Path(a.race) if a.race else d / "race.json"
        if not race.exists():
            import race_timing
            json.dump(race_timing.build(shot["replay_path"]), open(race, "w"), separators=(",", ":"))
        T = json.load(open(race))
        out = d / "tv_overlay"
        t0_, fps = float(shot["start_time"]), float(shot["fps"])
        a.fps = fps
        todo = [("still", a.still)] if a.still is not None else [(f"o_{i + 1:05d}", t0_ + i / fps) for i in range(shot["frame_count"])]
        try:
            for k in json.load(open(d / "camera_path.json"))["keys"]:
                c = k.get("cam")
                keys.append((k["t"], next((v["car"] for v in c.values() if "car" in v), None) if isinstance(c, dict) else None))
        except (OSError, KeyError, ValueError):
            pass
    out.mkdir(parents=True, exist_ok=True)
    race = Race(T)
    # stretches of continuous time (a cut-up video jumps between them)
    begin = 0
    for i in range(1, len(todo) + 1):
        if i == len(todo) or not 0 <= todo[i][1] - todo[i - 1][1] < 1:
            race.settle(race.key(todo[begin][1]), race.key(todo[i - 1][1]))
            begin = i

    def follows(t):
        if a.no_driver:
            return None
        c = a.focus if a.focus is not None else next((c for kt, c in reversed(keys) if kt <= t + 1e-3), None)
        c = T["cars"].get(str(c))
        return tv_name(c["name"]) if c else None

    def number(t):
        c = a.focus if a.focus is not None else next((c for kt, c in reversed(keys) if kt <= t + 1e-3), None)
        return (T["cars"].get(str(c)) or {}).get("number", "")

    who = follows(todo[0][1])
    Web.state = show(driver=who, intervals="session" not in T, session=T.get("session", "RACE1"))
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), Web).serve_forever, daemon=True).start()
    clients = set()

    async def game(ws):
        clients.add(ws)
        try:
            await push(ws, todo[0][1])
            await ws.wait_closed()
        finally:
            clients.discard(ws)

    async def push(ws, t):
        info, cars = race.at(t)
        await ws.send(json.dumps({"type": "sessionInfo", "body": info}))
        await ws.send(json.dumps({"type": "standings", "body": cars}))

    p, prof, url = await chromium((1920, 1080))
    try:
        async with websockets.serve(game, "127.0.0.1", PORT + 1), websockets.connect(url, max_size=None) as cdp:
            n = 0

            async def call(m, **k):
                nonlocal n
                n += 1
                await cdp.send(json.dumps({"id": n, "method": m, "params": k}))
                while True:
                    r = json.loads(await cdp.recv())
                    if r.get("method") == "Runtime.consoleAPICalled" and r["params"]["type"] in ("error", "warning"):
                        log("page:", " ".join(str(x.get("value", x.get("description", "")))[:160] for x in r["params"]["args"]))
                    if r.get("id") == n:
                        return r.get("result", r)
            await call("Runtime.enable")
            await call("Emulation.setDeviceMetricsOverride", width=2048, height=1152, deviceScaleFactor=0.9375, mobile=False)
            await call("Emulation.setDefaultBackgroundColorOverride", color={"r": 0, "g": 0, "b": 0, "a": 0})
            await call("Page.navigate", url=f"http://127.0.0.1:{PORT}/overlays/overlays.html")
            await asyncio.sleep(5)
            await call("Runtime.evaluate", expression="document.head.appendChild(Object.assign(document.createElement('style'),{textContent:'html,body,#app,#app>*{background:transparent!important;background-color:transparent!important}'}))")
            await call("Runtime.evaluate", expression=(Path(__file__).resolve().parent / "tv_overlay_anim.js").read_text())
            await asyncio.sleep(1)
            last, t0, before, still = None, time.time(), None, False
            for i, (name, t) in enumerate(todo):
                cut = before is not None and not 0 <= t - before < 1
                before, fresh = t, cut
                if follows(t) != who:
                    who = follows(t)
                    Web.state = show(driver=who, intervals="session" not in T, session=T.get("session", "RACE1"))
                    await asyncio.sleep(0.5)            # the page looks for this every 0.3 s
                    fresh = True
                key = race.key(t)
                if key != last:
                    for ws in list(clients):
                        await push(ws, t)
                    last = key
                    fresh = True
                    await asyncio.sleep(0.04)
                vt = i / a.fps if a.still is None else 5.0
                j = await call("Runtime.evaluate", returnByValue=True, expression=f"tvFrame({vt:.4f}, {str(cut).lower()}, {len(todo) / a.fps if a.still is None else 99}, {a.box or 1e6}, {json.dumps(number(t))})")
                busy = j.get("result", {}).get("value")
                if busy is None:
                    raise SystemExit(f"overlay animation failed: {j}")
                if still and not busy and not fresh:     # nothing moved since the last picture
                    f = out / f"{name}.png"
                    f.unlink(missing_ok=True)
                    os.link(out / f"{todo[i - 1][0]}.png", f)
                    continue
                still = not busy
                r = await call("Page.captureScreenshot", format="png", optimizeForSpeed=True)
                (out / f"{name}.png").write_bytes(base64.b64decode(r["data"]))
                if i % 200 == 199:
                    log(f"{i + 1}/{len(todo)}  {(time.time() - t0) / (i + 1):.3f} s each")
            for ws in list(clients):
                await ws.close()
            os.killpg(p.pid, signal.SIGTERM)
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        import shutil
        shutil.rmtree(prof, ignore_errors=True)
    log("done", len(todo))

    if not a.map and a.still is None and (d / "video.mp4").exists():
        fps = json.load(open(d / "shot.json"))["fps"]
        tmp = d / "video_wec.part.mp4"
        subprocess.run(["nice", "ffmpeg", "-y", "-v", "error", "-i", str(d / "video.mp4"), "-framerate", str(fps), "-i", str(out / "o_%05d.png"), "-filter_complex",
                        "[1:v][0:v]scale2ref[o][v];[v][o]overlay=eof_action=pass[x]", "-map", "[x]", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(tmp)], check=True)
        os.replace(tmp, d / "video_wec.mp4")
        import shutil
        shutil.rmtree(out)
        log("DONE", d / "video_wec.mp4")


asyncio.run(main())
