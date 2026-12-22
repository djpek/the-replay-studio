#!/usr/bin/env python3
"""LMU's own official broadcast overlay over a rendered replay.

The game's overlay page (Bin/UI/overlays/overlays.html, read from the user's own install) normally asks
the running game for the standings. This stands in for the game: it answers with the replay's race data
(tools/race_timing.py) at each frame's time, and Chromium draws the overlay with a transparent background.

  overlay_render.py TIMING.json OUT_DIR  --frames 1,400,2300        test pictures (source frames)
  overlay_render.py TIMING.json OUT_DIR  --map MAP.json             MAP: [[output number, source frame, part], ...]
"""
import argparse, asyncio, base64, http, json, mimetypes, os, signal, subprocess, sys, tempfile, time, urllib.parse, urllib.request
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


def show(tower=True, driver=None, intervals=True):
    on = lambda s, e=True: {"enabled": e, "show": s}
    return {
        "leagueName": "FIA WORLD ENDURANCE CHAMPIONSHIP", "leagueLogoType": "wec", "leagueLogoUrl": "", "eventType": "RACE1", "speedUnit": "kmh",
        "primaryOverlays": {"checkeredFlag": False, "fullCourseYellow": False, "greenFlag": False, "redFlag": False, "safetyCar": False, "tower": tower, "yellowFlag": False},
        "towerDataOverlays": {"championshipStandingsAll": False, "championshipStandingsTop": False, "driver": True, "gaps": not intervals, "gridProgress": False,
                              "intervals": intervals, "pitStops": False, "team": False, "virtualEnergy": False},
        "uiGaps": on(not intervals), "uiIntervals": on(intervals),
        "lowerThirdOverlays": {k: on(k == "driverId" and driver is not None) for k in ("announcer", "carId", "comparison", "driverId", "event", "information", "qualifying")},
        "selectedDriverId": driver, "selectedClassFilter": "Mixed", "visibleClasses": ["GT3"],
    }


class Race:
    def __init__(self, T, total=0):
        self.T = T

    def at(self, f):
        T = self.T
        r = T["rows"][min(len(T["rows"]) - 1, max(0, f // T["step"]))]
        cars, best = [], {}
        lead = r["o"][0][3] if r["o"] else 0
        for pos, (cid, gap, it, lap) in enumerate(r["o"], 1):
            c = T["cars"][str(cid)]
            behind = 0
            cars.append({
                "slotID": cid, "position": pos, "classPosition": pos, "driverName": c["name"].split("#")[0], "fullTeamName": c["car"], "carNumber": c["number"],
                "carClass": "GT3", "vehicleName": c["car"], "vehicleFilename": "", "manufacturerName": next((n for k, n in MAKERS if k in c["car"].lower()), c["car"].split()[0]),
                "carImageUrl": "data:,", "driverImageUrl": "data:,", "timeBehindLeader": gap or 0, "timeBehindClassLeader": gap or 0, "timeBehindNext": it or 0,
                "lapsBehindLeader": behind, "lapsBehindClassLeader": behind, "lapsBehindNext": 0, "qualification": c["grid"], "lapsCompleted": max(0, lap - 1),
                "bestLapTime": 0, "lastLapTime": 0, "pitting": False, "pitstops": 0, "finishStatus": "FSTAT_NONE", "flag": "GREEN", "sector": "SECTOR1", "timeIntoLap": 1,
                "countLapFlag": "COUNT_LAP_AND_TIME", "veFraction": 0.9, "inGarageStall": False, "status": "NONE", "hasFocus": False, "carVelocity": {"velocity": 0}})
        t = r["t"] - T.get("green", 0)
        info = {"session": "RACE1", "trackName": T["venue"], "currentEventTime": max(0.0, t), "endEventTime": T.get("race_seconds", 7200), "gamePhase": 5, "maximumLaps": 2147483647,
                "numberOfVehicles": len(cars), "raceCompletion": {"timeCompletion": 0.0}, "sectorFlag": ["NONE"] * 3, "yellowFlagState": "NONE", "lapNumber": lead}
        return info, cars


async def chromium(size):
    d = tempfile.mkdtemp(prefix="ovl_", dir=Path(__file__).parent)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("timing")
    ap.add_argument("out")
    ap.add_argument("--frames")
    ap.add_argument("--map")
    ap.add_argument("--focus", type=int, default=6)
    ap.add_argument("--driver", action="store_true", help="show the driver box too")
    a = ap.parse_args()
    T = json.load(open(a.timing))
    race = Race(T)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(f"src_{int(f):05d}", int(f), 0) for f in a.frames.split(",")] if a.frames else [(f"o_{n:05d}", int(f), p) for n, f, p in json.load(open(a.map))]
    Web.state = show(driver=T["cars"][str(a.focus)]["name"].split("#")[0] if a.driver else None)
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), Web).serve_forever, daemon=True).start()
    clients = set()

    async def game(ws):
        clients.add(ws)
        try:
            await push(ws, todo[0][1])
            await ws.wait_closed()
        finally:
            clients.discard(ws)

    async def push(ws, f):
        info, cars = race.at(f)
        await ws.send(json.dumps({"type": "sessionInfo", "body": info}))
        await ws.send(json.dumps({"type": "standings", "body": cars}))

    p, d, url = await chromium((1920, 1080))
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
            await asyncio.sleep(1)
            last, t0 = None, time.time()
            for i, (name, f, part) in enumerate(todo):
                key = f // T["step"]
                if key != last:
                    for ws in list(clients):
                        await push(ws, f)
                    last = key
                    if a.frames:
                        await asyncio.sleep(2.0)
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
        shutil.rmtree(d, ignore_errors=True)
    log("done", len(todo))

asyncio.run(main())
