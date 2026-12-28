#!/usr/bin/env python3
"""Makes the studio's cars and tracks on this PC out of its own installed Le Mans Ultimate, so the big models folder doesn't
have to be copied over. Needs the small kit from the PC that has them already (tools/make_kit.py), only once.

  python3 tools/build_models.py --kit DIR           everything (cars first, then tracks). Stop with Ctrl+C, run again to go on
  python3 tools/build_models.py --only NAME ...     just these, by any part of the name: genesis watkins
  python3 tools/build_models.py --list              what's made, what isn't, what the game has updated since
  --keep        keep the full-detail models too: Blender renders need them (about 5 GB a track, 2 GB a car)
  --work DIR    where to work (default: lmu-analysis with --keep, else a folder that's emptied after each car or track)

One car or track at a time, at low priority, and it waits while the game is running. The game's files are only read."""
import argparse, glob, json, os, re, shutil, signal, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LMU = os.path.join(REPO, "models", "lmu")
STATE = os.path.join(LMU, "built_here.json")
CFG = os.path.expanduser("~/.config/lmu-replay-studio/kit.json")
RUN8 = "mas_extractor/test_results/car_mas/run_008"
sys.path.insert(0, HERE)
import places  # noqa: E402


def stop(msg):
    sys.exit(f"\n{msg}")


def load(p, default):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def save(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".part", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".part", p)


def find_kit(given):
    kit = os.path.abspath(os.path.expanduser(given or load(CFG, {}).get("kit", "")))
    if not os.path.exists(os.path.join(kit, "kit.json")):
        stop(f"{given} isn't a kit: it has no kit.json" if given else "Which kit? Make one with tools/make_kit.py on the PC that has the models, then: "
             "build_models.py --kit DIR")
    save(CFG, {"kit": kit})
    return kit


def find_blender():
    ver = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(os.path.dirname(p)))[:3]]     # noqa: E731
    mine = sorted(glob.glob(os.path.expanduser("~/opt/blender-*/blender")), key=ver)
    steam = os.path.join(os.path.dirname(places.game()), "Blender", "blender")
    return os.environ.get("BLENDER") or (mine[-1] if mine else steam if os.path.exists(steam) else shutil.which("blender"))


def blender_pil(blender, kit_cfg):
    """The track builder reads pictures with Pillow inside Blender. A distro's Blender has it, blender.org's doesn't: then it's
    fetched once, for Blender alone."""
    site = os.path.expanduser("~/.cache/lmu-replay-studio/blender-python")
    code = f"import sys; sys.path.append({site!r}); print('PY', '%d.%d' % sys.version_info[:2])\ntry:\n import PIL.Image; print('PIL', 'yes')\nexcept Exception: pass"
    out = subprocess.run([blender, "-b", "--factory-startup", "--python-expr", code], capture_output=True, text=True).stdout
    py = re.search(r"^PY (\S+)", out, re.M)
    if not py:
        stop(f"{blender} doesn't start:\n{out[-600:]}")
    if "PIL yes" not in out:
        shutil.rmtree(site, ignore_errors=True)
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--target", site, "--python-version", py[1], "--only-binary=:all:", "pillow"]
        print("Blender has no Pillow, fetching it:", " ".join(cmd[2:]), flush=True)
        if subprocess.run(cmd).returncode:
            stop("That didn't work. It needs internet and pip (sudo apt install python3-pip), only this once.")
    return site


def installed(kind):
    """{name: its version folders and sizes}: changes when the game updates it."""
    out = {}
    for d in sorted(glob.glob(os.path.join(places.game(), "Installed", kind, "*"))):
        mas = sorted(glob.glob(os.path.join(d, "*", "*.mas")))
        if mas and "showroom" not in d.lower():
            out[os.path.basename(d)] = [[os.path.relpath(m, d), os.path.getsize(m)] for m in mas]
    return out


def damaged(kind, name, idx):
    """What's wrong with a car's or track's files, or None: gone, cut short, or not readable. Only looks, quickly."""
    if kind == "Locations":
        glbs = [os.path.join(LMU, "tracks", name + ".lite.glb")]
    else:
        mine = {k: v for k, v in idx["vehicles"].items() if v["car"] == name}
        # (an old car the game no longer races; its live copy was never made)
        glbs = [os.path.join(LMU, "bases", b + ".lite.glb") for b in {v["base"] for v in mine.values()} if b != "Aston_Martin_Vantage_AMR_2023__AMV_GTE_lm"]
        for k in mine:
            d = os.path.join(LMU, "liveries", k)
            f = os.path.join(d, "livery.json")
            if not os.path.exists(f):
                continue                            # copied sets only have the liveries that were needed
            try:
                files = [t for m in json.load(open(f))["materials"].values() for t in m.values()]
            except (OSError, ValueError, KeyError, AttributeError):
                return f"livery {k} can't be read"
            if any(not os.path.exists(os.path.join(d, t)) or not os.path.getsize(os.path.join(d, t)) for t in files):
                return f"livery {k} has pictures missing"
    for g in glbs:
        try:
            with open(g, "rb") as f:
                magic, _, size, n, _ = struct.unpack("<5I", f.read(20))
                if magic != 0x46546C67 or size != os.path.getsize(g):
                    return os.path.basename(g) + " is cut short"
                json.loads(f.read(n))
        except FileNotFoundError:
            return os.path.basename(g) + " is gone"
        except (OSError, ValueError, struct.error):
            return os.path.basename(g) + " can't be read"
    return None


def newest(kind, name):
    return max((os.path.getmtime(m) for m in glob.glob(os.path.join(places.game(), "Installed", kind, name, "*", "*.mas"))), default=0)


def overview(todo, state, idx):
    """[{kind, name, status, why}] with status new, updated, damaged or ok."""
    cars, tracks = {v["car"] for v in idx["vehicles"].values()}, {t["location"] for t in idx["tracks"].values()}
    out = []
    for kind, name, sig in todo:
        st, why = "ok", ""
        if name not in (cars if kind == "Vehicles" else tracks):
            st = "new"
        elif bad := damaged(kind, name, idx):
            st, why = "damaged", bad
        elif name in state:
            st = "ok" if state[name]["game"] == sig else "updated"
        else:                                       # copied from another PC: no note of which version of the game it's from
            g = os.path.join(LMU, "tracks", name + ".lite.glb") if kind == "Locations" else next(
                (os.path.join(LMU, "bases", v["base"] + ".lite.glb") for v in idx["vehicles"].values() if v["car"] == name), "")
            st = "updated" if os.path.exists(g) and newest(kind, name) > os.path.getmtime(g) else "ok"
        out.append({"kind": "car" if kind == "Vehicles" else "track", "name": name, "status": st, "why": why})
    return out


def wait_for_game():
    said = False
    while subprocess.run(["pgrep", "-x", "Le Mans Ultim"], capture_output=True).returncode == 0:
        if not said:
            print("  waiting: Le Mans Ultimate is running", flush=True)
            said = True
        time.sleep(20)


class Build:
    def __init__(self, kit, work, keep, blender, site):
        self.kit, self.work, self.keep = kit, work, keep
        self.pipe = os.path.join(kit, "pipeline")
        self.env = {**os.environ, "LMU_ASSETS": work, "LMU_DIR": places.game(), "BLENDER": blender, "LMU_PYSITE": site, "LMU_KIT": kit, "LMU_KEEP": "1" if keep else "",
                    "LIBGL_ALWAYS_SOFTWARE": "1"}         # Blender only converts here: it leaves the graphics card to others
        os.environ.update(LMU_ASSETS=work, LMU_DIR=places.game())
        ga = os.path.join(work, "batch_output", "Global_Assets")
        for d in ("batch_output/Vehicles", "batch_output/Locations", "batch_output/Batch_Reports", "batch_output/Logs", RUN8 + "/pipeline", RUN8 + "/full_tracks"):
            os.makedirs(os.path.join(work, d), exist_ok=True)
        os.makedirs(ga, exist_ok=True)
        # pictures and materials cars and tracks borrow from each other: next to what's extracted, as the builders expect
        for f in glob.glob(os.path.join(kit, "shared", "**", "*"), recursive=True):
            to = os.path.join(ga, "shared", os.path.relpath(f, os.path.join(kit, "shared")))
            if os.path.isfile(f) and not os.path.exists(to):
                os.makedirs(os.path.dirname(to), exist_ok=True)
                shutil.copy2(f, to)
        for n in ("global_name_index", "global_material_index", "location_texture_index"):
            to = os.path.join(ga, n + ".json")
            if not os.path.exists(to) or not keep:
                open(to, "w").write(open(os.path.join(kit, "index", n + ".json")).read().replace("@SHARED@", json.dumps(os.path.join(ga, "shared"))[1:-1]))

    def run(self, cmd, log, cwd=None, env=None):
        with open(log, "a") as f:
            r = subprocess.run(["nice", "-n", "15", *map(str, cmd)], cwd=cwd or self.work, env={**self.env, **(env or {})}, stdout=f, stderr=subprocess.STDOUT)
        return r.returncode

    def extract(self, kind, name, log):
        sys.path.insert(0, self.pipe)
        import inventory
        rows = []
        for p in sorted(glob.glob(os.path.join(places.game(), "Installed", kind, name, "*", "*.mas"))):
            rel = os.path.relpath(p, os.path.join(places.game(), "Installed"))
            stem, ver = os.path.splitext(os.path.basename(p))[0].lower(), rel.split(os.sep)[2]
            role = ("vehicle_upgrade" if "upgrade" in stem else "vehicle_base") if kind == "Vehicles" else "location_layout" if stem.startswith("layout") else "location_assets"
            rows.append({"rel": rel, "category": kind, "component": name, "version": ver, "archive": os.path.basename(p), "role": role,
                         "format": inventory.classify(inventory.Path(p)), "size": os.path.getsize(p), "sha256": inventory.sha256(inventory.Path(p)), "duplicate_of": ""})
        seen = {}
        for r in rows:
            r["duplicate_of"] = seen.get(r["sha256"], "")
            seen.setdefault(r["sha256"], r["rel"])
        save(os.path.join(self.work, "batch_output/Batch_Reports/archive_inventory.json"), rows)
        self.run([sys.executable, os.path.join(self.pipe, "run_extract.py"), "--only", name, "--jobs", "2"], log)
        ok = {os.path.dirname(f) for f in glob.glob(os.path.join(self.work, "batch_output", kind, name, "Extracted", "*", "extraction_status.json"))
              if load(f, {}).get("status") in ("ok", "partial")}
        if len(ok) < sum(not r["duplicate_of"] for r in rows):
            raise RuntimeError("the game's files couldn't all be read (maybe the game changed them in an update)")

    def merge(self, only_kind, name):
        """What was just made goes into the studio's list, the rest of the list stays."""
        import prep_lmu
        new = prep_lmu.build_index()
        path = os.path.join(LMU, "index.json")
        idx = load(path, {"vehicles": {}, "tracks": {}})
        if only_kind == "Vehicles":
            new = {k: v for k, v in new["vehicles"].items() if v["car"] == name}
            idx["vehicles"] = {k: v for k, v in idx["vehicles"].items() if v["car"] != name}
            old = load(path, {"vehicles": {}})["vehicles"]
            idx["vehicles"].update(new)
        else:
            new = {k: v for k, v in new["tracks"].items() if v["location"] == name}
            old = load(path, {"tracks": {}})["tracks"]
            idx["tracks"].update(new)
        if not new:
            raise RuntimeError("no model came out")

        def done():
            # the full-detail files of this one are about to go: Blender renders keep the ones they had, if there are any
            for k, v in new.items():
                o = old.get(k, {})
                big = o.get("base_glb") or o.get("glb")
                if not self.keep and big and os.path.exists(big) and not big.startswith(self.work + os.sep):
                    v.update({f: o[f] for f in ("base_glb", "base_blend", "livery_json", "default_livery_json", "glb", "blend") if f in o})
            save(path, idx)
        return prep_lmu, new, done

    def whole(self, report, key, name):
        """Nothing may have fallen out on the way: a model with parts missing looks fine in a list and wrong on track."""
        d = load(report, None)
        if d is None:
            raise RuntimeError(f"Blender didn't finish {name}")
        if d.get(key):
            shutil.copy2(report, os.path.join(self.work, "batch_output/Logs", name + ".parts.json"))
            raise RuntimeError(f"{len(d[key])} parts of {name} didn't come through")

    def car(self, name, log):
        self.extract("Vehicles", name, log)
        self.run([sys.executable, os.path.join(self.pipe, "build_bases.py"), name, "--resolve", "--no-render"], log)
        plans = glob.glob(os.path.join(self.work, "batch_output/Vehicles", name, "Base/*/base_plan.json"))
        for p in plans:
            self.whole(os.path.join(os.path.dirname(p), "build_report.json"), "errors", os.path.basename(os.path.dirname(p)))
        prep, new, done = self.merge("Vehicles", name)
        for b, glb in {(e["base"], e["base_glb"]) for e in new.values()}:
            dst = os.path.join(LMU, "bases", b + ".lite.glb")
            for old in (dst, dst + ".v"):
                if os.path.exists(old):
                    os.remove(old)
            if not prep.shrink(glb, dst, 512):
                raise RuntimeError(f"{b} couldn't be made small")
        for k, e in new.items():
            shutil.rmtree(os.path.join(LMU, "liveries", k), ignore_errors=True)
            prep.make_livery(k, e)
        done()
        return f"{len(new)} liveries"

    def track(self, name, log):
        self.extract("Locations", name, log)
        man = os.path.join(self.work, RUN8, "pipeline/track_layout_manifest.json")
        self.run([sys.executable, os.path.join(self.pipe, "create_track_manifest.py")], log)
        t = next((t for t in load(man, {"tracks": []})["tracks"] if t["location"] == name), None)
        if t is None:
            raise RuntimeError("no track layout in the game's files")
        want = load(os.path.join(self.kit, "kit.json"), {}).get("layouts", {}).get(name)
        scn = next(iter(glob.glob(os.path.join(self.work, "batch_output/Locations", name, "Extracted/*/files/**", want or "-"), recursive=True)), t["scn"])
        out = os.path.join(self.work, RUN8, "full_tracks", name)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        self.run([self.env["BLENDER"], "-b", "--factory-startup", "--python", os.path.join(self.pipe, "build_full_track_layout.py")], log,
                 env={"LMU_LOCATION": os.path.join("batch_output/Locations", name), "LMU_SCN": os.path.relpath(scn, self.work), "LMU_OUT": os.path.relpath(out, self.work)})
        self.whole(os.path.join(out, "full_track_integration_report.json"), "mesh_errors", name)
        prep, new, done = self.merge("Locations", name)
        dst = os.path.join(LMU, "tracks", name + ".lite.glb")
        for old in (dst, dst + ".v"):
            if os.path.exists(old):
                os.remove(old)
        if not prep.shrink(next(iter(new.values()))["glb"], dst, 1024):
            raise RuntimeError("the track couldn't be made small")
        self.run([sys.executable, os.path.join(HERE, "kerb_tris.py"), name], log)
        done()
        return f"{os.path.getsize(dst) / 1e9:.1f} GB"

    def tidy(self, kind, name):
        """--keep: only what renders use stays. Otherwise nothing does."""
        root = os.path.join(self.work, "batch_output", kind, name)
        if not self.keep:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(os.path.join(self.work, RUN8, "full_tracks", name), ignore_errors=True)
            shutil.rmtree(os.path.join(self.work, "batch_output/Global_Assets/texture_cache"), ignore_errors=True)


def kit_files(kit):
    """The small things that aren't in the game's files: trees, sounds, camera and light tables."""
    n = 0
    for f in glob.glob(os.path.join(kit, "models", "**", "*"), recursive=True):
        to = os.path.join(REPO, "models", os.path.relpath(f, os.path.join(kit, "models")))
        if os.path.isfile(f) and not os.path.exists(to):
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copy2(f, to)
            n += 1
    if n:
        print(f"{n} small files from the kit", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit")
    ap.add_argument("--only", nargs="+", default=[])
    ap.add_argument("--names", nargs="+", default=[], help="like --only, but whole names, and made again even if they're up to date")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", action="store_true", help="with --list: for the studio's Models window")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--work")
    ap.add_argument("--again", action="store_true", help="make them again even if they're up to date")
    a = ap.parse_args()
    state = load(STATE, {})
    todo = [(k, n, sig) for k in ("Vehicles", "Locations") for n, sig in installed(k).items()]
    if not todo:
        stop(f"No cars or tracks in {places.game()}. Is Le Mans Ultimate installed? If it's somewhere unusual, pick it in the studio (Settings, Folders).")
    have = load(os.path.join(LMU, "index.json"), {"vehicles": {}, "tracks": {}})
    if a.only:
        todo = [t for t in todo if any(w.lower() in t[1].lower() for w in a.only)]
        if not todo:
            stop("Nothing installed has that in its name. See --list")
    if a.names:
        todo = [t for t in todo if t[1] in a.names]
        if not todo:
            stop("Those aren't installed. See --list")
    seen = overview(todo, state, have)
    if a.list:
        if a.json:
            print(json.dumps(seen))
            return
        for s in seen:
            print(f"{ {'ok': 'ok', 'new': 'not made', 'updated': 'game updated it', 'damaged': 'DAMAGED'}[s['status']]:16} {s['kind']:5} {s['name']}{'  (' + s['why'] + ')' if s['why'] else ''}")
        return
    if not (a.again or a.names):
        todo = [t for t, s in zip(todo, seen) if s["status"] != "ok"]
    if not todo:
        print("Everything is made and up to date.")
        return
    kit = find_kit(a.kit)
    for tool, pkg in (("gcc", "gcc"), ("nice", "coreutils")):
        if not shutil.which(tool):
            stop(f"Needs {tool}: sudo apt install {pkg}")
    try:
        import numpy, PIL  # noqa: F401, E401
    except ImportError:
        stop("Needs two Python packages: pip install numpy pillow")
    if not os.path.exists(os.path.join(REPO, "target/release/vcrdump")):
        print("(the studio itself isn't built yet: cargo build --release)")
    blender = find_blender()
    if not blender:
        stop("Needs Blender: from Steam or blender.org")
    kit_files(kit)
    work = os.path.abspath(os.path.expanduser(a.work or (places.assets() if a.keep else os.path.join(REPO, "target", "models-work"))))
    mark = os.path.join(work, "made-by-build_models")
    if os.path.exists(os.path.join(work, "batch_output")) and not os.path.exists(mark):
        stop(f"{work} already has extracted files that this didn't make, and it won't touch those. Pick another folder with --work.")
    os.makedirs(work, exist_ok=True)
    open(mark, "w").close()
    for d in ("bases", "liveries", "tracks"):
        os.makedirs(os.path.join(LMU, d), exist_ok=True)
    b = Build(kit, work, a.keep, blender, blender_pil(blender, kit) if any(k == "Locations" for k, _, _ in todo) else "")
    print(f"{len(todo)} to make, in {work}", flush=True)
    bad, times = [], {"Vehicles": [], "Locations": []}
    for i, (kind, name, sig) in enumerate(todo, 1):
        wait_for_game()
        need = 14 if kind == "Locations" else 6
        free = shutil.disk_usage(work).free / 1e9
        if free < need:
            stop(f"Stopped before {name}: {free:.0f} GB free, it needs {need} to work in. What's made stays. Free some room or use --work on another drive, then run this again.")
        mem = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 1048576
        if kind == "Locations" and mem < 10:
            stop(f"Stopped before {name}: a track needs about 10 GB of free memory, there's {mem:.0f}. Close some programs and run this again.")
        log = os.path.join(work, "batch_output/Logs", name + ".log")
        open(log, "w").close()
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {name} ...", end=" ", flush=True)
        try:
            b.tidy(kind, name) if not a.keep else shutil.rmtree(os.path.join(work, "batch_output", kind, name), ignore_errors=True)
            what = (b.car if kind == "Vehicles" else b.track)(name, log)
            state[name] = {"game": sig, "when": time.strftime("%Y-%m-%d")}
            save(STATE, state)
        except Exception as e:  # noqa: BLE001
            bad.append(name)
            print(f"didn't work: {e}. Details: {log}", flush=True)
        else:
            times[kind].append(time.time() - t0)
            left = sum(sum(times[k]) / len(times[k]) if times[k] else 0 for k, _, _ in todo[i:])
            print(f"{what}, {(time.time() - t0) / 60:.1f} min" + (f" (about {left / 60:.0f} min left)" if left > 60 and all(times[k] for k, _, _ in todo[i:]) else ""), flush=True)
        b.tidy(kind, name)
    if a.keep:
        b.run([sys.executable, os.path.join(HERE, "texture_index.py")], os.path.join(work, "batch_output/Logs/texture_index.log"))
        b.run([sys.executable, os.path.join(HERE, "dds_cache.py")], os.path.join(work, "batch_output/Logs/dds_cache.log"))
    elif not bad and not a.work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Done: {len(todo) - len(bad)} made" + (f", {len(bad)} didn't work: {', '.join(bad)}" if bad else ""))
    sys.exit(bool(bad))


def told_to_stop(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):         # the studio's Stop button, Ctrl+C (ignored by default when started in the background)
        signal.signal(sig, told_to_stop)
    try:
        main()
    except KeyboardInterrupt:
        stop("Stopped. Run it again to go on with the next one.")
