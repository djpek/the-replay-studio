#!/usr/bin/env python3
"""The small kit tools/build_models.py needs to make the cars and tracks on another PC from the game installed there. Run it on
the PC that has everything already, put the folder on a USB stick, use it on your other PC.

  python3 tools/make_kit.py DEST [--renders]      --renders: also the ground, plants and land that Blender renders use

In it: the conversion scripts out of lmu-analysis (with this PC's folders taken out), the pictures cars and tracks borrow from
each other, and what isn't in the game's files at all: trees, sounds, camera and light tables. It holds parts of the game and
the reader for its files, so it's for your own PCs: not for GitHub, not to hand out."""
import collections, glob, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import places  # noqa: E402

A = places.assets()
OUT = os.path.join(A, "batch_output")
RUN8 = os.path.join(A, "mas_extractor/test_results/car_mas/run_008")
SCRIPTS = ["run_extract", "inventory", "validate_files", "resolve_vehicle", "gmt_meta", "uv_match", "textures", "car_lights", "blender_build",
           "blender_validate", "build_bases", "build_vehicle"]
ENV = '__import__("os").environ'
SWAP = [('Path("/home/dj-vryt/lmu-analysis/batch_output")', f'Path({ENV}["LMU_ASSETS"], "batch_output")'),
        ('HOME = Path("/home/dj-vryt")', f'KIT = Path({ENV}["LMU_KIT"])'),
        ('HOME / ".steam/debian-installation/steamapps/common/Le Mans Ultimate/Installed"', f'Path({ENV}["LMU_DIR"], "Installed")'),
        ('Path("/home/dj-vryt/.steam/debian-installation/steamapps/common/Le Mans Ultimate/Installed")', f'Path({ENV}["LMU_DIR"], "Installed")'),
        ('HOME / "lmu-analysis/batch_output"', f'Path({ENV}["LMU_ASSETS"], "batch_output")'),
        ('HOME / "lmu-analysis/mas_extractor/mas_extract_protected.py"', 'KIT / "reader/mas_extract_protected.py"'),
        ('HOME / "lmu-analysis/export/mas_deep/mas_transform_report.txt"', 'KIT / "reader/mas_transform_report.txt"'),
        ('HOME / "Downloads/MAS2Extract-master"', 'KIT / "reader"'),
        ('"/home/dj-vryt/lmu-analysis/mas_extractor/test_results/car_mas/run_005/conversion/vendor"', f'{ENV}["LMU_KIT"] + "/vendor"'),
        ("sys.path.insert(0, os.path.abspath('mas_extractor/test_results/car_mas/run_005/conversion/vendor'))",
         "sys.path.insert(0, os.environ['LMU_KIT'] + '/vendor'); sys.path.append(os.environ.get('LMU_PYSITE') or ''); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))"),
        # pictures the game plays as a little film are X00, X01, ...: newer versions of a car leave the plain X out
        ("""        if not cands:
            return None
        if prefer_dir is not None:""", """        if not cands:
            stem, dot, ext = name.lower().rpartition(".") if "." in name[-5:] else (name.lower(), "", "")
            cands = [p for p in self.stem_index.get(stem + "00", []) if p.suffix.lower() in (".dds", ".tga", ".png", ".bmp")]
        if not cands:
            return None
        if prefer_dir is not None:"""),
        # glowing lamps: newer Blenders only export a picture and a glow that are plugged in directly
        ("bpy.ops.export_scene.gltf(filepath=OUT_GLB,", """lamps = [m for m in bpy.data.materials if m.get("lmu_glow")]
for m in lamps:
    bs = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = next((n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"), None)
    for l in [l for l in m.node_tree.links if l.to_socket in (bs.inputs["Emission Strength"], bs.inputs["Alpha"], bs.inputs["Base Color"])]:
        m.node_tree.links.remove(l)
    bs.inputs["Emission Strength"].default_value = 1.0
    if tex:
        m.node_tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
        m.node_tree.links.new(tex.outputs["Alpha"], bs.inputs["Alpha"])
bpy.ops.export_scene.gltf(filepath=OUT_GLB,"""),
        ('if r.get("status") == "error"])', 'if r.get("status") == "error"] + [{"car_lights": report[k]} for k in ("car_lights_error",) if k in report])'),
        # the whole Blender scene of a track is only for renders: without it, 4 GB less memory
        ("""bpy.ops.file.pack_all()
for im in bpy.data.images:
    if im.source=='FILE' and not im.packed_file: errors.append({'image':im.name,'error':'not packed'})
bpy.ops.wm.save_as_mainfile(filepath=str(BLEND.resolve()))""", """if os.environ.get('LMU_KEEP'):
    bpy.ops.file.pack_all()
    for im in bpy.data.images:
        if im.source=='FILE' and not im.packed_file: errors.append({'image':im.name,'error':'not packed'})
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND.resolve()))"""),
        ('["blender", "-b"', f'[{ENV}.get("BLENDER", "blender"), "-b"')]
# The importer reads triangles from the collision list, whose point numbers stop at 65535: bigger parts (a Cadillac's chassis,
# Fuji's fences) got stray triangles metres long. The list the game draws from counts from each piece's own first point.
BIG = ("""        res = _build_exact(data, bbox, vstart, 96, vc, fstart, fc, 'S (stream)')
        if res is not None:
            return res
""", """        res = _build_exact(data, bbox, vstart, 96, vc, fstart, fc, 'S (stream)')
        if res is not None:
            if vc > 65535:
                recs = [struct.unpack_from('<10I', data, STREAM_HEADER_END + skip + i * STREAM_MESH_SIZE) for i in range(mc)]
                if sum(r[1] for r in recs) != vc or sum(r[3] for r in recs) != fc * 3:
                    raise ValueError('a part with %d points whose pieces do not add up' % vc)
                at, tris, subs = vstart + vc * 96, [], []
                for i, r in enumerate(recs):
                    ix = struct.unpack_from('<%dH' % r[3], data, at + r[8] * 2)
                    tris += [(ix[k] + r[6], ix[k + 1] + r[6], ix[k + 2] + r[6]) for k in range(0, r[3], 3)]
                    subs += [i] * (r[3] // 3)
                if max(map(max, tris)) >= vc:
                    raise ValueError('a part with %d points has triangles past its end' % vc)
                res['triangles'], res['mesh_indices'] = tris, subs
            return res
""")
# small and not in the game's files (or slow to work out again)
SMALL = ["models/clouds", "models/hdri", "models/people", "models/textures", "models/pbr/trees", "models/lmu/audio", "models/lmu/dash", "models/lmu/fonts",
         "models/lmu/numbers", "models/lmu/standin", "models/lmu/trackmaps", "models/lmu/tyres", "models/lmu/*.json", "models/lmu/crew.blend",
         "models/lmu/tracks/*.npz", "models/terrain/*.*"]
MADE = {"index.json", "texture_index.json", "render_times.json", "built_here.json"}


def report(f):
    try:
        return json.load(open(f))
    except (OSError, ValueError):
        return {}


def borrowed():
    """{file: (kind, component)} of what cars and tracks take from another car's or track's files."""
    cars, tex, mat = set(), set(), {}
    for f in glob.glob(f"{OUT}/Vehicles/*/Base/*/base_plan.json") + glob.glob(f"{OUT}/Vehicles/*/Reports/plans/*.json"):
        me = f.split("/Vehicles/")[1].split("/")[0]
        for m in report(f).get("materials", {}).values():
            for s, what in [(m.get("json"), m["material"])] + [(st.get("path"), None) for st in m["stages"]]:
                if s and f"/Vehicles/{me}/" not in s:
                    cars.add(s)
                    if what:
                        mat[what.upper()] = s
    for f in glob.glob(f"{RUN8}/full_tracks/*/full_track_integration_report.json"):
        d = report(f)
        for t in d["textures"]:
            if t.get("source") and f"/{d['circuit']}/" not in t["source"]:
                tex.add(os.path.join(A, t["source"]))
        for m in d["materials"]:
            if m.get("material_json") and f"/{d['circuit']}/" not in m["material_json"]:
                mat[m["material"].upper()] = os.path.join(A, m["material_json"])
    return cars | tex | set(mat.values()), mat


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    kit = os.path.abspath(os.path.expanduser(args[0]))
    if os.path.exists(kit) and os.listdir(kit) and not os.path.exists(os.path.join(kit, "kit.json")):
        sys.exit(f"{kit} has other things in it, pick a new folder")
    for d in ("pipeline", "reader", "vendor", "shared", "index", "models"):
        shutil.rmtree(os.path.join(kit, d), ignore_errors=True)
        os.makedirs(os.path.join(kit, d))
    # the scripts, with this PC's folders swapped for the other one's
    src = [f"{A}/batch_pipeline/{s}.py" for s in SCRIPTS] + [f"{RUN8}/pipeline/{s}.py" for s in ("build_full_track_layout", "create_track_manifest")]
    used = collections.Counter()
    for f in src:
        t = open(f).read()
        for a, b in SWAP:
            used[a] += t.count(a)
            t = t.replace(a, b)
        # written for Blender 4.0: newer ones have no shadow_method (whole objects fell out) and forget what blend_method was
        t = re.sub(r"(\w+)\.shadow_method\s*=\s*(['\"]\w+['\"])", r"(setattr(\1, 'shadow_method', \2) if hasattr(\1, 'shadow_method') else None)", t)
        t = re.sub(r"(\w+)\.blend_method\s*=\s*['\"](\w+)['\"]", lambda m: f"{m[0]}; {m[1]}['lmu_alpha'] = {'MASK' if m[2] == 'CLIP' else 'BLEND'!r}", t)
        for at, glb in (("export_yup=True, export_lights=True)", "OUT_GLB"), ("export_image_format='AUTO')", "GLB")):
            t = t.replace(at, at + f"\nimport glb_alpha; glb_alpha.fix({glb}, {{m.name: m.get('lmu_alpha') for m in bpy.data.materials}}, [m.name for m in bpy.data.materials if m.get('lmu_glow')])")
        code = "\n".join(line for line in t.splitlines() if not line.lstrip().startswith("#"))
        if "/home/" in code or re.search(r"\bHOME\b", code):
            sys.exit(f"{f} still has a folder of this PC in it")
        open(os.path.join(kit, "pipeline", os.path.basename(f)), "w").write(t)
    gone = [a for a, _ in SWAP if not used[a]]
    if gone:
        sys.exit(f"the scripts in lmu-analysis changed, not found any more: {gone}")
    shutil.copy2(f"{HERE}/glb_alpha.py", f"{kit}/pipeline")
    shutil.copy2(f"{A}/mas_extractor/mas_extract_protected.py", f"{kit}/reader")
    shutil.copy2(f"{A}/export/mas_deep/mas_transform_report.txt", f"{kit}/reader")
    shutil.copy2(os.path.expanduser("~/Downloads/MAS2Extract-master/mas2extract.py"), f"{kit}/reader")
    shutil.copytree(f"{A}/mas_extractor/test_results/car_mas/run_005/conversion/vendor/rfactor2_gmt_importer", f"{kit}/vendor/rfactor2_gmt_importer",
                    ignore=shutil.ignore_patterns("__pycache__"))
    f = f"{kit}/vendor/rfactor2_gmt_importer/__init__.py"
    t = open(f).read()
    if t.count(BIG[0]) != 1:
        sys.exit("the mesh importer in lmu-analysis changed: the fix for parts over 65535 points doesn't fit any more")
    open(f, "w").write(t.replace(*BIG))
    print("scripts done", flush=True)

    files, mat = borrowed()
    rel = lambda p: p.split("/batch_output/")[1]        # noqa: E731
    want = collections.defaultdict(set)
    for p in files:
        to = os.path.join(kit, "shared", rel(p))
        if os.path.exists(p):
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copy2(p, to)
        else:                                           # cleaned up since: out of the game again
            comp, arch = rel(p).split("/")[1], rel(p).split("/")[3].split("__", 1)[1]
            want[comp, arch].add(rel(p))
    tmp_root = "/dev/shm" if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free > 6e9 else None
    lost = []
    for n, ((comp, arch), rels) in enumerate(sorted(want.items()), 1):
        mas = sorted(glob.glob(os.path.join(places.game(), "Installed/*", comp, "*", arch + ".mas")))
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            if mas:
                subprocess.run(["nice", "-n", "15", sys.executable, "-I", f"{kit}/reader/mas_extract_protected.py", mas[-1], "--out", tmp + "/x", "--table-report",
                                f"{kit}/reader/mas_transform_report.txt"], capture_output=True)
            got = {os.path.basename(f).lower(): f for f in glob.glob(tmp + "/x/extracted/**/*", recursive=True) if os.path.isfile(f)}
            for r in rels:
                f = got.get(os.path.basename(r).lower())
                if f is None:
                    lost.append(r)
                    continue
                to = os.path.join(kit, "shared", r)
                os.makedirs(os.path.dirname(to), exist_ok=True)
                shutil.copy2(f, to)
        print(f"[{n}/{len(want)}] {comp} {arch}: {len(rels)} files", flush=True)
    if lost:
        print(f"{len(lost)} not in the game any more: {lost[:5]}")

    # the lists the builders look names up in, with only what's really borrowed
    here = {rel(p) for p in files if os.path.exists(os.path.join(kit, "shared", rel(p)))}
    at = lambda r: "@SHARED@/" + r                      # noqa: E731
    ga = f"{OUT}/Global_Assets"
    names, locs, mats = {}, {}, {}
    full = {k: json.load(open(f"{ga}/{k}.json")) for k in ("global_name_index", "location_texture_index", "global_material_index")}
    for r in here:
        n, stem = os.path.basename(r).lower(), os.path.splitext(os.path.basename(r))[0].lower()
        for idx, key, out in ((full["global_name_index"], n, names), (full["location_texture_index"], stem, locs)):
            if key in idx and len(idx[key]["sha256"]) == 1:
                out[key] = {**idx[key], "paths": [at(r)]}
    for m, p in mat.items():
        for key in (m, m + "_000"):
            if key in full["global_material_index"] and rel(p) in here:
                mats[key] = [{**e, "path": at(rel(p))} for e in full["global_material_index"][key]]
    for k, d in (("global_name_index", names), ("location_texture_index", locs), ("global_material_index", mats)):
        json.dump(d, open(f"{kit}/index/{k}.json", "w"))

    small = SMALL + (["models/pbr", "models/lmu/wind"] if "--renders" in args + sys.argv else [])
    for pat in small:
        for f in glob.glob(os.path.join(REPO, pat)):
            if os.path.basename(f) in MADE:
                continue
            to = os.path.join(kit, os.path.relpath(f, REPO))
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copytree(f, to, dirs_exist_ok=True) if os.path.isdir(f) else shutil.copy2(f, to)
    layouts = {t["location"]: t["layout"] for t in report(f"{RUN8}/pipeline/track_layout_manifest.json").get("tracks", [])}
    json.dump({"version": 1, "layouts": layouts, "renders": "--renders" in sys.argv}, open(f"{kit}/kit.json", "w"), indent=1)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(kit) for f in fs)
    print(f"kit: {kit}, {size / 1e9:.2f} GB, {len(here)} borrowed files\nOn the other PC: python3 tools/build_models.py --kit /path/to/{os.path.basename(kit)}")


if __name__ == "__main__":
    main()
