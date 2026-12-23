"""Every installed LMU track's material list (names, colour picture, multiply picture, tint, tiling) ->
~/lmu-replay-studio/models/lmu/track_materials.json. Reads the game, writes only here."""
import glob, json, os, shutil, subprocess, sys
H = os.path.expanduser("~")
LOC = H + "/.steam/debian-installation/steamapps/common/Le Mans Ultimate/Installed/Locations"
EX = H + "/lmu-analysis/mas_extractor/mas_extract_protected.py"
TMP = H + "/claude-tools/track_mats"
out = {}
for t in sorted(os.listdir(LOC)):
    d = {}
    for mas in sorted(glob.glob(f"{LOC}/{t}/*/*.mas")):          # versions in order, newer ones win
        if not os.path.basename(mas).lower().startswith(("assetsmat", "shared")) or os.path.getsize(mas) > 5e6:
            continue
        o = f"{TMP}/{t}/{os.path.basename(os.path.dirname(mas))}_{os.path.basename(mas)[:-4]}"
        if not os.path.isdir(o):
            subprocess.run([sys.executable, EX, mas, "--out", o], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for f in glob.glob(o + "/**/*.json", recursive=True):
            try:
                j = json.load(open(f))
                tx = {x["Name"].lower(): x.get("Texture") for x in j.get("textures") or [] if x.get("Texture")}
            except Exception:
                continue
            if "shader" not in j:
                continue
            cb = (j.get("parameters") or {}).get("cbParameters") or {}
            pp = j.get("preprocessorFlags") or {}
            d[os.path.basename(f)[:-5].upper()] = {
                "shader": j.get("shader"), "albedo": tx.get("albedomap"), "detail": tx.get("detailmap"),
                "detail_mode": pp.get("DETAILALBEDO"), "tint": ((cb.get("Material_Adjust") or {}).get("AlbedoTint") or [1, 1, 1])[:3],
                "uv": (cb.get("UV_Scale") or {}).get("Albedo") or [1, 1], "all": tx}
    out[t] = d
    print(t, len(d), "materials", flush=True)
json.dump(out, open(H + "/lmu-replay-studio/models/lmu/track_materials.json", "w"))
