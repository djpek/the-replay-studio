"""The second texture layout (UV_B) of a track's materials, which the converted models lost: from the game's own meshes
(extracted to a folder) -> models/lmu/tracks/<track>.uvb.npz with, per material, points (game x y z), first layout and second.
python3 tools/track_uv_b.py LongBeach_2026 <folder with .gmt files> CWALL_BARRIER CWALL_BARRIERB"""
import glob, os, sys
import numpy as np
import places
sys.path.insert(0, os.path.join(places.assets(), "batch_pipeline"))
import gmt_meta as G

track, src, want = sys.argv[1], sys.argv[2], {w.upper() for w in sys.argv[3:]}
out = {}
for f in sorted(glob.glob(src + "/**/*.gmt", recursive=True) + glob.glob(src + "/**/*.GMT", recursive=True)):
    d = open(f, "rb").read()
    if f[:-4].lower().endswith("_col") or not any(w.encode() in d.upper() for w in want):      # (_col: only for contact)
        continue
    loc = G.locate(d)
    if not loc:
        print("can't read", f); continue
    names = G.materials(d, loc["mc"])[0]
    mat = {s["index"]: names[s["material_index"]].upper() for s in G.submeshes(d, loc) if s["material_index"] < len(names)}
    F = np.frombuffer(d, dtype=np.dtype([("v", "<u2", 3), ("f", "<u2"), ("m", "<u4"), ("r", "V20")]), count=loc["fc"], offset=loc["fstart"])
    V = np.frombuffer(d, np.uint8, loc["vc"] * loc["stride"], loc["vstart"]).reshape(loc["vc"], loc["stride"])
    at = lambda o, n: V[:, o:o + 4 * n].copy().view("<f4").reshape(-1, n)
    for m, name in mat.items():
        if name in want:
            i = np.unique(F["v"][F["m"] == m])
            if len(i):
                out.setdefault(name, []).append(np.c_[at(0, 3), at(64, 2), at(72, 2)][i])
                print(os.path.basename(f), name, len(i), "at", np.frombuffer(d, "<f4", 3, 0x114), "uvB", out[name][-1][:, 5:].min(0), out[name][-1][:, 5:].max(0))
out = {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}
print({k: v.shape for k, v in out.items()})
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "tracks", f"{track}.uvb.npz"), **out)
