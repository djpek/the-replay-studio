"""The wind tunnel runs of the cars (~/claude-tools/all-cars-wind/Sims) -> models/lmu/wind/<car>__<model>/ for the dust, smoke
and sparks: air (half floats, opened straight off the disk), the way out of the body for anything that ends up in it,
the height of the floor, and where each end of the car scrapes the road first.
wind_import.py [SIMS_DIR]"""
import json, os, sys
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

SIMS = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/claude-tools/all-cars-wind/Sims")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "wind")


def stl(p):
    raw = np.fromfile(p, np.uint8)
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    return np.frombuffer(raw[84:84 + 50 * n], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(np.float64)


for name in sorted(os.listdir(SIMS)):
    d, o = os.path.join(SIMS, name), os.path.join(OUT, name)
    if not os.path.exists(d + "/u_rms.npy") or (os.path.exists(o + "/info.json") and os.path.getmtime(o + "/info.json") > os.path.getmtime(d + "/u_rms.npy") and '"pitch"' in open(o + "/info.json").read()):
        continue
    os.makedirs(o, exist_ok=True)
    j = json.load(open(d + "/field.json"))
    u = np.load(d + "/u_mean.npy", mmap_mode="r")
    solid = (u[..., 0] == 0) & (u[..., 1] == 0) & (u[..., 2] == 0)
    if not os.path.exists(o + "/r.npy"):
        np.save(o + "/u.npy", np.asarray(u, np.float16))
        np.save(o + "/r.npy", np.asarray(np.load(d + "/u_rms.npy", mmap_mode="r"), np.float16))
    h, org = j["spacing_m"], np.array(j["origin_m"])
    solid[0] = False                                       # (the road's own layer)
    # closed-off rooms (the cabin, the engine bay) count as body: nothing blows in there
    lab, _ = label(~binary_dilation(solid, iterations=2))
    out = binary_dilation(lab == lab[-2, 2, 2], iterations=3)
    under = np.arange(solid.shape[0])[:, None, None] < np.where(solid.any(0), solid.argmax(0), 0)[None]
    solid = solid | ~(out | under)
    solid[0] = False
    # nearest free cell from every cell of the body, as steps along z, y, x
    ix = distance_transform_edt(solid, return_distances=False, return_indices=True)
    way = np.stack([ix[a] - np.arange(solid.shape[a]).reshape([-1 if b == a else 1 for b in range(3)]) for a in range(3)], -1)
    np.save(o + "/way.npy", np.clip(way, -127, 127).astype(np.int8))
    low = np.where(solid.any(0), solid.argmax(0), 255).astype(np.uint8)       # first body cell above the road, per column
    np.save(o + "/floor.npy", low)
    # scraping points: flat downward metal, the lowest of the front, the middle and the rear
    t = stl(d + "/body.stl")
    c, nn = t.mean(1), np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ar = np.linalg.norm(nn, axis=1) / 2
    flat = (np.abs(nn[:, 2]) / (2 * ar + 1e-12) > 0.85) & (np.abs(c[:, 0]) < 0.9) & (c[:, 2] < 0.2)
    wb = j["wheelbase_m"]
    pts = {}
    for end, (a, b) in {"front": (-wb / 2 - 1.0, -wb / 2 + 0.55), "middle": (-wb / 2 + 0.55, wb / 2 - 0.5), "rear": (wb / 2 - 0.5, wb / 2 + 0.7)}.items():
        k = np.flatnonzero(flat & (c[:, 1] > a) & (c[:, 1] < b))
        k = k[np.argsort(c[k, 2])]
        cum = np.cumsum(ar[k])
        if not len(k) or cum[-1] < 0.01:
            pts[end] = []
            continue
        z0 = c[k[np.searchsorted(cum, 0.004)], 2]           # (the first 40 cm2: not one stray screw)
        q = k[c[k, 2] < z0 + 0.006]
        rng = np.random.default_rng(1)
        q = rng.choice(q, min(60, len(q)), replace=len(q) < 60, p=ar[q] / ar[q].sum())
        pts[end] = np.round(c[q], 3).tolist()
    json.dump({"origin": org.tolist(), "h": h, "speed": j["speed_m_s"], "axle_shift": j["axle_shift_y_m"], "lift": j["lift_m"], "pitch": j["pitch_deg"], "wheelbase": wb,
               "y_range": j["y_range"], "scrape": pts}, open(o + "/info.json", "w"))
    print(name, "body cells", int(solid.sum()), {k: (len(v), round(min(p[2] for p in v), 3), round(float(np.mean([p[1] for p in v])), 2)) if v else None for k, v in pts.items()}, flush=True)
