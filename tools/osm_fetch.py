"""OpenStreetMap around a track (via the Overpass API): buildings (with height /
levels / roof tags), forests and woods, tree rows and single trees, water.
Saved raw to models/terrain/osm/<track>.json (OSM data (c) OpenStreetMap
contributors, ODbL).

python3 tools/osm_fetch.py Spa_2023 [radius_m]
"""
import json
import time, math, os, sys, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
track = sys.argv[1]
R = float(sys.argv[2]) if len(sys.argv) > 2 else 7000.0
geo = json.load(open(os.path.join(MODELS, "terrain", f"{track}.georef.json")))
lat0, lon0 = geo["lat0"], geo["lon0"]
# georef origin is the track model's (0,0); centre the box on the model
dlat, dlon = R / geo["ky"], R / geo["kx"]
s, n = lat0 - dlat + geo["ty"] / geo["ky"], lat0 + dlat + geo["ty"] / geo["ky"]
w, e = lon0 - dlon + geo["tx"] / geo["kx"], lon0 + dlon + geo["tx"] / geo["kx"]
bb = f"{s:.5f},{w:.5f},{n:.5f},{e:.5f}"
q = f"""[out:json][timeout:180];
(
  way["building"]({bb});
  relation["building"]({bb});
  way["landuse"~"^(forest|orchard)$"]({bb});
  relation["landuse"="forest"]({bb});
  way["natural"~"^(wood|scrub|tree_row|water)$"]({bb});
  relation["natural"~"^(wood|water)$"]({bb});
  node["natural"="tree"]({bb});
);
out geom tags;"""
ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
d = None
for attempt in range(8):
    url = ENDPOINTS[attempt % len(ENDPOINTS)]
    try:
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "lmu-replay-studio (personal replay renderer)"})
        d = json.load(urllib.request.urlopen(req, timeout=300))
        break
    except Exception as ex:  # noqa: BLE001  (busy servers answer 429 / 502 / 504)
        print(f"  overpass {url}: {ex}", flush=True)
        time.sleep(20 + 20 * attempt)
if d is None:
    raise SystemExit("overpass: no server answered")
os.makedirs(os.path.join(MODELS, "terrain", "osm"), exist_ok=True)
out = os.path.join(MODELS, "terrain", "osm", f"{track}.json")
json.dump(d, open(out, "w"))
el = d["elements"]


def has(t, k, v=None):
    return k in t and (v is None or t[k] in v)


tags = [x.get("tags", {}) for x in el]
b = [t for t in tags if "building" in t]
print(f"{track}: box {bb}, {len(el)} elements -> {os.path.getsize(out) / 1e6:.1f} MB")
print(f"  buildings {len(b)} (with height {sum('height' in t for t in b)}, levels {sum('building:levels' in t for t in b)}, roof shape {sum('roof:shape' in t for t in b)})")
print(f"  forest/wood areas {sum(has(t, 'landuse', ('forest',)) or has(t, 'natural', ('wood',)) for t in tags)}, "
      f"scrub {sum(has(t, 'natural', ('scrub',)) for t in tags)}, tree rows {sum(has(t, 'natural', ('tree_row',)) for t in tags)}, "
      f"single trees {sum(has(t, 'natural', ('tree',)) for t in tags)}, water {sum(has(t, 'natural', ('water',)) for t in tags)}")
lt = {}
for t in tags:
    if "leaf_type" in t:
        lt[t["leaf_type"]] = lt.get(t["leaf_type"], 0) + 1
print("  forest leaf_type tags:", lt)
