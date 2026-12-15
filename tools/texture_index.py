"""Index of every LMU texture extracted on this PC, for track materials that
came through without theirs (shared trackside props - parked cars, trucks,
tents, the TV cameraman, flags... - live in LMU's common packs, not in each
track's own files, so a track build can miss them).

Writes models/lmu/texture_index.json: { family: { kind: path } }, where
family is the texture's name without hash / map suffix, lower case
("veh_truck_eu_01") and kind is alb / alba / albr / nm / aos / mr / em.
Converted PNGs (from any track build) win over raw DDS.

python3 tools/texture_index.py
"""
import json, os, re, sys

HOME = os.path.expanduser("~")
ROOTS = [
    f"{HOME}/lmu-analysis/mas_extractor/test_results/car_mas/run_008",        # converted track builds (png)
    f"{HOME}/lmu-analysis/analysis/sky_audit_2026-11-26/core_all_runtime_capture_2026-11-26/all_core_remaining/Locations",  # Commonmaps (dds)
    f"{HOME}/lmu-analysis/batch_output/Locations",                             # raw track packs (dds)
]
KINDS = ("alba", "albr", "alb", "nm", "aos", "mr", "em", "mu", "dc", "dca")
PAT = re.compile(r"^(?P<fam>.+?)_(?P<kind>" + "|".join(KINDS) + r")(?:_[a-z0-9]+)?(?:__[0-9a-f]{10})?(?:_nmgl|_mrgltf)?$", re.I)


def family(stem):
    m = PAT.match(stem)
    if not m:
        return None, None
    return m.group("fam").lower(), m.group("kind").lower()


def build():
    idx = {}
    for root in ROOTS:
        for dp, dn, fn in os.walk(root):
            if "_superseded" in dp:
                continue
            for f in fn:
                ext = f.rsplit(".", 1)[-1].lower()
                if ext not in ("png", "dds"):
                    continue
                fam, kind = family(f.rsplit(".", 1)[0])
                if not fam:
                    continue
                cur = idx.setdefault(fam, {}).get(kind)
                p = os.path.join(dp, f)
                # a converted png beats a dds
                if cur is None or (cur.lower().endswith(".dds") and ext == "png"):
                    idx[fam][kind] = p
    return idx


if __name__ == "__main__":
    idx = build()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "texture_index.json")
    json.dump(idx, open(out, "w"), indent=0, sort_keys=True)
    print(f"{len(idx)} texture families -> {os.path.normpath(out)}")
    for k in sys.argv[1:]:
        print(k, idx.get(k.lower()))
