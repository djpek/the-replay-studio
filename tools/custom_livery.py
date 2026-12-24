#!/usr/bin/env python3
"""Custom (player) liveries for the studio.

  tools/custom_livery.py cache <VEH> <UID> <NAME> [<VEH> <UID> <NAME> ...]
      Replay cars: extract UserData/CustomLiveryCache/<UID>.mas (if present) and
      build CUSTOM_<UID>.
  tools/custom_livery.py import <file.mas|.xcf|.dds|.png|.jpg> <VEH> [name]
      .xcf (GIMP, LMU paint template layout): the visible layers become the
      paint, the "Region" group the material regions, "* Stickers" groups the
      stickers; the UVW / wiremesh and "Disable for export" layers are left out.
      Import a livery file for a car (VEH = any of that car's veh ids, e.g.
      397_24_BMW). Prints the new livery key.
  tools/custom_livery.py sharpen [UID ...]
      Liveries stored at half size by an older version: read again at full size
      (those whose .mas / image is still there). Materials chosen since stay.
  tools/custom_livery.py list
      JSON list of custom liveries.

Each livery lands in models/lmu/custom/<uid>/:
  livery.json   game-format livery for Blender (the car's player livery with the
                painted materials swapped for the custom textures)
  meta.json     {veh, uid, name, source}
  *.png         full-size textures (4096 px max: what the game's livery editor makes)
and a live-view copy in models/lmu/liveries/CUSTOM_<uid>/ (prep_lmu make_livery).
The cache .mas files are only read.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_lmu  # noqa: E402

CUSTOM = os.path.join(prep_lmu.OUT, "custom")
CACHE = os.path.expanduser(os.environ.get(
    "LMU_LIVERY_CACHE",
    "~/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/CustomLiveryCache"))
MAS = os.path.join(prep_lmu.LMU, "mas_extractor")
FULL_MAX = 4096


REGIONS = ("Red", "Green", "Blue", "Black", "White")
# every material LMU's livery editor offers, seen in the livery cache
MATERIALS = (
    "basePaintDefault", "basePaintMatte", "carPaint", "carPaintMetallicSoft", "carPaintMetallicMedium",
    "carPaintMetallicShinySoft", "carPaintMetallicShinyStrong", "carPaintMetallicFlakesMedium",
    "carPaintMetallicShinyFlakesSoft", "carPaintMetallicShinyFlakesMedium", "carPaintMetallicShinyFlakesStrong",
    "vinylWrapMatte", "vinylWrapMedium", "vinylWrapMediumStrong", "vinylWrapShiny",
    "vinylHeavyMatte", "vinylHeavyStrongMatte", "vinylHeavyMedium", "vinylHeavyShiny",
    "carbonFibreShinyMedium", "chrome", "chromeMatte",
)
DEFAULT_MATERIALS = {r: "carPaint" for r in REGIONS}


def finish_of(name):
    """(roughness, metallic, clear coat) for an LMU livery material name."""
    n = name.lower()
    if "chrome" in n:
        return (0.32 if "matte" in n else 0.06), 1.0, 0.0
    rough = 0.28
    if "strongmatte" in n:
        rough = 0.85
    elif "matte" in n:
        rough = 0.72
    elif "mediumstrong" in n:
        rough = 0.38
    elif "medium" in n:
        rough = 0.45
    elif "shiny" in n:
        rough = 0.16
    metal = 0.0
    if "metallic" in n:
        metal = 0.85 if "strong" in n else 0.7
        if "flakes" in n:
            rough = min(rough + 0.05, 0.6)
    coat = 0.0
    if n.startswith("carpaint") or n.startswith("basepaint") and "matte" not in n:
        coat = 1.0
    if "carbon" in n:
        rough, coat = 0.3, 1.0
    if n.startswith("vinyl") and "shiny" in n:
        coat = 0.4
    return rough, metal, coat


def region_masks(img):
    """RGB region image (float 0..1) -> dict region -> mask (sums to ~1)."""
    import numpy as np
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    return {
        "White": mn,
        "Black": 1 - mx,
        "Red": np.clip(r - np.maximum(g, b), 0, 1),
        "Green": np.clip(g - np.maximum(r, b), 0, 1),
        "Blue": np.clip(b - np.maximum(r, g), 0, 1),
    }


def write_finish(uid):
    """Bake the region map + chosen materials into finish maps:
    custom/<uid>/finish.png (R roughness, G metallic, B coat) for Blender and
    liveries/CUSTOM_<uid>/metal_rough.png (G roughness, B metallic, glTF) for the studio."""
    import numpy as np
    d = os.path.join(CUSTOM, uid)
    meta_p = os.path.join(d, "meta.json")
    meta = json.load(open(meta_p))
    reg = meta.get("region")
    if not reg or not os.path.exists(os.path.join(d, reg)):
        return False
    mats = {**DEFAULT_MATERIALS, **(meta.get("materials") or {})}
    im = np.asarray(Image.open(os.path.join(d, reg)).convert("RGB").resize((2048, 2048)), dtype=np.float32) / 255
    masks = region_masks(im)
    tot = sum(masks.values())
    out = np.zeros(im.shape[:2] + (3,), np.float32)
    for k, m in masks.items():
        out += (m / np.maximum(tot, 1e-4))[..., None] * np.array(finish_of(mats[k]), np.float32)
    rgb = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(os.path.join(d, "finish.png"))
    live = os.path.join(prep_lmu.OUT, "liveries", "CUSTOM_" + uid)
    if os.path.isdir(live):
        mr = np.zeros_like(rgb)
        mr[..., 0] = 255
        mr[..., 1] = rgb[..., 0]
        mr[..., 2] = rgb[..., 1]
        Image.fromarray(mr).resize((512, 512)).save(os.path.join(live, "metal_rough.png"))
        lj = os.path.join(live, "livery.json")
        j = json.load(open(lj))
        j.setdefault("materials", {}).setdefault("WCCARBODY", {})["metal_rough"] = "metal_rough.png"
        json.dump(j, open(lj, "w"), indent=0)
    apply_carbon(uid, d, mats, masks, tot)
    meta["materials"] = mats
    json.dump(meta, open(meta_p, "w"), indent=1)
    return True


CARBON_TOW_PX = 6   # one carbon tow at 2048 px across the body texture (~1.5 cm)


def apply_carbon(uid, d, mats, masks, tot):
    """Carbon regions show bare carbon weave, not the paint underneath: in
    LMU's livery editor a carbon region replaces the colour (text cut out of
    the carbon shows the paint below). Composites the weave into the body
    texture where the region map says carbon (custom/<uid>/wccarbody.png for
    Blender, liveries/CUSTOM_<uid>/wccarbody.* for the studio). The original
    paint is kept as wccarbody_paint.png so this can be redone."""
    import numpy as np
    carbon = [k for k, v in mats.items() if "carbon" in v.lower()]
    paint_p = os.path.join(d, "wccarbody_paint.png")
    body_p = os.path.join(d, "wccarbody.png")
    if not os.path.exists(body_p):
        return
    if not os.path.exists(paint_p):
        shutil.copyfile(body_p, paint_p)
    paint = Image.open(paint_p).convert("RGB")
    W, H = paint.size
    if not carbon:
        paint.save(body_p)
        mask = None
    else:
        m = sum(masks[k] for k in carbon) / np.maximum(tot, 1e-4)
        mask = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
        tile = Image.open(os.path.join(prep_lmu.OUT, "standin", "carbon_alb.png")).convert("RGB")
        ts = max(8, int(round(CARBON_TOW_PX * 8 * W / 2048)))   # 8 tows per standin tile
        tile = tile.resize((ts, ts), Image.LANCZOS)
        # the stand-in tile is a mid grey for tinting; bare clear-coated carbon
        # is near black (sRGB ~0.12) with the weave just showing
        t = np.asarray(tile, np.float32) / 255
        t = np.clip(0.035 + (t - t.mean()) * 0.10 + t.mean() * 0.08, 0, 1)
        tile = Image.fromarray((t * 255).astype(np.uint8))
        weave = Image.new("RGB", (W, H))
        for y in range(0, H, ts):
            for x in range(0, W, ts):
                weave.paste(tile, (x, y))
        Image.composite(weave, paint, mask).save(body_p)
    live = os.path.join(prep_lmu.OUT, "liveries", "CUSTOM_" + uid)
    if os.path.isdir(live):
        for f in os.listdir(live):
            if f.lower().startswith("wccarbody.") and not f.lower().endswith(".ktx2"):
                lp = os.path.join(live, f)
                size = Image.open(lp).size
                out = Image.open(body_p).convert("RGB").resize(size, Image.LANCZOS)
                if f.lower().endswith(".png"):
                    out.save(lp)
                else:
                    out.save(lp, "JPEG", quality=90)
    print(f"{uid}: carbon in {', '.join(carbon) or 'no'} region(s)", flush=True)


def extract_mas(path, out):
    """Unpack a livery .mas into out. Wrapped archives go through
    mas_extract_protected.py; the cache's plain LMU100 archives through the
    64-bit index reader (the protected reader rejects them)."""
    for script in ("mas_extract_protected.py", "mas_extract_inner64.py"):
        shutil.rmtree(out, ignore_errors=True)
        r = subprocess.run([sys.executable, os.path.join(MAS, script), path, "--out", out],
                           cwd=MAS, capture_output=True, text=True)
        files = [f for f in os.listdir(out)] if os.path.isdir(out) else []
        if r.returncode == 0 and any(f.lower().endswith((".dds", ".json")) for f in files):
            return out
    raise RuntimeError(f"could not extract {path}")


def find_ci(d, name):
    low = name.lower()
    for f in os.listdir(d):
        if f.lower() == low:
            return os.path.join(d, f)
    return None


def save_tex(src, dst_dir, stem):
    im = Image.open(src)
    im.load()
    if max(im.size) > FULL_MAX:
        k = FULL_MAX / max(im.size)
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    dst = os.path.join(dst_dir, stem + ".png")
    im.convert("RGB").save(dst, "PNG")
    return dst


def build(uid, veh, name, source, textures):
    """textures: material (e.g. WCCARBODY) -> image path."""
    idx = json.load(open(os.path.join(prep_lmu.OUT, "index.json")))
    e = idx["vehicles"].get(veh.upper())
    if not e:
        raise RuntimeError(f"unknown vehicle {veh}")
    d = os.path.join(CUSTOM, uid)
    os.makedirs(d, exist_ok=True)
    game = json.load(open(e["livery_json"]))
    ldir = os.path.dirname(e["livery_json"])
    mats = game.setdefault("materials", {})
    for m in mats.values():  # absolute paths: the json now lives elsewhere
        for t in (m.get("textures") or {}).values():
            if t.get("file"):
                t["file"] = os.path.join(ldir, t["file"])
    for mat, img in textures.items():
        png = save_tex(img, d, mat.lower())
        key = next((k for k in mats if k.upper() == mat.upper()), mat.upper())
        tex = mats.setdefault(key, {}).setdefault("textures", {})
        tex["base_color"] = {"file": png, "same_as_base": False}
    # a fresh body texture: the carbon pass starts from this paint
    if os.path.exists(os.path.join(d, "wccarbody_paint.png")):
        os.remove(os.path.join(d, "wccarbody_paint.png"))
    lj = os.path.join(d, "livery.json")
    json.dump(game, open(lj, "w"), indent=1)
    json.dump({"veh": veh.upper(), "uid": uid, "name": name, "source": source},
              open(os.path.join(d, "meta.json"), "w"), indent=1)
    prep_lmu.make_livery("CUSTOM_" + uid, {"livery_json": lj, "base": e["base"]})
    return "CUSTOM_" + uid


def from_mas(path, uid, veh, name):
    with tempfile.TemporaryDirectory() as tmp:
        out = extract_mas(path, os.path.join(tmp, "x"))
        cj = find_ci(out, "content.json")
        lm = (json.load(open(cj)).get("LiveryMaterials") if cj else None) or {"WCCARBODY": "custom_paint.dds"}
        tex = {}
        for mat, f in lm.items():
            p = find_ci(out, f)
            if p:
                tex[mat] = p
        if not tex:
            raise RuntimeError(f"{path}: no livery textures inside")
        key = build(uid, veh, name, os.path.abspath(path), tex)
        reg = find_ci(out, "custom_paint_region.dds")
        pj = find_ci(out, "custom_paint.json")
        if reg:
            d = os.path.join(CUSTOM, uid)
            Image.open(reg).convert("RGB").save(os.path.join(d, "region.png"))
            meta = json.load(open(os.path.join(d, "meta.json")))
            meta["region"] = "region.png"
            if pj:
                sel = (json.load(open(pj)).get("meta") or {}).get("selectedMaterial") or {}
                meta["materials"] = {k: v for k, v in sel.items() if k in REGIONS}
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
            write_finish(uid)
        return key


def done(uid):
    return os.path.exists(os.path.join(prep_lmu.OUT, "liveries", "CUSTOM_" + uid, "livery.json"))


def cmd_cache(pairs):
    out = {}
    for veh, uid, name in zip(pairs[0::3], pairs[1::3], pairs[2::3]):
        if not re.fullmatch(r"[0-9a-f]{24}", uid):
            continue
        if done(uid):
            out[uid] = "CUSTOM_" + uid
            continue
        mas = os.path.join(CACHE, uid + ".mas")
        if not os.path.exists(mas):
            print(f"  {veh} {uid}: not in the livery cache", flush=True)
            continue
        try:
            out[uid] = from_mas(mas, uid, veh, name or uid[-6:])
            print(f"  {veh} {uid}: extracted", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"  {veh} {uid}: {ex}", flush=True)
    print(json.dumps(out))


XCF_SKIP = ("uvw", "wire", "disable for export")


def split_xcf(path, out_dir, log=print):
    """GIMP livery -> paint / region / stickers PNGs in out_dir. Returns paths."""
    from xcf import Xcf
    x = Xcf(path)

    def names(l):
        return [p.name.lower() for p in l.parents] + [l.name.lower()]

    skip = lambda l: any(any(k in n for k in XCF_SKIP) for n in names(l))
    region = lambda l: any(n.startswith("region") for n in names(l))
    sticker = lambda l: any("sticker" in n for n in names(l))
    shown = x.shown
    out = {}
    os.makedirs(out_dir, exist_ok=True)
    paint = x.composite(lambda l, _: not skip(l) and not region(l), log=log)
    # the Region group is usually hidden while painting: its layers still count
    x.shown = lambda l: l.visible and all(p.visible or p.name.lower().startswith("region") for p in l.parents)
    reg = x.composite(lambda l, _: region(l) and not skip(l), log=log)
    x.shown = shown
    stk = x.composite(lambda l, _: sticker(l) and not skip(l), log=log)
    for key, arr, mode in (("paint", paint, "RGB"), ("region", reg, "RGB"), ("stickers", stk, "RGBA")):
        if key != "paint" and arr[..., 3].max() == 0:
            continue
        p = os.path.join(out_dir, f"xcf_{key}.png")
        Image.fromarray(arr).convert(mode).save(p)
        out[key] = p
    log(f"  xcf: {', '.join(out)} from {len(x.layers)} layers")
    return out


def cmd_import(path, veh, name=None):
    name = name or os.path.splitext(os.path.basename(path))[0]
    uid = "imp_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
    if path.lower().endswith(".mas"):
        key = from_mas(path, uid, veh, name)
    elif path.lower().endswith(".xcf"):
        d = os.path.join(CUSTOM, uid)
        parts = split_xcf(path, d)
        key = build(uid, veh, name, os.path.abspath(path), {"WCCARBODY": parts["paint"]})
        if "region" in parts:
            meta = json.load(open(os.path.join(d, "meta.json")))
            meta["region"] = os.path.basename(parts["region"])
            meta.setdefault("materials", dict(DEFAULT_MATERIALS))
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
            write_finish(uid)
    else:
        key = build(uid, veh, name, os.path.abspath(path), {"WCCARBODY": path})
    print(key)


def sharpen(uid, again=False):
    d = os.path.join(CUSTOM, uid)
    meta = json.load(open(os.path.join(d, "meta.json")))
    src = meta.get("source") or ""
    if not os.path.exists(src) or uid.startswith("imp_") and not src.lower().endswith(".mas"):
        return None
    with Image.open(os.path.join(d, "wccarbody.png")) as im:
        if max(im.size) >= FULL_MAX and os.path.exists(os.path.join(d, "finish.png")) and Image.open(os.path.join(d, "finish.png")).size[0] >= 2048 and not again:
            return False
    from_mas(src, uid, meta["veh"], meta["name"])
    if meta.get("materials"):
        p = os.path.join(d, "meta.json")
        new = json.load(open(p))
        if new.get("materials") != meta["materials"]:
            new["materials"] = meta["materials"]
            json.dump(new, open(p, "w"), indent=1)
            write_finish(uid)
    return True


def cmd_sharpen(uids):
    from concurrent.futures import ProcessPoolExecutor
    uids = uids or sorted(u for u in os.listdir(CUSTOM) if os.path.exists(os.path.join(CUSTOM, u, "meta.json")))
    n = 0
    with ProcessPoolExecutor(6) as ex:
        jobs = {u: ex.submit(sharpen, u) for u in uids}
        for u, j in jobs.items():
            try:
                n += j.result() is True
            except Exception as e:  # noqa: BLE001
                print(f"  {u}: {type(e).__name__} {e}", flush=True)
    print(f"{n} liveries read again at full size")


def cmd_list():
    out = []
    if os.path.isdir(CUSTOM):
        for uid in sorted(os.listdir(CUSTOM)):
            m = os.path.join(CUSTOM, uid, "meta.json")
            if os.path.exists(m):
                out.append(json.load(open(m)))
    print(json.dumps(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["cache"]:
        cmd_cache(a[1:])
    elif a[:1] == ["import"] and len(a) >= 3:
        cmd_import(*a[1:4])
    elif a[:1] == ["sharpen"]:
        cmd_sharpen(a[1:])
    elif a[:1] == ["list"]:
        cmd_list()
    elif a[:1] == ["finish"] and len(a) >= 2:
        print("CUSTOM_" + a[1] if write_finish(a[1]) else f"{a[1]}: no region map")
    elif a[:1] == ["materials"]:
        print(json.dumps({"regions": REGIONS, "materials": MATERIALS}))
    else:
        print(__doc__)
        sys.exit(1)
