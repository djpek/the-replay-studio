"""Track materials that came out plain white (their picture missing, not wired, or their name cut short in the export),
filled from what the installed game says they are (models/lmu/track_materials.json, made by tools/track_materials.py)."""
import json
import os
import re

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("alb", "alba", "albr", "dc", "dca")


def base(n):
    return re.sub(r"\.\d{3}$", "", n)


def shader(m):
    return next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.use_nodes else None


def entry(name, table):
    """The game's material for a name that may have lost its first 24 letters, or its end."""
    n = base(name).upper()
    if n in table:
        return n
    c = [k for k in table if len(k) > 24 and k[24:] == n] or (len(n) >= 24 and [k for k in table if k[:24] == n[:24]]) or []
    if not c and len(n) >= 6:
        c = [k for k in table if k.endswith(n)]
    return c[0] if len(c) == 1 or (c and len({table[k]["albedo"] for k in c}) == 1) else None


def picture(tex, index):
    """The file of a game texture name (TRACK_ROADA_ALBR), or None."""
    m = re.match(r"(.+)_([a-z]+)$", (tex or "").lower())
    if not m:
        return None
    maps = index.get(m[1]) or {}
    p = maps.get(m[2])
    if not p:
        return None
    if p.lower().endswith(".dds"):
        p = os.path.join(HERE, "..", "models", "lmu", "tex_cache", os.path.splitext(os.path.basename(p))[0] + ".png")
    return p if os.path.exists(p) else None


def blank(img):
    if not img.size[0]:
        return False
    a = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(-1, img.channels)[:, :3]
    return a.mean() > 0.93 and a.std() < 0.08


def times(nt, a, b):
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
    mx.inputs["Factor"].default_value = 1.0
    nt.links.new(a, mx.inputs[6])
    if hasattr(b, "links"):
        nt.links.new(b, mx.inputs[7])
    else:
        mx.inputs[7].default_value = (*b[:3], 1.0)
    return mx.outputs[2]


def unused_pictures(nt):
    # (size last: asking for it reads the whole picture)
    return [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and not any(s.is_linked for s in n.outputs)
            and re.search(r"_(dca?|alba?|albr)__", n.image.name, re.I) and "palette" not in n.image.name.lower()
            and n.image.colorspace_settings.name == "sRGB" and n.image.size[0]]


def fill(objs, track, index):
    """Returns the road materials it made, with the tint to put on them once the ground layers are built."""
    try:
        table = json.load(open(os.path.join(HERE, "..", "models", "lmu", "track_materials.json"))).get(track) or {}
    except Exception:  # noqa: BLE001
        table = {}
    slots = {}
    for o in objs:
        for s in getattr(o, "material_slots", []):
            if s.material and s.material.use_nodes:
                slots.setdefault(s.material, []).append(s)
    by_picture = {}
    for m in slots:
        b = shader(m)
        if b and b.inputs["Base Color"].is_linked:
            n = b.inputs["Base Color"].links[0].from_node
            if n.type == "TEX_IMAGE" and n.image:
                by_picture.setdefault(re.sub(r"__[0-9a-f]+.*$", "", n.image.name).lower(), []).append(m)
    done = {"road": [], "boards": [], "picture": [], "grey": []}
    tints = {}
    for m, ss in list(slots.items()):
        b = shader(m)
        if b is None:
            continue
        nt, bc = m.node_tree, b.inputs["Base Color"]
        key = entry(m.name, table)
        e = table.get(key) or {}
        if bc.is_linked:
            n = bc.links[0].from_node
            un = unused_pictures(nt) if n.type == "TEX_IMAGE" and n.image else []
            if un and (e.get("detail_mode") in (None, "Multiply")) and blank(n.image):
                nt.links.new(times(nt, n.outputs["Color"], un[0].outputs["Color"]), bc)
                done["boards"].append(m.name)
            continue
        if min(bc.default_value[:3]) < 0.6 or b.inputs["Alpha"].is_linked or b.inputs["Alpha"].default_value < 0.3 or b.inputs["Emission Strength"].default_value > 0:
            continue
        donors = by_picture.get((e.get("albedo") or "").lower()) or []
        road = "ROAD" in str(e.get("shader") or m.get("lmu_shader") or "").upper()
        if road and donors:                                # the same asphalt lies next to it: all its layers
            d = min(donors, key=lambda x: len(x.name))
            new = d.copy()
            new.name = "tmp"
            old, m.name = m.name, m.name + "_white"
            new.name = old
            for s in ss:
                s.material = new
            tints[new.name] = e.get("tint") or [1, 1, 1]
            done["road"].append(f"{old} <- {d.name}")
            continue
        p = picture(e.get("albedo"), index)
        un = unused_pictures(nt)
        if p or un:
            if p:
                t = nt.nodes.new("ShaderNodeTexImage")
                t.image = bpy.data.images.load(p, check_existing=True)
            else:
                t = un[0]
            if t.image.size[0]:
                c = t.outputs["Color"]
                d = picture(e.get("detail"), index) if e.get("detail_mode") == "Multiply" else None
                if d:
                    t2 = nt.nodes.new("ShaderNodeTexImage")
                    t2.image = bpy.data.images.load(d, check_existing=True)
                    c = times(nt, c, t2.outputs["Color"])
                if min(e.get("tint") or [1]) < 0.98:
                    c = times(nt, c, e["tint"])
                nt.links.new(c, bc)
                done["picture"].append(m.name)
                continue
        # unknown: painted metal / concrete grey, not a white hole in the picture
        bc.default_value = (0.09, 0.09, 0.095, 1.0) if road else (0.32, 0.32, 0.31, 1.0)
        done["grey"].append(m.name)
    for k, v in done.items():
        if v:
            print(f"white materials -> {k}: {len(v)} {', '.join(v)[:400]}", flush=True)
    return tints


def tint(objs, tints):
    """The darker / lighter shade the game gives a road that shares its picture with another."""
    seen = set()
    for o in objs:
        for s in getattr(o, "material_slots", []):
            m = s.material
            if not m or m.name in seen or m.name not in tints:
                continue
            seen.add(m.name)
            bc = shader(m).inputs["Base Color"]
            if bc.is_linked and min(tints[m.name]) < 0.99:
                m.node_tree.links.new(times(m.node_tree, bc.links[0].from_socket, tints[m.name]), bc)
