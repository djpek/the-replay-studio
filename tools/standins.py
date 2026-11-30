#!/usr/bin/env python3
"""Stand-in PBR materials for car parts whose textures live in LMU's encrypted
Core archives (shared plastics, rubber, carbon, alcantara, driver suit, gloves,
boots, helmet, harness). Those archives can't be extracted, so the car builds
left these parts flat 0.5 grey.

From each base's build plan we know what the game *wanted*: the missing
texture name (e.g. _PLASTIC02_ALB, _CARBON10_ALB, Sparco_Blue_Albr) and the
material's UV_Scale. That is enough to pick a believable material class,
colour, roughness and tiling.

Writes
  models/lmu/standins.json            material name -> {kind, color, rough, metal, coat, tile}
  models/lmu/standin/<kind>_alb.png   tiling detail albedo (grey, multiplied by color)
  models/lmu/standin/<kind>_nrm.png   tiling normal map (OpenGL +Y)
Used by the studio (crates/studio/src/standins.rs) and render_blender.py.
"""
import glob, json, os, re, sys
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "models", "lmu")
VEH = os.path.expanduser("~/lmu-analysis/batch_output/Vehicles")
N = 512

COLOURS = {"BLACK": (0.025, 0.025, 0.027), "WHITE": (0.72, 0.72, 0.70), "BLUE": (0.04, 0.10, 0.38),
           "RED": (0.42, 0.025, 0.03), "YELLOW": (0.55, 0.38, 0.02), "GREY": (0.18, 0.18, 0.18),
           "GRAY": (0.18, 0.18, 0.18), "ORANGE": (0.6, 0.18, 0.02), "GREEN": (0.04, 0.22, 0.06)}


def colour_word(s, default):
    for w, c in COLOURS.items():
        if w in s:
            return list(c)
    return list(default)


def classify(mat, tex):
    """(kind, color, rough, metal, coat, tile_mult) or None to leave alone."""
    M, T = mat.upper(), (tex or "").upper()
    s = M + " " + T
    if any(k in s for k in ("TIRE", "TYRE", "RIM", "GLOW", "MIRROR", "TAPE", "DECAL", "HUD", "WINDSHIELD",
                            "WINDOW", "GLASS", "LIGHT", "DISPLAY", "SCREEN", "FLAG", "NUMBER", "PLATE")):
        return None
    if "WIPER" in s:
        return ("grain", (0.02, 0.02, 0.02), 0.55, 0.0, 0.0, 20.0)
    if "EXHAUST" in s or "HEATSHIELD" in s or "HEAT_SHIELD" in s:
        return ("brushed", (0.6, 0.58, 0.55), 0.38, 1.0, 0.0, 10.0)
    if M == "DEFAULT":
        return ("grain", (0.04, 0.04, 0.042), 0.6, 0.0, 0.0, 20.0)
    if "CARBON" in s:
        col = colour_word(T.replace("CARBON", ""), (0.032, 0.032, 0.034))
        return ("carbon", col, 0.32, 0.0, 0.8, 1.0)
    if "GLOVE" in s or (M.startswith("WCEXTRA1") and "ALBR" in T):
        return ("leather", colour_word(T, (0.03, 0.03, 0.03)), 0.55, 0.0, 0.0, 30.0)
    if "BOOT" in s:
        return ("leather", colour_word(T, (0.03, 0.03, 0.03)), 0.5, 0.0, 0.0, 30.0)
    if "HELMET" in s:
        return ("grain", colour_word(T, (0.7, 0.7, 0.68)), 0.18, 0.0, 1.0, 8.0)
    if "HARNESS" in s or "BELT" in s:
        return ("fabric", colour_word(T, (0.035, 0.035, 0.04)), 0.8, 0.0, 0.0, 60.0)
    if "DRIVER" in s or M.startswith("WCDRIVER"):
        return ("fabric", colour_word(T, (0.045, 0.05, 0.065)), 0.85, 0.0, 0.0, 40.0)
    if "ALC" in s or "ALCANTARA" in s or "SEAT" in s or "HEADREST" in s:
        return ("fabric", colour_word(T, (0.035, 0.035, 0.037)), 0.95, 0.0, 0.0, 40.0)
    if "RUBBER" in s:
        return ("grain", (0.018, 0.018, 0.018), 0.88, 0.0, 0.0, 20.0)
    if "METAL" in s or "CAGE" in s or "BRAKE_SET" in s:
        if "WHITE" in s or "SHELL" in s:
            return ("grain", (0.7, 0.7, 0.68), 0.45, 0.0, 0.0, 20.0)
        if "BLACK" in s:
            return ("grain", (0.03, 0.03, 0.03), 0.45, 0.4, 0.0, 20.0)
        return ("brushed", (0.55, 0.55, 0.56), 0.32, 1.0, 0.0, 10.0)
    if "PLAST" in s or "_DEFTEX" in T or "INSULATION" in s or "PLANK" in s or "MECHANIC" in s:
        if re.search(r"PLASTICW|WHITE", s):
            return ("grain", (0.6, 0.6, 0.58), 0.55, 0.0, 0.0, 20.0)
        return ("grain", (0.035, 0.035, 0.037), 0.6, 0.0, 0.0, 20.0)
    return None


# ------------------------------------------------------------------ textures
def height_to_normal(h, strength):
    gy, gx = np.gradient(h)
    nx, ny = -gx * strength, gy * strength
    nz = np.ones_like(h)
    l = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / l, ny / l, nz / l], -1)
    return Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8))


def tile_noise(rng, cells, octaves=4):
    """Seamless value noise in [0,1]."""
    acc = np.zeros((N, N)); amp = 1.0; tot = 0.0
    for o in range(octaves):
        c = cells * 2 ** o
        g = rng.random((c, c))
        g = np.kron(g, np.ones((N // c, N // c))) if N % c == 0 else np.array(Image.fromarray(g).resize((N, N)))
        # smooth by wrapping blur
        k = max(1, N // c // 2)
        for ax in (0, 1):
            g = sum(np.roll(g, s, ax) for s in range(-k, k + 1)) / (2 * k + 1)
        acc += amp * g; tot += amp; amp *= 0.5
    acc /= tot
    return (acc - acc.min()) / (np.ptp(acc) + 1e-9)


def make_textures():
    d = os.path.join(OUT, "standin"); os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:N, 0:N] / N
    # 2x2 twill carbon: 8 tows per tile; warp/weft alternate in a diagonal step
    tows = 8
    u, v = x * tows, y * tows
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    warp_on_top = ((iu + iv) // 2) % 2 == 0
    fu, fv = u - iu, v - iv
    bump_w = np.sin(np.pi * fu) ** 0.6  # tow cross-section
    bump_f = np.sin(np.pi * fv) ** 0.6
    h = np.where(warp_on_top, bump_w, bump_f)
    # fibre direction shading -> anisotropic look baked as albedo variation
    fibre = np.where(warp_on_top, 0.5 + 0.5 * np.sin(fv * np.pi * 2 * 6 + fu), 0.5 + 0.5 * np.sin(fu * np.pi * 2 * 6 + fv))
    alb = 0.55 + 0.3 * np.where(warp_on_top, 1.0, 0.45) * (0.6 + 0.4 * h) + 0.08 * fibre
    alb = np.clip(alb, 0, 1)
    Image.fromarray((alb * 255).astype(np.uint8)).convert("RGB").save(os.path.join(d, "carbon_alb.png"))
    height_to_normal(h, 6.0).save(os.path.join(d, "carbon_nrm.png"))
    # fabric: fine plain weave + fuzz
    th = 32
    wu = np.sin(np.pi * 2 * x * th) * 0.5 + 0.5
    wv = np.sin(np.pi * 2 * y * th) * 0.5 + 0.5
    chk = ((np.floor(x * th) + np.floor(y * th)) % 2)
    h = np.where(chk > 0, wu, wv) * 0.7 + 0.3 * tile_noise(rng, 16, 3)
    alb = 0.82 + 0.18 * h
    Image.fromarray((alb * 255).astype(np.uint8)).convert("RGB").save(os.path.join(d, "fabric_alb.png"))
    height_to_normal(h, 3.0).save(os.path.join(d, "fabric_nrm.png"))
    # pebbled grain (plastic / rubber / helmet / painted metal)
    h = tile_noise(rng, 32, 4)
    alb = 0.9 + 0.1 * tile_noise(rng, 8, 3)
    Image.fromarray((alb * 255).astype(np.uint8)).convert("RGB").save(os.path.join(d, "grain_alb.png"))
    height_to_normal(h, 2.0).save(os.path.join(d, "grain_nrm.png"))
    # leather: larger, softer cells + creases
    h = tile_noise(rng, 16, 3) ** 1.5
    alb = 0.85 + 0.15 * tile_noise(rng, 4, 2)
    Image.fromarray((alb * 255).astype(np.uint8)).convert("RGB").save(os.path.join(d, "leather_alb.png"))
    height_to_normal(h, 3.0).save(os.path.join(d, "leather_nrm.png"))
    # brushed metal: streaks along U
    streak = rng.random(N)
    for _ in range(3):
        streak = (np.roll(streak, 1) + streak + np.roll(streak, -1)) / 3
    h = np.tile(streak[:, None], (1, N)) * 0.7 + 0.3 * tile_noise(rng, 64, 1)
    alb = 0.85 + 0.15 * h
    Image.fromarray((alb * 255).astype(np.uint8)).convert("RGB").save(os.path.join(d, "brushed_alb.png"))
    height_to_normal(h, 1.0).save(os.path.join(d, "brushed_nrm.png"))


def main():
    out = {}
    for f in sorted(glob.glob(os.path.join(VEH, "*", "Base", "*", "base_plan.json"))):
        plan = json.load(open(f))
        for key, m in plan["materials"].items():
            st = {s["role"]: s for s in m.get("stages", []) if s.get("role")}
            b = st.get("base_color")
            if b and b.get("png") and b.get("status") == "ok":
                continue  # has its real albedo
            tex = b["texture"] if b else ""
            c = classify(m["material"], tex)
            if not c:
                continue
            kind, col, rough, metal, coat, mult = c
            scale = 1.0
            try:
                js = json.load(open(m["json"])) if m.get("json") else {}
                scale = float(js["parameters"]["cbParameters"]["UV_Scale"]["Albedo"][0])
            except Exception:
                pass
            tile = scale if scale > 1.5 else mult
            out[m["material"]] = {"kind": kind, "color": [round(v, 4) for v in col], "rough": rough,
                                  "metal": metal, "coat": coat, "tile": tile, "missing": tex}
    make_textures()
    json.dump(out, open(os.path.join(OUT, "standins.json"), "w"), indent=1, sort_keys=True)
    kinds = {}
    for v in out.values():
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    print(f"{len(out)} stand-in materials: {kinds}")


if __name__ == "__main__":
    main()
