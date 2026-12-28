"""How see-through each material of a .glb is, written the way the game means it. Blender 4.2 and newer guess it from the nodes
and make every cut-out (fences, leaves, grilles) a glass-like blend; 4.1 and older took it from the material."""
import json, os, struct


def fix(path, modes, lamps=()):
    """modes: {material name: "MASK", "BLEND" or None for solid}. lamps: glow cards, black until the studio lights them."""
    path = str(path)
    with open(path, "rb") as f:
        head, (n, kind) = f.read(12), struct.unpack("<II", f.read(8))
        j = json.loads(f.read(n))
        for m in j.get("materials", []):
            mode = modes.get(m.get("name"))
            m.pop("alphaMode", None)
            m.pop("alphaCutoff", None)
            if m.get("name") in lamps:
                m.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [0, 0, 0, 0]
            if mode:
                m["alphaMode"] = mode
            if mode == "MASK":
                m["alphaCutoff"] = 0.5
        t = json.dumps(j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        with open(path + ".part", "wb") as o:
            o.write(head[:8] + struct.pack("<I", struct.unpack("<I", head[8:])[0] - n + len(t)) + struct.pack("<II", len(t), kind) + t)
            while chunk := f.read(1 << 24):
                o.write(chunk)
    os.replace(path + ".part", path)
