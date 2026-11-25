"""Render an LMU Replay Studio shot in Blender.

    blender -b --factory-startup --python tools/render_blender.py -- <shot.json>

Builds the scene (track model or generated track, car models with animated
wheels/steering, block cars, camera, sun + sky), saves scene.blend next to the
shot so it can be tweaked by hand, renders PNG frames and joins them into an
MP4 with ffmpeg. Prints STUDIO_* lines that the studio reads for progress.

Coordinates in shot.json are Bevy space (Y up, -Z forward); Blender is Z up.
"""
import json
import math
import os
import re
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


_PROGRESS = None


def say(kind, msg=""):
    """Progress line for the studio. Also written to progress.log so the render
    keeps going (and can be followed) even if the studio is closed."""
    line = f"STUDIO_{kind} {msg}"
    if _PROGRESS is not None:
        _PROGRESS.write(line + "\n")
        _PROGRESS.flush()
    try:
        print(line, flush=True)
    except (BrokenPipeError, OSError):
        pass


# ------------------------------------------------------------------ helpers

QC = Quaternion((math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0))  # +90 deg about X


def cv(p):
    """Bevy point -> Blender point."""
    return Vector((p[0], -p[2], p[1]))


def cq(q):
    """Bevy rotation [x,y,z,w] of an object whose own axes are converted too."""
    return Quaternion((q[3], q[0], -q[2], q[1]))


def cs(s):
    return Vector((s[0], s[2], s[1]))


def cam_q(q):
    """Bevy camera rotation -> Blender camera (both look down local -Z, +Y up)."""
    return QC @ Quaternion((q[3], q[0], q[1], q[2]))


def base_name(name):
    return re.sub(r"\.\d{3}$", "", name)


INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}


def animate(id_data, data_path, channels, frames, interp="LINEAR"):
    """Fast keyframing: one fcurve per channel, filled with foreach_set."""
    ad = id_data.animation_data or id_data.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{id_data.name}_act")
    act = ad.action
    n = len(frames)
    for idx, vals in enumerate(channels):
        old = act.fcurves.find(data_path, index=idx)
        if old is not None:
            act.fcurves.remove(old)
        fc = act.fcurves.new(data_path, index=idx)
        fc.keyframe_points.add(n)
        co = np.empty(2 * n, dtype=np.float32)
        co[0::2] = frames
        co[1::2] = vals
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [INTERP[interp]] * n)
        fc.update()


def continuous_quats(quats):
    """Flip signs so consecutive quaternions don't take the long way round."""
    out = []
    prev = None
    for q in quats:
        if prev is not None and prev.dot(q) < 0:
            q = -q
        out.append(q)
        prev = q
    return out


def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return new


def descendants(obj):
    out = [obj]
    for c in obj.children:
        out.extend(descendants(c))
    return out


SEE_THROUGH = ["glass", "window", "screen", "light", "lamp", "lens", "visor", "windshield", "transp"]
ROAD = ["asph", "apsh", "road", "pit", "conc", "curb", "kerb", "track", "tarmac", "sand", "gravel", "grass", "grs", "ground", "terrain"]
OVERLAY = ["marble", "groove", "decal", "skid", "rubber", "dirt", "shadow", "starts", "logo", "spons", "paint"]


def principled(mat):
    if not mat or not mat.use_nodes:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def cutout(mat, bsdf, threshold=0.5):
    """Hard alpha (no x-ray / no soft edges) in both EEVEE and Cycles."""
    nt = mat.node_tree
    link = next((l for l in nt.links if l.to_socket == bsdf.inputs["Alpha"]), None)
    if link is None or link.from_node.type == "MATH":
        return
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = "GREATER_THAN"
    m.inputs[1].default_value = threshold
    nt.links.new(link.from_socket, m.inputs[0])
    nt.links.new(m.outputs[0], bsdf.inputs["Alpha"])
    mat.blend_method = "CLIP"
    mat.shadow_method = "CLIP"


def fix_car_materials(objs):
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            bsdf = principled(mat)
            if bsdf is None:
                continue
            if mat.blend_method == "BLEND" and not any(k in mat.name.lower() for k in SEE_THROUGH):
                cutout(mat, bsdf)


def car_paint(objs):
    """Give opaque body materials a clear-coat paint finish so dark liveries
    still pick up sky reflections instead of reading as flat black."""
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            b = principled(mat)
            if b is None or mat.blend_method != "OPAQUE":
                continue
            name = mat.name.lower()
            if any(k in name for k in ("tire", "tyre", "rubber", "glass", "light", "carbon", "interior", "seat")):
                continue
            if b.inputs["Roughness"].is_linked or b.inputs["Metallic"].is_linked:
                continue
            b.inputs["Roughness"].default_value = 0.28
            for key in ("Coat Weight", "Clearcoat"):
                if key in b.inputs:
                    b.inputs[key].default_value = 1.0
            for key in ("Coat Roughness", "Clearcoat Roughness"):
                if key in b.inputs:
                    b.inputs[key].default_value = 0.04


def brighten_world(scene):
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Strength"].default_value = 0.9


def fix_track_materials(objs):
    seen = set()
    stats = {"grass": 0, "cut": 0, "blend": 0}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            bsdf = principled(mat)
            if bsdf is None:
                continue
            nt = mat.node_tree
            link = next((l for l in nt.links if l.to_socket == bsdf.inputs["Base Color"]), None)
            if link is None or link.from_node.type != "TEX_IMAGE" or link.from_node.image is None:
                continue
            tex = link.from_node
            img = tex.image
            w, h = img.size
            if w * h == 0 or w * h > 2048 * 2048:
                continue
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            name = mat.name.lower()
            if px.max() == 0.0:
                nt.links.remove(link)
                bsdf.inputs["Base Color"].default_value = (0.028, 0.07, 0.016, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.95
                stats["grass"] += 1
                continue
            clear = float((px[3::4] < 0.5).mean())
            if clear > 0.05 and not any(k in name for k in ROAD):
                if not bsdf.inputs["Alpha"].is_linked:
                    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                mat.use_backface_culling = False
                if any(k in name for k in OVERLAY):
                    mat.blend_method = "BLEND"
                    mat.shadow_method = "NONE"
                    stats["blend"] += 1
                else:
                    cutout(mat, bsdf, 0.4)
                    stats["cut"] += 1
    print(f"track materials: {stats}", flush=True)


def generated_track_materials(objs):
    """Nicer materials for the OBJ track (asphalt grain, grass variation, kerb colours)."""
    for o in objs:
        for slot in o.material_slots:
            mat = slot.material
            if not mat:
                continue
            mat.use_nodes = True
            bsdf = principled(mat)
            nt = mat.node_tree
            name = base_name(mat.name).lower()
            if name == "kerb":
                attr = nt.nodes.new("ShaderNodeVertexColor")
                nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
                bsdf.inputs["Roughness"].default_value = 0.5
            elif name in ("grass", "terrain", "asphalt"):
                noise = nt.nodes.new("ShaderNodeTexNoise")
                noise.inputs["Scale"].default_value = 0.08 if name != "asphalt" else 40.0
                ramp = nt.nodes.new("ShaderNodeValToRGB")
                nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
                if name == "asphalt":
                    ramp.color_ramp.elements[0].color = (0.035, 0.035, 0.038, 1)
                    ramp.color_ramp.elements[1].color = (0.075, 0.075, 0.08, 1)
                    bsdf.inputs["Roughness"].default_value = 0.85
                else:
                    ramp.color_ramp.elements[0].color = (0.035, 0.11, 0.02, 1)
                    ramp.color_ramp.elements[1].color = (0.08, 0.19, 0.035, 1)
                    bsdf.inputs["Roughness"].default_value = 0.95
                nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
            elif name == "barrier":
                bsdf.inputs["Metallic"].default_value = 0.6
                bsdf.inputs["Roughness"].default_value = 0.35


# ------------------------------------------------------------------ scene

def denoise_available():
    """Render a tiny throwaway scene with OIDN to see if this build has it."""
    test = bpy.data.scenes.new("oidn_probe")
    try:
        test.render.engine = "CYCLES"
        test.cycles.samples = 1
        test.cycles.use_denoising = True
        test.cycles.denoiser = "OPENIMAGEDENOISE"
        test.render.resolution_x = test.render.resolution_y = 8
        cam = bpy.data.objects.new("probe_cam", bpy.data.cameras.new("probe_cam"))
        test.collection.objects.link(cam)
        test.camera = cam
        bpy.ops.render.render(scene=test.name)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"denoiser unavailable: {e}", flush=True)
        return False
    finally:
        bpy.data.scenes.remove(test)


def build(shot):
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    n = shot["frame_count"]
    frames = np.arange(1, n + 1, dtype=np.float32)
    scene.frame_start, scene.frame_end = 1, n
    scene.render.fps = shot["fps"]
    scene.render.resolution_x = shot["width"]
    scene.render.resolution_y = shot["height"]
    scene.render.resolution_percentage = 100

    # Track.
    say("STAGE", "loading track")
    tr = shot["track"]
    if tr.get("model"):
        objs = import_gltf(tr["model"])
        root = bpy.data.objects.new("track", None)
        scene.collection.objects.link(root)
        t = tr["transform"]
        root.location = cv(t["pos"])
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = cq(t["rot"])
        root.scale = cs(t["scale"])
        for o in objs:
            if o.parent is None:
                o.parent = root
        fix_track_materials(objs)
    elif tr.get("obj"):
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=tr["obj"], forward_axis="NEGATIVE_Z", up_axis="Y")
        objs = [o for o in bpy.data.objects if o not in before]
        generated_track_materials(objs)

    # Car templates: import each model once, hide, then copy per car.
    say("STAGE", "loading cars")
    templates_coll = bpy.data.collections.new("templates")
    scene.collection.children.link(templates_coll)
    cars_coll = bpy.data.collections.new("cars")
    scene.collection.children.link(cars_coll)
    templates = {}
    for car in shot["cars"]:
        path = car.get("model")
        if not path or path in templates:
            continue
        if not os.path.exists(path):
            print(f"missing model {path}", flush=True)
            continue
        objs = import_gltf(path)
        for o in objs:
            for c in o.users_collection:
                c.objects.unlink(o)
            templates_coll.objects.link(o)
        fix_car_materials(objs)
        car_paint(objs)
        templates[path] = [o for o in objs if o.parent is None]
    bpy.context.view_layer.layer_collection.children["templates"].exclude = True

    block_mesh = None

    def copy_tree(obj, parent, mapping):
        new = obj.copy()
        cars_coll.objects.link(new)
        new.parent = parent
        if new.animation_data:
            new.animation_data_clear()
        mapping.setdefault(base_name(obj.name), new)
        for c in obj.children:
            copy_tree(c, new, mapping)
        return new

    away = Vector((0.0, 0.0, -10000.0))
    for car in shot["cars"]:
        label = f"car_{car['id']}_{car['number']}"
        root = bpy.data.objects.new(label, None)
        cars_coll.objects.link(root)
        root.rotation_mode = "QUATERNION"
        mapping = {}
        if car.get("model") in templates:
            holder = bpy.data.objects.new(label + "_model", None)
            cars_coll.objects.link(holder)
            holder.parent = root
            mt = car["model_transform"]
            holder.location = cv(mt["pos"])
            holder.rotation_mode = "QUATERNION"
            holder.rotation_quaternion = cq(mt["rot"])
            holder.scale = cs(mt["scale"])
            for t in templates[car["model"]]:
                copy_tree(t, holder, mapping)
        else:
            if block_mesh is None:
                bpy.ops.mesh.primitive_cube_add(size=1.0)
                tmp = bpy.context.active_object
                block_mesh = tmp.data
                block_mesh.transform(Matrix.Diagonal((1.95, 4.7, 0.75, 1.0)) @ Matrix.Translation((0, 0, 0.5)))
                bpy.data.objects.remove(tmp, do_unlink=True)
            body = bpy.data.objects.new(label + "_block", block_mesh)
            cars_coll.objects.link(body)
            body.parent = root
            body.location = (0, 0, 0.25)
            mat = bpy.data.materials.new(label + "_paint")
            mat.use_nodes = True
            b = principled(mat)
            r, g, bb = car["color"]
            b.inputs["Base Color"].default_value = (r ** 2.2, g ** 2.2, bb ** 2.2, 1)
            b.inputs["Roughness"].default_value = 0.3
            body.data = block_mesh
            body.active_material = mat
            body.material_slots[0].link = "OBJECT"
            body.material_slots[0].material = mat

        # Per-frame car pose.
        locs, rots = [], []
        nodes = car["nodes"]
        nn = len(nodes)
        node_loc = [[] for _ in nodes]
        node_rot = [[] for _ in nodes]
        node_scl = [[] for _ in nodes]
        fast = []
        last = None
        for f in car["frames"]:
            if f is None:
                f = last if last is not None else None
                locs.append(away)
                rots.append(Quaternion())
                fast.append(0.0)
                for i in range(nn):
                    if f is not None and len(f) >= 8 + 10 * nn:
                        o = 8 + 10 * i
                        node_loc[i].append(cv(f[o:o + 3]))
                        node_rot[i].append(cq(f[o + 3:o + 7]))
                        node_scl[i].append(cs(f[o + 7:o + 10]))
                    else:
                        node_loc[i].append(node_loc[i][-1] if node_loc[i] else Vector())
                        node_rot[i].append(node_rot[i][-1] if node_rot[i] else Quaternion())
                        node_scl[i].append(node_scl[i][-1] if node_scl[i] else Vector((1, 1, 1)))
                continue
            last = f
            locs.append(cv(f[0:3]))
            rots.append(cq(f[3:7]))
            fast.append(f[7])
            for i in range(nn):
                o = 8 + 10 * i
                node_loc[i].append(cv(f[o:o + 3]))
                node_rot[i].append(cq(f[o + 3:o + 7]))
                node_scl[i].append(cs(f[o + 7:o + 10]))
        rots = continuous_quats(rots)
        animate(root, "location", [[v[k] for v in locs] for k in range(3)], frames)
        animate(root, "rotation_quaternion", [[q[k] for q in rots] for k in range(4)], frames)

        for i, name in enumerate(nodes):
            obj = mapping.get(name)
            if obj is None:
                continue
            obj.rotation_mode = "QUATERNION"
            nr = continuous_quats(node_rot[i])
            animate(obj, "location", [[v[k] for v in node_loc[i]] for k in range(3)], frames)
            animate(obj, "rotation_quaternion", [[q[k] for q in nr] for k in range(4)], frames)
            animate(obj, "scale", [[v[k] for v in node_scl[i]] for k in range(3)], frames)

        # Sharp vs motion-blurred rims.
        for names, show_when_fast in ((car["sharp_rims"], False), (car["blur_rims"], True)):
            hidden = [0.0 if (fv > 0.5) == show_when_fast else 1.0 for fv in fast]
            for name in names:
                obj = mapping.get(name)
                if obj is None:
                    continue
                for d in descendants(obj):
                    animate(d, "hide_render", [hidden], frames, "CONSTANT")
                    animate(d, "hide_viewport", [hidden], frames, "CONSTANT")

    # Camera.
    say("STAGE", "camera and lighting")
    cam_data = bpy.data.cameras.new("studio_cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 20000.0
    cam = bpy.data.objects.new("studio_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    cf = shot["camera"]
    cl = [cv(c[0:3]) for c in cf]
    cr = continuous_quats([cam_q(c[3:7]) for c in cf])
    lens = [12.0 / math.tan(math.radians(c[7]) / 2.0) for c in cf]
    animate(cam, "location", [[v[k] for v in cl] for k in range(3)], frames)
    animate(cam, "rotation_quaternion", [[q[k] for q in cr] for k in range(4)], frames)
    animate(cam_data, "lens", [lens], frames)

    # Sun + sky.
    d = cv(shot["sun_dir"]).normalized()
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 4.5
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("sun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    if hasattr(sun_data, "shadow_cascade_max_distance"):
        sun_data.shadow_cascade_max_distance = 400.0
        sun_data.shadow_cascade_count = 4
        sun_data.use_contact_shadow = True

    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    wn = world.node_tree
    bg = next(n for n in wn.nodes if n.type == "BACKGROUND")
    sky = wn.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = max(math.asin(max(-1.0, min(1.0, -d.z))), math.radians(5))
    sky.sun_rotation = math.atan2(-d.x, -d.y)
    sky.altitude = 200.0
    wn.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.35
    brighten_world(scene)

    # Render settings.
    r = scene.render
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        scene.view_settings.view_transform = "Filmic"
    if shot["engine"] == "CYCLES":
        r.engine = "CYCLES"
        cyc = scene.cycles
        cyc.samples = shot["samples"]
        cyc.use_denoising = denoise_available()
        if cyc.use_denoising:
            cyc.denoiser = "OPENIMAGEDENOISE"
        else:
            # distro Blender builds often lack OpenImageDenoise: render without
            # it, with more samples to keep the noise down
            cyc.samples = max(cyc.samples, 128)
            say("STAGE", "no denoiser in this Blender build, using more samples")
        cyc.use_adaptive_sampling = True
        cyc.max_bounces = 6
        prefs = bpy.context.preferences.addons["cycles"].preferences
        device = "CPU"
        for kind in ("HIP", "OPTIX", "CUDA", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                gpus = [dv for dv in prefs.devices if dv.type == kind]
                if gpus:
                    for dv in prefs.devices:
                        dv.use = dv.type == kind
                    cyc.device = "GPU"
                    device = kind
                    break
            except TypeError:
                continue
        print(f"cycles device: {device}", flush=True)
        say("STAGE", f"Cycles on {device}")
        r.use_motion_blur = shot["motion_blur"]
        r.motion_blur_shutter = 0.5
    else:
        r.engine = "BLENDER_EEVEE"
        ee = scene.eevee
        ee.taa_render_samples = shot["samples"]
        ee.use_gtao = True
        ee.gtao_distance = 1.5
        ee.use_bloom = True
        ee.bloom_intensity = 0.03
        ee.use_ssr = True
        ee.use_ssr_refraction = True
        ee.use_soft_shadows = True
        ee.shadow_cascade_size = "4096"
        ee.use_motion_blur = shot["motion_blur"]
        ee.motion_blur_shutter = 0.5
        ee.motion_blur_steps = 2
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.film_transparent = False


def main():
    shot_path = sys.argv[sys.argv.index("--") + 1]
    shot = json.load(open(shot_path))
    out = shot["out_dir"]
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    global _PROGRESS
    _PROGRESS = open(os.path.join(out, "progress.log"), "a")
    # If the studio goes away, stdout breaks: send Blender's own chatter to a file.
    try:
        fd = os.open(os.path.join(out, "blender_stdout.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
    except OSError:
        pass
    build(shot)

    say("STAGE", "saving scene.blend")
    try:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "scene.blend"), compress=False)
    except Exception as e:  # noqa: BLE001
        print(f"couldn't save blend: {e}", flush=True)

    scene = bpy.context.scene
    n = shot["frame_count"]
    say("STAGE", "rendering")
    t0 = time.time()

    def on_write(sc, *_):
        say("FRAME", f"{sc.frame_current} {n} {time.time() - t0:.1f}")

    bpy.app.handlers.render_write.append(on_write)
    # One animation render: Blender keeps the scene loaded between frames
    # instead of re-syncing everything for each still.
    scene.render.filepath = os.path.join(out, "frames", "f_#####")
    if scene.render.engine == "CYCLES":
        scene.render.use_persistent_data = True
    bpy.ops.render.render(animation=True)

    say("STAGE", "encoding video")
    video = os.path.join(out, "video.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(shot["fps"]),
        "-i", os.path.join(out, "frames", "f_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", video,
    ]
    res = subprocess.run(cmd)
    if res.returncode == 0:
        say("VIDEO", video)
    else:
        say("ERROR", "ffmpeg failed (frames are in the frames/ folder)")


try:
    main()
except Exception as e:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    say("ERROR", f"{type(e).__name__}: {e}")
    sys.exit(1)
