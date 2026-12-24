"""Turn the exposure down when a daylight picture would come out white, like a camera's own meter."""
import os
import tempfile

import bpy
import numpy as np


def white_share(path):
    """(share of nearly white pixels, mean brightness 0..255) of a saved picture."""
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color"
        a = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(-1, im.channels)
        lum = a[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32) * 255
        return float((lum > 225).mean()), float(lum.mean())
    finally:
        bpy.data.images.remove(im)


def tame(scene, frames, most=1.8):
    """Meter the frames (small, quick renders; none = the picture just rendered). Lowers scene.view_settings.exposure
    only where over a quarter of the picture is nearly white. LMU_AUTO_EXPOSURE=0 leaves it alone."""
    if os.environ.get("LMU_AUTO_EXPOSURE") == "0":
        return 0.0
    r, vs = scene.render, scene.view_settings
    start, now = vs.exposure, scene.frame_current
    keep = (r.resolution_percentage, r.filepath, r.use_motion_blur, scene.cycles.samples)
    tmp = os.path.join(tempfile.gettempdir(), f"lmu_meter_{os.getpid()}.png")
    cut = 0.0
    try:
        for f in frames or [None]:
            if f is not None:
                r.resolution_percentage, scene.cycles.samples = 15, 8         # (motion blur stays: switching it sends every shape to the card again)
                scene.frame_set(f)
                bpy.ops.render.render()
            res = bpy.data.images["Render Result"]
            vs.exposure = start
            res.save_render(tmp, scene=scene)
            white, mean = white_share(tmp)
            if white < 0.25:
                continue
            c = 0.0
            while c < most and (white > 0.12 or mean > 185):
                c += 0.15
                vs.exposure = start - c
                res.save_render(tmp, scene=scene)
                white, mean = white_share(tmp)
            cut = max(cut, c)
    finally:
        r.resolution_percentage, r.filepath, r.use_motion_blur, scene.cycles.samples = keep
        vs.exposure = start - cut
        if scene.frame_current != now:
            scene.frame_set(now)
        if os.path.exists(tmp):
            os.remove(tmp)
    if cut:
        print(f"too bright: exposure {start:.2f} -> {vs.exposure:.2f}", flush=True)
    return cut
