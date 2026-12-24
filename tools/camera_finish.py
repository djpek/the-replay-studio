"""Makes rendered frames look like they came from the camera that would really be there.

  camera_finish.py SHOT.json FRAMES_IN FRAMES_OUT [LINES]

- Camera riding in a car: the cars' own cameras hold far less detail than the broadcast (edges in WEC onboards
  2026: like 500-580 lines, an IMSA stream ~360), and by day the road never comes out white.
- Trackside fan: a phone at full zoom. Noise filter, opened shadows, nearly white sky, hard sharpening.
- Anything else (TV cameras, drone, chase, ...) is passed through as rendered.
LINES = detail of the cabin camera (default 648, which measures like ~540 after the camera's own sharpening).
"""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import io  # noqa: E402

import numpy as np  # noqa: E402
try:
    from PIL import Image  # noqa: E402
    from scipy.ndimage import gaussian_filter  # noqa: E402
except ImportError:          # inside Blender: only kinds() is used there
    Image = gaussian_filter = None


def curve(pts):
    a = np.array(pts, float)
    return (np.interp(np.arange(256) / 255, a[:, 0], a[:, 1]) * 255).clip(0, 255).astype(np.float32)


# driving into a low sun the road came out near white (0.75-0.9; real onboards sit at 0.35-0.6): upper middle down
ROAD = curve([(0, 0), (.1, .1), (.3, .28), (.5, .425), (.7, .565), (.85, .69), (.94, .83), (1, 1)])
# four fan clips (WEC Spa 2022, F1 Spa 2022, ELMS Silverstone 2025 x2): lifted blacks, sky nearly white
PHONE = curve([(0, .035), (.05, .075), (.2, .235), (.5, .555), (.75, .79), (1, .965)])
HDR = np.interp(np.arange(256), [0, 60, 130, 200, 255], [1.28, 1.14, 1.0, 0.95, 0.93]).astype(np.float32)


def luma(a):
    return a @ np.array([.299, .587, .114], np.float32)


def blur(a, s):
    return np.stack([gaussian_filter(a[..., c], s, mode="nearest") for c in range(3)], -1)


def wide_blur(L, s):
    """A big blur, done small."""
    h, w = L.shape
    im = Image.fromarray(L.clip(0, 255).astype(np.uint8)).resize((w // 8, h // 8), Image.BOX)
    b = gaussian_filter(np.asarray(im, np.float32), s, mode="nearest").astype(np.uint8)
    return np.asarray(Image.fromarray(b).resize((w, h), Image.BILINEAR), np.float32)


def jpeg(a, q):
    f = io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(f, "JPEG", quality=q)
    return Image.open(f).convert("RGB")


def cabin_camera(a, lines, day, size=None):
    h, w = a.shape[:2]
    W, H = size or (w, h)
    if day > 0:
        L = luma(a)
        want = ROAD[L.astype(np.uint8)] + (L - wide_blur(L, 9 * h / 1080)) * 0.18
        k = (want.clip(0, 255) / np.maximum(L, 1)).clip(0.45, 1.25)
        # the road, not the sky: a pale sky turned grey
        low = np.interp(np.arange(h) / h, [0.24, 0.42], [0.3, 1.0]).astype(np.float32)[:, None]
        a = a * (1 + (k - 1) * day * low)[..., None]
    if lines and lines < H:
        s = np.asarray(Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((round(lines * w / h), lines), Image.BOX if h >= lines else Image.BICUBIC), np.float32)
        s = s + 0.6 * (s - blur(s, 1.1))                        # the camera sharpens what little it has
        a = np.asarray(jpeg(s, 70).resize((W, H), Image.BICUBIC), np.float32)      # and the radio link squeezes it
    return a


def phone(a, seed):
    h = a.shape[0]
    d = a - blur(a, 1.6 * h / 1080)
    a = a - d * np.exp(-(d / 14.0) ** 2) * 0.8                  # noise filter: fine texture turns to paint, edges stay
    a = a * HDR[wide_blur(luma(a), 14 * h / 1080).astype(np.uint8)][..., None]
    a = PHONE[a.clip(0, 255).astype(np.uint8)]
    L = luma(a)[..., None]
    a = L + (a - L) * 0.9
    a = a + 0.75 * (a - blur(a, 1.7 * h / 1080))
    n = gaussian_filter(np.random.default_rng(seed).normal(0, 1, a.shape[:2]).astype(np.float32), 0.9) * 3.2
    return np.asarray(jpeg(a + n[..., None], 62), np.float32)


def kinds(shot):
    """Per frame: 'car' (the camera rides in one), 'fan', or None."""
    cam = np.array([c[:3] for c in shot["camera"]], float)
    n = len(cam)
    ride = np.zeros(n, bool)
    for c in shot["cars"]:
        p = np.array([f[:3] if f is not None else [1e9] * 3 for f in c["frames"][:n]], float)
        ride[:len(p)] |= np.linalg.norm(p - cam[:len(p)], axis=1) < 3.0
    out = ["car" if r else None for r in ride]
    if shot.get("camera_style") == "fan" and shot.get("look") != "iphone":       # the iPhone look has its own grading
        step = np.r_[0, np.linalg.norm(np.diff(cam, axis=0), axis=1)] * shot["fps"]
        near = np.minimum(step, np.r_[step[1:], 0])               # one big step is a cut, not a moving camera
        out = [k or ("fan" if v < 4.0 else None) for k, v in zip(out, near)]
    if shot.get("look") in ("gopro", "iphone"):
        out = [None] * n
    return out


def one(job):
    src, dst, kind, lines, day, i, size = job
    if kind is None and Image.open(src).size == size:
        try:
            if os.path.exists(dst):
                os.remove(dst)
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        return
    a = np.asarray(Image.open(src).convert("RGB"), np.float32)
    if kind != "car" and a.shape[:2] != (size[1], size[0]):      # rendered small (fast mode)
        a = np.asarray(Image.fromarray(a.astype(np.uint8)).resize(size, Image.LANCZOS), np.float32)
        a = a + 0.35 * (a - blur(a, 1.0))
    a = cabin_camera(a, lines, day, size) if kind == "car" else phone(a, i) if kind else a
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(dst, compress_level=1)


def main():
    shot, src, dst = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    lines = int(float(sys.argv[4])) if len(sys.argv) > 4 else 648
    os.makedirs(dst, exist_ok=True)
    day = float(np.clip((shot.get("sun_elevation", 30.0) - 2.0) / 8.0, 0, 1)) * (1 - 0.7 * min(1.0, 2 * float(shot.get("rain", 0) or 0)))
    k, size = kinds(shot), (shot["width"], shot["height"])
    del shot
    jobs = []
    for i, kind in enumerate(k, 1):
        f = f"f_{i:05d}.png"
        if os.path.exists(os.path.join(src, f)):
            jobs.append((os.path.join(src, f), os.path.join(dst, f), kind, lines, day, i, size))
    with ProcessPoolExecutor(max(2, min(8, (os.cpu_count() or 4) // 2))) as ex:
        list(ex.map(one, jobs, chunksize=8))
    print(f"real camera picture: {sum(j[2] == 'car' for j in jobs)} frames from a car's own camera ({lines} lines), "
          f"{sum(j[2] == 'fan' for j in jobs)} from a fan's phone, {sum(j[2] is None for j in jobs)} as rendered", flush=True)


if __name__ == "__main__":
    main()
