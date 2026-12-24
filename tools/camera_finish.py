"""Makes rendered frames look like they came from the camera that would really be there.

  camera_finish.py SHOT.json FRAMES_IN FRAMES_OUT [LINES]

- Camera riding in a car: the cars' own cameras hold far less detail than the broadcast (edges in WEC onboards
  2026: like 500-580 lines, an IMSA stream ~360), by day the road never comes out white, the car shakes it while it's
  being read out (camera_shake.py; shot "camera_shake" for the engine and "camera_shake_kerb", 1 = as measured), and a radio link squeezes it all.
- Trackside fan: a phone at full zoom. Noise filter, opened shadows, nearly white sky, hard sharpening.
- Anything else (TV cameras, drone, chase, ...) is passed through as rendered.
LINES = detail of the cabin camera (default 540).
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


def cabin_camera(a, day):
    h, w = a.shape[:2]
    if day > 0:
        L = luma(a)
        want = ROAD[L.astype(np.uint8)] + (L - wide_blur(L, 9 * h / 1080)) * 0.18
        k = (want.clip(0, 255) / np.maximum(L, 1)).clip(0.45, 1.25)
        # the road, not the sky: a pale sky turned grey
        low = np.interp(np.arange(h) / h, [0.24, 0.42], [0.3, 1.0]).astype(np.float32)[:, None]
        a = a * (1 + (k - 1) * day * low)[..., None]
    return a


def small_sensor(a, lines, seed):
    """What the little camera hands to the radio link: soft lens, glowing highlights, colour coarser than light, some noise."""
    h, w = a.shape[:2]
    lines = min(lines, h) // 2 * 2
    s = blur(a, 0.45 * h / lines) if lines < h else a
    hot = np.clip(s - 225, 0, None)
    if hot.any():
        im = [Image.fromarray(hot[..., c]).resize((w // 4, h // 4), Image.BOX) for c in range(3)]
        s = s + 1.2 * np.stack([np.asarray(Image.fromarray(gaussian_filter(np.asarray(q), 6 * h / 1080)).resize((w, h), Image.BILINEAR)) for q in im], -1)
    size = (round(lines * w / h) // 2 * 2, lines)
    s = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(s[..., c], np.float32)).resize(size, Image.BOX if lines < h else Image.BICUBIC)) for c in range(3)], -1)
    L = luma(s)
    n = gaussian_filter(np.random.default_rng(seed).normal(0, 3.5, L.shape).astype(np.float32), 0.7)
    out = L + n
    out = out + 0.9 * (out - gaussian_filter(out, 1.0))
    return np.clip(out[..., None] + blur(s - L[..., None], 1.6), 0, 255).astype(np.uint8)


def radio_link(files, small, size, lines, fps):
    """The frames of one stretch through a real, tight video codec, then back to full size."""
    import subprocess
    kb = int(1800 * (lines / 540) ** 1.8 * (fps / 30) ** 0.6)
    w, h = Image.open(small[0]).size
    tmp = small[0] + ".mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-b:v", f"{kb}k", "-maxrate", f"{kb}k",
                          "-bufsize", f"{kb // 3}k", "-g", "15", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for f in small:
        p.stdin.write(np.asarray(Image.open(f).convert("RGB")).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not squeeze the onboard picture")
    q = subprocess.Popen(["ffmpeg", "-v", "error", "-i", tmp, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    for f in files:
        b = q.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            raise RuntimeError("the squeezed onboard picture is short of frames")
        Image.frombytes("RGB", (w, h), b).resize(size, Image.BICUBIC).save(f, compress_level=1)
    q.stdout.close()
    q.wait()


def rides(shot):
    """Per frame: which car the camera rides in (index), or -1."""
    cam = np.array([c[:3] for c in shot["camera"]], float)
    out, best = np.full(len(cam), -1), np.full(len(cam), 3.0)
    for i, c in enumerate(shot["cars"]):
        p = np.array([f[:3] if f is not None else [1e9] * 3 for f in c["frames"][:len(cam)]], float)
        d = np.linalg.norm(p - cam[:len(p)], axis=1)
        m = d < best[:len(p)]
        out[:len(p)][m], best[:len(p)][m] = i, d[m]
    return out


def shakes(shot):
    """car index -> its camera's shake over the shot"""
    strength = float(shot.get("camera_shake", 1.0))
    on_kerbs = float(shot.get("camera_shake_kerb", 1.0))
    if strength <= 0 and on_kerbs <= 0:
        return {}
    from camera_shake import Shake
    kerbs = contact = None
    try:
        import engine_audio
        kerbs, contact = engine_audio.kerb_points(shot), engine_audio.kerb_contact
    except Exception as e:  # noqa: BLE001
        print(f"camera shake: no kerbs ({e})", flush=True)
    out, fps = {}, shot["fps"]
    for i in set(rides(shot).tolist()) - {-1}:
        c = shot["cars"][i]
        p = np.array([f[:3] if f is not None else [np.nan] * 3 for f in c["frames"]], float)
        ok = np.isfinite(p[:, 0])
        if ok.sum() < 3:
            continue
        for k in range(3):
            p[:, k] = np.interp(np.arange(len(p)), np.flatnonzero(ok), p[ok, k])
        v = np.gradient(p, axis=0) * fps
        speed = np.linalg.norm(v, axis=1)
        kerb = contact(kerbs, p, ok, np.arctan2(v[:, 0], v[:, 2])) if kerbs is not None else np.zeros(len(p))
        eng = np.array(c.get("engine") or [[0, 0, 0]] * len(p), float)
        if len(eng) != len(p) or (eng[:, 0] > 500).mean() < 0.5:
            eng = np.stack([3000 + 60 * np.clip(speed, 0, 75), np.full(len(p), 0.7)], 1)
        out[i] = Shake(fps, eng[:, 0], np.clip(eng[:, 1], 0, 1), speed, kerb, strength, on_kerbs, seed=int(c.get("id", i)) + 1)
        print(f"camera shake: car {c.get('number')}, on kerbs {100 * (kerb > 0.3).mean():.0f} % of the time", flush=True)
    return out


_SHAKE = {}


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


def auto_exposure(files, k, fps):
    """What a car's own camera does with its iris: into the shade it opens up, back in the sun it closes, always about half
    a second late. Files of one ride -> gain per frame, from the middle of the picture."""
    def look(f):
        a = np.asarray(Image.open(f).convert("L").resize((64, 36), Image.BILINEAR), np.float32)[6:27, 8:56]
        return float(np.exp(np.log(a.clip(4, 250)).mean()))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        L = np.log(np.array(list(ex.map(look, files))))
    usual = np.median(L)
    late, seen = np.empty(len(L)), L[:max(1, int(fps * 0.3))].mean()
    for i, x in enumerate(L):
        seen += (x - seen) * min(1.0, 1.0 / fps / (0.28 if x > seen else 0.5))     # closes faster than it opens
        late[i] = seen
    return np.exp(np.clip(-(late - usual) * k, -0.45, 0.45))


_GAIN = {}


def one(job):
    src, dst, kind, lines, day, i, size, car = job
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
    if kind == "car":
        if i in _GAIN:
            # the middle tones move by the gain, what's burnt out stays white
            a = 255 * (a.clip(0, 255) / 255) ** (np.log(110 / 255 * _GAIN[i]) / np.log(110 / 255))
        if car in _SHAKE:
            a = _SHAKE[car].warp(a, i - 1)
        Image.fromarray(small_sensor(cabin_camera(a, day), lines, i)).save(dst + ".small.png", compress_level=1)
        return
    a = phone(a, i) if kind else a
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(dst, compress_level=1)


def main():
    shot, src, dst = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    lines = int(float(sys.argv[4])) if len(sys.argv) > 4 else 540
    os.makedirs(dst, exist_ok=True)
    day = float(np.clip((shot.get("sun_elevation", 30.0) - 2.0) / 8.0, 0, 1)) * (1 - 0.7 * min(1.0, 2 * float(shot.get("rain", 0) or 0)))
    k, size, ride, fps = kinds(shot), (shot["width"], shot["height"]), rides(shot), shot["fps"]
    if "car" in k:
        _SHAKE.update(shakes(shot))
    del shot
    jobs = []
    for i, kind in enumerate(k, 1):
        f = f"f_{i:05d}.png"
        if os.path.exists(os.path.join(src, f)):
            jobs.append((os.path.join(src, f), os.path.join(dst, f), kind, lines, day, i, size, int(ride[i - 1])))
    iris = float(os.environ.get("LMU_IRIS", "0.3"))
    rides_ = []
    for j in jobs if iris > 0 else ():
        if j[2] == "car":
            if not rides_ or rides_[-1][-1][5] != j[5] - 1 or rides_[-1][-1][7] != j[7]:
                rides_.append([])
            rides_[-1].append(j)
    for r in rides_:
        if len(r) > fps:
            g = auto_exposure([j[0] for j in r], iris, fps)
            _GAIN.update({j[5]: float(x) for j, x in zip(r, g)})
            print(f"camera iris: {g.min():.2f} to {g.max():.2f}", flush=True)
    with ProcessPoolExecutor(max(2, min(8, (os.cpu_count() or 4) // 2))) as ex:
        list(ex.map(one, jobs, chunksize=4))
        # each stretch in a car goes over the link in one piece
        runs, last = [], None
        for j in jobs:
            if j[2] == "car":
                if last is None or last[5] != j[5] - 1 or last[7] != j[7]:
                    runs.append([])
                runs[-1].append(j[1])
                last = j
        small = [f + ".small.png" for r in runs for f in r]
        for w in [ex.submit(radio_link, r, [f + ".small.png" for f in r], size, lines, fps) for r in runs]:
            w.result()
    for f in small + [r[0] + ".small.png.mp4" for r in runs]:
        os.remove(f)
    print(f"real camera picture: {sum(j[2] == 'car' for j in jobs)} frames from a car's own camera ({lines} lines), "
          f"{sum(j[2] == 'fan' for j in jobs)} from a fan's phone, {sum(j[2] is None for j in jobs)} as rendered", flush=True)


if __name__ == "__main__":
    main()
