"""What the screens in the garages show: the running order, a map with everybody on it, and "the broadcast": earlier videos of the same
race (or the same track) with a timing tower over them. Small mp4s in OUT/tv, one picture per frame of the shot."""
import bisect, glob, json, os, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "..", "target", "release", "vcrdump")
W, H = 960, 540
BG, LINE, INK, DIM, ACC = (9, 13, 24), (26, 34, 54), (236, 240, 248), (138, 150, 172), (0, 158, 226)
CLASS = {"HYPER": (206, 30, 38), "LMP2": (24, 88, 178), "LMP3": (120, 60, 160), "GT3": (0, 128, 72), "GTE": (0, 128, 72)}


def font(size, bold=True):
    from PIL import ImageFont
    for f in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def colour(info):
    c = (info.get("class") or "").upper()
    return next((v for k, v in CLASS.items() if k in c), (70, 80, 100))


def short(n):
    n = re.sub(r"#\d+$", "", n or "").strip()
    p = n.split()
    return (p[0][0] + ". " + p[-1]).upper()[:17] if len(p) > 1 else n.upper()[:17]


def order(shot):
    """race_timing's rows round the shot: {cars, rows, length}"""
    sys.path.insert(0, HERE)
    import race_timing
    return race_timing.build(shot["replay_path"])


def gap(r, k):
    laps, secs = r[4 + k], r[1 + k]
    return f"+{laps} LAP{'S' if laps > 1 else ''}" if laps > 0 else f"+{secs:.3f}" if secs < 60 else f"+{int(secs // 60)}:{secs % 60:04.1f}"


def head(d, title, t, laps):
    d.rectangle((0, 0, W, 46), fill=(14, 22, 42))
    d.rectangle((0, 46, W, 49), fill=ACC)
    d.text((18, 23), title, font=font(23), fill=INK, anchor="lm")
    d.text((W - 18, 23), f"LAP {laps}    {int(t // 3600)}:{int(t // 60) % 60:02d}:{int(t) % 60:02d}", font=font(21), fill=INK, anchor="rm")


def times_page(R, row, t):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    rows = row[1]
    head(d, "TIMING", t - R.get("green", 0), max((r[3] for r in rows), default=0))
    n = min(20, len(rows))
    h = (H - 82) / max(12, n)
    f, s = font(int(h * .62)), font(13)
    for x, q, a in ((40, "POS", "mm"), (104, "NO", "mm"), (150, "DRIVER", "lm"), (450, "CAR", "lm"), (690, "LAPS", "rm"), (822, "GAP", "rm"), (942, "INT", "rm")):
        d.text((x, 64), q, font=s, fill=DIM, anchor=a)
    for i, r in enumerate(rows[:n]):
        c = R["cars"].get(str(r[0]), {})
        y = 78 + h * i
        if i % 2 == 0:
            d.rectangle((8, y, W - 8, y + h - 1), fill=(15, 20, 35))
        m = y + h / 2
        d.text((40, m), str(i + 1), font=f, fill=INK, anchor="mm")
        d.rounded_rectangle((76, y + 2, 132, y + h - 3), 4, fill=colour(c))
        d.text((104, m), str(c.get("number", "")), font=f, fill=(255, 255, 255), anchor="mm")
        d.text((150, m), short(c.get("name")), font=f, fill=INK, anchor="lm")
        d.text((450, m), re.sub(r"\s*(LMGT3|GT3)?\s*(Evo)?\s*(20\d\d)?$", "", str(c.get("car", "")))[:18], font=f, fill=DIM, anchor="lm")
        d.text((690, m), str(r[3]), font=f, fill=INK, anchor="rm")
        if r[6]:
            d.text((822, m), "IN PIT", font=f, fill=(255, 196, 0), anchor="rm")
        elif i:
            d.text((822, m), gap(r, 0), font=f, fill=INK, anchor="rm")
            d.text((942, m), gap(r, 1), font=f, fill=(120, 230, 140) if r[2] < 1 and not r[5] else DIM, anchor="rm")
    return im


def tower(im, R, row, t):
    """the running order down the left side of the broadcast"""
    from PIL import Image, ImageDraw
    d = ImageDraw.Draw(im, "RGBA")
    k = im.size[1] / 360
    f, s = font(int(11 * k)), font(int(10 * k))
    x0, y0, w, h = 10 * k, 12 * k, 134 * k, 15.5 * k
    d.rectangle((x0, y0, x0 + w, y0 + h * 1.2), fill=(9, 13, 24, 235))
    d.rectangle((x0, y0 + h * 1.2 - 2 * k, x0 + w, y0 + h * 1.2), fill=ACC)
    d.text((x0 + 6 * k, y0 + h * .56), "RACE", font=f, fill=INK, anchor="lm")
    d.text((x0 + w - 5 * k, y0 + h * .56), f"LAP {max((r[3] for r in row[1]), default=0)}", font=s, fill=INK, anchor="rm")
    for i, r in enumerate(row[1][:12]):
        c = R["cars"].get(str(r[0]), {})
        y = y0 + h * (1.3 + i)
        d.rectangle((x0, y, x0 + w, y + h - 1), fill=(9, 13, 24, 205))
        d.text((x0 + 9 * k, y + h / 2), str(i + 1), font=s, fill=INK, anchor="mm")
        d.rectangle((x0 + 18 * k, y + 1.5 * k, x0 + 41 * k, y + h - 2.5 * k), fill=(*colour(c), 255))
        d.text((x0 + 29.5 * k, y + h / 2), str(c.get("number", "")), font=s, fill=(255, 255, 255), anchor="mm")
        d.text((x0 + 46 * k, y + h / 2), re.sub(r"[^A-Z0-9]", "", short(c.get("name")).split(". ")[-1])[:3], font=s, fill=INK, anchor="lm")
        d.text((x0 + w - 5 * k, y + h / 2), "PIT" if r[6] else "LEADER" if not i else gap(r, 1).replace(" LAPS", "L").replace(" LAP", "L")[:7], font=s, fill=(255, 196, 0) if r[6] else INK, anchor="rm")
    d.rectangle((im.size[0] - 46 * k, y0, im.size[0] - 10 * k, y0 + h), fill=(200, 20, 30, 255))
    d.text((im.size[0] - 28 * k, y0 + h / 2), "LIVE", font=s, fill=(255, 255, 255), anchor="mm")
    return im


def official(shot, R, hz=4):
    """LMU's own WEC tower (tv_overlay.py), `hz` pictures a second with nothing behind it: [file], or [] when that doesn't work here"""
    n, fps, t0 = int(shot["frame_count"]), float(shot["fps"]), float(shot.get("start_time") or 0)
    d = os.path.join(shot["out_dir"], "tv")
    o = os.path.join(d, "tower")
    k = int(np.ceil(n / fps * hz)) + 1
    try:
        json.dump(R, open(os.path.join(d, "race.json"), "w"), separators=(",", ":"))
        json.dump([[i + 1, t0 + i / hz] for i in range(k)], open(os.path.join(d, "tower.json"), "w"))
        subprocess.run([sys.executable if "python" in os.path.basename(sys.executable) else "python3", os.path.join(HERE, "tv_overlay.py"), "--race", os.path.join(d, "race.json"),
                        "--map", os.path.join(d, "tower.json"), "--no-driver", "--fps", str(hz), o], check=True, timeout=60 + k * .5, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        f = [os.path.join(o, f"o_{i + 1:05d}.png") for i in range(k)]
        return f if all(os.path.exists(x) for x in f) else []
    except Exception as e:  # noqa: BLE001
        print(f"garage screens: the WEC tower: {type(e).__name__} {str(e)[:160]}", flush=True)
        return []


def places(shot, hz=6):
    tmp = os.path.join(shot["out_dir"], "tv", "positions.bin")
    try:
        subprocess.run([EXE, shot["replay_path"], "--positions", tmp, str(hz)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=True)
        with open(tmp, "rb") as fh:
            h = json.loads(fh.readline())
            A = np.frombuffer(fh.read(), "<f4").reshape(len(h["cars"]), h["n"], 3)[..., [0, 2]].copy()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return h, A


class Map:
    def __init__(self, h, A, R):
        from PIL import Image, ImageDraw
        self.h, self.A, self.R = h, A, R
        v = np.linalg.norm(np.diff(A, axis=1), axis=2) * h["hz"]
        best = int(np.nanargmax(np.where(np.isfinite(v), v > 25, 0).sum(1)))      # the line of who drove most
        q = A[best][:-1][(v[best] > 14) & (v[best] < 110)]
        q = q[np.isfinite(q).all(1)][:int(400 * h["hz"])]
        c = q.mean(0)
        u = np.linalg.svd(q - c, full_matrices=False)[2]
        if np.linalg.det(u) < 0:                                 # turned, never mirrored
            u[1] *= -1
        self.M = lambda p: (p - c) @ u.T
        p = self.M(q)
        lo, hi = p.min(0), p.max(0)
        k = min((W - 330) / (hi - lo)[0], (H - 120) / (hi - lo)[1])
        o = np.array([270 + (W - 300) / 2, 50 + (H - 50) / 2]) - (lo + hi) / 2 * k
        self.at = lambda p: self.M(p) * k + o
        self.im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(self.im)
        p = self.at(q)
        jump = np.linalg.norm(np.diff(p, axis=0), axis=1) > 40
        for wd, col in ((13, LINE), (7, (96, 108, 134))):
            for piece in np.split(p, np.flatnonzero(jump) + 1):
                if len(piece) > 2:
                    d.line([tuple(x) for x in piece], fill=col, width=wd, joint="curve")

    def page(self, row, t):
        from PIL import ImageDraw
        im = self.im.copy()
        d = ImageDraw.Draw(im)
        head(d, "TRACK", t - self.R.get("green", 0), max((r[3] for r in row[1]), default=0))
        i = (t - self.h["start"]) * self.h["hz"]
        a = int(np.clip(i, 0, self.h["n"] - 2))
        w = float(np.clip(i - a, 0, 1))
        ids = [c["id"] for c in self.h["cars"]]
        s, f = font(13), font(17)
        for k, r in reversed(list(enumerate(row[1]))):
            if r[0] not in ids:
                continue
            q = self.A[ids.index(r[0])]
            p = q[a] * (1 - w) + q[a + 1] * w
            if not np.isfinite(p).all():
                continue
            x, y = self.at(p[None])[0]
            c = self.R["cars"].get(str(r[0]), {})
            d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=colour(c), outline=(255, 255, 255) if k < 3 else (20, 26, 42), width=2)
            d.text((x, y), str(c.get("number", ""))[:3], font=s, fill=(255, 255, 255), anchor="mm")
        for k, r in enumerate(row[1][:15]):
            c = self.R["cars"].get(str(r[0]), {})
            y = 74 + k * 30
            d.text((34, y), str(k + 1), font=f, fill=DIM, anchor="mm")
            d.rounded_rectangle((52, y - 12, 100, y + 12), 4, fill=colour(c))
            d.text((76, y), str(c.get("number", "")), font=f, fill=(255, 255, 255), anchor="mm")
            d.text((110, y), short(c.get("name")).split(". ")[-1][:11], font=f, fill=INK, anchor="lm")
        return im


def write(path, frames, fps, size):
    """frames: pictures one after the other"""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "16", "-pix_fmt", "yuv420p", "-g", "30", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    return path if p.returncode == 0 else None


def films(shot):
    """finished videos to show as the broadcast: of this race first, then of this track. [(file, seconds)]"""
    root = os.path.join(HERE, "..", "renders")
    me = os.path.basename(os.path.normpath(shot["out_dir"]))
    rep, tr = os.path.basename(shot.get("replay") or shot.get("replay_path") or ""), shot.get("track_name")
    got = []
    for j in glob.glob(os.path.join(root, "*", "shot.json")):
        d = os.path.dirname(j)
        v = os.path.join(d, "video.mp4")
        if os.path.basename(d) == me or not os.path.exists(v) or os.path.getsize(v) < 200000:
            continue
        with open(j, errors="ignore") as fh:
            h = fh.read(3000)
        same = f'"{rep}"' in h
        if not same and f'"track_name": "{tr}"' not in h and f'"track_name":"{tr}"' not in h:
            continue
        try:
            s = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v], capture_output=True, text=True, timeout=20).stdout)
        except ValueError:
            continue
        if s > 3:
            got.append((not same, -os.path.getmtime(v), v, s))
    return [(v, s) for _a, _b, v, s in sorted(got)[:4]]


def pages(shot):
    """makes the three films. Returns {race, times, map: (file, frames)}"""
    out = os.path.join(shot["out_dir"], "tv")
    os.makedirs(out, exist_ok=True)
    n, fps, t0 = int(shot["frame_count"]), float(shot["fps"]), float(shot.get("start_time") or 0)
    R = order(shot)
    T = [r[0] for r in R["rows"]]
    at = lambda t: R["rows"][max(0, min(len(T) - 1, bisect.bisect_right(T, t) - 1))]
    got = {}

    def held(draw, hz):
        """a page drawn `hz` times a second and held in between"""
        last, im = None, None
        for f in range(n):
            t = t0 + f / fps
            k = int(t * hz)
            if k != last:
                last, im = k, draw(at(t), t)
            yield im
    p = write(os.path.join(out, "times.mp4"), held(lambda row, t: times_page(R, row, t), 2), fps, (W, H))
    if p:
        got["times"] = (p, n)
    M = Map(*places(shot), R)
    p = write(os.path.join(out, "map.mp4"), held(M.page, min(fps, 12)), fps, (W, H))
    if p:
        got["map"] = (p, n)
    F = films(shot)
    T_ = official(shot, R) if F else []

    def broadcast():
        w, h = 960, 540
        left, k = n, 0
        from PIL import Image
        on = [None, None]

        def over(im, t):
            if not T_:
                return tower(im, R, at(t), t)
            i = min(len(T_) - 1, int((t - t0) * 4))
            if on[0] != i:
                on[:] = i, Image.open(T_[i]).convert("RGBA").resize((w, h), Image.LANCZOS)
            im.paste(on[1], (0, 0), on[1])
            return im
        while left > 0:
            v, s = F[k % len(F)]
            q = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(0, s * .15):.2f}", "-i", v, "-t", "11", "-vf", f"fps={fps:g},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 stdout=subprocess.PIPE)
            some = False
            while left > 0:
                b = q.stdout.read(w * h * 3)
                if len(b) < w * h * 3:
                    break
                some = True
                t = t0 + (n - left) / fps
                yield over(Image.frombuffer("RGB", (w, h), b).copy(), t)
                left -= 1
            q.kill()
            k += 1
            if not some and k > 8:
                while left > 0:
                    yield Image.new("RGB", (w, h), BG)
                    left -= 1
    if F:
        p = write(os.path.join(out, "race.mp4"), broadcast(), fps, (960, 540))
        if p:
            got["race"] = (p, n)
    got.setdefault("race", got.get("map"))
    return {k: v for k, v in got.items() if v}


if __name__ == "__main__":
    s = json.load(open(sys.argv[1]))
    print(json.dumps(pages(s)))
