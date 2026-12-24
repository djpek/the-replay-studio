"""How long is left of a render, from real frames.

A few frames spread over the whole video are rendered first (they are kept, so nothing is rendered twice). They show
where smoke, trees or close cars make frames slow, before the render gets there. Every finished frame after that makes
the picture finer, and how the last frames compared to what was expected corrects for a busy PC.
Finished renders are noted in models/lmu/render_times.json: the studio's estimate before a render comes from there."""
import json, os, time
import numpy as np

HIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "lmu", "render_times.json")


def scout_step(n, done):
    """Every how many frames to look ahead, or 0 (too short, or mostly done already)."""
    if n - done < 60 or os.environ.get("LMU_SCOUT") == "0":
        return 0
    return max(5, int(round((n - 1) / np.clip(n / 25, 7, 24))))


def history():
    try:
        return json.load(open(HIST))
    except (OSError, ValueError):
        return []


class Eta:
    def __init__(self, shot, done=()):
        self.n, self.fps = shot["frame_count"], shot["fps"]
        self.shot = {k: shot.get(k) for k in ("engine", "width", "height", "samples")}
        self.smoke = np.array(shot.get("smoke") or [0.0] * self.n, float)[: self.n]
        self.done = set(done)
        self.t = {}                                   # frame -> seconds
        self.off = []                                 # log(real / expected) of the latest frames
        self.first = True
        h = [p for p in history() if p.get("cycles")] or [{"tail": 25.0, "tail_per_s": 1.5}]
        self.tail = h[-1]["tail"] + h[-1].get("tail_per_s", 0) * self.n / self.fps

    def expect(self, frames):
        k = np.array(sorted(self.t))
        if not len(k):
            return None
        v = np.array([self.t[i] for i in k])
        if len(k) > 6:                                # one odd frame (something else had the card) isn't the scene
            pad = np.pad(v, 1, "edge")
            v = np.minimum(v, 1.6 * np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), 0))
        # between two frames that were rendered: the smoke the replay promises there shapes the way from one to the other
        w = lambda f: 1 + 0.4 * self.smoke[np.clip(np.asarray(f) - 1, 0, self.n - 1)]
        return np.interp(frames, k, v / w(k)) * w(frames)

    def add(self, frame, secs):
        self.done.add(frame)
        if self.first:                                # has the scene's upload to the card in it
            self.first = False
            return
        e = self.expect([frame])
        if e is not None and len(self.t) > 5:
            self.off = (self.off + [float(np.log(max(secs, 0.1) / max(e[0], 0.1)))])[-12:]
        self.t[frame] = secs

    def left(self):
        todo = np.array([f for f in range(1, self.n + 1) if f not in self.done])
        if not len(todo):
            return self.tail
        e = self.expect(todo)
        if e is None:
            return None
        k = float(np.exp(np.median(self.off))) if len(self.off) >= 6 else 1.0
        # what the last frames were off by fades out over the next ones
        k = 1 + (np.clip(k, 0.5, 2.0) - 1) * np.exp(-np.arange(len(todo)) / 20.0)
        return float((e * k).sum()) + self.tail

    def note(self, build, tail, work=None):
        """Keep what this render took. `work`: megapixels (of 1920x1080) really rendered, times samples."""
        f = np.array(sorted(self.t))
        if len(f) < 30 or self.shot["engine"] != "CYCLES":
            return
        v, s = np.array([self.t[i] for i in f]), self.smoke[f - 1]
        smoke = 1.0
        if (s > 0.4).sum() > 10 and (s < 0.15).sum() > 10:
            a, *_ = np.linalg.lstsq(np.c_[np.ones(len(s)), s], v, rcond=None)
            smoke = float(np.clip(a[1] / max(a[0], 1), 0.1, 3.0))
        per = 1.5
        e = {"cycles": True, "work": round(work or self.shot["width"] * self.shot["height"] / 2073600 * self.shot["samples"], 2),
             "clear": round(float(np.mean(v) / np.mean(1 + smoke * s)), 2), "smoke": round(smoke, 2), "build": round(build, 1),
             "tail": round(max(5.0, tail - per * self.n / self.fps), 1), "tail_per_s": per, "frames": self.n,
             "when": time.strftime("%Y-%m-%d %H:%M")}
        h = (history() + [e])[-40:]
        with open(HIST + ".new", "w") as o:
            json.dump(h, o, indent=1)
        os.replace(HIST + ".new", HIST)
        print("render time noted:", e, flush=True)
