"""space.py: people don't go through each other. The whole crew's ways are worked out once without building anybody; who's on the move
then makes room for the others, and with that the crew is built."""
import numpy as np

ROOM = .56              # between the middles of two people (m)
STEP = .1


def _smooth(v, s):
    k = np.hanning(max(3, int(s / STEP) | 1) + 2)[1:-1]
    a = len(k) // 2
    return np.stack([np.convolve(np.pad(v[:, j], a, "edge"), k / k.sum(), "valid") for j in range(v.shape[1])], 1)


def part(tracks, ta, tb, car=None):
    """tracks: [dict(path [(t, x, y)], held, J)] -> offsets: [(times, N x 2 in the track's own axes) or None]. car: (its axes, half its
    width, front end, rear end, from, to): where it stands"""
    U = np.arange(ta, tb, STEP)
    N, K = len(tracks), len(U)
    if N < 2 or K < 10:
        return [None] * N
    X, M = np.empty((N, K, 2)), np.empty((N, K))
    for i, q in enumerate(tracks):
        T = [k[0] for k in q["path"]]
        p = np.stack([np.interp(U, T, [k[j] for k in q["path"]]) for j in (1, 2)], 1)
        X[i] = p @ q["J"][:2, :2].T + q["J"][:2, 3]
        sp = np.linalg.norm(np.gradient(X[i], STEP, axis=0), axis=1)
        fixed = np.zeros(K, bool)
        e = np.flatnonzero(np.diff(np.r_[False, sp < .15, False].astype(int)))
        for a, b in zip(e[::2], e[1::2]):
            if (b - a) * STEP > .3:
                fixed[a:b] = True
        for a, b in q["held"]:
            fixed |= (U > a - .1) & (U < b + .1)
        near = np.full(K, 1e9)
        f = np.flatnonzero(fixed)
        if len(f):
            j = np.clip(np.searchsorted(f, np.arange(K)), 0, len(f) - 1)
            near = np.minimum(np.abs(f[j] - np.arange(K)), np.abs(f[np.maximum(j - 1, 0)] - np.arange(K))) * STEP
        M[i] = np.clip(near / .45, 0, 1)
    O = np.zeros_like(X)
    I, J_ = np.triu_indices(N, 1)
    for it in range(60):
        Y = X + O
        F, hits = np.zeros_like(X), 0
        d = Y[I] - Y[J_]
        D = np.linalg.norm(d, axis=2)
        V = np.gradient(Y, STEP, axis=1)
        for p in np.flatnonzero((D < ROOM - .02).any(1)):
            i, j = I[p], J_[p]
            e = np.flatnonzero(np.diff(np.r_[False, D[p] < ROOM - .02, False].astype(int)))
            for a, b in zip(e[::2], e[1::2]):
                w = M[i, a:b] + M[j, a:b]
                if w.max() < .05:
                    continue
                hits += 1
                m = a + int(np.argmin(D[p, a:b]))
                v = V[i, m] - V[j, m]
                s = np.linalg.norm(v)
                if s > .5:                                       # they pass: each to his side
                    n = np.array([-v[1], v[0]]) / s
                    c = float(d[p, m] @ n)
                    n = n if c > 1e-3 or (abs(c) <= 1e-3 and (i + j) % 2) else -n
                    along = d[p, a:b] @ (v / s)
                    want = np.sqrt(np.maximum(0, ROOM ** 2 - np.minimum(along, ROOM) ** 2))
                    q = np.outer(np.maximum(0, want - d[p, a:b] @ n), n)
                else:
                    q = d[p, a:b] / np.maximum(D[p, a:b, None], .05) * (ROOM - D[p, a:b])[:, None]
                w = np.maximum(w, 1e-6)
                F[i, a:b] += q * (M[i, a:b] / w)[:, None]
                F[j, a:b] -= q * (M[j, a:b] / w)[:, None]
        for i in range(N):
            if np.abs(F[i]).max() > 1e-4 or np.abs(O[i]).max() > 1e-4:
                o = O[i] + .8 * F[i]
                o = _smooth(o, .7) * .35 + o * .65
                if car is not None:                              # not into the car
                    Jc, half, y0, y1, c0, c1 = car
                    q = (X[i] + o - Jc[:2, 3]) @ Jc[:2, :2]
                    h, l0, l1 = half + .24, y0 - .26, y1 + .26
                    inn = (np.abs(q[:, 0]) < h) & (q[:, 1] > l0) & (q[:, 1] < l1) & (U > c0) & (U < c1) & (np.linalg.norm(o, axis=1) > .02)
                    if inn.any():
                        gap = np.stack([h - np.abs(q[:, 0]), q[:, 1] - l0, l1 - q[:, 1]], 1)
                        k = gap.argmin(1)
                        r = np.zeros_like(q)
                        r[:, 0] = np.where(k == 0, np.sign(q[:, 0]) * gap[:, 0], 0)
                        r[:, 1] = np.where(k == 1, -gap[:, 1], np.where(k == 2, gap[:, 2], 0))
                        o = o + (r @ Jc[:2, :2].T) * inn[:, None]
                l = np.linalg.norm(o, axis=1, keepdims=True)
                O[i] = o * np.minimum(1, 1.3 / np.maximum(l, 1e-6)) * np.clip(M[i] * 1.6, 0, 1)[:, None]
        if not hits:
            break
    left = 0
    Y = X + O
    D = np.linalg.norm(Y[I] - Y[J_], axis=2)
    left = int(((D < .32) & ((M[I] + M[J_]) > .1)).any(1).sum())
    out = []
    for i, q in enumerate(tracks):
        o = _smooth(O[i], .7) @ q["J"][:2, :2]
        out.append((U, o) if np.abs(o).max() > .03 else None)
    print(f"crew: {N} people, {sum(o is not None for o in out)} of them make room for somebody" + (f", {left} pairs still too close" if left else ""), flush=True)
    return out


def moved(path, off):
    """his way with that offset"""
    if off is None:
        return path
    U, o = off
    T = np.array([k[0] for k in path], float)
    P = np.array([k[1:3] for k in path], float)
    s = np.abs(o).max(1) > .002
    if not s.any():
        return path
    a, b = max(0, np.flatnonzero(s)[0] - 1), min(len(U) - 1, np.flatnonzero(s)[-1] + 1)
    t = np.unique(np.r_[T, U[a:b + 1]])
    x = np.stack([np.interp(t, T, P[:, j]) + np.interp(t, U, o[:, j], left=0, right=0) for j in (0, 1)], 1)
    return [(float(p), float(q[0]), float(q[1])) for p, q in zip(t, x)]
