"""panels.py: where a prototype's nose and tail really part from the rest: along the gaps between its body panels, as its model has them.
The game's body is one mesh, but its panels don't touch: along the gaps the mesh is open, nearly all the way round. The cheapest cut from
one end to the middle runs along them (a minimum cut: what isn't open costs its length).
Runs with the system's Python (scipy): panels.py IN.npz OUT.npy"""
import sys
import numpy as np


def cut(P, F, on, yf, yr, R, zf, front, half, mid_=.45, flat=None):
    """P: corners of all faces after each other (car axes), F: how many each face has, on: which faces are painted bodywork.
    Returns for every face: does it come off (only where `on`)"""
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import maximum_flow, connected_components
    n = len(F)
    fs = np.repeat(np.arange(n), F)
    st = np.r_[0, np.cumsum(F)[:-1]]
    nx = np.arange(len(fs)) + 1
    nx[st + F - 1] = st
    key = np.round(P / .0012).astype(np.int64)
    _u, V = np.unique(key, axis=0, return_inverse=True)
    V = V.ravel()
    a, b = V, V[nx]
    L = np.linalg.norm(P - P[nx], axis=1)
    k = on[fs] & (a != b)
    lo, hi = np.minimum(a, b)[k], np.maximum(a, b)[k]
    e = lo * (V.max() + 1) + hi
    o = np.argsort(e, kind="stable")
    e, f, l = e[o], fs[k][o], L[k][o]
    same = np.flatnonzero(e[1:] == e[:-1])
    I, J, W = f[same], f[same + 1], l[same]
    p0 = P[st]                                                   # a fold in the metal is nearly as good as a gap
    c_ = np.cross(P - p0[fs], P[nx] - p0[fs])
    N = np.stack([np.add.reduceat(c_[:, j], st) for j in range(3)], 1)
    N /= np.maximum(1e-12, np.linalg.norm(N, axis=1))[:, None]
    bend = np.degrees(np.arccos(np.clip((N[I] * N[J]).sum(1), -1, 1)))
    mid = np.stack([np.add.reduceat(P[:, j], st) / F for j in range(3)], 1)
    from scipy.spatial import cKDTree
    use = np.flatnonzero(on)
    tree = cKDTree(mid[use])
    ed = P[nx][k][o][same] - P[k][o][same]
    m_ = P[k][o][same] + ed / 2
    t_ = np.cross((N[I] + N[J]), ed)
    t_ /= np.maximum(1e-9, np.linalg.norm(t_, axis=1))[:, None]
    n1, n2 = (N[use[tree.query(m_ + s * t_)[1]]] for s in (.014, -.014))
    fold = np.degrees(np.arccos(np.clip((n1 * n2).sum(1), -1, 1)))         # (rounded ones too)
    fold = np.where(fold > 120, 0, fold)
    W = W * (1 - .85 * np.clip((np.maximum(bend, fold) - 14) / 22, 0, 1))
    y, x, z = mid[:, 1], np.abs(mid[:, 0]), mid[:, 2]
    outer = x > .62 * half
    if front:                                                    # (what's on the monocoque in the middle stays: a hatch, the tow loop)
        src = on & ((y < yf - 1.0 * R) | outer & (y < yf + .62 * R))
        snk = on & ((y > yf + 3.2 * R) | (x < .42 * half) & (y > yf + mid_ * R))
        if flat is not None:                                     # (the middle has no gap: it's been cut straight across there)
            m_ = x < .5 * half
            src, snk = src & ~m_ | on & m_ & (y < flat), snk & ~m_ | on & m_ & (y >= flat)
    else:
        src = on & ((y > yr - .3 * R) & (z > zf + 1.25 * R) | (y > yr + 1.2 * R) & (z > zf + .3 * R))
        snk = on & ((y < yr - 4.6 * R) | outer & (z < zf + .2 * R) & (y < yr - 1.05 * R))
    cap = np.maximum(1, np.round(W * 2000)).astype(np.int64)
    S, T = n, n + 1
    big = 20_000_000
    i = np.r_[I, J, np.full(src.sum(), S), np.flatnonzero(snk)]
    j = np.r_[J, I, np.flatnonzero(src), np.full(snk.sum(), T)]
    c = np.r_[cap, cap, np.full(src.sum(), big), np.full(snk.sum(), big)]
    G = coo_matrix((c, (i, j)), shape=(n + 2, n + 2)).tocsr()
    G.data = np.minimum(G.data, 2**30).astype(np.int32)
    r = maximum_flow(G, S, T)
    left = (G - r.flow)
    left.data = (left.data > 0).astype(np.int8)
    left.eliminate_zeros()
    from scipy.sparse.csgraph import breadth_first_order
    got = np.zeros(n + 2, bool)
    got[breadth_first_order(left.tocsr(), S, return_predecessors=False)] = True
    # ---- pieces that hang on nothing: with what's nearest
    Adj = coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n))
    _m, lab = connected_components(Adj, directed=False)
    known = np.zeros(_m, bool)
    known[lab[src]] = known[lab[snk]] = True
    out = got[:n] & on
    lost = np.flatnonzero(on & ~known[lab])
    if len(lost):
        ok = np.flatnonzero(on & known[lab])
        d, q = cKDTree(mid[ok]).query(mid[lost], k=1)
        vote = np.zeros(_m)
        cnt = np.zeros(_m)
        np.add.at(vote, lab[lost], out[ok][q])
        np.add.at(cnt, lab[lost], 1)
        out[lost] = (vote / np.maximum(cnt, 1))[lab[lost]] > .5
    return out, r.flow_value / 2000


if __name__ == "__main__":
    Z = np.load(sys.argv[1])
    a = [Z["P"].astype(float), Z["F"], Z["on"], *[float(q) for q in Z["at"][:4]], bool(Z["at"][4]), float(Z["at"][5])]
    if len(Z["at"]) > 6:
        out, v = cut(*a, flat=float(Z["at"][6]))
    else:
        out, v = cut(*a)
        if a[7] and v > .2:
            o2, v2 = cut(*a, mid_=.8)
            if v2 < v - .15:
                out, v = o2, v2
    np.save(sys.argv[2], out)
    print(f"{v:.3f}")
