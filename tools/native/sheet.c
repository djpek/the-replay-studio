/* sheet.c : a car's outer skin as thin sheet (nodes ~2.5 cm apart) through a crash.
   Every edge is a stiff strip that gives for good past its yield and rips when it is pulled too far; every pair of triangles
   that share an edge is a hinge that springs back a little and stays folded beyond that. The skin sits on the car's structure
   (which moves as soft.py found) with fasteners that slip and let go, can't go into it, nor into what was hit, nor into itself.
   Everything in the car's own axes, SI units. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
typedef float f;
#define MIN(a,b) ((a)<(b)?(a):(b))
#define MAX(a,b) ((a)>(b)?(a):(b))
static inline f clampf(f x, f a, f b) { return x < a ? a : x > b ? b : x; }

typedef struct {
    int nn, ne, nh, ns, nt, nk, rec, steps_per_sample, threads, nw, nf;
    /* what was hit: nt tyres (cylinders), or nk points along a rail / wall, or a box */
    f dt, ke, ey, cdamp, kb, thy, kc, mu, floor_z, h, tyre_r, tyre_h, rail_half, rail_wave, box_x, box_y, box_top, vmax;
} Par;

/* node -> its elements */
static void incidence(int nn, int nel, int k, const int *el, int **start, int **item) {
    int *s = calloc(nn + 1, sizeof(int)), *it = malloc(sizeof(int) * (size_t)nel * k + 4);
    for (long i = 0; i < (long)nel * k; i++) s[el[i] + 1]++;
    for (int i = 0; i < nn; i++) s[i + 1] += s[i];
    int *c = malloc(sizeof(int) * (nn + 1));
    memcpy(c, s, sizeof(int) * (nn + 1));
    for (long i = 0; i < (long)nel * k; i++) it[c[el[i]]++] = (int)i;
    free(c);
    *start = s; *item = it;
}

/* returns the number of steps done, negative if it blew up */
int sheet_run(const Par *P, const f *X0, f *x, f *v, const f *m, const int *E, const f *L00, f *L0, const f *brk, unsigned char *torn,
              const int *H, const f *kbh, f *th0, const f *thr, const f *km, const f *fm, const f *eb, f *off, unsigned char *held, unsigned char *edge /* nodes at a rim or a rip */, const f *nin, const f *gap,
              const f *U /* ns*nn*3 */, const f *acc /* ns*3 */, const f *T /* ns*nt*3 or ns*nk*3 */, const f *N /* ns*3: rail normal */, const f *BC, const f *BR /* box */, const f *WH /* ns*nw*5: a wheel's middle, radius, half its width */,
              const int *fi /* nn: which frame place lies behind it, or -1 */, const f *FX /* nf*3 */, const f *FU /* ns*nf*3: how far they've moved */,
              f *out /* (ns/rec+1)*nn*3 */) {
    const int nn = P->nn, ne = P->ne, nh = P->nh;
    const f dt = P->dt;
    omp_set_num_threads(P->threads);
    int *es, *ei, *hs, *hi;
    incidence(nn, ne, 2, E, &es, &ei);
    incidence(nn, nh, 4, H, &hs, &hi);
    f *Fe = calloc((size_t)ne * 3 + 8, sizeof(f)), *Fh = calloc((size_t)nh * 12 + 8, sizeof(f)), *Fs = calloc((size_t)nn * 3 + 8, sizeof(f));
    /* self contact: a grid of cells as wide as the reach */
    const f reach = P->h * .72f, cell = P->h * 1.35f;
    const int HB = 1 << 16;
    int *head = malloc(sizeof(int) * HB), *next = malloc(sizeof(int) * nn);
    int cap = 24, *cand = malloc(sizeof(int) * (size_t)nn * cap), *nc = calloc(nn, sizeof(int));
    int tcap = 6, *tc = malloc(sizeof(int) * (size_t)nn * tcap), *ntc = calloc(nn, sizeof(int));
    int nout = 0, bad = 0, done = 0, quiet = 0, met = 0, still = 0;
    for (int s = 0; s < P->ns - 1 && !bad; s++) {
        if (s % P->rec == 0) { memcpy(out + (size_t)nout * nn * 3, x, sizeof(f) * nn * 3); nout++; }
        if (still) { continue; }
        const f calm = met && quiet > 14 ? 28.f : 3.f;
        int touched = 0; f fast = 0;
        const f *U0 = U + (size_t)s * nn * 3, *U1 = U0 + (size_t)nn * 3;
        const f idts = 1.f / (dt * P->steps_per_sample);
        /* who is near whom for the next while */
        memset(head, -1, sizeof(int) * HB);
#define KEY(a, b, c) ((unsigned)((a) * 73856093 ^ (b) * 19349663 ^ (c) * 83492791) & (HB - 1))
        for (int i = 0; i < nn; i++) {
            int a = (int)floorf(x[3 * i] / cell), b = (int)floorf(x[3 * i + 1] / cell), c = (int)floorf(x[3 * i + 2] / cell);
            unsigned k = KEY(a, b, c);
            next[i] = head[k]; head[k] = i;
        }
#pragma omp parallel for schedule(dynamic, 512)
        for (int i = 0; i < nn; i++) {
            nc[i] = 0;
            const f *xi = x + 3 * i, *Xi = X0 + 3 * i;
            f mv = 0;
            for (int c = 0; c < 3; c++) { f d = xi[c] - Xi[c]; mv += d * d; }
            int a = (int)floorf(xi[0] / cell), b = (int)floorf(xi[1] / cell), g = (int)floorf(xi[2] / cell);
            if (mv > 4e-4f)
            for (int da = -1; da <= 1; da++) for (int db = -1; db <= 1; db++) for (int dg = -1; dg <= 1; dg++)
                for (int j = head[KEY(a + da, b + db, g + dg)]; j >= 0; j = next[j]) {
                    if (j == i || nc[i] >= cap) continue;
                    f d2 = 0, r2 = 0;
                    for (int c = 0; c < 3; c++) { f d = x[3 * j + c] - xi[c], r = X0[3 * j + c] - Xi[c]; d2 += d * d; r2 += r * r; }
                    if (d2 > cell * cell || r2 < 4.4f * P->h * P->h) continue;
                    int dup = 0;
                    for (int q = 0; q < nc[i]; q++) dup |= cand[i * cap + q] == j;
                    if (!dup) cand[i * cap + nc[i]++] = j;
                }
            ntc[i] = 0;
            if (P->nt) {
                const f *Y = T + (size_t)s * P->nt * 3;
                for (int j = 0; j < P->nt && ntc[i] < tcap; j++) {
                    f dx = xi[0] - Y[3 * j], dy = xi[1] - Y[3 * j + 1], dz = xi[2] - Y[3 * j + 2];
                    f R = P->tyre_r + .11f;
                    if (dx * dx + dy * dy < R * R && fabsf(dz) < P->tyre_h + .07f) tc[i * tcap + ntc[i]++] = j;
                }
            }
        }
#pragma omp parallel
        for (int st = 0; st < P->steps_per_sample; st++) {
            const f w = (st + .5f) / P->steps_per_sample, w1 = 1 - w;
#pragma omp for schedule(static)
            for (int e = 0; e < ne; e++) {
                f *F = Fe + 3 * e;
                if (torn[e]) { F[0] = F[1] = F[2] = 0; continue; }
                const f *a = x + 3 * E[2 * e], *b = x + 3 * E[2 * e + 1], *va = v + 3 * E[2 * e], *vb = v + 3 * E[2 * e + 1];
                f d0 = b[0] - a[0], d1 = b[1] - a[1], d2 = b[2] - a[2];
                f L = sqrtf(d0 * d0 + d1 * d1 + d2 * d2) + 1e-9f, iL = 1 / L;
                f rv = ((vb[0] - va[0]) * d0 + (vb[1] - va[1]) * d1 + (vb[2] - va[2]) * d2) * iL;
                f lim = P->ke * P->ey * L00[e] * (1 + 7.f * fabsf(L0[e] / L00[e] - 1));
                f fo = P->ke * (L - L0[e]);
                if (fo > lim) { L0[e] = L - lim / P->ke; fo = lim; }
                else if (fo < -lim) { L0[e] = MAX(L + lim / P->ke, .55f * L00[e]); fo = P->ke * (L - L0[e]); }
                {                                                            /* a rip runs on from an edge; out in the middle it takes far more */
                    f most = brk[e] * MAX(L00[e], .9f * P->h) * ((edge[E[2 * e]] | edge[E[2 * e + 1]]) ? 1.f : 2.6f);
                    if (L - L00[e] > most) { torn[e] = 1; edge[E[2 * e]] = edge[E[2 * e + 1]] = 1; F[0] = F[1] = F[2] = 0; continue; }
                }
                fo += clampf(P->cdamp * rv, -2 * lim, 2 * lim);
                fo *= iL;
                F[0] = fo * d0; F[1] = fo * d1; F[2] = fo * d2;
            }
#pragma omp for schedule(static)
            for (int q = 0; q < nh; q++) {
                f *F = Fh + 12 * q;
                memset(F, 0, 12 * sizeof(f));
                if (kbh[q] <= 0) continue;
                const f *a = x + 3 * H[4 * q], *b = x + 3 * H[4 * q + 1], *c = x + 3 * H[4 * q + 2], *d = x + 3 * H[4 * q + 3];
                /* a-b the hinge, c and d the tips */
                f e[3], ac[3], ad[3], bc[3], bd[3], n1[3], n2[3];
                for (int k = 0; k < 3; k++) { e[k] = b[k] - a[k]; ac[k] = c[k] - a[k]; ad[k] = d[k] - a[k]; bc[k] = c[k] - b[k]; bd[k] = d[k] - b[k]; }
                n1[0] = e[1] * ac[2] - e[2] * ac[1]; n1[1] = e[2] * ac[0] - e[0] * ac[2]; n1[2] = e[0] * ac[1] - e[1] * ac[0];
                n2[0] = ad[1] * e[2] - ad[2] * e[1]; n2[1] = ad[2] * e[0] - ad[0] * e[2]; n2[2] = ad[0] * e[1] - ad[1] * e[0];
                f l1 = n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2], l2 = n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2], le2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                f floor2 = 4e-3f * P->h * P->h * P->h * P->h;
                if (l1 < floor2 || l2 < floor2 || le2 < 1e-6f) continue;
                f le = sqrtf(le2), il = 1 / sqrtf(l1 * l2);
                f cs = (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) * il;
                f cr0 = n1[1] * n2[2] - n1[2] * n2[1], cr1 = n1[2] * n2[0] - n1[0] * n2[2], cr2 = n1[0] * n2[1] - n1[1] * n2[0];
                f sn = (cr0 * e[0] + cr1 * e[1] + cr2 * e[2]) * il / le;
                f th = atan2f(sn, cs);
                f de = th - th0[q];
                if (de > 3.14159f) de -= 6.28318f; else if (de < -3.14159f) de += 6.28318f;
                f ty = P->thy * (1 + .8f * MIN(fabsf(th0[q] - thr[q]), 1.5f));
                if (de > ty) { th0[q] += de - ty; de = ty; } else if (de < -ty) { th0[q] += de + ty; de = -ty; }
                /* gradients of the angle */
                f g1 = le / l1, g2 = le / l2, ie = 1 / le;
                f sb1 = (bc[0] * e[0] + bc[1] * e[1] + bc[2] * e[2]) * ie, sa1 = (ac[0] * e[0] + ac[1] * e[1] + ac[2] * e[2]) * ie;
                f sb2 = (bd[0] * e[0] + bd[1] * e[1] + bd[2] * e[2]) * ie, sa2 = (ad[0] * e[0] + ad[1] * e[1] + ad[2] * e[2]) * ie;
                f M = kbh[q] * de;
                /* n1 turns with c, n2 with d */
                f Gc[3], Gd[3], Ga[3], Gb[3], rate = 0;
                for (int k = 0; k < 3; k++) {
                    Gc[k] = -n1[k] * g1; Gd[k] = -n2[k] * g2;
                    Ga[k] = -(n1[k] / l1) * sb1 - (n2[k] / l2) * sb2;
                    Gb[k] = (n1[k] / l1) * sa1 + (n2[k] / l2) * sa2;
                    rate += Gc[k] * v[3 * H[4 * q + 2] + k] + Gd[k] * v[3 * H[4 * q + 3] + k] + Ga[k] * v[3 * H[4 * q] + k] + Gb[k] * v[3 * H[4 * q + 1] + k];
                }
                M += clampf(kbh[q] * 6e-5f * rate, -kbh[q] * ty, kbh[q] * ty);
                f gm = 0;
                for (int k = 0; k < 3; k++) { gm = MAX(gm, fabsf(Gc[k])); gm = MAX(gm, fabsf(Gd[k])); }
                if (gm > 160.f) M *= 160.f / gm;
                for (int k = 0; k < 3; k++) { F[k] = -M * Ga[k]; F[3 + k] = -M * Gb[k]; F[6 + k] = -M * Gc[k]; F[9 + k] = -M * Gd[k]; }
            }
            /* everything at the nodes */
#pragma omp for schedule(static)
            for (int i = 0; i < nn; i++) {
                f F[3] = {0, 0, 0};
                for (int k = es[i]; k < es[i + 1]; k++) {
                    int it = ei[k]; const f *g = Fe + 3 * (it >> 1); f sg = (it & 1) ? -1.f : 1.f;
                    F[0] += sg * g[0]; F[1] += sg * g[1]; F[2] += sg * g[2];
                }
                for (int k = hs[i]; k < hs[i + 1]; k++) { const f *g = Fh + 3 * hi[k]; F[0] += g[0]; F[1] += g[1]; F[2] += g[2]; }
                const f *xi = x + 3 * i; f *vi = v + 3 * i;
                /* the structure underneath */
                f e[3], sv[3], en = 0;
                for (int c = 0; c < 3; c++) {
                    f u0 = U0[3 * i + c], u1 = U1[3 * i + c];
                    e[c] = xi[c] - (X0[3 * i + c] + u0 * w1 + u1 * w);
                    sv[c] = (u1 - u0) * idts;
                    en += e[c] * nin[3 * i + c];
                }
                if (held[i]) {
                    f *o = off + 3 * i, r[3], q = 0, le = 0;
                    for (int c = 0; c < 3; c++) { r[c] = e[c] - o[c]; q += r[c] * r[c]; le += e[c] * e[c]; }
                    q = sqrtf(q);
                    f fo = km[i] * q;
                    if (fo > fm[i]) { f k = 1 - fm[i] / fo; for (int c = 0; c < 3; c++) { o[c] += r[c] * k; r[c] *= 1 - k; } }
                    for (int c = 0; c < 3; c++) F[c] -= km[i] * r[c] + 2.f * sqrtf(km[i] * m[i]) * .35f * (vi[c] - sv[c]);
                    if (le > eb[i] * eb[i]) held[i] = 0;
                }
                if (en > gap[i]) {
                    f p = MIN(en - gap[i], .03f), vn = 0;
                    for (int c = 0; c < 3; c++) vn += (vi[c] - sv[c]) * nin[3 * i + c];
                    f fo = P->kc * p + 1.2f * MAX(vn, 0.f) * sqrtf(P->kc * m[i]);
                    for (int c = 0; c < 3; c++) F[c] -= fo * nin[3 * i + c];
                }
                /* the frame, engine, radiators behind it: hard */
                if (P->nf && fi[i] >= 0) {
                    const f *X = FX + 3 * fi[i], *A = FU + ((size_t)s * P->nf + fi[i]) * 3, *Bq = A + (size_t)P->nf * 3, *nn_ = nin + 3 * i;
                    f d[3], in = 0, l2 = 0, vn = 0;
                    for (int c = 0; c < 3; c++) { d[c] = xi[c] - (X[c] + A[c] * w1 + Bq[c] * w); in += d[c] * nn_[c]; }
                    for (int c = 0; c < 3; c++) { f t = d[c] - in * nn_[c]; l2 += t * t; vn += (vi[c] - (Bq[c] - A[c]) * idts) * nn_[c]; }
                    in += .006f;                                 /* its own thickness and a bit */
                    if (in > 0 && l2 < .0144f) {
                        f fo = 1.5f * P->kc * MIN(in, .03f) + MAX(vn, 0.f) * sqrtf(P->kc * m[i]);
                        for (int c = 0; c < 3; c++) F[c] -= fo * nn_[c];
                    }
                }
                /* what was hit */
                f cn[3] = {0, 0, 0}, pen = 0, ov[3] = {0, 0, 0};
                if (P->nt) {
                    for (int q = 0; q < ntc[i]; q++) {
                        int j = tc[i * tcap + q];
                        const f *Y0 = T + ((size_t)s * P->nt + j) * 3, *Y1 = Y0 + (size_t)P->nt * 3;
                        f y0 = Y0[0] * w1 + Y1[0] * w, y1 = Y0[1] * w1 + Y1[1] * w, y2 = Y0[2] * w1 + Y1[2] * w;
                        f dx = xi[0] - y0, dy = xi[1] - y1, dz = xi[2] - y2, r = sqrtf(dx * dx + dy * dy) + 1e-6f;
                        /* a tyre's rounded shoulder */
                        f z = MIN(fabsf(dz) / P->tyre_h, 1.f), R = P->tyre_r - .055f * z * z * z * z;
                        if (fabsf(dz) < P->tyre_h && r < R && R - r > pen) {
                            pen = R - r; cn[0] = dx / r; cn[1] = dy / r; cn[2] = .25f * (dz > 0 ? 1 : -1) * z * z * z;
                            for (int c = 0; c < 3; c++) ov[c] = (Y1[c] - Y0[c]) * idts;
                        }
                    }
                } else if (P->nk) {
                    const f *Y0 = T + (size_t)s * P->nk * 3, *Y1 = Y0 + (size_t)P->nk * 3, *n0 = N + 3 * s;
                    /* along the rail: its points are evenly spaced */
                    f a0 = Y0[0] * w1 + Y1[0] * w, a1 = Y0[1] * w1 + Y1[1] * w, zm = Y0[2] * w1 + Y1[2] * w;
                    int l = P->nk - 1;
                    f b0 = Y0[3 * l] * w1 + Y1[3 * l] * w - a0, b1 = Y0[3 * l + 1] * w1 + Y1[3 * l + 1] * w - a1;
                    f tx = -n0[1], ty = n0[0];
                    if (tx * b0 + ty * b1 < 0) { tx = -tx; ty = -ty; }
                    f len = tx * b0 + ty * b1, sp = (tx * (xi[0] - a0) + ty * (xi[1] - a1)) / MAX(len, .1f) * l;
                    if (sp > 0 && sp < l && fabsf(xi[2] - zm) < P->rail_half) {
                        int k = (int)sp; f g = sp - k;
                        f p0 = (Y0[3 * k] * w1 + Y1[3 * k] * w) * (1 - g) + (Y0[3 * k + 3] * w1 + Y1[3 * k + 3] * w) * g;
                        f p1 = (Y0[3 * k + 1] * w1 + Y1[3 * k + 1] * w) * (1 - g) + (Y0[3 * k + 4] * w1 + Y1[3 * k + 4] * w) * g;
                        f d = (xi[0] - p0) * n0[0] + (xi[1] - p1) * n0[1];
                        f prof = P->rail_wave * .5f * (cosf(6.28318f * (xi[2] - zm) / .155f) - 1);
                        if (d < prof && d > -.6f) {
                            pen = prof - d; cn[0] = n0[0]; cn[1] = n0[1];
                            for (int c = 0; c < 3; c++) ov[c] = (Y1[3 * k + c] - Y0[3 * k + c]) * idts;
                        }
                    }
                } else if (P->box_x > 0) {
                    const f *c0 = BC + 3 * s, *R = BR + 9 * s;
                    f d[3], l[3];
                    for (int c = 0; c < 3; c++) d[c] = xi[c] - (c0[c] * w1 + c0[3 + c] * w);
                    for (int c = 0; c < 3; c++) l[c] = R[c] * d[0] + R[3 + c] * d[1] + R[6 + c] * d[2];      /* into the box's axes */
                    /* rounded in plan like a car's ends */
                    f ex = P->box_x - .30f, ey_ = P->box_y - .35f, rr = .32f;
                    f qx = fabsf(l[0]) - ex, qy = fabsf(l[1]) - ey_;
                    f ox = MAX(qx, 0.f), oy = MAX(qy, 0.f), o = sqrtf(ox * ox + oy * oy), sd = o + MIN(MAX(qx, qy), 0.f) - rr;
                    if (sd < 0 && sd > -.5f && l[2] < P->box_top) {
                        f nl[3] = {0, 0, 0};
                        if (o > 1e-5f) { nl[0] = ox / o * (l[0] > 0 ? 1 : -1); nl[1] = oy / o * (l[1] > 0 ? 1 : -1); }
                        else if (qx > qy) nl[0] = l[0] > 0 ? 1 : -1; else nl[1] = l[1] > 0 ? 1 : -1;
                        pen = -sd;
                        for (int c = 0; c < 3; c++) { cn[c] = R[3 * c] * nl[0] + R[3 * c + 1] * nl[1] + R[3 * c + 2] * nl[2]; ov[c] = (c0[3 + c] - c0[c]) * idts; }
                    }
                }
                if (pen > 0) {
                    if (!touched) touched = 1;
                    f rv[3], vn = 0;
                    for (int c = 0; c < 3; c++) { rv[c] = vi[c] - ov[c]; vn += rv[c] * cn[c]; }
                    f fo = P->kc * MIN(pen, .025f) - 1.0f * MIN(vn, 0.f) * sqrtf(P->kc * m[i]);
                    f vt = 0;
                    for (int c = 0; c < 3; c++) { rv[c] -= vn * cn[c]; vt += rv[c] * rv[c]; }
                    vt = sqrtf(vt) + 1e-6f;
                    f fr = P->mu * fo * MIN(1.f, vt / .5f);
                    fr = MIN(fr, .4f * m[i] * vt / dt * .2f);
                    for (int c = 0; c < 3; c++) F[c] += fo * cn[c] - fr * rv[c] / vt;
                }
                /* the wheels */
                for (int q = 0; q < P->nw; q++) {
                    const f *Wa = WH + ((size_t)s * P->nw + q) * 5, *Wb = Wa + (size_t)P->nw * 5, *W0 = WH + 5 * q;
                    const f W[5] = {Wa[0] * w1 + Wb[0] * w, Wa[1] * w1 + Wb[1] * w, Wa[2] * w1 + Wb[2] * w, Wa[3], Wa[4]};
                    f dx = xi[0] - W[0], dy = xi[1] - W[1], dz = xi[2] - W[2], r2 = dy * dy + dz * dz;
                    if (fabsf(dx) >= W[4] || r2 >= W[3] * W[3]) continue;
                    f Dx = X0[3 * i] - W0[0], Dy = X0[3 * i + 1] - W0[1], Dz = X0[3 * i + 2] - W0[2];
                    if (fabsf(Dx) < W[4] && Dy * Dy + Dz * Dz < W[3] * W[3]) continue;                    /* it was in there to begin with */
                    f r = sqrtf(r2) + 1e-6f, pr = W[3] - r, px = W[4] - fabsf(dx), n[3] = {0, 0, 0}, p;
                    if (px < pr && dx * W[0] > 0) { n[0] = dx > 0 ? 1 : -1; p = px; } else { n[1] = dy / r; n[2] = dz / r; p = pr; }
                    f vn = vi[0] * n[0] + vi[1] * n[1] + vi[2] * n[2];
                    f fo = P->kc * MIN(p, .02f) - MIN(vn, 0.f) * sqrtf(P->kc * m[i]);
                    for (int c = 0; c < 3; c++) F[c] += fo * n[c] - .25f * m[i] * 60.f * (vi[c] - vn * n[c]);
                }
                /* itself */
                for (int q = 0; q < nc[i]; q++) {
                    int j = cand[i * cap + q];
                    f d[3], r = 0;
                    for (int c = 0; c < 3; c++) { d[c] = xi[c] - x[3 * j + c]; r += d[c] * d[c]; }
                    if (r > reach * reach) continue;
                    r = sqrtf(r) + 1e-7f;
                    f vn = 0;
                    for (int c = 0; c < 3; c++) vn += (vi[c] - v[3 * j + c]) * d[c] / r;
                    f fo = .35f * P->kc * (reach - r) - .3f * MIN(vn, 0.f) * sqrtf(P->kc * m[i]);
                    for (int c = 0; c < 3; c++) F[c] += fo * d[c] / r;
                }
                if (xi[2] < P->floor_z) F[2] += P->kc * MIN(P->floor_z - xi[2], .02f);
                const f *ac = acc + 3 * s;
                for (int c = 0; c < 3; c++) F[c] -= m[i] * (ac[c] * w1 + ac[3 + c] * w);
                for (int c = 0; c < 3; c++) Fs[3 * i + c] = F[c];
            }
#pragma omp for schedule(static)
            for (int i = 0; i < nn; i++) {
                f im = dt / m[i], *vi = v + 3 * i, sp = 0;
                for (int c = 0; c < 3; c++) { vi[c] = (vi[c] + im * Fs[3 * i + c]) * (1 - calm * dt); sp += vi[c] * vi[c]; }
                if (st == 0 && sp > fast) fast = sp;
                if (!(sp < P->vmax * P->vmax)) { if (sp != sp) { bad = 1; vi[0] = vi[1] = vi[2] = 0; } else { f k = P->vmax / sqrtf(sp); vi[0] *= k; vi[1] *= k; vi[2] *= k; } }
                x[3 * i] += dt * vi[0]; x[3 * i + 1] += dt * vi[1]; x[3 * i + 2] += dt * vi[2];
            }
        }
        done += P->steps_per_sample;
        if (touched) { met += !met; quiet = 0; } else quiet++;
        if (met) met++;
        if ((met && quiet > 40 && fast < .09f) || (met > 110 && fast < 1.f) || met > 210) still = 1;           /* it has come to rest */
    }
    memcpy(out + (size_t)nout * nn * 3, x, sizeof(f) * nn * 3);
    free(es); free(ei); free(hs); free(hi); free(Fe); free(Fh); free(Fs); free(head); free(next); free(cand); free(nc); free(tc); free(ntc);
    return bad ? -done : done;
}
