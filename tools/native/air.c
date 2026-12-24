/* The slow loops of car_air.py and the smoke grids, in C: every bit of dust flies on its own, so all cores share the work.
   Built by native.py the first time it's needed; without a compiler the Python versions do the same job.
   Same formulas as car_air.py (at, shove, kick, step, road, carry): change them there and here together. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

typedef struct {
    const double *O, *M, *V;       /* per frame: origin (3), axes (3x3, columns = tunnel axes), velocity (3) */
    const uint8_t *here;
    const uint16_t *u, *r;         /* half floats: (nz, ny, nx, 3) and (nz, ny, nx) */
    const int8_t *way;
    int32_t nz, ny, nx, id;
    double h, o[3], speed, y0, y1;
} Car;

typedef struct {
    int32_t n;
    const double *k, *ph, *w;      /* wave vectors (n, 3), phases, turning speeds (already * 2 pi / lam * 0.35) */
    const double *a;               /* (n, 3) */
} Waves;

typedef struct { double O[3], M[9], V[3], sp; int here; } Pose;

static inline double clip(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static inline double dmax(double a, double b) { return a > b ? a : b; }
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double half(uint16_t x) { return _cvtsh_ss(x); }

static void pose(const Car *c, int n, double fps, double t, Pose *q) {
    double k = dmin(dmax(t, 0.0), n - 1.0);
    int a = (int)k;
    if (a > n - 2) a = n - 2;
    if (a < 0) a = 0;
    int b = a + 1 < n ? a + 1 : n - 1;
    double w = k - a;
    const double *V = c->V + 3 * (t < 0 ? a : b);
    for (int i = 0; i < 3; i++) q->O[i] = c->O[3 * a + i] * (1 - w) + c->O[3 * b + i] * w + V[i] * ((t - k) / fps);
    for (int i = 0; i < 9; i++) q->M[i] = c->M[9 * a + i] * (1 - w) + c->M[9 * b + i] * w;
    for (int i = 0; i < 3; i++) q->V[i] = c->V[3 * a + i] * (1 - w) + c->V[3 * b + i] * w;
    q->here = c->here[(int)rint(k)];
    q->sp = sqrt(q->V[0] * q->V[0] + q->V[1] * q->V[1] + q->V[2] * q->V[2]);
}

static inline void into(const Pose *q, const double *p, double *x) {     /* world -> tunnel axes */
    double d[3] = {p[0] - q->O[0], p[1] - q->O[1], p[2] - q->O[2]};
    for (int j = 0; j < 3; j++) x[j] = d[0] * q->M[j] + d[1] * q->M[3 + j] + d[2] * q->M[6 + j];
}
static inline void turn(const Pose *q, const double *u, double *w) {     /* tunnel -> world direction */
    for (int i = 0; i < 3; i++) w[i] = u[0] * q->M[3 * i] + u[1] * q->M[3 * i + 1] + u[2] * q->M[3 * i + 2];
}

static void swirl(const Waves *s, const double *X, double t, double rms, double *out) {
    out[0] = out[1] = out[2] = 0;
    if (!(rms > 0.03)) return;
    double tr = dmin(t * rms, 1e4), x = 0, y = 0, z = 0;
    double arg[64];
    float f[64];
    int n = s->n;
    for (int i = 0; i < n; i++) {
        double q = (X[0] * s->k[3 * i] + X[1] * s->k[3 * i + 1] + X[2] * s->k[3 * i + 2] + s->ph[i] + tr * s->w[i]) * 0.15915494309189535;
        arg[i] = q - floor(q);
    }
    for (int i = 0; i < n; i++) f[i] = (float)(arg[i] * 6.283185307179586);
    for (int i = 0; i < n; i++) f[i] = sinf(f[i]);
    for (int i = 0; i < n; i++) { x += f[i] * s->a[3 * i]; y += f[i] * s->a[3 * i + 1]; z += f[i] * s->a[3 * i + 2]; }
    out[0] = x; out[1] = y; out[2] = z;
}

/* the air at p: velocity W, roughness, p moved out of any body, drift of the eddies */
static void at(const Car *cars, const Pose *P, int nc, double *p, double *W, double *rough, double *drift) {
    double S = 0, G = 0;
    W[0] = W[1] = W[2] = drift[0] = drift[1] = drift[2] = 0;
    for (int ci = 0; ci < nc; ci++) {
        const Pose *q = P + ci;
        if (!q->here || q->sp < 1.0) continue;
        double d0 = p[0] - q->O[0], d1 = p[1] - q->O[1], d2 = p[2] - q->O[2];
        if (d0 * d0 + d1 * d1 + d2 * d2 >= 55.0 * 55.0) continue;
        const Car *c = cars + ci;
        double x[3], h = c->h;
        into(q, p, x);
        double y1 = c->o[1] + (c->ny - 1) * h - 1.0, past = dmax(0.0, x[1] - y1);
        double wide = 1, keep = 1;
        if (past > 0) {
            wide = cbrt(1 + past / 8.0);
            double e = cbrt(1 + past / 7.0);
            keep = 1.0 / (e * e) * clip((45.0 - past) / 15.0, 0, 1);
        }
        double z = dmax(dmax(x[2], h) / wide, h);
        double g[3] = {(z - c->o[2]) / h, (dmin(x[1], y1) - c->o[1]) / h, (x[0] / wide - c->o[0]) / h};
        double side = dmin(dmin(g[2], c->nx - 1 - g[2]), dmin(g[1], c->nz - 1 - g[0])) * h;
        if (!(side > 0)) continue;
        int i0 = (int)rint(g[0]), j0 = (int)rint(g[1]), k0 = (int)rint(g[2]);
        i0 = i0 < 0 ? 0 : i0 >= c->nz ? c->nz - 1 : i0; j0 = j0 < 0 ? 0 : j0 >= c->ny ? c->ny - 1 : j0; k0 = k0 < 0 ? 0 : k0 >= c->nx ? c->nx - 1 : k0;
        const int8_t *wy = c->way + 3 * (((size_t)i0 * c->ny + j0) * c->nx + k0);
        if (wy[0] | wy[1] | wy[2]) {                     /* in the car: out by the shortest way, onto its skin */
            double mv[3] = {wy[2] * h, wy[1] * h, wy[0] * h}, w[3];
            turn(q, mv, w);
            for (int i = 0; i < 3; i++) p[i] += w[i];
            g[0] = i0 + wy[0]; g[1] = j0 + wy[1]; g[2] = k0 + wy[2];
        }
        int I[3], n3[3] = {c->nz, c->ny, c->nx};
        double w[3];
        for (int i = 0; i < 3; i++) {
            I[i] = (int)floor(g[i]);
            if (I[i] > n3[i] - 2) I[i] = n3[i] - 2;
            if (I[i] < 0) I[i] = 0;
            w[i] = g[i] - I[i];
        }
        double u[3] = {0, 0, 0}, r = 0, ws = 0;
        for (int a = 0; a < 8; a++) {
            int ez = a >> 2, ey = a >> 1 & 1, ex = a & 1;
            size_t at_ = ((size_t)(I[0] + ez) * c->ny + I[1] + ey) * c->nx + I[2] + ex;
            const uint16_t *uu = c->u + 3 * at_;
            if (!((uu[0] | uu[1] | uu[2]) & 0x7fff)) continue;               /* (body cells hold no air) */
            double wt = (ez ? w[0] : 1 - w[0]) * (ey ? w[1] : 1 - w[1]) * (ex ? w[2] : 1 - w[2]);
            u[0] += half(uu[0]) * wt; u[1] += half(uu[1]) * wt; u[2] += half(uu[2]) * wt;
            r += half(c->r[at_]) * wt;
            ws += wt;
        }
        double ks = q->sp / c->speed, fade = clip(side, 0, 1) * keep, W_[3];
        int still = ws < 1e-3;
        double iw = 1.0 / dmax(ws, 1e-3);
        if (still) { W_[0] = q->V[0]; W_[1] = q->V[1]; W_[2] = q->V[2]; }
        else {
            for (int i = 0; i < 3; i++) u[i] *= iw * ks;
            turn(q, u, W_);
            for (int i = 0; i < 3; i++) W_[i] += q->V[i];
        }
        double s2 = 1e-6;
        for (int i = 0; i < 3; i++) { W_[i] *= fade; s2 += W_[i] * W_[i]; }
        r = r * iw * ks * fade;
        for (int i = 0; i < 3; i++) W[i] += W_[i] * s2;
        S += s2;
        if (r > G) { G = r; for (int i = 0; i < 3; i++) drift[i] = 0.3 * q->O[i]; }
    }
    if (S > 0) for (int i = 0; i < 3; i++) W[i] /= S;
    *rough = G;
}

static void shove(const Car *cars, const Pose *P, int nc, const double *p, double size, double k0, double *X, double *torn, double *rough) {
    X[0] = X[1] = X[2] = *torn = *rough = 0;
    if (k0 <= 0) return;
    for (int ci = 0; ci < nc; ci++) {
        const Pose *q = P + ci;
        double sp = q->sp, y0 = cars[ci].y0, y1 = cars[ci].y1, t[3];
        if (!q->here || sp < 3.0) continue;
        double d0 = p[0] - q->O[0], d1 = p[1] - q->O[1];
        if (d0 * d0 + d1 * d1 > 75.0 * 75.0) continue;
        into(q, p, t);
        double x = t[0], y = t[1], z = t[2];
        if (!(y > y0 - 3.0 && y < y1 + 60.0 && fabs(x) < 7.0 && z < 6.0)) continue;
        z = dmax(z, 0);
        double pad = dmin(size * 0.9, 0.35), L = 2.0 + 0.09 * sp, back = clip((y - y1) / L, 0, 1);
        double shape = sqrt(clip((y - y0 + 0.4) / 1.4, 0, 1)) * (1 - back * sqrt(back));
        double a = dmax(shape * 1.05, 1e-3) + pad, b = dmax(shape * 1.2, 1e-3) + pad;
        double rho = sqrt((x / a) * (x / a) + (z / b) * (z / b)) + 1e-6;
        double rx = x / (a * a), rz = z / (b * b) + 0.25 / b, rn = sqrt(rx * rx + rz * rz) + 1e-9;
        rx /= rn; rz /= rn;
        double yb = dmax(y - y1, 0);
        double out = shape > 0.02 && rho < 1 ? (1 - rho) * dmin(a, b) * sp / 0.55 : 0;
        double e = (y - (y0 + 0.5)) / 1.5;
        double bow = e * e < 40 ? exp(-e * e) * 0.24 * sp / pow(dmax(rho, 1.0), 1.6) : 0;
        double suck = clip((y - y1 - 0.45 * L) / (0.5 * L), 0, 1) * exp(-dmax(y - y1 - L, 0) / 14.0) * 0.27 * sp * clip(rho, 0, 1.5) * exp(-dmax(rho - 1.6, 0));
        double vr = k0 * (out + bow - suck), vx = rx * vr, vz = rz * vr;
        double tail = clip((y - y1 + 1.0) / 2.0, 0, 1) * exp(-yb / 20.0), wide = 0.75 + 0.03 * yb;
        for (int sg = -1; sg <= 1; sg += 2) {
            double dx = x - sg * wide, dz = z - (0.75 + 0.02 * yb), dd = dx * dx + dz * dz, dl = sqrt(dd + 1e-9);
            double w = k0 * tail * 0.20 * sp * 0.55 / (dd + 0.2);           /* (* dl / dl) */
            (void)dl;
            vx += sg * w * dz;
            vz += -sg * w * dx;
        }
        double v[3] = {vx, -k0 * tail * 0.12 * sp * exp(-rho * rho / 4), vz}, wv[3];
        turn(q, v, wv);
        for (int i = 0; i < 3; i++) X[i] += wv[i];
        *torn = dmax(*torn, clip(1.6 - rho, 0, 1) * clip((y - y0 + 1) / 1.5, 0, 1) * exp(-back));
        double stir = clip((y - y1 + 1.0) / 2.0, 0, 1) * exp(-yb / 34.0);
        *rough = dmax(*rough, 0.13 * sp * stir * exp(-dmax(sqrt(x * x + (z - 0.8) * (z - 0.8)) - 2.0, 0)));
    }
}

static void kick(const Car *cars, const Pose *P, int nc, const double *p, double kk, double dt, double *K, double *who) {
    *K *= exp(-dt / 1.0);
    for (int ci = 0; ci < nc; ci++) {
        const Pose *q = P + ci;
        if (!q->here || q->sp < 3.0) continue;
        double d0 = p[0] - q->O[0], d1 = p[1] - q->O[1], t[3];
        if (d0 * d0 + d1 * d1 > 25.0 * 25.0) continue;
        into(q, p, t);
        double y0 = cars[ci].y0, y1 = cars[ci].y1;
        if (!(t[1] < y1 + 7.0)) continue;
        double ax = dmax(fabs(t[0]) - 1.0, 0), az = dmax(t[2] - 1.2, 0);
        double k = kk * 0.15 * q->sp * clip((t[1] - y0 + 1.5) / 3.0, 0, 1) * exp(-(ax * ax + az * az) / (3.5 * 3.5));
        if (k > *K) { *who = cars[ci].id; *K = k; }
    }
}

static double road(const Car *c, int n, double fps, const double *p, double t) {
    t = dmin(dmax(t, 0), n - 1);
    int a = (int)t - (int)(3 * fps), b = (int)t + (int)(0.3 * fps) + 2;
    if (a < 0) a = 0;
    if (b > n) b = n;
    int st = (b - a) / 24 > 1 ? (b - a) / 24 : 1, k = a;
    double best = 1e300;
    for (int i = a; i < b; i += st) {
        double d0 = p[0] - c->O[3 * i], d1 = p[1] - c->O[3 * i + 1], d = d0 * d0 + d1 * d1;
        if (d < best) { best = d; k = i; }
    }
    const double *O = c->O + 3 * k, *M = c->M + 9 * k;
    double d0 = p[0] - O[0], d1 = p[1] - O[1], far = dmax(1.0, sqrt(d0 * d0 + d1 * d1) / 6.0);
    return O[2] - (d0 * M[2] + d1 * M[5]) / dmax(0.5, M[8]) / far;
}

/* All bits from birth to gone. P0, V0, S0 in; C (frames, N, 3), Z (frames, N) out, filled for the frames each bit lives. */
void carry(const Car *cars, int nc, int own, int n, double fps, const Waves *sw, const Waves *big, long N, const double *born, const int64_t *b0,
           const double *P0, const double *V0, const double *S0, const int64_t *frames, const double *ta, const double *br, double sink, double grow,
           int flat, int first, int end, double push, double kickk, float *C, float *Z, int threads) {
    /* where every car is at each step: worked out once, for steps of 1/24 frame at most */
    const double dt = 1.0 / fps;
#pragma omp parallel for schedule(dynamic, 32) num_threads(threads)
    for (long i = 0; i < N; i++) {
        double p[3], v[3], s = S0[i], K = 0, who = 0, W[3], X[3], e[3], drift[3], torn = 0, r, r2, q[3];
        Pose *P = (Pose *)malloc(sizeof(Pose) * (nc > 0 ? nc : 1));
        memcpy(p, P0 + 3 * i, 24); memcpy(v, V0 + 3 * i, 24);
        long last = b0[i] + frames[i] < (long)end + 1 ? b0[i] + frames[i] : (long)end + 1;
        for (long f = b0[i]; f < last; f++) {
            if (f == b0[i] && b0[i] - born[i] > 1e-6) {     /* born between two frames: it flies the rest of the way to this one */
                double d = (b0[i] - born[i]) * dt;
                for (int c = 0; c < nc; c++) pose(cars + c, n, fps, f - 0.5, P + c);
                memcpy(q, p, 24);
                at(cars, P, nc, q, W, &r, drift);
                shove(cars, P, nc, q, s, push, X, &torn, &r2);
                r = dmax(r, r2);
                double z[3] = {q[0] - drift[0], q[1] - drift[1], q[2] - drift[2]};
                swirl(sw, z, f * dt, r, e);
                double g = exp(-d / ta[i]);
                for (int k = 0; k < 3; k++) {
                    W[k] += X[k] + br[k] + e[k] * r - (k == 2 ? sink : 0);
                    v[k] = W[k] + (v[k] - W[k]) * g;
                    p[k] = q[k] + v[k] * d;
                }
            }
            float *c_ = C + 3 * ((f - first) * N + i);
            c_[0] = p[0]; c_[1] = p[1]; c_[2] = p[2];
            Z[(f - first) * N + i] = s;
            /* tiny steps only for what a car is right on top of; the rest of the cloud drifts in two */
            int m = 2, hot = 0, any = 0;
            double fast = 1;
            for (int c = 0; c < nc; c++) {
                pose(cars + c, n, fps, f, P + c);
                if (!P[c].here) continue;
                double d0 = p[0] - P[c].O[0], d1 = p[1] - P[c].O[1], d2 = p[2] - P[c].O[2], d = d0 * d0 + d1 * d1 + d2 * d2;
                if (d < 85.0 * 85.0) any = 1;
                if (d < 121.0) hot = 1;
                if (d < 144.0) fast = dmax(fast, ceil(P[c].sp / fps / 0.18));
            }
            if (hot) m = (int)dmin(fast, 24);
            double d = dt / m;
            int calm = !any && K < 0.02;
            for (int j = 0; j < m; j++) {
                double t = f + (j + 0.5) / m;
                if (!calm) {
                    for (int c = 0; c < nc; c++) pose(cars + c, n, fps, t, P + c);
                    kick(cars, P, nc, p, kickk, d, &K, &who);
                    memcpy(q, p, 24);
                    at(cars, P, nc, q, W, &r, drift);
                    shove(cars, P, nc, q, s, push, X, &torn, &r2);
                    r = dmax(r, r2);
                    for (int k = 0; k < 3; k++) W[k] += X[k];
                    if (K > 0.05) {
                        double z[3] = {q[0] + who * 13.7, q[1] + who * 5.1, q[2] + who * 9.3};
                        swirl(big, z, (f + (double)j / m) * dt, 5.0, e);
                        for (int k = 0; k < 3; k++) W[k] += e[k] * K;
                    }
                    if (r > 0.03) {
                        double z[3] = {q[0] - drift[0], q[1] - drift[1], q[2] - drift[2]};
                        swirl(sw, z, (f + (double)j / m) * dt, r, e);
                        for (int k = 0; k < 3; k++) W[k] += e[k] * r;
                    }
                } else {
                    memcpy(q, p, 24);
                    W[0] = W[1] = W[2] = r = torn = 0;
                    K *= exp(-d);
                }
                double g = exp(-d / ta[i]);
                for (int k = 0; k < 3; k++) {
                    W[k] += br[k] - (k == 2 ? sink : 0);
                    v[k] = W[k] + (v[k] - W[k]) * g;
                    p[k] = q[k] + v[k] * d;
                }
                s += (grow + 0.03 * r) * d * (1.0 / (1 + s / 0.5));
                /* a puff the car goes through is torn into small bits */
                s += (dmin(s, 0.11) - s) * clip(torn * d / 0.03, 0, 1);
                int close = 0;
                if (hot)
                    for (int c = 0; c < nc && !close; c++) {
                        Pose w;
                        pose(cars + c, n, fps, f, &w);
                        double d0 = p[0] - w.O[0], d1 = p[1] - w.O[1], d2 = p[2] - w.O[2];
                        close = w.here && d0 * d0 + d1 * d1 + d2 * d2 < 4.5 * 4.5;
                    }
                double gr = road(cars + own, n, fps, p, f) + (close ? 0.02 : (flat ? 0.35 : 0.5) * s);
                if (p[2] < gr) { p[2] = gr; v[2] = dmax(v[2], 0); }
                if (flat) v[2] *= exp(-d / 0.3);
            }
        }
        free(P);
    }
}

/* car_air.at() for many points at once (sparks, stones) */
void air_at(const Car *cars, int nc, int n, double fps, double t, long N, double *p, double *W, double *G, double *drift, int threads) {
    Pose P[64];
    if (nc > 64) nc = 64;
    for (int c = 0; c < nc; c++) pose(cars + c, n, fps, t, P + c);
#pragma omp parallel for schedule(static) num_threads(threads) if (N > 256)
    for (long i = 0; i < N; i++) at(cars, P, nc, p + 3 * i, W + 3 * i, G + i, drift + 3 * i);
}

void swirl_many(const Waves *s, long N, const double *X, double t, const double *rms, double *out, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads) if (N > 256)
    for (long i = 0; i < N; i++) swirl(s, X + 3 * i, t, rms[i], out + 3 * i);
}

/* Soft round puffs into a grid (nx, ny, nz), centres q in cells. The kernel falls to exactly zero at its edge. */
void splat(long N, const float *q, const float *sig, const float *mass, float *grid, int nx, int ny, int nz) {
    for (long i = 0; i < N; i++) {
        float s = sig[i], wx[256], wy[256], wz[256], *ws[3] = {wx, wy, wz};
        if (s < 0.5f) s = 0.5f;
        int rad = (int)ceilf(2.6f * s), n[3] = {nx, ny, nz}, a[3], b[3], ok = 1;
        if (rad > 120) rad = 120;
        float edge = expf(-0.5f * (rad + 0.5f) * (rad + 0.5f) / (s * s)), k = -0.5f / (s * s);
        for (int d = 0; d < 3; d++) {
            float c = q[3 * i + d];
            int c0 = (int)floorf(c + 0.5f);
            a[d] = c0 - rad; b[d] = c0 + rad + 1;
            if (a[d] < 0) a[d] = 0;
            if (b[d] > n[d]) b[d] = n[d];
            if (b[d] <= a[d]) { ok = 0; break; }
            for (int j = a[d]; j < b[d]; j++) { float e = j - c; e = expf(k * e * e) - edge; ws[d][j - a[d]] = e > 0 ? e : 0; }
        }
        if (!ok) continue;
        int m = b[2] - a[2];
        for (int x = a[0]; x < b[0]; x++) {
            float mx = mass[i] * wx[x - a[0]];
            if (mx <= 0) continue;
            for (int y = a[1]; y < b[1]; y++) {
                float my = mx * wy[y - a[1]];
                if (my < 1e-5f) continue;
                float *g = grid + ((size_t)x * ny + y) * nz + a[2];
                for (int z = 0; z < m; z++) g[z] += my * wz[z];
            }
        }
    }
}

/* Fine billows for the smoke grids: the same soft noise the smoke material used to work out at every step of every ray,
   put into the grid once. out (nx, ny, nz): 0.12 - 1.7 around each cell centre lo + (i + 0.5) * vs. */
static inline float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }
static inline uint32_t hash3(int x, int y, int z) {
    uint32_t h = (uint32_t)x * 0x8da6b343u ^ (uint32_t)y * 0xd8163841u ^ (uint32_t)z * 0xcb1ab31fu;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return h;
}
static inline float grad3(uint32_t h, float x, float y, float z) {
    h &= 15;
    float u = h < 8 ? x : y, v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
static float perlin(float x, float y, float z) {
    int X = (int)floorf(x), Y = (int)floorf(y), Z = (int)floorf(z);
    x -= X; y -= Y; z -= Z;
    float u = fade(x), v = fade(y), w = fade(z), r[8];
    for (int i = 0; i < 8; i++) { int a = i >> 2, b = i >> 1 & 1, c = i & 1; r[i] = grad3(hash3(X + a, Y + b, Z + c), x - a, y - b, z - c); }
    float p = r[0] + w * (r[1] - r[0]), q = r[2] + w * (r[3] - r[2]), s = r[4] + w * (r[5] - r[4]), t = r[6] + w * (r[7] - r[6]);
    p += v * (q - p); s += v * (t - s);
    return 0.982f * (p + u * (s - p));
}
void billow(const double *lo, double vs, int nx, int ny, int nz, float *out, int threads) {
    /* waves shorter than two cells can't be held by the grid */
    int oct = 1;
    while (oct < 6 && 1.0 / (1.3 * (1 << oct)) > 1.6 * vs) oct++;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
            for (int k = 0; k < nz; k++) {
                float x = 1.3f * (float)(lo[0] + (i + 0.5) * vs), y = 1.3f * (float)(lo[1] + (j + 0.5) * vs), z = 1.3f * (float)(lo[2] + (k + 0.5) * vs);
                float dx = perlin(x + 13.5f, y + 13.5f, z + 13.5f), dy = perlin(x + 41.2f, y + 7.1f, z), dz = perlin(x, y + 71.3f, z + 29.9f);
                x += 0.6f * dx; y += 0.6f * dy; z += 0.6f * dz;
                float s = 0, a = 1, m = 0, f = 1;
                for (int o = 0; o < oct; o++) { s += a * perlin(x * f, y * f, z * f); m += a; a *= 0.62f; f *= 2; }
                float t = (0.5f + 0.5f * s / m - 0.32f) / 0.36f;
                t = t < 0 ? 0 : t > 1 ? 1 : t;
                out[((size_t)i * ny + j) * nz + k] = 0.12f + 1.58f * t * t * (3 - 2 * t);
            }
}
