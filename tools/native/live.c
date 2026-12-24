// Fast work for fast_live.py: points that are the same joined, and pictures squeezed to the graphics card's own formats.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Joins equal rows of `stride` bytes. remap[i] = which kept row stands for row i; the kept ones go to out. Answers how many.
int64_t weld(const uint8_t *in, int64_t n, int64_t stride, uint32_t *remap, uint8_t *out) {
    uint64_t size = 1;
    while (size < (uint64_t)n * 2) size <<= 1;
    uint32_t *tab = malloc(size * 4);
    if (!tab) return -1;
    memset(tab, 0xff, size * 4);
    int64_t kept = 0;
    for (int64_t i = 0; i < n; i++) {
        const uint8_t *r = in + i * stride;
        uint64_t h = 1469598103934665603ull;
        for (int64_t k = 0; k + 4 <= stride; k += 4) { uint32_t w; memcpy(&w, r + k, 4); h = (h ^ w) * 1099511628211ull; h ^= h >> 29; }
        for (h &= size - 1;; h = (h + 1) & (size - 1)) {
            if (tab[h] == 0xffffffffu) { tab[h] = kept; memcpy(out + kept * stride, r, stride); remap[i] = kept++; break; }
            if (!memcmp(out + (int64_t)tab[h] * stride, r, stride)) { remap[i] = tab[h]; break; }
        }
    }
    free(tab);
    return kept;
}

// ------------------------------------------------------------------ pictures, 4 x 4 pixels at a time

static void take(const uint8_t *px, int w, int h, int bx, int by, uint8_t b[16][4]) {
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        int sx = bx * 4 + x, sy = by * 4 + y;
        if (sx >= w) sx = w - 1;
        if (sy >= h) sy = h - 1;
        memcpy(b[y * 4 + x], px + ((size_t)sy * w + sx) * 4, 4);
    }
}

// the line through a block's colours that they lie along best
static void line(uint8_t b[16][4], int ch, float lo[4], float hi[4]) {
    float m[4] = {0}, c[4][4] = {{0}}, v[4] = {1, 1, 1, 1};
    for (int i = 0; i < 16; i++) for (int k = 0; k < ch; k++) m[k] += b[i][k] / 16.0f;
    for (int i = 0; i < 16; i++) for (int k = 0; k < ch; k++) for (int j = 0; j < ch; j++) c[k][j] += (b[i][k] - m[k]) * (b[i][j] - m[j]);
    for (int t = 0; t < 6; t++) {
        float q[4] = {0}, l = 0;
        for (int k = 0; k < ch; k++) { for (int j = 0; j < ch; j++) q[k] += c[k][j] * v[j]; l = fmaxf(l, fabsf(q[k])); }
        if (l < 1e-6f) break;
        for (int k = 0; k < ch; k++) v[k] = q[k] / l;
    }
    float l = 0, a = 1e9f, z = -1e9f;
    for (int k = 0; k < ch; k++) l += v[k] * v[k];
    for (int i = 0; i < 16; i++) {
        float d = 0;
        for (int k = 0; k < ch; k++) d += (b[i][k] - m[k]) * v[k];
        d /= l;
        a = fminf(a, d); z = fmaxf(z, d);
    }
    for (int k = 0; k < 4; k++) {
        lo[k] = k < ch ? fminf(255, fmaxf(0, m[k] + v[k] * a)) : 255;
        hi[k] = k < ch ? fminf(255, fmaxf(0, m[k] + v[k] * z)) : 255;
    }
}

// ends moved so that the blend steps chosen fit the block best (least squares); w = each pixel's share of `hi`
static void refit(uint8_t b[16][4], int ch, const float w[16], float lo[4], float hi[4]) {
    float aa = 0, ab = 0, bb = 0, ax[4] = {0}, bx[4] = {0};
    for (int i = 0; i < 16; i++) {
        float h = w[i], l = 1 - h;
        aa += l * l; ab += l * h; bb += h * h;
        for (int k = 0; k < ch; k++) { ax[k] += l * b[i][k]; bx[k] += h * b[i][k]; }
    }
    float d = aa * bb - ab * ab;
    if (fabsf(d) < 1e-4f) return;
    for (int k = 0; k < ch; k++) {
        lo[k] = fminf(255, fmaxf(0, (ax[k] * bb - bx[k] * ab) / d));
        hi[k] = fminf(255, fmaxf(0, (bx[k] * aa - ax[k] * ab) / d));
    }
}

static uint16_t to565(const float c[4]) { return ((int)(c[0] * 31 / 255 + .5f) << 11) | ((int)(c[1] * 63 / 255 + .5f) << 5) | (int)(c[2] * 31 / 255 + .5f); }
static void from565(uint16_t v, int c[3]) { int r = v >> 11, g = (v >> 5) & 63, b = v & 31; c[0] = r << 3 | r >> 2; c[1] = g << 2 | g >> 4; c[2] = b << 3 | b >> 2; }

static int bc1_try(uint8_t b[16][4], const float lo[4], const float hi[4], uint8_t out[8], float w[16]) {
    uint16_t c0 = to565(hi), c1 = to565(lo);
    int p[4][3], err = 0;
    if (c0 < c1) { uint16_t t = c0; c0 = c1; c1 = t; }
    if (c0 == c1) { if (c1) c1--; else c0++; }          // four-step mode needs the first one bigger
    from565(c0, p[0]); from565(c1, p[1]);
    for (int k = 0; k < 3; k++) { p[2][k] = (2 * p[0][k] + p[1][k]) / 3; p[3][k] = (p[0][k] + 2 * p[1][k]) / 3; }
    static const float share[4] = {1, 0, 2 / 3.0f, 1 / 3.0f};
    uint32_t bits = 0;
    for (int i = 0; i < 16; i++) {
        int best = 1 << 30, q = 0;
        for (int j = 0; j < 4; j++) {
            int e = 0;
            for (int k = 0; k < 3; k++) { int d = b[i][k] - p[j][k]; e += d * d; }
            if (e < best) best = e, q = j;
        }
        bits |= (uint32_t)q << (2 * i); err += best; w[i] = share[q];
    }
    memcpy(out, &c0, 2); memcpy(out + 2, &c1, 2); memcpy(out + 4, &bits, 4);
    return err;
}

static void bc1(uint8_t b[16][4], uint8_t out[8]) {
    float lo[4], hi[4], w[16];
    uint8_t t[8];
    line(b, 3, lo, hi);
    int e = bc1_try(b, lo, hi, out, w);
    for (int k = 0; k < 2 && e; k++) {
        refit(b, 3, w, lo, hi);
        int f = bc1_try(b, lo, hi, t, w);
        if (f >= e) break;
        e = f; memcpy(out, t, 8);
    }
}

// one channel (half of BC5)
static void bc4(uint8_t b[16][4], int c, uint8_t out[8]) {
    int lo = 255, hi = 0;
    for (int i = 0; i < 16; i++) { if (b[i][c] < lo) lo = b[i][c]; if (b[i][c] > hi) hi = b[i][c]; }
    memset(out, 0, 8);
    out[0] = hi; out[1] = lo;
    if (hi == lo) return;
    uint64_t bits = 0;
    for (int i = 0; i < 16; i++) {
        int s = ((hi - b[i][c]) * 14 + (hi - lo)) / (2 * (hi - lo));     // 0 = hi ... 7 = lo
        uint64_t q = s == 0 ? 0 : s >= 7 ? 1 : s + 1;
        bits |= q << (3 * i);
    }
    for (int k = 0; k < 6; k++) out[2 + k] = bits >> (8 * k);
}

// BC7 mode 6: colour and alpha on one line, 16 steps, ends of 7 bits + 1 shared
static const int W4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

static int bc7_try(uint8_t b[16][4], const float lo[4], const float hi[4], int e0[4], int e1[4], int idx[16], float w[16]) {
    const float *src[2] = {lo, hi};
    int *dst[2] = {e0, e1};
    for (int s = 0; s < 2; s++) {
        float be = 1e18f;
        for (int p = 0; p < 2; p++) {
            int q[4]; float e = 0;
            for (int k = 0; k < 4; k++) {
                int v = (int)((src[s][k] - p) / 2 + .5f);
                v = v < 0 ? 0 : v > 127 ? 127 : v;
                q[k] = v * 2 + p; e += (q[k] - src[s][k]) * (q[k] - src[s][k]);
            }
            if (e < be) { be = e; memcpy(dst[s], q, sizeof q); }
        }
    }
    int pal[16][4], err = 0, d[4], dd = 0;
    for (int j = 0; j < 16; j++) for (int k = 0; k < 4; k++) pal[j][k] = ((64 - W4[j]) * e0[k] + W4[j] * e1[k] + 32) >> 6;
    for (int k = 0; k < 4; k++) { d[k] = e1[k] - e0[k]; dd += d[k] * d[k]; }
    for (int i = 0; i < 16; i++) {
        int t = 0, g = 0, best = 1 << 30;
        if (dd) { for (int k = 0; k < 4; k++) t += (b[i][k] - e0[k]) * d[k]; g = (int)((float)t / dd * 15 + .5f); }
        for (int j = g - 1; j <= g + 1; j++) {
            if (j < 0 || j > 15) continue;
            int e = 0;
            for (int k = 0; k < 4; k++) { int x = b[i][k] - pal[j][k]; e += x * x; }
            if (e < best) best = e, idx[i] = j;
        }
        if (best == 1 << 30) { idx[i] = g < 0 ? 0 : 15; best = 0; for (int k = 0; k < 4; k++) { int x = b[i][k] - pal[idx[i]][k]; best += x * x; } }
        err += best; w[i] = W4[idx[i]] / 64.0f;
    }
    return err;
}

static void bc7(uint8_t b[16][4], uint8_t out[16]) {
    float lo[4], hi[4], w[16];
    int e0[4], e1[4], idx[16], f0[4], f1[4], jdx[16];
    line(b, 4, lo, hi);
    int e = bc7_try(b, lo, hi, e0, e1, idx, w);
    for (int k = 0; k < 2 && e; k++) {
        refit(b, 4, w, lo, hi);
        int f = bc7_try(b, lo, hi, f0, f1, jdx, w);
        if (f >= e) break;
        e = f; memcpy(e0, f0, sizeof e0); memcpy(e1, f1, sizeof e1); memcpy(idx, jdx, sizeof idx);
    }
    if (idx[0] > 7) {                                   // the first pixel's step is stored one bit short
        for (int k = 0; k < 4; k++) { int t = e0[k]; e0[k] = e1[k]; e1[k] = t; }
        for (int i = 0; i < 16; i++) idx[i] = 15 - idx[i];
    }
    unsigned __int128 v = 1 << 6;
    int at = 7;
#define PUT(x, n) (v |= (unsigned __int128)(x) << at, at += (n))
    for (int k = 0; k < 4; k++) { PUT(e0[k] >> 1, 7); PUT(e1[k] >> 1, 7); }
    PUT(e0[0] & 1, 1); PUT(e1[0] & 1, 1);
    PUT(idx[0], 3);
    for (int i = 1; i < 16; i++) PUT(idx[i], 4);
    memcpy(out, &v, 16);
}

// px: w x h RGBA. kind 1 = BC1 (8 bytes a block), 5 = BC5 (16), 7 = BC7 (16)
void squeeze(const uint8_t *px, int w, int h, int kind, uint8_t *out) {
    int bw = (w + 3) / 4, bh = (h + 3) / 4;
    uint8_t b[16][4];
    for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) {
        take(px, w, h, x, y, b);
        size_t at = (size_t)y * bw + x;
        if (kind == 1) bc1(b, out + at * 8);
        else if (kind == 5) { bc4(b, 0, out + at * 16); bc4(b, 1, out + at * 16 + 8); }
        else bc7(b, out + at * 16);
    }
}

// half the size, each pixel the middle of four; what's see-through doesn't tint the rest (its colour is black, mostly:
// far trees and fences got dark edges)
void halve(const uint8_t *px, int w, int h, uint8_t *out) {
    int nw = w > 1 ? w / 2 : 1, nh = h > 1 ? h / 2 : 1;
    for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
        int x1 = x * 2 + 1 < w ? x * 2 + 1 : w - 1, y1 = y * 2 + 1 < h ? y * 2 + 1 : h - 1, x0 = x * 2 < w ? x * 2 : w - 1, y0 = y * 2 < h ? y * 2 : h - 1;
        const uint8_t *q[4] = {px + ((size_t)y0 * w + x0) * 4, px + ((size_t)y0 * w + x1) * 4, px + ((size_t)y1 * w + x0) * 4, px + ((size_t)y1 * w + x1) * 4};
        uint8_t *o = out + ((size_t)y * nw + x) * 4;
        int a = q[0][3] + q[1][3] + q[2][3] + q[3][3];
        for (int c = 0; c < 3; c++) {
            int t = 0, u = 0;
            for (int k = 0; k < 4; k++) t += q[k][c] * q[k][3], u += q[k][c];
            o[c] = a ? (t + a / 2) / a : (u + 2) / 4;
        }
        o[3] = (a + 2) / 4;
    }
}
