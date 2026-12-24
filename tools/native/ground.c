/* The highest surface straight under many points at once (trees on the hills: 250000 of them). Built by native.py. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* tri: (nt, 3, 3) world corners; pts (n, 2) -> z (n), NAN where there's nothing underneath */
int top_z(const float *tri, long nt, const double *pts, long n, double *z, int threads) {
    if (nt < 1 || n < 1) return 0;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (long i = 0; i < n; i++) {
        x0 = fmin(x0, pts[2 * i]); x1 = fmax(x1, pts[2 * i]);
        y0 = fmin(y0, pts[2 * i + 1]); y1 = fmax(y1, pts[2 * i + 1]);
        z[i] = -1e30;
    }
    double cell = fmax(4.0, sqrt((x1 - x0 + 1) * (y1 - y0 + 1) / 4e6));
    long nx = (long)((x1 - x0) / cell) + 1, ny = (long)((y1 - y0) / cell) + 1;
    int *start = calloc(nx * ny + 1, sizeof(int)), *idx = malloc(n * sizeof(int));
    if (!start || !idx) return 1;
#define CELL(i) ((long)((pts[2 * (i) + 1] - y0) / cell) * nx + (long)((pts[2 * (i)] - x0) / cell))
    for (long i = 0; i < n; i++) start[CELL(i) + 1]++;
    for (long c = 0; c < nx * ny; c++) start[c + 1] += start[c];
    int *at = malloc(nx * ny * sizeof(int));
    if (!at) return 1;
    memcpy(at, start, nx * ny * sizeof(int));
    for (long i = 0; i < n; i++) idx[at[CELL(i)]++] = i;
    free(at);
    /* points of one cell are only ever looked at by one thread at a time: the rows of cells are shared out */
#pragma omp parallel num_threads(threads)
    {
        double *best = malloc(n * sizeof(double));
        for (long i = 0; i < n; i++) best[i] = -1e30;
#pragma omp for schedule(dynamic, 2048)
        for (long t = 0; t < nt; t++) {
            const float *a = tri + 9 * t, *b = a + 3, *c = a + 6;
            double lx = fmin(fmin(a[0], b[0]), c[0]), hx = fmax(fmax(a[0], b[0]), c[0]), ly = fmin(fmin(a[1], b[1]), c[1]), hy = fmax(fmax(a[1], b[1]), c[1]);
            if (hx < x0 || lx > x1 || hy < y0 || ly > y1) continue;
            double d = (double)(b[1] - c[1]) * (a[0] - c[0]) + (double)(c[0] - b[0]) * (a[1] - c[1]);
            if (fabs(d) < 1e-9) continue;
            long i0 = (long)fmax(0, (lx - x0) / cell), i1 = (long)fmin(nx - 1, (hx - x0) / cell), j0 = (long)fmax(0, (ly - y0) / cell), j1 = (long)fmin(ny - 1, (hy - y0) / cell);
            for (long j = j0; j <= j1; j++)
                for (int k = start[j * nx + i0]; k < start[j * nx + i1 + 1]; k++) {
                    int p = idx[k];
                    double x = pts[2 * p], y = pts[2 * p + 1];
                    double u = ((double)(b[1] - c[1]) * (x - c[0]) + (double)(c[0] - b[0]) * (y - c[1])) / d, v = ((double)(c[1] - a[1]) * (x - c[0]) + (double)(a[0] - c[0]) * (y - c[1])) / d, w = 1 - u - v;
                    if (u < -1e-6 || v < -1e-6 || w < -1e-6) continue;
                    double h = u * a[2] + v * b[2] + w * c[2];
                    if (h > best[p]) best[p] = h;
                }
        }
#pragma omp critical
        for (long i = 0; i < n; i++) if (best[i] > z[i]) z[i] = best[i];
        free(best);
    }
    free(start); free(idx);
    return 0;
}
