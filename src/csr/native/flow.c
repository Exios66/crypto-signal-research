/*
 * Rolling order-flow imbalance, the optional C module of Project A.
 *
 *   out[t] = (B - S) / (B + S),  B = sum buy[t-w+1 .. t],  S = sum sell[t-w+1 .. t]
 *   out[t] = 0 when B + S == 0 (no volume in the window).
 *
 * Each window is summed directly, oldest bar first, in exactly the order the NumPy
 * reference (csr.features.flow.flow_imbalance_np) uses, so the results match bit for
 * bit. Do not compile with -ffast-math: it lets the compiler reorder the additions.
 *
 * Build: make native   (cc -O2 -shared -fPIC -o src/csr/native/libflow.so ...)
 */
#include <stddef.h>

void flow_imbalance(const double *buy, const double *sell, size_t n, size_t w, double *out)
{
    for (size_t t = 0; t < n; t++) {
        size_t start = (t + 1 >= w) ? t + 1 - w : 0;
        double b = 0.0, s = 0.0;
        for (size_t k = start; k <= t; k++) {
            b += buy[k];
            s += sell[k];
        }
        double tot = b + s;
        out[t] = (tot > 0.0) ? (b - s) / tot : 0.0;
    }
}
