// Dense float64 accumulation for PIM 0.4. Binning matches v00_histogram.bin_ids.
// xyz and gripper are taken from the target. For rotation use columns 0 and 1
// of R_target @ R_reference.T, in column-major rot6d order.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
namespace {
constexpr int zero = 1 << 17, bins = 2 * zero;
int bin(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    auto mag = bits & 0x7fffffffu;
    if (!mag) return zero;
    int index = std::clamp(int((mag + 8192u) >> 14), 1, 0x7f7fffff >> 14);
    return bits >> 31 ? zero - index : zero + index;
}
}

extern "C" int accumulate_windows(int n, int off, int horizon, const double* s, const double* a,
        const double* sr, const double* ar, const int* lengths, double* hist, double* stats) {
    for (int i = 0; i < n; ++i) {
        const int steps = lengths[i];
        if (!steps) continue;
        if (steps < 0 || steps > horizon || steps > n-i) return -1;
        for (int j = i; j < i + steps; ++j) {
            // The final real target also accounts for repeats, never read into the next span.
            const double w = (j == i + steps - 1 ? horizon - steps + 1.0 : 1.0) / horizon;
            double v[10];
            for (int k = 0; k < 3; ++k)
                v[k] = a[20*j+off+k] - s[20*i+off+k];
            for (int col = 0; col < 2; ++col) {
                const double* b = sr + 9*i + col*3;
                for (int row = 0; row < 3; ++row) {
                    const double* c = ar + 9*j + row*3;
                    v[3+3*col+row] = b[0]*c[0] + b[1]*c[1] + b[2]*c[2];
                }
            }
            v[9] = a[20*j+off+9];
            for (int d = 0; d < 10; ++d) {
                const int k = d+off;
                const double x = v[d];
                if (!std::isfinite(float(x))) return -2;
                hist[k*bins+bin(float(x))] += w;
                stats[k] = std::min(stats[k], x);
                stats[k+20] = std::max(stats[k+20], x);
                stats[k+40] += w*x;
                stats[k+60] += w*x*x;
            }
        }
    }
    return 0;
}
