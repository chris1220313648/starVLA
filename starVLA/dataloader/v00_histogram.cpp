// Dense float64 accumulation for PIM. Binning matches v00_histogram.bin_ids.
// In delta mode position is relative to the anchor, the gripper stays absolute and rotation
// represents R_target @ R_reference.T in rot6d or principal rotation vectors.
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

// Quaternion order is xyzw. Compose q_action * inverse(q_state), then take
// the principal logarithm. atan2 remains well conditioned near pi.
void relative_rotvec(const double* s, const double* a, double* out) {
    const double x = s[3]*a[0] - a[3]*s[0] + (a[2]*s[1] - a[1]*s[2]);
    const double y = s[3]*a[1] - a[3]*s[1] + (a[0]*s[2] - a[2]*s[0]);
    const double z = s[3]*a[2] - a[3]*s[2] + (a[1]*s[0] - a[0]*s[1]);
    const double w = a[3]*s[3] + a[0]*s[0] + a[1]*s[1] + a[2]*s[2];
    // Match scipy's canonical sign at exactly pi and use the analytic limit at zero.
    const bool flip = w < 0 || (w == 0 && (x != 0 ? x : (y != 0 ? y : z)) < 0);
    const double r = std::sqrt(x*x + y*y + z*z);
    const double scale = (flip ? -1.0 : 1.0) * (r < 1e-8 ? 2.0 : 2*std::atan2(r, std::abs(w))/r);
    out[0] = scale*x;
    out[1] = scale*y;
    out[2] = scale*z;
}

template<int dim>
int accumulate(int n, int off, int horizon, bool delta, const double* s, const double* a,
        const double* sr, const double* ar, const int* lengths, double* hist, double* stats) {
    for (int i = 0; i < n; ++i) {
        const int steps = lengths[i];
        if (!steps) continue;
        if (steps < 0 || steps > horizon || steps > n-i) return -1;
        for (int j = i; j < i + steps; ++j) {
            // The final real target also accounts for repeats, never read into the next span.
            const double w = (j == i + steps - 1 ? horizon - steps + 1.0 : 1.0) / horizon;
            constexpr int width = dim / 2;
            double v[width];
            if (!delta) {
                std::copy_n(a + dim*j + off, width, v);
            } else {
                for (int k = 0; k < 3; ++k)
                    v[k] = a[dim*j+off+k] - s[dim*i+off+k];
                if constexpr (dim == 14) {
                    relative_rotvec(sr + 4*i, ar + 4*j, v + 3);
                } else {
                    for (int col = 0; col < 2; ++col) {
                        const double* b = sr + 9*i + col*3;
                        for (int row = 0; row < 3; ++row) {
                            const double* c = ar + 9*j + row*3;
                            v[3+3*col+row] = b[0]*c[0] + b[1]*c[1] + b[2]*c[2];
                        }
                    }
                }
                v[width-1] = a[dim*j+off+width-1];
            }
            for (int d = 0; d < width; ++d) {
                const int k = d+off;
                const double x = v[d];
                if (!std::isfinite(float(x))) return -2;
                hist[k*bins+bin(float(x))] += w;
                stats[k] = std::min(stats[k], x);
                stats[k+dim] = std::max(stats[k+dim], x);
                stats[k+2*dim] += w*x;
                stats[k+3*dim] += w*x*x;
            }
        }
    }
    return 0;
}
}  // namespace

extern "C" int accumulate_windows(int n, int off, int horizon, int dim, bool delta, const double* s, const double* a,
        const double* sr, const double* ar, const int* lengths, double* hist, double* stats) {
    if (dim == 14) return accumulate<14>(n, off, horizon, delta, s, a, sr, ar, lengths, hist, stats);
    if (dim == 20) return accumulate<20>(n, off, horizon, delta, s, a, sr, ar, lengths, hist, stats);
    return -1;
}
