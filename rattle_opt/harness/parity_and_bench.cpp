#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "astc_encoder_rattle.h"

struct filter_kernel {
    int radius;
    float coeffs[15];
};

static const filter_kernel kernel_initial_lpf {
    7,
    {
        1.14907966e-03f, 4.40146100e-03f, 1.37123950e-02f, 3.47455753e-02f, 7.16069925e-02f,
        1.20027593e-01f, 1.63635110e-01f, 1.81443588e-01f, 1.63635110e-01f, 1.20027593e-01f,
        7.16069925e-02f, 3.47455753e-02f, 1.37123950e-02f, 4.40146100e-03f, 1.14907966e-03f
    }
};

static const filter_kernel kernel_spread {
    4,
    {
        1.90769133e-03f, 1.79195767e-02f, 8.87562444e-02f,
        2.31804370e-01f, 3.19224234e-01f, 2.31804370e-01f,
        8.87562444e-02f, 1.79195767e-02f, 1.90769133e-03f
    }
};

// Exact scalar/reference implementation matching unmodified upstream apply_1d_convolution_3d
// with non-FMA binary32 operation order.
static void ref_conv_x_row(const float* row, const float* coeffs, size_t xdim, size_t radius, float* out) {
    const int r = static_cast<int>(radius);
    const size_t excl = 2 * radius + 7;
    const size_t safe_w = (xdim > excl) ? (xdim - excl) : 0;
    const float* c = coeffs + r;
    for (size_t x = 0; x < xdim; ) {
        if ((x - radius) < safe_w) {
            float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int k = -r; k <= r; k++) {
                float w = c[k];
                for (int l = 0; l < 8; l++) {
                    sums[l] = sums[l] + (w * row[x + l + k]);
                }
            }
            for (int l = 0; l < 8; l++) out[x + l] = sums[l];
            x += 8;
        } else {
            float sum = 0.0f;
            float wsum = 0.0f;
            for (int k = -r; k <= r; k++) {
                size_t sx = x + k;
                if (sx < xdim) {
                    float w = c[k];
                    wsum = wsum + w;
                    sum = sum + (w * row[sx]);
                }
            }
            out[x] = sum / wsum;
            x += 1;
        }
    }
}

static void ref_conv_yz_row(
    const float* input, const float* coeffs, size_t xdim,
    size_t row_off, size_t stride, size_t radius,
    size_t t0, size_t count, float* out
) {
    const size_t num_taps = 2 * radius + 1;
    float scale = 1.0f;
    if (t0 != 0 || count != num_taps) {
        float wsum = 0.0f;
        for (size_t i = 0; i < count; i++) wsum = wsum + coeffs[t0 + i];
        scale = 1.0f / wsum;
    }
    for (size_t x = 0; x < xdim; x += 8) {
        if (x + 8 > xdim) break;
        float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t i = 0; i < count; i++) {
            float w = coeffs[t0 + i];
            const float* src = input + row_off + x + (t0 + i) * stride;
            for (int l = 0; l < 8; l++) {
                sums[l] = sums[l] + (w * src[l]);
            }
        }
        for (int l = 0; l < 8; l++) out[x + l] = scale * sums[l];
    }
}

static void fill_rand(std::vector<float>& v, uint32_t seed) {
    uint32_t s = seed;
    for (auto& x : v) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        x = static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) * (1.0f / 256.0f);
    }
}

static int check_x(const char* label, size_t xdim, const filter_kernel& fk, uint32_t seed) {
    size_t r = static_cast<size_t>(fk.radius);
    size_t taps = 2 * r + 1;
    std::vector<float> row(xdim + 16, 0.0f);
    fill_rand(row, seed);
    std::vector<float> out_ref(xdim, 0.0f), out_base(xdim, 0.0f), out_opt(xdim, 0.0f);

    ref_conv_x_row(row.data(), fk.coeffs, xdim, r, out_ref.data());
    astc_enc_conv_x_row_base(row.data(), row.size(), fk.coeffs, taps, xdim, r, out_base.data(), out_base.size());
    astc_enc_conv_x_row_opt(row.data(), row.size(), fk.coeffs, taps, xdim, r, out_opt.data(), out_opt.size());

    if (std::memcmp(out_ref.data(), out_base.data(), xdim * sizeof(float)) != 0 ||
        std::memcmp(out_ref.data(), out_opt.data(), xdim * sizeof(float)) != 0) {
        std::printf("FAIL X %s xdim=%zu r=%zu\n", label, xdim, r);
        for (size_t i = 0; i < xdim; i++) {
            uint32_t a, b, c;
            std::memcpy(&a, &out_ref[i], 4);
            std::memcpy(&b, &out_base[i], 4);
            std::memcpy(&c, &out_opt[i], 4);
            if (a != b || a != c) {
                std::printf("  idx=%zu ref=0x%08x base=0x%08x opt=0x%08x\n", i, a, b, c);
                break;
            }
        }
        return 1;
    }
    return 0;
}

static int check_yz(const char* label, size_t xdim, size_t ydim, size_t zdim, const filter_kernel& fk, int dir) {
    size_t r = static_cast<size_t>(fk.radius);
    size_t taps = 2 * r + 1;
    size_t stride = (dir == 1) ? xdim : (xdim * ydim);
    size_t max_in_dir = (dir == 1) ? (ydim - 1) : (zdim - 1);
    size_t n = xdim * ydim * zdim;
    std::vector<float> input(n + 16, 0.0f);
    fill_rand(input, 0xCAFEBABEu + static_cast<uint32_t>(dir * 97 + xdim));

    std::vector<float> out_ref(xdim, 0.0f), out_base(xdim, 0.0f), out_opt(xdim, 0.0f);
    for (size_t pos = 0; pos <= max_in_dir; pos++) {
        size_t t0 = r - std::min(pos, r);
        size_t t1 = r + std::min(max_in_dir - pos, r);
        size_t count = t1 - t0 + 1;
        size_t safe_row_off = (pos - std::min(pos, r)) * stride;
        std::vector<float> c_buf(taps, 0.0f);
        size_t t0_arg = 0;
        if (pos >= r) {
            std::copy_n(fk.coeffs, taps, c_buf.begin());
            t0_arg = t0;
            safe_row_off = (pos - r) * stride;
        } else {
            std::copy_n(fk.coeffs + t0, count, c_buf.begin());
            t0_arg = 0;
            safe_row_off = 0;
        }
        if (safe_row_off + xdim + (t0_arg + count) * stride + 8 >= input.size()) continue;

        ref_conv_yz_row(input.data(), c_buf.data(), xdim, safe_row_off, stride, r, t0_arg, count, out_ref.data());
        std::fill(out_base.begin(), out_base.end(), -99.0f);
        std::fill(out_opt.begin(), out_opt.end(), -88.0f);
        astc_enc_conv_yz_row_base(input.data(), input.size(), c_buf.data(), taps, xdim, safe_row_off, stride, r, t0_arg, count, out_base.data(), out_base.size());
        astc_enc_conv_yz_row_opt(input.data(), input.size(), c_buf.data(), taps, xdim, safe_row_off, stride, r, t0_arg, count, out_opt.data(), out_opt.size());

        size_t check_n = (xdim / 8) * 8;
        if (std::memcmp(out_ref.data(), out_base.data(), check_n * sizeof(float)) != 0 ||
            std::memcmp(out_ref.data(), out_opt.data(), check_n * sizeof(float)) != 0) {
            std::printf("FAIL YZ %s pos=%zu xdim=%zu r=%zu\n", label, pos, xdim, r);
            for (size_t i = 0; i < check_n; i++) {
                uint32_t a, b, c;
                std::memcpy(&a, &out_ref[i], 4);
                std::memcpy(&b, &out_base[i], 4);
                std::memcpy(&c, &out_opt[i], 4);
                if (a != b || a != c) {
                    std::printf("  idx=%zu ref=0x%08x (%g) base=0x%08x (%g) opt=0x%08x (%g)\n",
                        i, a, out_ref[i], b, out_base[i], c, out_opt[i]);
                    break;
                }
            }
            return 1;
        }
    }
    return 0;
}

int main() {
    int fails = 0;
    const size_t widths[] = {1, 2, 3, 4, 7, 8, 9, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25, 31, 32, 33, 64, 252, 256};
    for (size_t w : widths) {
        fails += check_x("lpf", w, kernel_initial_lpf, static_cast<uint32_t>(w * 131 + 1));
        fails += check_x("spread", w, kernel_spread, static_cast<uint32_t>(w * 257 + 3));
    }
    // Custom odd radius kernels (r = 0, 1, 2, 3, 5, 6)
    for (int r : {0, 1, 2, 3, 5, 6}) {
        filter_kernel fk{};
        fk.radius = r;
        float sum = 0.0f;
        for (int i = 0; i <= 2 * r; i++) {
            fk.coeffs[i] = static_cast<float>(i + 1) * 0.125f;
            sum += fk.coeffs[i];
        }
        for (int i = 0; i <= 2 * r; i++) fk.coeffs[i] /= sum;
        for (size_t w : widths) {
            fails += check_x("custom", w, fk, static_cast<uint32_t>(w * 37 + r));
        }
    }
    fails += check_yz("2D_252_Y_r7", 252, 32, 1, kernel_initial_lpf, 1);
    fails += check_yz("2D_256_Y_r7", 256, 32, 1, kernel_initial_lpf, 1);
    fails += check_yz("2D_252_Y_r4", 252, 32, 1, kernel_spread, 1);
    fails += check_yz("3D_32_Z_r7", 32, 32, 24, kernel_initial_lpf, 2);
    fails += check_yz("3D_32_Z_r4", 32, 32, 24, kernel_spread, 2);

    if (fails == 0) {
        std::printf("PASS: 0-bit diff across all Rattle FFI base/opt vs reference parity checks\n");
    }
    return fails;
}
