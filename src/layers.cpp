#include "bitnet/layers.hpp"

#include <cmath>
#include <stdexcept>

namespace bitnet {

void rms_norm(const float* x, const float* gamma, float* out,
              std::size_t len, float eps) noexcept {
    if (len == 0) {
        return;
    }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(len) + static_cast<double>(eps)));
    if (gamma != nullptr) {
        for (std::size_t i = 0; i < len; ++i) {
            out[i] = x[i] * inv_rms * gamma[i];
        }
    } else {
        for (std::size_t i = 0; i < len; ++i) {
            out[i] = x[i] * inv_rms;
        }
    }
}

void apply_rope(float* vec, std::size_t n_heads, std::size_t head_dim,
                std::size_t pos, float theta_base) noexcept {
    const std::size_t half = head_dim / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const double freq = std::pow(static_cast<double>(theta_base),
                                     -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * freq;
        const float cs = static_cast<float>(std::cos(angle));
        const float sn = static_cast<float>(std::sin(angle));
        for (std::size_t h = 0; h < n_heads; ++h) {
            float* hp = vec + h * head_dim;
            const float x0 = hp[2 * i];
            const float x1 = hp[2 * i + 1];
            hp[2 * i] = x0 * cs - x1 * sn;
            hp[2 * i + 1] = x0 * sn + x1 * cs;
        }
    }
}

float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

void BitLinear::forward(const float* x, float* out,
                        KernelMode mode, std::size_t num_threads) const {
    if (weight.rows == 0 || weight.cols == 0) {
        throw std::logic_error("BitLinear weight is empty");
    }
    if (use_pre_norm) {
        std::vector<float> normed(weight.cols);
        const float* g = pre_norm_gamma.empty() ? nullptr : pre_norm_gamma.data();
        rms_norm(x, g, normed.data(), weight.cols, norm_eps);
        gemv_dispatch(weight, normed.data(), out, mode, num_threads);
    } else {
        gemv_dispatch(weight, x, out, mode, num_threads);
    }
}

void SwiGLU::forward(const float* x, float* out,
                     KernelMode mode, std::size_t num_threads) const {
    const std::size_t hidden = gate.out_dim();
    if (hidden != up.out_dim() || hidden != down.in_dim()) {
        throw std::logic_error("SwiGLU projection dimensions mismatch");
    }
    std::vector<float> g(hidden);
    std::vector<float> u(hidden);
    gate.forward(x, g.data(), mode, num_threads);
    up.forward(x, u.data(), mode, num_threads);
    for (std::size_t i = 0; i < hidden; ++i) {
        g[i] = silu(g[i]) * u[i];
    }
    down.forward(g.data(), out, mode, num_threads);
}

}
