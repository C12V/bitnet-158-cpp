#include "bitnet/layers.hpp"

#include <cmath>
#include <stdexcept>

namespace bitnet {

void RopeTable::init(std::size_t max_seq, std::size_t h_dim, float theta) {
    if (max_seq == 0 || h_dim == 0 || h_dim % 2 != 0) {
        throw std::invalid_argument("invalid RoPE table dimensions");
    }
    max_seq_len = max_seq;
    head_dim = h_dim;
    half_dim = h_dim / 2;
    theta_base = theta;
    cos_vals.resize(max_seq_len * half_dim);
    sin_vals.resize(max_seq_len * half_dim);

    for (std::size_t pos = 0; pos < max_seq_len; ++pos) {
        float* c = cos_vals.data() + pos * half_dim;
        float* s = sin_vals.data() + pos * half_dim;
        for (std::size_t i = 0; i < half_dim; ++i) {
            const double freq = std::pow(static_cast<double>(theta_base),
                                         -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
            const double angle = static_cast<double>(pos) * freq;
            c[i] = static_cast<float>(std::cos(angle));
            s[i] = static_cast<float>(std::sin(angle));
        }
    }
}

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

void rms_norm_backward(const float* x, const float* gamma, const float* dy,
                       float* dx, float* dgamma, std::size_t len,
                       float eps) noexcept {
    if (len == 0) {
        return;
    }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(len) + static_cast<double>(eps));

    double dot_gx = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const double xhat = static_cast<double>(x[i]) * inv_rms;
        const double g = gamma ? static_cast<double>(gamma[i]) : 1.0;
        const double dyi = static_cast<double>(dy[i]);
        dot_gx += dyi * g * xhat;
        if (dgamma != nullptr) {
            dgamma[i] += static_cast<float>(dyi * xhat);
        }
    }
    const double coeff = dot_gx / static_cast<double>(len);
    for (std::size_t i = 0; i < len; ++i) {
        const double xhat = static_cast<double>(x[i]) * inv_rms;
        const double g = gamma ? static_cast<double>(gamma[i]) : 1.0;
        const double dyi = static_cast<double>(dy[i]);
        dx[i] = static_cast<float>(inv_rms * (dyi * g - xhat * coeff));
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

void apply_rope_cached(float* vec, std::size_t n_heads, std::size_t head_dim,
                       std::size_t pos, const RopeTable& table) noexcept {
    if (!table.ready(pos, head_dim)) {
        apply_rope(vec, n_heads, head_dim, pos, table.theta_base);
        return;
    }
    const std::size_t half = table.half_dim;
    const float* cs_row = table.cos_row(pos);
    const float* sn_row = table.sin_row(pos);
    for (std::size_t h = 0; h < n_heads; ++h) {
        float* hp = vec + h * head_dim;
        for (std::size_t i = 0; i < half; ++i) {
            const float cs = cs_row[i];
            const float sn = sn_row[i];
            const float x0 = hp[2 * i];
            const float x1 = hp[2 * i + 1];
            hp[2 * i] = x0 * cs - x1 * sn;
            hp[2 * i + 1] = x0 * sn + x1 * cs;
        }
    }
}

void apply_rope_backward_cached(const float* dy, float* dx, std::size_t n_heads,
                                std::size_t head_dim, std::size_t pos,
                                const RopeTable& table) noexcept {
    const std::size_t half = head_dim / 2;
    const float* cs_row = table.ready(pos, head_dim) ? table.cos_row(pos) : nullptr;
    const float* sn_row = table.ready(pos, head_dim) ? table.sin_row(pos) : nullptr;
    for (std::size_t h = 0; h < n_heads; ++h) {
        const float* dyp = dy + h * head_dim;
        float* dxp = dx + h * head_dim;
        for (std::size_t i = 0; i < half; ++i) {
            float cs = 0.0f;
            float sn = 0.0f;
            if (cs_row != nullptr) {
                cs = cs_row[i];
                sn = sn_row[i];
            } else {
                const double freq = std::pow(static_cast<double>(table.theta_base),
                                             -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
                const double angle = static_cast<double>(pos) * freq;
                cs = static_cast<float>(std::cos(angle));
                sn = static_cast<float>(std::sin(angle));
            }
            const float g0 = dyp[2 * i];
            const float g1 = dyp[2 * i + 1];
            dxp[2 * i] = g0 * cs + g1 * sn;
            dxp[2 * i + 1] = -g0 * sn + g1 * cs;
        }
    }
}

float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

float silu_grad(float x) noexcept {
    const float sig = 1.0f / (1.0f + std::exp(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

float relu_sq(float x) noexcept {
    return x > 0.0f ? (x * x) : 0.0f;
}

float relu_sq_grad(float x) noexcept {
    return x > 0.0f ? (2.0f * x) : 0.0f;
}

float ffn_act(float x, FfnActivation act) noexcept {
    return (act == FfnActivation::ReluSquared) ? relu_sq(x) : silu(x);
}

float ffn_act_grad(float x, FfnActivation act) noexcept {
    return (act == FfnActivation::ReluSquared) ? relu_sq_grad(x) : silu_grad(x);
}

void BitLinear::forward(const float* x, float* out,
                        KernelMode mode, std::size_t num_threads,
                        ThreadPool* pool, KernelScratch* scratch,
                        float* norm_buf) const {
    if (weight.rows == 0 || weight.cols == 0) {
        throw std::logic_error("BitLinear weight is empty");
    }
    if (use_pre_norm) {
        std::vector<float> owned_norm;
        float* nptr = norm_buf;
        if (!nptr) {
            owned_norm.resize(weight.cols);
            nptr = owned_norm.data();
        }
        const float* g = pre_norm_gamma.empty() ? nullptr : pre_norm_gamma.data();
        rms_norm(x, g, nptr, weight.cols, norm_eps);
        gemv_dispatch(weight, nptr, out, mode, num_threads, pool, scratch);
    } else {
        gemv_dispatch(weight, x, out, mode, num_threads, pool, scratch);
    }
}

void GatedFFN::forward(const float* x, float* out,
                       FfnActivation act,
                       KernelMode mode, std::size_t num_threads,
                       ThreadPool* pool, KernelScratch* scratch,
                       float* g_buf, float* u_buf, float* norm_buf) const {
    const std::size_t hidden = gate.out_dim();
    if (hidden != up.out_dim() || hidden != down.in_dim()) {
        throw std::logic_error("GatedFFN projection dimensions mismatch");
    }
    std::vector<float> owned_g;
    std::vector<float> owned_u;
    float* gp = g_buf;
    float* up_p = u_buf;
    if (!gp) {
        owned_g.resize(hidden);
        gp = owned_g.data();
    }
    if (!up_p) {
        owned_u.resize(hidden);
        up_p = owned_u.data();
    }
    gate.forward(x, gp, mode, num_threads, pool, scratch, norm_buf);
    up.forward(x, up_p, mode, num_threads, pool, scratch, norm_buf);
    for (std::size_t i = 0; i < hidden; ++i) {
        gp[i] = ffn_act(gp[i], act) * up_p[i];
    }
    down.forward(gp, out, mode, num_threads, pool, scratch, norm_buf);
}

}
