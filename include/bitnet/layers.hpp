#pragma once

#include "bitnet/kernels.hpp"
#include "bitnet/packing.hpp"
#include "bitnet/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitnet {

enum class FfnActivation : std::uint8_t {
    SwiGLU = 0,
    ReluSquared = 1
};

struct RopeTable {
    std::size_t max_seq_len = 0;
    std::size_t head_dim = 0;
    std::size_t half_dim = 0;
    float theta_base = 10000.0f;
    std::vector<float> cos_vals;
    std::vector<float> sin_vals;

    void init(std::size_t max_seq, std::size_t h_dim, float theta = 10000.0f);
    bool ready(std::size_t pos, std::size_t h_dim) const noexcept {
        return pos < max_seq_len && h_dim == head_dim && !cos_vals.empty();
    }
    const float* cos_row(std::size_t pos) const noexcept { return cos_vals.data() + pos * half_dim; }
    const float* sin_row(std::size_t pos) const noexcept { return sin_vals.data() + pos * half_dim; }
};

void rms_norm(const float* x, const float* gamma, float* out,
              std::size_t len, float eps = 1e-5f) noexcept;

void rms_norm_backward(const float* x, const float* gamma, const float* dy,
                       float* dx, float* dgamma, std::size_t len,
                       float eps = 1e-5f) noexcept;

void apply_rope(float* vec, std::size_t n_heads, std::size_t head_dim,
                std::size_t pos, float theta_base = 10000.0f) noexcept;

void apply_rope_cached(float* vec, std::size_t n_heads, std::size_t head_dim,
                       std::size_t pos, const RopeTable& table) noexcept;

void apply_rope_backward_cached(const float* dy, float* dx, std::size_t n_heads,
                                std::size_t head_dim, std::size_t pos,
                                const RopeTable& table) noexcept;

float silu(float x) noexcept;
float silu_grad(float x) noexcept;
float relu_sq(float x) noexcept;
float relu_sq_grad(float x) noexcept;
float ffn_act(float x, FfnActivation act) noexcept;
float ffn_act_grad(float x, FfnActivation act) noexcept;

struct BitLinear {
    PackedMatrix weight;
    std::vector<float> pre_norm_gamma;
    float norm_eps = 1e-5f;
    bool use_pre_norm = false;

    std::size_t out_dim() const noexcept { return weight.rows; }
    std::size_t in_dim() const noexcept { return weight.cols; }

    void forward(const float* x, float* out,
                 KernelMode mode = KernelMode::LutTL1,
                 std::size_t num_threads = 1,
                 ThreadPool* pool = nullptr,
                 KernelScratch* scratch = nullptr,
                 float* norm_buf = nullptr) const;
};

struct GatedFFN {
    BitLinear gate;
    BitLinear up;
    BitLinear down;

    void forward(const float* x, float* out,
                 FfnActivation act = FfnActivation::ReluSquared,
                 KernelMode mode = KernelMode::LutTL1,
                 std::size_t num_threads = 1,
                 ThreadPool* pool = nullptr,
                 KernelScratch* scratch = nullptr,
                 float* g_buf = nullptr,
                 float* u_buf = nullptr,
                 float* norm_buf = nullptr) const;
};

using SwiGLU = GatedFFN;

}
