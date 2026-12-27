#pragma once

#include "bitnet/kernels.hpp"
#include "bitnet/packing.hpp"

#include <cstddef>
#include <vector>

namespace bitnet {

void rms_norm(const float* x, const float* gamma, float* out,
              std::size_t len, float eps = 1e-5f) noexcept;

void apply_rope(float* vec, std::size_t n_heads, std::size_t head_dim,
                std::size_t pos, float theta_base = 10000.0f) noexcept;

float silu(float x) noexcept;

struct BitLinear {
    PackedMatrix weight;
    std::vector<float> pre_norm_gamma;
    float norm_eps = 1e-5f;
    bool use_pre_norm = false;

    std::size_t out_dim() const noexcept { return weight.rows; }
    std::size_t in_dim() const noexcept { return weight.cols; }

    void forward(const float* x, float* out,
                 KernelMode mode = KernelMode::LutTL1,
                 std::size_t num_threads = 1) const;
};

struct SwiGLU {
    BitLinear gate;
    BitLinear up;
    BitLinear down;

    void forward(const float* x, float* out,
                 KernelMode mode = KernelMode::LutTL1,
                 std::size_t num_threads = 1) const;
};

}
