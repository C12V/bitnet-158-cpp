#pragma once

#include "bitnet/packing.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitnet {

enum class KernelMode : std::uint8_t {
    ZeroMul = 0,
    LutTL1 = 1,
    RefInt8 = 2
};

inline constexpr std::size_t kTL1GroupSize = 4;
inline constexpr std::size_t kTL1EntriesPerGroup = 81;

void build_tl1_lut(const std::int8_t* q, std::size_t len, std::vector<std::int16_t>& lut);

void gemv_ref_int8_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out);
void gemv_zero_mul_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                       std::size_t num_threads = 1);
void gemv_lut_tl1_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                      std::size_t num_threads = 1);

void gemv_dispatch(const PackedMatrix& w, const float* x, float* out,
                   KernelMode mode = KernelMode::LutTL1, std::size_t num_threads = 1);
void gemv_fp32_ternary_ref(const PackedMatrix& w, const float* x, float* out);

}
