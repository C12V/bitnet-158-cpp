#pragma once

#include "bitnet/packing.hpp"
#include "bitnet/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitnet {

enum class KernelMode : std::uint8_t {
    ZeroMul = 0,
    LutTL1 = 1,
    RefInt8 = 2,
    ZeroMulScalar = 3,
    LutTL1Scalar = 4
};

inline constexpr std::size_t kTL1GroupSize = 4;
inline constexpr std::size_t kTL1EntriesPerGroup = 81;

struct KernelScratch {
    std::vector<std::int8_t> q_buf;
    std::vector<std::int32_t> raw_buf;
    std::vector<std::int16_t> tl1_lut;
    std::vector<std::uint8_t> tl1_2trit_lo;
    std::vector<std::uint8_t> tl1_2trit_hi;

    void reserve_for(std::size_t max_rows, std::size_t max_cols) {
        if (q_buf.size() < max_cols) {
            q_buf.resize(max_cols);
        }
        if (raw_buf.size() < max_rows) {
            raw_buf.resize(max_rows);
        }
        const std::size_t lut81_sz = (max_cols / kTL1GroupSize) * kTL1EntriesPerGroup;
        if (tl1_lut.size() < lut81_sz) {
            tl1_lut.resize(lut81_sz);
        }
        const std::size_t lut2_sz = (max_cols / 4) * 32;
        if (tl1_2trit_lo.size() < lut2_sz) {
            tl1_2trit_lo.resize(lut2_sz);
        }
        if (tl1_2trit_hi.size() < lut2_sz) {
            tl1_2trit_hi.resize(lut2_sz);
        }
    }
};

bool has_avx2_kernels() noexcept;

void build_tl1_lut(const std::int8_t* q, std::size_t len, std::vector<std::int16_t>& lut);
void build_tl1_lut_into(const std::int8_t* q, std::size_t len, std::int16_t* lut) noexcept;
void build_tl1_2trit_lut_into(const std::int8_t* q, std::size_t len,
                              std::uint8_t* lut_lo, std::uint8_t* lut_hi) noexcept;

void gemv_ref_int8_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out);

void gemv_zero_mul_scalar_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                              std::size_t num_threads = 1, ThreadPool* pool = nullptr);
void gemv_zero_mul_avx2_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                            std::size_t num_threads = 1, ThreadPool* pool = nullptr);
void gemv_zero_mul_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                       std::size_t num_threads = 1, ThreadPool* pool = nullptr);

void gemv_lut_tl1_scalar_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                             std::size_t num_threads = 1, ThreadPool* pool = nullptr,
                             std::int16_t* lut_scratch = nullptr);
void gemv_lut_tl1_avx2_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                           std::size_t num_threads = 1, ThreadPool* pool = nullptr,
                           KernelScratch* scratch = nullptr);
void gemv_lut_tl1_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                      std::size_t num_threads = 1, ThreadPool* pool = nullptr,
                      KernelScratch* scratch = nullptr);

void gemv_dispatch(const PackedMatrix& w, const float* x, float* out,
                   KernelMode mode = KernelMode::LutTL1,
                   std::size_t num_threads = 1,
                   ThreadPool* pool = nullptr,
                   KernelScratch* scratch = nullptr);

void gemv_fp32_ternary_ref(const PackedMatrix& w, const float* x, float* out);

}
