#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitnet {

enum class PackingFormat : std::uint8_t {
    I2_S = 0,
    Base3Packed = 1
};

inline constexpr std::size_t i2s_row_bytes(std::size_t cols) noexcept {
    return (cols + 3) / 4;
}

inline constexpr std::size_t base3_row_bytes(std::size_t cols) noexcept {
    return (cols + 4) / 5;
}

inline constexpr std::size_t packed_row_bytes(PackingFormat fmt, std::size_t cols) noexcept {
    return (fmt == PackingFormat::I2_S) ? i2s_row_bytes(cols) : base3_row_bytes(cols);
}

struct PackedMatrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t row_bytes = 0;
    PackingFormat format = PackingFormat::I2_S;
    std::vector<std::uint8_t> data;
    std::vector<float> row_scales;

    const std::uint8_t* row_ptr(std::size_t r) const noexcept {
        return data.data() + r * row_bytes;
    }
    std::size_t weight_bytes() const noexcept {
        return data.size();
    }
    std::size_t total_bytes() const noexcept {
        return data.size() + row_scales.size() * sizeof(float);
    }
    double bits_per_weight_weights_only() const noexcept {
        if (rows == 0 || cols == 0) {
            return 0.0;
        }
        return (static_cast<double>(data.size()) * 8.0) /
               (static_cast<double>(rows) * static_cast<double>(cols));
    }
    double compression_ratio_vs_fp32(bool include_scales = true) const noexcept {
        if (rows == 0 || cols == 0) {
            return 0.0;
        }
        const double fp32_bytes = static_cast<double>(rows) * static_cast<double>(cols) * sizeof(float);
        const std::size_t denom = include_scales ? total_bytes() : weight_bytes();
        return denom == 0 ? 0.0 : fp32_bytes / static_cast<double>(denom);
    }
};

struct QuantizedActivations {
    std::vector<std::int8_t> data;
    float scale = 1.0f;
};

float absmean_scale(const float* src, std::size_t len) noexcept;
void quantize_weights_absmean_rowwise(const float* weights, std::size_t rows, std::size_t cols,
                                      std::vector<std::int8_t>& trits,
                                      std::vector<float>& row_scales);

void pack_i2s_row(const std::int8_t* trits, std::size_t cols, std::uint8_t* dst);
void unpack_i2s_row(const std::uint8_t* src, std::size_t cols, std::int8_t* dst);

void pack_base3_row(const std::int8_t* trits, std::size_t cols, std::uint8_t* dst);
void unpack_base3_row(const std::uint8_t* src, std::size_t cols, std::int8_t* dst);

PackedMatrix pack_trits(const std::int8_t* trits, const float* row_scales,
                        std::size_t rows, std::size_t cols, PackingFormat fmt);
PackedMatrix quantize_and_pack(const float* weights, std::size_t rows, std::size_t cols,
                               PackingFormat fmt);
std::vector<std::int8_t> unpack_to_trits(const PackedMatrix& mat);
PackedMatrix convert_packing(const PackedMatrix& src, PackingFormat dst_fmt);

void validate_packed_matrix(const PackedMatrix& mat);
void validate_packed_matrix(const PackedMatrix& mat, std::size_t expected_rows,
                            std::size_t expected_cols);

float quantize_activations_int8_into(const float* x, std::size_t len, std::int8_t* dst) noexcept;
QuantizedActivations quantize_activations_int8(const float* x, std::size_t len);

}
