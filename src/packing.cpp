#include "bitnet/packing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace bitnet {

namespace {

inline constexpr float kScaleEps = 1e-8f;

constexpr std::array<std::array<std::int8_t, 5>, 243> make_base3_unpack_table() {
    std::array<std::array<std::int8_t, 5>, 243> tbl{};
    for (std::size_t code = 0; code < 243; ++code) {
        std::size_t v = code;
        for (std::size_t k = 0; k < 5; ++k) {
            tbl[code][k] = static_cast<std::int8_t>(static_cast<int>(v % 3) - 1);
            v /= 3;
        }
    }
    return tbl;
}

inline constexpr auto kBase3Unpack = make_base3_unpack_table();

std::uint8_t encode_trit_u(std::int8_t t) noexcept {
    if (t > 0) {
        return 2u;
    }
    if (t < 0) {
        return 0u;
    }
    return 1u;
}

}

float absmean_scale(const float* src, std::size_t len) noexcept {
    if (len == 0) {
        return kScaleEps;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        if (std::isfinite(src[i])) {
            sum += std::abs(static_cast<double>(src[i]));
        }
    }
    return static_cast<float>(sum / static_cast<double>(len) + static_cast<double>(kScaleEps));
}

void quantize_weights_absmean_rowwise(const float* weights, std::size_t rows, std::size_t cols,
                                      std::vector<std::int8_t>& trits,
                                      std::vector<float>& row_scales) {
    trits.resize(rows * cols);
    row_scales.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* src = weights + r * cols;
        std::int8_t* dst = trits.data() + r * cols;
        const float gamma = absmean_scale(src, cols);
        const float inv = 1.0f / gamma;
        row_scales[r] = gamma;
        for (std::size_t c = 0; c < cols; ++c) {
            if (!std::isfinite(src[c])) {
                dst[c] = 0;
                continue;
            }
            const float v = std::round(src[c] * inv);
            dst[c] = static_cast<std::int8_t>(std::clamp(v, -1.0f, 1.0f));
        }
    }
}

void pack_i2s_row(const std::int8_t* trits, std::size_t cols, std::uint8_t* dst) {
    const std::size_t nbytes = i2s_row_bytes(cols);
    for (std::size_t b = 0; b < nbytes; ++b) {
        const std::size_t base = b * 4;
        std::uint8_t byte = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const std::uint8_t code = (base + k < cols) ? encode_trit_u(trits[base + k]) : 1u;
            byte |= static_cast<std::uint8_t>(code << (k * 2));
        }
        dst[b] = byte;
    }
}

void unpack_i2s_row(const std::uint8_t* src, std::size_t cols, std::int8_t* dst) {
    for (std::size_t c = 0; c < cols; ++c) {
        const std::uint8_t code = static_cast<std::uint8_t>((src[c >> 2] >> ((c & 3) * 2)) & 0x03u);
        if (code == 3u) {
            throw std::runtime_error("invalid I2_S trit code 0b11");
        }
        dst[c] = static_cast<std::int8_t>(static_cast<int>(code) - 1);
    }
}

void pack_base3_row(const std::int8_t* trits, std::size_t cols, std::uint8_t* dst) {
    const std::size_t nbytes = base3_row_bytes(cols);
    for (std::size_t b = 0; b < nbytes; ++b) {
        const std::size_t base = b * 5;
        std::uint32_t acc = 0;
        std::uint32_t mult = 1;
        for (std::size_t k = 0; k < 5; ++k) {
            const std::uint32_t digit = (base + k < cols) ? encode_trit_u(trits[base + k]) : 1u;
            acc += digit * mult;
            mult *= 3u;
        }
        dst[b] = static_cast<std::uint8_t>(acc);
    }
}

void unpack_base3_row(const std::uint8_t* src, std::size_t cols, std::int8_t* dst) {
    const std::size_t nbytes = base3_row_bytes(cols);
    for (std::size_t b = 0; b < nbytes; ++b) {
        const std::uint8_t byte = src[b];
        if (byte >= 243u) {
            throw std::runtime_error("invalid Base3Packed byte value");
        }
        const auto& vals = kBase3Unpack[byte];
        const std::size_t base = b * 5;
        const std::size_t limit = std::min<std::size_t>(5, cols - base);
        for (std::size_t k = 0; k < limit; ++k) {
            dst[base + k] = vals[k];
        }
    }
}

PackedMatrix pack_trits(const std::int8_t* trits, const float* row_scales,
                        std::size_t rows, std::size_t cols, PackingFormat fmt) {
    PackedMatrix mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.format = fmt;
    mat.row_bytes = packed_row_bytes(fmt, cols);
    mat.data.resize(rows * mat.row_bytes, 0u);
    mat.row_scales.assign(row_scales, row_scales + rows);

    for (std::size_t r = 0; r < rows; ++r) {
        const std::int8_t* src = trits + r * cols;
        std::uint8_t* dst = mat.data.data() + r * mat.row_bytes;
        if (fmt == PackingFormat::I2_S) {
            pack_i2s_row(src, cols, dst);
        } else {
            pack_base3_row(src, cols, dst);
        }
    }
    return mat;
}

PackedMatrix quantize_and_pack(const float* weights, std::size_t rows, std::size_t cols,
                               PackingFormat fmt) {
    std::vector<std::int8_t> trits;
    std::vector<float> scales;
    quantize_weights_absmean_rowwise(weights, rows, cols, trits, scales);
    return pack_trits(trits.data(), scales.data(), rows, cols, fmt);
}

std::vector<std::int8_t> unpack_to_trits(const PackedMatrix& mat) {
    std::vector<std::int8_t> out(mat.rows * mat.cols);
    for (std::size_t r = 0; r < mat.rows; ++r) {
        const std::uint8_t* src = mat.row_ptr(r);
        std::int8_t* dst = out.data() + r * mat.cols;
        if (mat.format == PackingFormat::I2_S) {
            unpack_i2s_row(src, mat.cols, dst);
        } else {
            unpack_base3_row(src, mat.cols, dst);
        }
    }
    return out;
}

PackedMatrix convert_packing(const PackedMatrix& src, PackingFormat dst_fmt) {
    if (src.format == dst_fmt) {
        return src;
    }
    const auto trits = unpack_to_trits(src);
    return pack_trits(trits.data(), src.row_scales.data(), src.rows, src.cols, dst_fmt);
}

void validate_packed_matrix(const PackedMatrix& mat) {
    if (mat.rows == 0 || mat.cols == 0) {
        throw std::runtime_error("packed matrix dimensions must be positive");
    }
    if (mat.row_bytes != packed_row_bytes(mat.format, mat.cols)) {
        throw std::runtime_error("packed matrix row stride mismatch");
    }
    if (mat.data.size() != mat.rows * mat.row_bytes) {
        throw std::runtime_error("packed matrix byte size mismatch");
    }
    if (mat.row_scales.size() != mat.rows) {
        throw std::runtime_error("packed matrix row_scales size mismatch");
    }
    for (float s : mat.row_scales) {
        if (!std::isfinite(s) || s < 0.0f) {
            throw std::runtime_error("packed matrix contains invalid row scale");
        }
    }
    if (mat.format == PackingFormat::Base3Packed) {
        for (std::uint8_t b : mat.data) {
            if (b >= 243u) {
                throw std::runtime_error("invalid Base3Packed byte value");
            }
        }
    } else if (mat.format == PackingFormat::I2_S) {
        for (std::uint8_t b : mat.data) {
            if ((b & 0x03u) == 3u || ((b >> 2) & 0x03u) == 3u ||
                ((b >> 4) & 0x03u) == 3u || ((b >> 6) & 0x03u) == 3u) {
                throw std::runtime_error("invalid I2_S trit code 0b11");
            }
        }
    } else {
        throw std::runtime_error("unknown packing format");
    }
}

void validate_packed_matrix(const PackedMatrix& mat, std::size_t expected_rows,
                            std::size_t expected_cols) {
    if (mat.rows != expected_rows || mat.cols != expected_cols) {
        throw std::runtime_error("packed matrix shape mismatch against model config");
    }
    validate_packed_matrix(mat);
}

float quantize_activations_int8_into(const float* x, std::size_t len, std::int8_t* dst) noexcept {
    if (len == 0) {
        return 1.0f;
    }
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < len; ++i) {
        const float v = x[i];
        if (!std::isfinite(v)) {
            continue;
        }
        const float a = std::abs(v);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs <= 1e-12f || !std::isfinite(max_abs)) {
        for (std::size_t i = 0; i < len; ++i) {
            const float v = x[i];
            if (std::isinf(v)) {
                dst[i] = std::signbit(v) ? std::int8_t(-127) : std::int8_t(127);
            } else {
                dst[i] = 0;
            }
        }
        return 1.0f;
    }
    const double inv_scale = 127.0 / static_cast<double>(max_abs);
    const float scale = max_abs / 127.0f;
    for (std::size_t i = 0; i < len; ++i) {
        const float v = x[i];
        if (std::isnan(v)) {
            dst[i] = 0;
            continue;
        }
        if (std::isinf(v)) {
            dst[i] = std::signbit(v) ? std::int8_t(-127) : std::int8_t(127);
            continue;
        }
        const double scaled = static_cast<double>(v) * inv_scale;
        const double clamped = std::clamp(scaled, -127.0, 127.0);
        dst[i] = static_cast<std::int8_t>(std::lround(clamped));
    }
    return scale;
}

QuantizedActivations quantize_activations_int8(const float* x, std::size_t len) {
    QuantizedActivations qa;
    qa.data.assign(len, 0);
    qa.scale = quantize_activations_int8_into(x, len, qa.data.data());
    return qa;
}

}
