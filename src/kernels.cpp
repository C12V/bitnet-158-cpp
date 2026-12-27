#include "bitnet/kernels.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <thread>

namespace bitnet {

namespace {

constexpr std::array<std::uint8_t, 256> make_i2s_to_lut81() {
    std::array<std::uint8_t, 256> tbl{};
    for (std::size_t b = 0; b < 256; ++b) {
        const std::size_t d0 = std::min<std::size_t>(b & 0x03u, 2u);
        const std::size_t d1 = std::min<std::size_t>((b >> 2) & 0x03u, 2u);
        const std::size_t d2 = std::min<std::size_t>((b >> 4) & 0x03u, 2u);
        const std::size_t d3 = std::min<std::size_t>((b >> 6) & 0x03u, 2u);
        tbl[b] = static_cast<std::uint8_t>(d0 + 3u * d1 + 9u * d2 + 27u * d3);
    }
    return tbl;
}

constexpr std::array<std::array<std::uint8_t, 5>, 243> make_base3_digits() {
    std::array<std::array<std::uint8_t, 5>, 243> tbl{};
    for (std::size_t code = 0; code < 243; ++code) {
        std::size_t v = code;
        for (std::size_t k = 0; k < 5; ++k) {
            tbl[code][k] = static_cast<std::uint8_t>(v % 3u);
            v /= 3u;
        }
    }
    return tbl;
}

constexpr std::array<std::array<std::int8_t, 5>, 243> make_base3_signed() {
    std::array<std::array<std::int8_t, 5>, 243> tbl{};
    for (std::size_t code = 0; code < 243; ++code) {
        std::size_t v = code;
        for (std::size_t k = 0; k < 5; ++k) {
            tbl[code][k] = static_cast<std::int8_t>(static_cast<int>(v % 3u) - 1);
            v /= 3u;
        }
    }
    return tbl;
}

inline constexpr auto kI2SToLut81 = make_i2s_to_lut81();
inline constexpr auto kBase3Digits = make_base3_digits();
inline constexpr auto kBase3Signed = make_base3_signed();

inline constexpr auto kMul3 = std::array<std::uint8_t, 3>{0u, 3u, 6u};
inline constexpr auto kMul9 = std::array<std::uint8_t, 3>{0u, 9u, 18u};
inline constexpr auto kMul27 = std::array<std::uint8_t, 3>{0u, 27u, 54u};

std::uint8_t pack4_digits(std::uint8_t d0, std::uint8_t d1,
                          std::uint8_t d2, std::uint8_t d3) noexcept {
    return static_cast<std::uint8_t>(d0 + kMul3[d1] + kMul9[d2] + kMul27[d3]);
}

std::int32_t dot_zero_mul_i2s(const std::uint8_t* row, const std::int8_t* q,
                              std::size_t cols) noexcept {
    std::int32_t acc = 0;
    const std::size_t full_bytes = cols >> 2;
    for (std::size_t b = 0; b < full_bytes; ++b) {
        const std::uint8_t byte = row[b];
        const std::int8_t* qg = q + (b << 2);
        const std::uint8_t c0 = byte & 0x03u;
        const std::uint8_t c1 = (byte >> 2) & 0x03u;
        const std::uint8_t c2 = (byte >> 4) & 0x03u;
        const std::uint8_t c3 = (byte >> 6) & 0x03u;
        if (c0 == 2u) { acc += qg[0]; } else if (c0 == 0u) { acc -= qg[0]; }
        if (c1 == 2u) { acc += qg[1]; } else if (c1 == 0u) { acc -= qg[1]; }
        if (c2 == 2u) { acc += qg[2]; } else if (c2 == 0u) { acc -= qg[2]; }
        if (c3 == 2u) { acc += qg[3]; } else if (c3 == 0u) { acc -= qg[3]; }
    }
    const std::size_t tail = full_bytes << 2;
    if (tail < cols) {
        const std::uint8_t byte = row[full_bytes];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            const std::uint8_t c = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
            if (c == 2u) { acc += q[tail + k]; } else if (c == 0u) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_zero_mul_base3(const std::uint8_t* row, const std::int8_t* q,
                                std::size_t cols) noexcept {
    std::int32_t acc = 0;
    const std::size_t full_bytes = cols / 5;
    for (std::size_t b = 0; b < full_bytes; ++b) {
        const auto& s = kBase3Signed[row[b]];
        const std::int8_t* qg = q + b * 5;
        if (s[0] > 0) { acc += qg[0]; } else if (s[0] < 0) { acc -= qg[0]; }
        if (s[1] > 0) { acc += qg[1]; } else if (s[1] < 0) { acc -= qg[1]; }
        if (s[2] > 0) { acc += qg[2]; } else if (s[2] < 0) { acc -= qg[2]; }
        if (s[3] > 0) { acc += qg[3]; } else if (s[3] < 0) { acc -= qg[3]; }
        if (s[4] > 0) { acc += qg[4]; } else if (s[4] < 0) { acc -= qg[4]; }
    }
    const std::size_t tail = full_bytes * 5;
    if (tail < cols) {
        const auto& s = kBase3Signed[row[full_bytes]];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            if (s[k] > 0) { acc += q[tail + k]; } else if (s[k] < 0) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_tl1_i2s(const std::uint8_t* row, const std::int16_t* lut,
                         const std::int8_t* q, std::size_t cols) noexcept {
    std::int32_t acc = 0;
    const std::size_t full_groups = cols >> 2;
    for (std::size_t g = 0; g < full_groups; ++g) {
        acc += lut[g * kTL1EntriesPerGroup + kI2SToLut81[row[g]]];
    }
    const std::size_t tail = full_groups << 2;
    if (tail < cols) {
        const std::uint8_t byte = row[full_groups];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            const std::uint8_t c = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
            if (c == 2u) { acc += q[tail + k]; } else if (c == 0u) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_tl1_base3(const std::uint8_t* row, const std::int16_t* lut,
                           const std::int8_t* q, std::size_t cols) noexcept {
    std::int32_t acc = 0;
    const std::size_t blocks20 = cols / 20;
    std::size_t g = 0;
    for (std::size_t blk = 0; blk < blocks20; ++blk) {
        const std::uint8_t* bp = row + blk * 4;
        const auto& a = kBase3Digits[bp[0]];
        const auto& b = kBase3Digits[bp[1]];
        const auto& c = kBase3Digits[bp[2]];
        const auto& d = kBase3Digits[bp[3]];
        acc += lut[(g + 0) * kTL1EntriesPerGroup + pack4_digits(a[0], a[1], a[2], a[3])];
        acc += lut[(g + 1) * kTL1EntriesPerGroup + pack4_digits(a[4], b[0], b[1], b[2])];
        acc += lut[(g + 2) * kTL1EntriesPerGroup + pack4_digits(b[3], b[4], c[0], c[1])];
        acc += lut[(g + 3) * kTL1EntriesPerGroup + pack4_digits(c[2], c[3], c[4], d[0])];
        acc += lut[(g + 4) * kTL1EntriesPerGroup + pack4_digits(d[1], d[2], d[3], d[4])];
        g += 5;
    }

    const std::size_t start = blocks20 * 20;
    const std::size_t rem_bytes = base3_row_bytes(cols) - blocks20 * 4;
    if (rem_bytes == 0) {
        return acc;
    }

    std::uint8_t tail_digits[20]{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < rem_bytes; ++i) {
        const auto& d = kBase3Digits[row[blocks20 * 4 + i]];
        for (std::size_t k = 0; k < 5 && start + count < cols; ++k) {
            tail_digits[count++] = d[k];
        }
    }
    std::size_t off = 0;
    while (off + 4 <= count) {
        const std::uint8_t idx = pack4_digits(tail_digits[off], tail_digits[off + 1],
                                              tail_digits[off + 2], tail_digits[off + 3]);
        acc += lut[g * kTL1EntriesPerGroup + idx];
        ++g;
        off += 4;
    }
    while (off < count) {
        if (tail_digits[off] == 2u) {
            acc += q[start + off];
        } else if (tail_digits[off] == 0u) {
            acc -= q[start + off];
        }
        ++off;
    }
    return acc;
}

template <typename Fn>
void run_parallel_rows(std::size_t rows, std::size_t num_threads, Fn&& worker) {
    if (num_threads <= 1 || rows < 64) {
        worker(0, rows);
        return;
    }
    const std::size_t tc = std::min(num_threads, rows);
    const std::size_t chunk = (rows + tc - 1) / tc;
    std::vector<std::thread> threads;
    threads.reserve(tc - 1);
    for (std::size_t t = 1; t < tc; ++t) {
        const std::size_t begin = t * chunk;
        if (begin >= rows) {
            break;
        }
        const std::size_t end = std::min(begin + chunk, rows);
        threads.emplace_back([begin, end, &worker]() { worker(begin, end); });
    }
    worker(0, std::min(chunk, rows));
    for (auto& th : threads) {
        th.join();
    }
}

}

void build_tl1_lut(const std::int8_t* q, std::size_t len, std::vector<std::int16_t>& lut) {
    const std::size_t groups = len / kTL1GroupSize;
    lut.resize(groups * kTL1EntriesPerGroup);
    // Base-3 expansion fills all 81 signed combinations using only add/sub.
    for (std::size_t g = 0; g < groups; ++g) {
        std::int16_t* tbl = lut.data() + g * kTL1EntriesPerGroup;
        const std::int8_t* qg = q + g * kTL1GroupSize;
        tbl[0] = 0;
        std::size_t stride = 1;
        for (std::size_t m = 0; m < kTL1GroupSize; ++m) {
            const std::int16_t a = static_cast<std::int16_t>(qg[m]);
            for (std::size_t i = 0; i < stride; ++i) {
                const std::int16_t base = tbl[i];
                tbl[i + 2 * stride] = static_cast<std::int16_t>(base + a);
                tbl[i + stride] = base;
                tbl[i] = static_cast<std::int16_t>(base - a);
            }
            stride *= 3;
        }
    }
}

void gemv_ref_int8_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out) {
    const auto trits = unpack_to_trits(w);
    for (std::size_t r = 0; r < w.rows; ++r) {
        const std::int8_t* row = trits.data() + r * w.cols;
        std::int32_t acc = 0;
        for (std::size_t c = 0; c < w.cols; ++c) {
            acc += static_cast<std::int32_t>(row[c]) * static_cast<std::int32_t>(q[c]);
        }
        out[r] = acc;
    }
}

void gemv_zero_mul_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                       std::size_t num_threads) {
    run_parallel_rows(w.rows, num_threads, [&](std::size_t begin, std::size_t end) {
        if (w.format == PackingFormat::I2_S) {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_zero_mul_i2s(w.row_ptr(r), q, w.cols);
            }
        } else {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_zero_mul_base3(w.row_ptr(r), q, w.cols);
            }
        }
    });
}

void gemv_lut_tl1_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                      std::size_t num_threads) {
    std::vector<std::int16_t> lut;
    build_tl1_lut(q, w.cols, lut);
    run_parallel_rows(w.rows, num_threads, [&](std::size_t begin, std::size_t end) {
        if (w.format == PackingFormat::I2_S) {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_tl1_i2s(w.row_ptr(r), lut.data(), q, w.cols);
            }
        } else {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_tl1_base3(w.row_ptr(r), lut.data(), q, w.cols);
            }
        }
    });
}

void gemv_dispatch(const PackedMatrix& w, const float* x, float* out,
                   KernelMode mode, std::size_t num_threads) {
    const auto qa = quantize_activations_int8(x, w.cols);
    std::vector<std::int32_t> raw(w.rows);
    switch (mode) {
        case KernelMode::ZeroMul:
            gemv_zero_mul_raw(w, qa.data.data(), raw.data(), num_threads);
            break;
        case KernelMode::LutTL1:
            gemv_lut_tl1_raw(w, qa.data.data(), raw.data(), num_threads);
            break;
        case KernelMode::RefInt8:
            gemv_ref_int8_raw(w, qa.data.data(), raw.data());
            break;
    }
    for (std::size_t r = 0; r < w.rows; ++r) {
        out[r] = static_cast<float>(raw[r]) * (w.row_scales[r] * qa.scale);
    }
}

void gemv_fp32_ternary_ref(const PackedMatrix& w, const float* x, float* out) {
    const auto trits = unpack_to_trits(w);
    for (std::size_t r = 0; r < w.rows; ++r) {
        const std::int8_t* row = trits.data() + r * w.cols;
        double acc = 0.0;
        for (std::size_t c = 0; c < w.cols; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
        }
        out[r] = static_cast<float>(acc * static_cast<double>(w.row_scales[r]));
    }
}

}
