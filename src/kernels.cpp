#include "bitnet/kernels.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bitnet {

namespace {

constexpr std::array<std::uint8_t, 256> make_i2s_to_lut81() {
    std::array<std::uint8_t, 256> tbl{};
    for (std::size_t b = 0; b < 256; ++b) {
        const std::size_t d0 = b & 0x03u;
        const std::size_t d1 = (b >> 2) & 0x03u;
        const std::size_t d2 = (b >> 4) & 0x03u;
        const std::size_t d3 = (b >> 6) & 0x03u;
        if (d0 == 3u || d1 == 3u || d2 == 3u || d3 == 3u) {
            tbl[b] = 255u;
        } else {
            tbl[b] = static_cast<std::uint8_t>(d0 + 3u * d1 + 9u * d2 + 27u * d3);
        }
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

void check_base3_byte(std::uint8_t b) {
    if (b >= 243u) {
        throw std::runtime_error("invalid Base3Packed byte value");
    }
}

void check_i2s_code(std::uint8_t c) {
    if (c == 3u) {
        throw std::runtime_error("invalid I2_S trit code 0b11");
    }
}

template <typename Fn>
void dispatch_rows(std::size_t rows, std::size_t num_threads, ThreadPool* pool,
                   std::size_t min_rows, Fn&& worker) {
    if (num_threads <= 1 || rows < min_rows) {
        worker(0, rows);
        return;
    }
    ThreadPool& active_pool = pool ? *pool : ThreadPool::shared(num_threads);
    active_pool.parallel_for(rows, min_rows, std::forward<Fn>(worker), num_threads);
}

std::int32_t dot_zero_mul_i2s_scalar(const std::uint8_t* row, const std::int8_t* q,
                                     std::size_t cols) {
    std::int32_t acc = 0;
    const std::size_t full_bytes = cols >> 2;
    for (std::size_t b = 0; b < full_bytes; ++b) {
        const std::uint8_t byte = row[b];
        const std::int8_t* qg = q + (b << 2);
        const std::uint8_t c0 = byte & 0x03u;
        const std::uint8_t c1 = (byte >> 2) & 0x03u;
        const std::uint8_t c2 = (byte >> 4) & 0x03u;
        const std::uint8_t c3 = (byte >> 6) & 0x03u;
        check_i2s_code(c0);
        check_i2s_code(c1);
        check_i2s_code(c2);
        check_i2s_code(c3);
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
            check_i2s_code(c);
            if (c == 2u) { acc += q[tail + k]; } else if (c == 0u) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_zero_mul_base3(const std::uint8_t* row, const std::int8_t* q,
                                std::size_t cols) {
    std::int32_t acc = 0;
    const std::size_t full_bytes = cols / 5;
    for (std::size_t b = 0; b < full_bytes; ++b) {
        check_base3_byte(row[b]);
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
        check_base3_byte(row[full_bytes]);
        const auto& s = kBase3Signed[row[full_bytes]];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            if (s[k] > 0) { acc += q[tail + k]; } else if (s[k] < 0) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_tl1_i2s_scalar(const std::uint8_t* row, const std::int16_t* lut,
                                const std::int8_t* q, std::size_t cols) {
    std::int32_t acc = 0;
    const std::size_t full_groups = cols >> 2;
    for (std::size_t g = 0; g < full_groups; ++g) {
        const std::uint8_t idx = kI2SToLut81[row[g]];
        if (idx == 255u) {
            throw std::runtime_error("invalid I2_S trit code 0b11");
        }
        acc += lut[g * kTL1EntriesPerGroup + idx];
    }
    const std::size_t tail = full_groups << 2;
    if (tail < cols) {
        const std::uint8_t byte = row[full_groups];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            const std::uint8_t c = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
            check_i2s_code(c);
            if (c == 2u) { acc += q[tail + k]; } else if (c == 0u) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

std::int32_t dot_tl1_base3(const std::uint8_t* row, const std::int16_t* lut,
                           const std::int8_t* q, std::size_t cols) {
    std::int32_t acc = 0;
    const std::size_t blocks20 = cols / 20;
    std::size_t g = 0;
    for (std::size_t blk = 0; blk < blocks20; ++blk) {
        const std::uint8_t* bp = row + blk * 4;
        if (bp[0] >= 243u || bp[1] >= 243u || bp[2] >= 243u || bp[3] >= 243u) {
            throw std::runtime_error("invalid Base3Packed byte value");
        }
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
        const std::uint8_t bv = row[blocks20 * 4 + i];
        check_base3_byte(bv);
        const auto& d = kBase3Digits[bv];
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

#if defined(__AVX2__)

inline std::int32_t hsum_epi32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

inline __m256i flush_acc16_to_acc32(__m256i acc32, __m256i acc16) noexcept {
    const __m256i lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16));
    const __m256i hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1));
    return _mm256_add_epi32(acc32, _mm256_add_epi32(lo32, hi32));
}

// Bit-plane extraction maps 2-bit I2_S codes to +1/0/-1 masks with zero integer multiplies.
std::int32_t dot_zero_mul_i2s_avx2(const std::uint8_t* row, const std::int8_t* q,
                                   std::size_t cols) {
    const __m128i dup4 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i pos_bit_mask = _mm256_setr_epi16(
        0x02, 0x08, 0x20, 0x80, 0x02, 0x08, 0x20, 0x80,
        0x02, 0x08, 0x20, 0x80, 0x02, 0x08, 0x20, 0x80);
    const __m256i neg_bit_mask = _mm256_setr_epi16(
        0x03, 0x0C, 0x30, 0xC0, 0x03, 0x0C, 0x30, 0xC0,
        0x03, 0x0C, 0x30, 0xC0, 0x03, 0x0C, 0x30, 0xC0);
    const __m256i zero = _mm256_setzero_si256();

    __m256i acc32 = zero;
    __m256i acc16 = zero;
    __m256i bad_acc = zero;
    int pending_steps = 0;

    const std::size_t blocks16 = cols >> 4;
    for (std::size_t blk = 0; blk < blocks16; ++blk) {
        std::uint32_t w32 = 0;
        std::memcpy(&w32, row + (blk << 2), sizeof(w32));
        const __m128i b4 = _mm_cvtsi32_si128(static_cast<int>(w32));
        const __m128i dup = _mm_shuffle_epi8(b4, dup4);
        const __m256i b16 = _mm256_cvtepu8_epi16(dup);

        const __m256i pos_bits = _mm256_and_si256(b16, pos_bit_mask);
        const __m256i pos_mask = _mm256_cmpeq_epi16(pos_bits, pos_bit_mask);
        const __m256i neg_bits = _mm256_and_si256(b16, neg_bit_mask);
        const __m256i neg_mask = _mm256_cmpeq_epi16(neg_bits, zero);
        bad_acc = _mm256_or_si256(bad_acc, _mm256_cmpeq_epi16(neg_bits, neg_bit_mask));

        const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + (blk << 4)));
        const __m256i q16 = _mm256_cvtepi8_epi16(q8);
        acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(q16, pos_mask));
        acc16 = _mm256_sub_epi16(acc16, _mm256_and_si256(q16, neg_mask));

        if (++pending_steps == 128) {
            acc32 = flush_acc16_to_acc32(acc32, acc16);
            acc16 = zero;
            pending_steps = 0;
        }
    }

    if (!_mm256_testz_si256(bad_acc, bad_acc)) {
        throw std::runtime_error("invalid I2_S trit code 0b11");
    }

    acc32 = flush_acc16_to_acc32(acc32, acc16);
    std::int32_t total = hsum_epi32_avx2(acc32);

    const std::size_t done = blocks16 << 4;
    if (done < cols) {
        total += dot_zero_mul_i2s_scalar(row + (done >> 2), q + done, cols - done);
    }
    return total;
}

std::int32_t dot_tl1_2trit_row_scalar(const std::uint8_t* row, const std::uint8_t* lut_lo,
                                      const std::uint8_t* lut_hi, const std::int8_t* q,
                                      std::size_t cols) {
    static constexpr std::array<std::uint8_t, 16> kInvalidNib = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1
    };
    std::int32_t acc = 0;
    const std::size_t full_bytes = cols >> 2;
    for (std::size_t b = 0; b < full_bytes; ++b) {
        const std::uint8_t byte = row[b];
        const std::uint8_t n0 = byte & 0x0Fu;
        const std::uint8_t n1 = (byte >> 4) & 0x0Fu;
        if (kInvalidNib[n0] || kInvalidNib[n1]) {
            throw std::runtime_error("invalid I2_S trit code 0b11");
        }
        const std::size_t off = b * 32;
        const auto v0 = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(lut_lo[off + n0]) |
            (static_cast<std::uint16_t>(lut_hi[off + n0]) << 8));
        const auto v1 = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(lut_lo[off + 16 + n1]) |
            (static_cast<std::uint16_t>(lut_hi[off + 16 + n1]) << 8));
        acc += static_cast<std::int32_t>(v0) + static_cast<std::int32_t>(v1);
    }
    const std::size_t tail = full_bytes << 2;
    if (tail < cols) {
        const std::uint8_t byte = row[full_bytes];
        for (std::size_t k = 0; tail + k < cols; ++k) {
            const std::uint8_t c = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
            check_i2s_code(c);
            if (c == 2u) { acc += q[tail + k]; } else if (c == 0u) { acc -= q[tail + k]; }
        }
    }
    return acc;
}

// 16-row vpshufb kernel: lane 0 looks up pair 2b and lane 1 looks up pair 2b+1 across 16 rows.
void gemv_tl1_2trit_16rows_avx2(const PackedMatrix& w, std::size_t r0,
                                const std::uint8_t* lut_lo, const std::uint8_t* lut_hi,
                                const std::int8_t* q, std::int32_t* out) {
    const __m128i nib_mask = _mm_set1_epi8(0x0F);
    const __m256i invalid_tbl = _mm256_setr_epi8(
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1);
    const __m256i zero = _mm256_setzero_si256();

    __m256i acc32_lo = zero;
    __m256i acc32_hi = zero;
    __m256i acc16_a = zero;
    __m256i acc16_b = zero;
    __m256i bad_acc = zero;
    int pending_bytes = 0;

    const std::uint8_t* rptrs[16];
    for (int i = 0; i < 16; ++i) {
        rptrs[i] = w.row_ptr(r0 + static_cast<std::size_t>(i));
    }

    auto flush_tile = [&]() {
        const __m256i a_p0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_a));
        const __m256i a_p1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_a, 1));
        const __m256i b_p0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_b));
        const __m256i b_p1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_b, 1));
        acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_add_epi32(a_p0, a_p1));
        acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_add_epi32(b_p0, b_p1));
        acc16_a = zero;
        acc16_b = zero;
        pending_bytes = 0;
    };

    const std::size_t full_bytes = w.cols >> 2;
    std::size_t b = 0;
    alignas(16) std::uint8_t tile[4][16];
    for (; b + 4 <= full_bytes; b += 4) {
        for (int r = 0; r < 16; ++r) {
            const std::uint8_t* p = rptrs[r] + b;
            tile[0][r] = p[0];
            tile[1][r] = p[1];
            tile[2][r] = p[2];
            tile[3][r] = p[3];
        }
        for (int k = 0; k < 4; ++k) {
            const std::size_t off = (b + static_cast<std::size_t>(k)) * 32;
            const __m128i wb = _mm_load_si128(reinterpret_cast<const __m128i*>(tile[k]));
            const __m128i n0 = _mm_and_si128(wb, nib_mask);
            const __m128i n1 = _mm_and_si128(_mm_srli_epi16(wb, 4), nib_mask);
            const __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(n0), n1, 1);

            bad_acc = _mm256_or_si256(bad_acc, _mm256_shuffle_epi8(invalid_tbl, idx));
            const __m256i tbl_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut_lo + off));
            const __m256i tbl_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut_hi + off));
            const __m256i r_lo = _mm256_shuffle_epi8(tbl_lo, idx);
            const __m256i r_hi = _mm256_shuffle_epi8(tbl_hi, idx);

            acc16_a = _mm256_add_epi16(acc16_a, _mm256_unpacklo_epi8(r_lo, r_hi));
            acc16_b = _mm256_add_epi16(acc16_b, _mm256_unpackhi_epi8(r_lo, r_hi));
        }
        pending_bytes += 4;
        if (pending_bytes == 64) {
            flush_tile();
        }
    }

    for (; b < full_bytes; ++b) {
        alignas(16) std::uint8_t col_bytes[16];
        for (int r = 0; r < 16; ++r) {
            col_bytes[r] = rptrs[r][b];
        }
        const std::size_t off = b * 32;
        const __m128i wb = _mm_load_si128(reinterpret_cast<const __m128i*>(col_bytes));
        const __m128i n0 = _mm_and_si128(wb, nib_mask);
        const __m128i n1 = _mm_and_si128(_mm_srli_epi16(wb, 4), nib_mask);
        const __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(n0), n1, 1);

        bad_acc = _mm256_or_si256(bad_acc, _mm256_shuffle_epi8(invalid_tbl, idx));
        const __m256i tbl_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut_lo + off));
        const __m256i tbl_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut_hi + off));
        const __m256i r_lo = _mm256_shuffle_epi8(tbl_lo, idx);
        const __m256i r_hi = _mm256_shuffle_epi8(tbl_hi, idx);

        acc16_a = _mm256_add_epi16(acc16_a, _mm256_unpacklo_epi8(r_lo, r_hi));
        acc16_b = _mm256_add_epi16(acc16_b, _mm256_unpackhi_epi8(r_lo, r_hi));
        if (++pending_bytes == 64) {
            flush_tile();
        }
    }

    if (!_mm256_testz_si256(bad_acc, bad_acc)) {
        throw std::runtime_error("invalid I2_S trit code 0b11");
    }
    if (pending_bytes > 0) {
        flush_tile();
    }

    alignas(32) std::int32_t res[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(res), acc32_lo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(res + 8), acc32_hi);

    const std::size_t tail = full_bytes << 2;
    if (tail < w.cols) {
        for (int r = 0; r < 16; ++r) {
            const std::uint8_t byte = rptrs[r][full_bytes];
            for (std::size_t k = 0; tail + k < w.cols; ++k) {
                const std::uint8_t c = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
                check_i2s_code(c);
                if (c == 2u) { res[r] += q[tail + k]; } else if (c == 0u) { res[r] -= q[tail + k]; }
            }
        }
    }

    for (int r = 0; r < 16; ++r) {
        out[r0 + static_cast<std::size_t>(r)] = res[r];
    }
}

#endif

}

bool has_avx2_kernels() noexcept {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

void build_tl1_lut_into(const std::int8_t* q, std::size_t len, std::int16_t* lut) noexcept {
    const std::size_t groups = len / kTL1GroupSize;
    // Base-3 expansion fills all 81 signed combinations using only add/sub.
    for (std::size_t g = 0; g < groups; ++g) {
        std::int16_t* tbl = lut + g * kTL1EntriesPerGroup;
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

void build_tl1_lut(const std::int8_t* q, std::size_t len, std::vector<std::int16_t>& lut) {
    const std::size_t groups = len / kTL1GroupSize;
    lut.resize(groups * kTL1EntriesPerGroup);
    build_tl1_lut_into(q, len, lut.data());
}

void build_tl1_2trit_lut_into(const std::int8_t* q, std::size_t len,
                              std::uint8_t* lut_lo, std::uint8_t* lut_hi) noexcept {
    const std::size_t full_bytes = len >> 2;
    auto fill_pair = [](std::int16_t q0, std::int16_t q1, std::uint8_t* lo, std::uint8_t* hi) {
        const std::int16_t t0[4] = {static_cast<std::int16_t>(-q0), 0, q0, 0};
        const std::int16_t t1[4] = {static_cast<std::int16_t>(-q1), 0, q1, 0};
        for (int c1 = 0; c1 < 4; ++c1) {
            for (int c0 = 0; c0 < 4; ++c0) {
                const int idx = c0 | (c1 << 2);
                const std::int16_t val = (c0 == 3 || c1 == 3)
                    ? std::int16_t(0)
                    : static_cast<std::int16_t>(t0[c0] + t1[c1]);
                const auto u = static_cast<std::uint16_t>(val);
                lo[idx] = static_cast<std::uint8_t>(u & 0xFFu);
                hi[idx] = static_cast<std::uint8_t>((u >> 8) & 0xFFu);
            }
        }
    };
    for (std::size_t b = 0; b < full_bytes; ++b) {
        const std::size_t off = b * 32;
        const std::int8_t* qb = q + (b << 2);
        fill_pair(qb[0], qb[1], lut_lo + off, lut_hi + off);
        fill_pair(qb[2], qb[3], lut_lo + off + 16, lut_hi + off + 16);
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

void gemv_zero_mul_scalar_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                              std::size_t num_threads, ThreadPool* pool) {
    dispatch_rows(w.rows, num_threads, pool, 64, [&](std::size_t begin, std::size_t end) {
        if (w.format == PackingFormat::I2_S) {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_zero_mul_i2s_scalar(w.row_ptr(r), q, w.cols);
            }
        } else {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_zero_mul_base3(w.row_ptr(r), q, w.cols);
            }
        }
    });
}

void gemv_zero_mul_avx2_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                            std::size_t num_threads, ThreadPool* pool) {
#if defined(__AVX2__)
    if (w.format == PackingFormat::I2_S) {
        dispatch_rows(w.rows, num_threads, pool, 64, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_zero_mul_i2s_avx2(w.row_ptr(r), q, w.cols);
            }
        });
        return;
    }
#endif
    gemv_zero_mul_scalar_raw(w, q, out, num_threads, pool);
}

void gemv_zero_mul_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                       std::size_t num_threads, ThreadPool* pool) {
#if defined(__AVX2__)
    gemv_zero_mul_avx2_raw(w, q, out, num_threads, pool);
#else
    gemv_zero_mul_scalar_raw(w, q, out, num_threads, pool);
#endif
}

void gemv_lut_tl1_scalar_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                             std::size_t num_threads, ThreadPool* pool,
                             std::int16_t* lut_scratch) {
    std::vector<std::int16_t> owned_lut;
    std::int16_t* lut_ptr = lut_scratch;
    if (!lut_ptr) {
        build_tl1_lut(q, w.cols, owned_lut);
        lut_ptr = owned_lut.data();
    } else {
        build_tl1_lut_into(q, w.cols, lut_ptr);
    }

    dispatch_rows(w.rows, num_threads, pool, 64, [&](std::size_t begin, std::size_t end) {
        if (w.format == PackingFormat::I2_S) {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_tl1_i2s_scalar(w.row_ptr(r), lut_ptr, q, w.cols);
            }
        } else {
            for (std::size_t r = begin; r < end; ++r) {
                out[r] = dot_tl1_base3(w.row_ptr(r), lut_ptr, q, w.cols);
            }
        }
    });
}

void gemv_lut_tl1_avx2_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                           std::size_t num_threads, ThreadPool* pool,
                           KernelScratch* scratch) {
#if defined(__AVX2__)
    if (w.format == PackingFormat::I2_S) {
        const std::size_t lut_sz = (w.cols >> 2) * 32;
        std::vector<std::uint8_t> owned_lo;
        std::vector<std::uint8_t> owned_hi;
        std::uint8_t* lo_ptr = nullptr;
        std::uint8_t* hi_ptr = nullptr;
        if (scratch && scratch->tl1_2trit_lo.size() >= lut_sz &&
            scratch->tl1_2trit_hi.size() >= lut_sz) {
            lo_ptr = scratch->tl1_2trit_lo.data();
            hi_ptr = scratch->tl1_2trit_hi.data();
        } else {
            owned_lo.resize(lut_sz);
            owned_hi.resize(lut_sz);
            lo_ptr = owned_lo.data();
            hi_ptr = owned_hi.data();
        }
        build_tl1_2trit_lut_into(q, w.cols, lo_ptr, hi_ptr);

        const std::size_t full_blocks = w.rows >> 4;
        const std::size_t rem_start = full_blocks << 4;
        if (full_blocks > 0) {
            dispatch_rows(full_blocks, num_threads, pool, 4, [&](std::size_t b0, std::size_t b1) {
                for (std::size_t blk = b0; blk < b1; ++blk) {
                    gemv_tl1_2trit_16rows_avx2(w, blk << 4, lo_ptr, hi_ptr, q, out);
                }
            });
        }
        for (std::size_t r = rem_start; r < w.rows; ++r) {
            out[r] = dot_tl1_2trit_row_scalar(w.row_ptr(r), lo_ptr, hi_ptr, q, w.cols);
        }
        return;
    }
#endif
    std::int16_t* lut_ptr = nullptr;
    if (scratch && scratch->tl1_lut.size() >= (w.cols / kTL1GroupSize) * kTL1EntriesPerGroup) {
        lut_ptr = scratch->tl1_lut.data();
    }
    gemv_lut_tl1_scalar_raw(w, q, out, num_threads, pool, lut_ptr);
}

void gemv_lut_tl1_raw(const PackedMatrix& w, const std::int8_t* q, std::int32_t* out,
                      std::size_t num_threads, ThreadPool* pool,
                      KernelScratch* scratch) {
#if defined(__AVX2__)
    gemv_lut_tl1_avx2_raw(w, q, out, num_threads, pool, scratch);
#else
    std::int16_t* lut_ptr = nullptr;
    if (scratch && scratch->tl1_lut.size() >= (w.cols / kTL1GroupSize) * kTL1EntriesPerGroup) {
        lut_ptr = scratch->tl1_lut.data();
    }
    gemv_lut_tl1_scalar_raw(w, q, out, num_threads, pool, lut_ptr);
#endif
}

void gemv_dispatch(const PackedMatrix& w, const float* x, float* out,
                   KernelMode mode, std::size_t num_threads,
                   ThreadPool* pool, KernelScratch* scratch) {
    std::vector<std::int8_t> owned_q;
    std::vector<std::int32_t> owned_raw;
    std::int8_t* q_ptr = nullptr;
    std::int32_t* raw_ptr = nullptr;

    if (scratch && scratch->q_buf.size() >= w.cols && scratch->raw_buf.size() >= w.rows) {
        q_ptr = scratch->q_buf.data();
        raw_ptr = scratch->raw_buf.data();
    } else {
        owned_q.resize(w.cols);
        owned_raw.resize(w.rows);
        q_ptr = owned_q.data();
        raw_ptr = owned_raw.data();
    }

    const float act_scale = quantize_activations_int8_into(x, w.cols, q_ptr);

    switch (mode) {
        case KernelMode::ZeroMul:
            gemv_zero_mul_raw(w, q_ptr, raw_ptr, num_threads, pool);
            break;
        case KernelMode::LutTL1:
            gemv_lut_tl1_raw(w, q_ptr, raw_ptr, num_threads, pool, scratch);
            break;
        case KernelMode::RefInt8:
            gemv_ref_int8_raw(w, q_ptr, raw_ptr);
            break;
        case KernelMode::ZeroMulScalar:
            gemv_zero_mul_scalar_raw(w, q_ptr, raw_ptr, num_threads, pool);
            break;
        case KernelMode::LutTL1Scalar: {
            std::int16_t* lut_ptr = nullptr;
            if (scratch && scratch->tl1_lut.size() >= (w.cols / kTL1GroupSize) * kTL1EntriesPerGroup) {
                lut_ptr = scratch->tl1_lut.data();
            }
            gemv_lut_tl1_scalar_raw(w, q_ptr, raw_ptr, num_threads, pool, lut_ptr);
            break;
        }
    }

    for (std::size_t r = 0; r < w.rows; ++r) {
        out[r] = static_cast<float>(raw_ptr[r]) * (w.row_scales[r] * act_scale);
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
