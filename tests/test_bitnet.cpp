#include "bitnet/kernels.hpp"
#include "bitnet/layers.hpp"
#include "bitnet/model_io.hpp"
#include "bitnet/packing.hpp"
#include "bitnet/thread_pool.hpp"
#include "bitnet/trainer.hpp"
#include "bitnet/transformer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_passed = 0;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    try {
        fn();
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << name << ": " << ex.what() << "\n";
        std::exit(1);
    }
}

std::vector<float> random_floats(std::size_t n, std::uint64_t seed, float stddev = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

std::vector<std::int8_t> random_int8(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::vector<std::int8_t> out(n);
    for (std::int8_t& v : out) {
        v = static_cast<std::int8_t>(dist(rng));
    }
    return out;
}

double l2_rel_err(const std::vector<float>& ref, const std::vector<float>& est) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(est[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        num += d * d;
        den += r * r;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void assert_grad_close(const std::vector<float>& analytic, const std::vector<float>& numeric,
                       const char* label) {
    const double l2 = l2_rel_err(analytic, numeric);
    if (l2 >= 1e-3) {
        throw std::runtime_error(std::string(label) + " l2_rel_err=" + std::to_string(l2));
    }
}

std::uint64_t fnv1a_checksum(const std::uint8_t* data, std::size_t len) {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(in), "failed to open temp file for reading");
    const auto sz = in.tellg();
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

void write_file_bytes(const std::string& path, const std::vector<std::uint8_t>& buf) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "failed to open temp file for writing");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void recompute_checksum(std::vector<std::uint8_t>& buf) {
    require(buf.size() >= sizeof(std::uint64_t), "buffer too small for checksum");
    const std::size_t payload = buf.size() - sizeof(std::uint64_t);
    const std::uint64_t digest = fnv1a_checksum(buf.data(), payload);
    std::memcpy(buf.data() + payload, &digest, sizeof(digest));
}

bool load_throws(const std::vector<std::uint8_t>& buf, const std::string& path) {
    write_file_bytes(path, buf);
    bool threw = false;
    try {
        (void)bitnet::load_model(path);
    } catch (const std::exception&) {
        threw = true;
    }
    std::remove(path.c_str());
    return threw;
}

void test_absmean_quantization_ternary() {
    const auto w = random_floats(64 * 128, 101);
    std::vector<std::int8_t> trits;
    std::vector<float> scales;
    bitnet::quantize_weights_absmean_rowwise(w.data(), 64, 128, trits, scales);
    require(trits.size() == 64 * 128 && scales.size() == 64, "unexpected quantized size");
    for (float s : scales) {
        require(s > 0.0f && std::isfinite(s), "scale must be positive and finite");
    }
    for (std::int8_t t : trits) {
        require(t == -1 || t == 0 || t == 1, "trit must lie in {-1, 0, +1}");
    }
}

void test_i2s_roundtrip_multiple_4() {
    for (std::size_t cols : {4u, 64u, 256u}) {
        const auto w = random_floats(16 * cols, 200 + cols);
        std::vector<std::int8_t> trits;
        std::vector<float> scales;
        bitnet::quantize_weights_absmean_rowwise(w.data(), 16, cols, trits, scales);
        const auto packed = bitnet::pack_trits(trits.data(), scales.data(), 16, cols,
                                               bitnet::PackingFormat::I2_S);
        const auto unpacked = bitnet::unpack_to_trits(packed);
        require(unpacked == trits, "I2_S round-trip mismatch");
    }
}

void test_i2s_roundtrip_non_multiple_4() {
    for (std::size_t cols : {1u, 2u, 3u, 5u, 7u, 13u, 127u}) {
        const auto w = random_floats(9 * cols, 300 + cols);
        std::vector<std::int8_t> trits;
        std::vector<float> scales;
        bitnet::quantize_weights_absmean_rowwise(w.data(), 9, cols, trits, scales);
        const auto packed = bitnet::pack_trits(trits.data(), scales.data(), 9, cols,
                                               bitnet::PackingFormat::I2_S);
        const auto unpacked = bitnet::unpack_to_trits(packed);
        require(unpacked == trits, "I2_S tail round-trip mismatch");
    }
}

void test_base3_all_243_combinations() {
    std::int8_t trits[5];
    std::int8_t back[5];
    std::uint8_t byte = 0;
    for (int a = -1; a <= 1; ++a) {
        for (int b = -1; b <= 1; ++b) {
            for (int c = -1; c <= 1; ++c) {
                for (int d = -1; d <= 1; ++d) {
                    for (int e = -1; e <= 1; ++e) {
                        trits[0] = static_cast<std::int8_t>(a);
                        trits[1] = static_cast<std::int8_t>(b);
                        trits[2] = static_cast<std::int8_t>(c);
                        trits[3] = static_cast<std::int8_t>(d);
                        trits[4] = static_cast<std::int8_t>(e);
                        bitnet::pack_base3_row(trits, 5, &byte);
                        require(byte < 243u, "Base3 byte out of range");
                        bitnet::unpack_base3_row(&byte, 5, back);
                        for (int k = 0; k < 5; ++k) {
                            require(trits[k] == back[k], "Base3 5-trit combination mismatch");
                        }
                    }
                }
            }
        }
    }
}

void test_base3_roundtrip_non_multiple_5() {
    for (std::size_t cols : {1u, 2u, 3u, 4u, 6u, 17u, 21u, 128u}) {
        const auto w = random_floats(11 * cols, 400 + cols);
        std::vector<std::int8_t> trits;
        std::vector<float> scales;
        bitnet::quantize_weights_absmean_rowwise(w.data(), 11, cols, trits, scales);
        const auto packed = bitnet::pack_trits(trits.data(), scales.data(), 11, cols,
                                               bitnet::PackingFormat::Base3Packed);
        const auto unpacked = bitnet::unpack_to_trits(packed);
        require(unpacked == trits, "Base3Packed tail round-trip mismatch");
    }
}

void test_compression_ratios() {
    const auto w = random_floats(256 * 1024, 505);
    const auto i2s = bitnet::quantize_and_pack(w.data(), 256, 1024, bitnet::PackingFormat::I2_S);
    const auto b3 = bitnet::quantize_and_pack(w.data(), 256, 1024, bitnet::PackingFormat::Base3Packed);
    require(std::abs(i2s.bits_per_weight_weights_only() - 2.0) < 1e-6, "I2_S must be 2.0 bits/w");
    require(i2s.compression_ratio_vs_fp32(true) > 15.0, "I2_S compression must exceed 15x");
    require(std::abs(b3.bits_per_weight_weights_only() - 1.6015625) < 0.01,
            "Base3Packed must be ~1.60 bits/w");
    require(b3.compression_ratio_vs_fp32(true) > 19.0, "Base3Packed compression must exceed 19x");
}

void test_activation_quantization_int8() {
    const auto x = random_floats(128, 606, 5.0f);
    const auto qa = bitnet::quantize_activations_int8(x.data(), x.size());
    int max_abs = 0;
    for (std::int8_t v : qa.data) {
        require(v != std::int8_t(-128), "INT8 activation out of [-127, 127]");
        max_abs = std::max(max_abs, std::abs(static_cast<int>(v)));
    }
    require(max_abs == 127, "absmax quantized vector must hit magnitude 127");

    const std::vector<float> zeros(32, 0.0f);
    const auto qz = bitnet::quantize_activations_int8(zeros.data(), zeros.size());
    require(qz.scale == 1.0f, "zero activation scale must default to 1.0");
    for (std::int8_t v : qz.data) {
        require(v == 0, "zero activation must stay zero");
    }
}

void test_activation_quantization_nan_inf_sanitized() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> mixed = {nan, 2.0f, -1.0f, inf, -inf, 0.0f};
    const auto qa = bitnet::quantize_activations_int8(mixed.data(), mixed.size());
    require(std::isfinite(qa.scale) && qa.scale > 0.0f, "scale must stay finite and positive");
    require(qa.data[0] == 0, "NaN must quantize to 0");
    require(qa.data[1] == 127, "max finite element must quantize to 127");
    require(qa.data[3] == 127, "+Inf must clamp to +127");
    require(qa.data[4] == -127, "-Inf must clamp to -127");

    const std::vector<float> all_bad = {nan, inf, -inf, nan};
    const auto qb = bitnet::quantize_activations_int8(all_bad.data(), all_bad.size());
    require(std::isfinite(qb.scale) && qb.scale == 1.0f, "all non-finite scale must fall back to 1.0");
    require(qb.data[0] == 0 && qb.data[1] == 127 && qb.data[2] == -127 && qb.data[3] == 0,
            "all non-finite sanitization mismatch");
}

void test_unpack_i2s_rejects_0b11() {
    for (int lane = 0; lane < 4; ++lane) {
        std::uint8_t byte = static_cast<std::uint8_t>(0x55u | (0x03u << (lane * 2)));
        std::int8_t out[4]{};
        bool threw = false;
        try {
            bitnet::unpack_i2s_row(&byte, 4, out);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "unpack_i2s_row must reject nibble 0b11");
    }
}

void test_unpack_base3_rejects_ge_243() {
    for (std::uint32_t bad = 243u; bad < 256u; ++bad) {
        std::uint8_t byte = static_cast<std::uint8_t>(bad);
        std::int8_t out[5]{};
        bool threw = false;
        try {
            bitnet::unpack_base3_row(&byte, 5, out);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "unpack_base3_row must reject bytes >= 243");
    }
}

void test_gemv_zero_mul_i2s_scalar_exact() {
    for (std::size_t cols : {13u, 63u, 129u, 512u, 1408u}) {
        const auto w = random_floats(37 * cols, 700 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 37, cols, bitnet::PackingFormat::I2_S);
        const auto q = random_int8(cols, 750 + cols);
        std::vector<std::int32_t> ref(37), out(37);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_zero_mul_scalar_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "scalar zero_mul (I2_S) differs from reference");
    }
}

void test_gemv_zero_mul_base3_scalar_exact() {
    for (std::size_t cols : {13u, 63u, 129u, 512u, 1408u}) {
        const auto w = random_floats(37 * cols, 800 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 37, cols, bitnet::PackingFormat::Base3Packed);
        const auto q = random_int8(cols, 850 + cols);
        std::vector<std::int32_t> ref(37), out(37);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_zero_mul_scalar_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "scalar zero_mul (Base3Packed) differs from reference");
    }
}

void test_gemv_lut_tl1_i2s_scalar_exact() {
    for (std::size_t cols : {13u, 63u, 129u, 512u, 1408u}) {
        const auto w = random_floats(37 * cols, 900 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 37, cols, bitnet::PackingFormat::I2_S);
        const auto q = random_int8(cols, 950 + cols);
        std::vector<std::int32_t> ref(37), out(37);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_lut_tl1_scalar_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "scalar tl1 (I2_S) differs from reference");
    }
}

void test_gemv_lut_tl1_base3_scalar_exact() {
    for (std::size_t cols : {13u, 63u, 129u, 512u, 1408u}) {
        const auto w = random_floats(37 * cols, 1000 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 37, cols, bitnet::PackingFormat::Base3Packed);
        const auto q = random_int8(cols, 1050 + cols);
        std::vector<std::int32_t> ref(37), out(37);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_lut_tl1_scalar_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "scalar tl1 (Base3Packed) differs from reference");
    }
}

void test_gemv_avx2_tl1_and_zeromul_bitexact() {
    for (std::size_t cols : {13u, 63u, 129u, 512u, 1408u}) {
        for (std::size_t rows : {1u, 7u, 16u, 17u, 33u, 64u}) {
            const auto w = random_floats(rows * cols, 1100 + rows * 31 + cols);
            const auto mat = bitnet::quantize_and_pack(w.data(), rows, cols, bitnet::PackingFormat::I2_S);
            const auto q = random_int8(cols, 1200 + cols);

            std::vector<std::int32_t> ref(rows), sc_zm(rows), sc_tl1(rows), avx_zm(rows), avx_tl1(rows);
            bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
            bitnet::gemv_zero_mul_scalar_raw(mat, q.data(), sc_zm.data(), 1);
            bitnet::gemv_lut_tl1_scalar_raw(mat, q.data(), sc_tl1.data(), 1);
            bitnet::gemv_zero_mul_avx2_raw(mat, q.data(), avx_zm.data(), 1);
            bitnet::gemv_lut_tl1_avx2_raw(mat, q.data(), avx_tl1.data(), 1);

            require(ref == sc_zm && ref == sc_tl1 && ref == avx_zm && ref == avx_tl1,
                    "AVX2/Scalar/Ref kernels are not bit-exact (max_diff != 0)");
        }
    }
}

void test_gemv_kernels_reject_invalid_bytes() {
    std::vector<float> w(32 * 64, 0.5f);
    auto i2s = bitnet::quantize_and_pack(w.data(), 32, 64, bitnet::PackingFormat::I2_S);
    i2s.data[17 * i2s.row_bytes + 5] = 0x57u;
    const auto q = random_int8(64, 1301);
    std::vector<std::int32_t> out(32);

    auto must_throw = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, msg);
    };
    must_throw([&]() { bitnet::gemv_zero_mul_scalar_raw(i2s, q.data(), out.data()); }, "sc_zm must reject 0b11");
    must_throw([&]() { bitnet::gemv_zero_mul_avx2_raw(i2s, q.data(), out.data()); }, "avx_zm must reject 0b11");
    must_throw([&]() { bitnet::gemv_lut_tl1_scalar_raw(i2s, q.data(), out.data()); }, "sc_tl1 must reject 0b11");
    must_throw([&]() { bitnet::gemv_lut_tl1_avx2_raw(i2s, q.data(), out.data()); }, "avx_tl1 must reject 0b11");

    auto b3 = bitnet::quantize_and_pack(w.data(), 32, 64, bitnet::PackingFormat::Base3Packed);
    b3.data[3 * b3.row_bytes + 2] = 243u;
    must_throw([&]() { bitnet::gemv_zero_mul_scalar_raw(b3, q.data(), out.data()); }, "base3 zm must reject >=243");
    must_throw([&]() { bitnet::gemv_lut_tl1_scalar_raw(b3, q.data(), out.data()); }, "base3 tl1 must reject >=243");
}

void test_extreme_activations_no_overflow() {
    constexpr std::size_t rows = 32;
    constexpr std::size_t cols = 200;
    std::vector<std::int8_t> trits(rows * cols, 1);
    std::vector<float> scales(rows, 1.0f);
    for (std::size_t i = 0; i < trits.size(); i += 3) {
        trits[i] = -1;
    }
    const auto mat_b3 = bitnet::pack_trits(trits.data(), scales.data(), rows, cols,
                                           bitnet::PackingFormat::Base3Packed);
    const auto mat_i2 = bitnet::convert_packing(mat_b3, bitnet::PackingFormat::I2_S);
    std::vector<std::int8_t> q(cols);
    for (std::size_t i = 0; i < cols; ++i) {
        q[i] = (i % 2 == 0) ? std::int8_t(127) : std::int8_t(-127);
    }
    std::vector<std::int32_t> ref(rows), zm_b3(rows), tl1_b3(rows), zm_i2(rows), tl1_i2(rows);
    bitnet::gemv_ref_int8_raw(mat_b3, q.data(), ref.data());
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm_b3.data(), 1);
    bitnet::gemv_lut_tl1_raw(mat_b3, q.data(), tl1_b3.data(), 1);
    bitnet::gemv_zero_mul_raw(mat_i2, q.data(), zm_i2.data(), 1);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl1_i2.data(), 1);
    require(ref == zm_b3 && ref == tl1_b3 && ref == zm_i2 && ref == tl1_i2,
            "extreme INT8 activations caused overflow/mismatch");
}

void test_thread_pool_multithreaded_exact() {
    const auto w = random_floats(257 * 512, 1412);
    const auto mat_b3 = bitnet::quantize_and_pack(w.data(), 257, 512, bitnet::PackingFormat::Base3Packed);
    const auto mat_i2 = bitnet::convert_packing(mat_b3, bitnet::PackingFormat::I2_S);
    const auto q = random_int8(512, 1413);

    bitnet::ThreadPool pool(4);
    std::vector<std::int32_t> zm1(257), zm2(257), zm4(257), tl1(257), tl2(257), tl4(257);
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm1.data(), 1, &pool);
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm2.data(), 2, &pool);
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm4.data(), 4, &pool);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl1.data(), 1, &pool);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl2.data(), 2, &pool);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl4.data(), 4, &pool);
    require(zm1 == zm2 && zm2 == zm4, "ThreadPool zero_mul mismatch across thread counts");
    require(tl1 == tl2 && tl2 == tl4, "ThreadPool tl1 mismatch across thread counts");
}

void test_rmsnorm() {
    const auto x = random_floats(128, 1513, 3.0f);
    std::vector<float> gamma(128, 1.0f);
    std::vector<float> out(128);
    bitnet::rms_norm(x.data(), gamma.data(), out.data(), 128, 1e-5f);
    double sum_sq = 0.0;
    for (float v : out) {
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    require(std::abs(std::sqrt(sum_sq / 128.0) - 1.0) < 1e-4, "RMSNorm output RMS should be ~1.0");

    const std::vector<float> zeros(32, 0.0f);
    std::vector<float> zout(32);
    bitnet::rms_norm(zeros.data(), nullptr, zout.data(), 32, 1e-5f);
    for (float v : zout) {
        require(std::isfinite(v) && v == 0.0f, "RMSNorm on zeros must remain zero");
    }
}

void test_rope_cached_norm_and_relative_invariance() {
    constexpr std::size_t n_heads = 4;
    constexpr std::size_t head_dim = 16;
    bitnet::RopeTable rope;
    rope.init(128, head_dim, 10000.0f);

    const auto base = random_floats(n_heads * head_dim, 1614);
    for (std::size_t pos : {0u, 1u, 7u, 42u, 127u}) {
        auto v_cached = base;
        auto v_ref = base;
        bitnet::apply_rope_cached(v_cached.data(), n_heads, head_dim, pos, rope);
        bitnet::apply_rope(v_ref.data(), n_heads, head_dim, pos, 10000.0f);
        for (std::size_t i = 0; i < base.size(); ++i) {
            require(std::abs(v_cached[i] - v_ref[i]) < 1e-6f, "cached RoPE differs from reference");
        }
        for (std::size_t h = 0; h < n_heads; ++h) {
            double n0 = 0.0, n1 = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d) {
                n0 += static_cast<double>(base[h * head_dim + d]) * base[h * head_dim + d];
                n1 += static_cast<double>(v_cached[h * head_dim + d]) * v_cached[h * head_dim + d];
            }
            require(std::abs(std::sqrt(n0) - std::sqrt(n1)) < 1e-5, "RoPE failed to preserve norm");
        }
    }

    const auto q0 = random_floats(head_dim, 1615);
    const auto k0 = random_floats(head_dim, 1616);
    auto dot_at = [&](std::size_t m, std::size_t n) {
        auto q = q0;
        auto k = k0;
        bitnet::apply_rope_cached(q.data(), 1, head_dim, m, rope);
        bitnet::apply_rope_cached(k.data(), 1, head_dim, n, rope);
        double d = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i) {
            d += static_cast<double>(q[i]) * k[i];
        }
        return d;
    };
    const double d1 = dot_at(5, 2);
    const double d2 = dot_at(19, 16);
    const double d3 = dot_at(103, 100);
    require(std::abs(d1 - d2) < 1e-4 && std::abs(d1 - d3) < 1e-4,
            "RoPE dot product must depend only on relative offset");
}

void test_relu_squared_and_swiglu_reference() {
    constexpr std::size_t dim = 32;
    constexpr std::size_t hidden = 64;
    const auto x = random_floats(dim, 1716);
    bitnet::GatedFFN ffn;
    ffn.gate.weight = bitnet::quantize_and_pack(random_floats(hidden * dim, 1717).data(),
                                                hidden, dim, bitnet::PackingFormat::I2_S);
    ffn.up.weight = bitnet::quantize_and_pack(random_floats(hidden * dim, 1718).data(),
                                              hidden, dim, bitnet::PackingFormat::I2_S);
    ffn.down.weight = bitnet::quantize_and_pack(random_floats(dim * hidden, 1719).data(),
                                                dim, hidden, bitnet::PackingFormat::I2_S);

    for (auto act : {bitnet::FfnActivation::SwiGLU, bitnet::FfnActivation::ReluSquared}) {
        std::vector<float> out(dim), g(hidden), u(hidden), ref(dim);
        ffn.forward(x.data(), out.data(), act, bitnet::KernelMode::LutTL1, 1);
        bitnet::gemv_dispatch(ffn.gate.weight, x.data(), g.data(), bitnet::KernelMode::RefInt8, 1);
        bitnet::gemv_dispatch(ffn.up.weight, x.data(), u.data(), bitnet::KernelMode::RefInt8, 1);
        for (std::size_t i = 0; i < hidden; ++i) {
            const float a = (act == bitnet::FfnActivation::ReluSquared)
                ? (g[i] > 0.0f ? g[i] * g[i] : 0.0f)
                : (g[i] / (1.0f + std::exp(-g[i])));
            g[i] = a * u[i];
        }
        bitnet::gemv_dispatch(ffn.down.weight, g.data(), ref.data(), bitnet::KernelMode::RefInt8, 1);
        for (std::size_t i = 0; i < dim; ++i) {
            require(std::abs(out[i] - ref[i]) < 1e-5f, "GatedFFN output differs from reference");
        }
    }
}

void test_subln_applied_before_wo_and_down() {
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.dim = 32;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.hidden_dim = 64;
    cfg.max_seq_len = 16;
    cfg.use_subln = true;
    cfg.ffn_activation = bitnet::FfnActivation::ReluSquared;

    const auto m_sub = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, 1818);
    for (const auto& blk : m_sub.layers) {
        require(!blk.wq.use_pre_norm && !blk.wk.use_pre_norm && !blk.wv.use_pre_norm,
                "SubLN must not be enabled on wq/wk/wv");
        require(blk.wo.use_pre_norm && blk.wo.pre_norm_gamma.size() == cfg.dim,
                "SubLN must be enabled on wo");
        require(!blk.ffn.gate.use_pre_norm && !blk.ffn.up.use_pre_norm,
                "SubLN must not be enabled on gate/up");
        require(blk.ffn.down.use_pre_norm && blk.ffn.down.pre_norm_gamma.size() == cfg.hidden_dim,
                "SubLN must be enabled on ffn.down");
    }

    auto m_scaled = m_sub;
    std::fill(m_scaled.layers[0].wo.pre_norm_gamma.begin(),
              m_scaled.layers[0].wo.pre_norm_gamma.end(), 2.5f);
    const std::vector<std::uint32_t> tokens = {1, 5, 9};
    const auto a = m_sub.forward_sequence(tokens);
    const auto b = m_scaled.forward_sequence(tokens);
    require(l2_rel_err(a, b) > 1e-2, "SubLN gamma must affect model output");
}

void test_kv_cache_matches_full_sequence_and_zero_alloc() {
    for (auto act : {bitnet::FfnActivation::ReluSquared, bitnet::FfnActivation::SwiGLU}) {
        bitnet::ModelConfig cfg;
        cfg.vocab_size = 64;
        cfg.dim = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.hidden_dim = 128;
        cfg.max_seq_len = 32;
        cfg.use_subln = true;
        cfg.ffn_activation = act;

        const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, 1917);
        const std::vector<std::uint32_t> tokens = {3, 17, 5, 42, 0, 19, 63, 8};
        const auto full_logits = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 1);

        bitnet::KVCache cache;
        cache.init(cfg);
        bitnet::InferenceScratch scratch;
        scratch.init(cfg);
        const float* x_ptr = scratch.x.data();
        const std::int8_t* q_ptr = scratch.kernel.q_buf.data();
        const std::uint8_t* lut_ptr = scratch.kernel.tl1_2trit_lo.data();

        std::vector<float> step_logits(cfg.vocab_size);
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            model.forward_token(tokens[t], t, cache, scratch, step_logits.data(),
                                bitnet::KernelMode::LutTL1, 1);
            require(scratch.x.data() == x_ptr && scratch.kernel.q_buf.data() == q_ptr &&
                    scratch.kernel.tl1_2trit_lo.data() == lut_ptr,
                    "InferenceScratch reallocated during forward_token");
            for (std::size_t v = 0; v < cfg.vocab_size; ++v) {
                const float diff = std::abs(step_logits[v] - full_logits[t * cfg.vocab_size + v]);
                require(diff < 1e-4f, "KV-cache step differs from full causal forward");
            }
        }
    }
}

void test_b158_v2_save_load_roundtrip() {
    for (auto fmt : {bitnet::PackingFormat::I2_S, bitnet::PackingFormat::Base3Packed}) {
        for (auto act : {bitnet::FfnActivation::SwiGLU, bitnet::FfnActivation::ReluSquared}) {
            for (bool subln : {false, true}) {
                bitnet::ModelConfig cfg;
                cfg.vocab_size = 48;
                cfg.dim = 32;
                cfg.n_layers = 2;
                cfg.n_heads = 4;
                cfg.n_kv_heads = 2;
                cfg.hidden_dim = 80;
                cfg.max_seq_len = 16;
                cfg.ffn_activation = act;
                cfg.use_subln = subln;

                const std::string path = "/tmp/test_bitnet_v2_rt.b158";
                const auto model = bitnet::BitNetModel::create_random(cfg, fmt, 2018);
                bitnet::save_model(model, path);
                const auto loaded = bitnet::load_model(path);
                std::remove(path.c_str());

                require(loaded.config.use_subln == subln, "use_subln not persisted");
                require(loaded.config.ffn_activation == act, "ffn_activation not persisted");
                require(loaded.format == fmt, "packing format not persisted");
                const std::vector<std::uint32_t> tokens = {1, 7, 13, 29};
                require(model.forward_sequence(tokens) == loaded.forward_sequence(tokens),
                        "reloaded .b158 v2 logits differ");
            }
        }
    }
}

void test_b158_fuzz_malformed_rejected() {
    const std::string path = "/tmp/test_bitnet_fuzz.b158";
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.hidden_dim = 32;
    cfg.max_seq_len = 8;
    cfg.use_subln = true;

    const auto m_i2s = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, 2119);
    bitnet::save_model(m_i2s, path);
    const auto base_i2s = read_file_bytes(path);
    std::remove(path.c_str());

    const auto m_b3 = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::Base3Packed, 2119);
    bitnet::save_model(m_b3, path);
    const auto base_b3 = read_file_bytes(path);
    std::remove(path.c_str());

    // Header layout: magic(4), ver(4), fmt(1), act(1), subln(1),
    // vocab(4), dim(4), layers(4), heads(4), kv_heads(4), hidden(4), max_seq(4), rope(4), eps(4) = 47 bytes
    const std::size_t hdr_size = 47;
    const std::size_t emb_bytes = static_cast<std::size_t>(cfg.vocab_size) * cfg.dim * sizeof(float);
    const std::size_t attn_norm_bytes = cfg.dim * sizeof(float);
    const std::size_t wq_hdr = hdr_size + emb_bytes + attn_norm_bytes;
    // BitLinear header: rows(8), cols(8), row_bytes(8), fmt(1), pre(1), eps(4) = 30 bytes
    const std::size_t wq_data = wq_hdr + 30;

    {
        auto b = base_i2s;
        b[20] ^= 0x55u;
        require(load_throws(b, path), "checksum mismatch must fail");
    }
    {
        auto b = base_i2s;
        b.resize(b.size() - 5);
        require(load_throws(b, path), "truncated file must fail");
    }
    {
        auto b = base_i2s;
        b.push_back(0x00u);
        require(load_throws(b, path), "trailing bytes must fail");
    }
    {
        auto b = base_i2s;
        b[0] = 'X';
        recompute_checksum(b);
        require(load_throws(b, path), "bad magic must fail");
    }
    {
        auto b = base_i2s;
        b[4] = 99u;
        recompute_checksum(b);
        require(load_throws(b, path), "bad version must fail");
    }
    {
        auto b = base_i2s;
        b[9] = 9u;
        recompute_checksum(b);
        require(load_throws(b, path), "invalid activation enum must fail");
    }
    {
        auto b = base_i2s;
        b[10] = 2u;
        recompute_checksum(b);
        require(load_throws(b, path), "invalid subln flag must fail");
    }
    {
        auto b = base_i2s;
        std::uint64_t bad_rows = cfg.dim + 1;
        std::memcpy(b.data() + wq_hdr, &bad_rows, sizeof(bad_rows));
        recompute_checksum(b);
        require(load_throws(b, path), "wq.rows != dim must fail");
    }
    {
        auto b = base_i2s;
        b[wq_data] = 0x03u;
        recompute_checksum(b);
        require(load_throws(b, path), "I2_S code 0b11 must fail");
    }
    {
        auto b = base_b3;
        b[wq_data] = 243u;
        recompute_checksum(b);
        require(load_throws(b, path), "Base3 byte >= 243 must fail");
    }
    {
        auto b = base_i2s;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const std::size_t wq_scales = wq_data + cfg.dim * bitnet::i2s_row_bytes(cfg.dim);
        std::memcpy(b.data() + wq_scales, &nan, sizeof(nan));
        recompute_checksum(b);
        require(load_throws(b, path), "NaN row scale must fail");
    }
}

void test_full_transformer_kernel_equivalence() {
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 64;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.hidden_dim = 160;
    cfg.max_seq_len = 32;
    cfg.use_subln = true;
    cfg.ffn_activation = bitnet::FfnActivation::ReluSquared;

    const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, 2026);
    const std::vector<std::uint32_t> tokens = {4, 12, 33, 7, 50};
    bitnet::ThreadPool pool(2);
    const auto a = model.forward_sequence(tokens, bitnet::KernelMode::ZeroMul, 1, &pool);
    const auto b = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 2, &pool);
    const auto c = model.forward_sequence(tokens, bitnet::KernelMode::ZeroMulScalar, 1, &pool);
    const auto d = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1Scalar, 1, &pool);
    const auto e = model.forward_sequence(tokens, bitnet::KernelMode::RefInt8, 1, &pool);
    require(a == b && b == c && c == d && d == e,
            "all kernels must produce bit-identical Transformer logits");
}

void test_gradcheck_rmsnorm() {
    constexpr std::size_t len = 16;
    const auto x = random_floats(len, 3001);
    const auto gamma = random_floats(len, 3002);
    const auto dy = random_floats(len, 3003);
    constexpr float eps = 1e-5f;

    std::vector<float> dx(len, 0.0f), dgamma(len, 0.0f);
    bitnet::rms_norm_backward(x.data(), gamma.data(), dy.data(), dx.data(), dgamma.data(), len, eps);

    auto loss_fn = [&](const std::vector<float>& xv, const std::vector<float>& gv) {
        std::vector<float> y(len);
        bitnet::rms_norm(xv.data(), gv.data(), y.data(), len, eps);
        double s = 0.0;
        for (std::size_t i = 0; i < len; ++i) {
            s += static_cast<double>(y[i]) * static_cast<double>(dy[i]);
        }
        return s;
    };

    constexpr float h = 5e-3f;
    std::vector<float> num_dx(len), num_dg(len);
    for (std::size_t i = 0; i < len; ++i) {
        auto xp = x;
        auto xm = x;
        xp[i] += h;
        xm[i] -= h;
        num_dx[i] = static_cast<float>((loss_fn(xp, gamma) - loss_fn(xm, gamma)) / (2.0 * h));

        auto gp = gamma;
        auto gm = gamma;
        gp[i] += h;
        gm[i] -= h;
        num_dg[i] = static_cast<float>((loss_fn(x, gp) - loss_fn(x, gm)) / (2.0 * h));
    }
    assert_grad_close(dx, num_dx, "RMSNorm dx");
    assert_grad_close(dgamma, num_dg, "RMSNorm dgamma");
}

void test_gradcheck_rope() {
    constexpr std::size_t n_heads = 2;
    constexpr std::size_t head_dim = 8;
    constexpr std::size_t n = n_heads * head_dim;
    bitnet::RopeTable rope;
    rope.init(16, head_dim, 10000.0f);

    const auto x = random_floats(n, 3101);
    const auto dy = random_floats(n, 3102);
    std::vector<float> dx(n);
    bitnet::apply_rope_backward_cached(dy.data(), dx.data(), n_heads, head_dim, 5, rope);

    auto loss_fn = [&](const std::vector<float>& xv) {
        auto y = xv;
        bitnet::apply_rope_cached(y.data(), n_heads, head_dim, 5, rope);
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            s += static_cast<double>(y[i]) * static_cast<double>(dy[i]);
        }
        return s;
    };

    constexpr float h = 1e-3f;
    std::vector<float> num_dx(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto xp = x;
        auto xm = x;
        xp[i] += h;
        xm[i] -= h;
        num_dx[i] = static_cast<float>((loss_fn(xp) - loss_fn(xm)) / (2.0 * h));
    }
    assert_grad_close(dx, num_dx, "RoPE dx");
}

void test_gradcheck_bitlinear_ste() {
    constexpr std::size_t seq = 3;
    constexpr std::size_t in_dim = 8;
    constexpr std::size_t out_dim = 6;
    std::mt19937_64 rng(3201);

    bitnet::TrainableBitLinear bl;
    bl.init(out_dim, in_dim, true, 1e-5f, rng);
    const auto x = random_floats(seq * in_dim, 3202);
    const auto dy = random_floats(seq * out_dim, 3203);

    bitnet::LinearCache cache;
    std::vector<float> y(seq * out_dim), dx(seq * in_dim);
    bl.zero_grad();
    bl.forward_seq(x.data(), seq, y.data(), cache, false, false);
    bl.backward_seq(dy.data(), seq, dx.data(), cache, false);

    auto loss_fn = [&](const std::vector<float>& xv, const std::vector<float>& wv, const std::vector<float>& gv) {
        auto copy = bl;
        copy.weight = wv;
        copy.pre_norm_gamma = gv;
        bitnet::LinearCache c;
        std::vector<float> out(seq * out_dim);
        copy.forward_seq(xv.data(), seq, out.data(), c, false, false);
        double s = 0.0;
        for (std::size_t i = 0; i < out.size(); ++i) {
            s += static_cast<double>(out[i]) * static_cast<double>(dy[i]);
        }
        return s;
    };

    constexpr float h = 1e-3f;
    std::vector<float> num_dx(dx.size()), num_dw(bl.weight.size()), num_dg(bl.pre_norm_gamma.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        auto xp = x;
        auto xm = x;
        xp[i] += h;
        xm[i] -= h;
        num_dx[i] = static_cast<float>((loss_fn(xp, bl.weight, bl.pre_norm_gamma) -
                                        loss_fn(xm, bl.weight, bl.pre_norm_gamma)) / (2.0 * h));
    }
    for (std::size_t i = 0; i < bl.weight.size(); ++i) {
        auto wp = bl.weight;
        auto wm = bl.weight;
        wp[i] += h;
        wm[i] -= h;
        num_dw[i] = static_cast<float>((loss_fn(x, wp, bl.pre_norm_gamma) -
                                        loss_fn(x, wm, bl.pre_norm_gamma)) / (2.0 * h));
    }
    for (std::size_t i = 0; i < bl.pre_norm_gamma.size(); ++i) {
        auto gp = bl.pre_norm_gamma;
        auto gm = bl.pre_norm_gamma;
        gp[i] += h;
        gm[i] -= h;
        num_dg[i] = static_cast<float>((loss_fn(x, bl.weight, gp) -
                                        loss_fn(x, bl.weight, gm)) / (2.0 * h));
    }
    assert_grad_close(dx, num_dx, "BitLinear SubLN dx");
    assert_grad_close(bl.grad_weight, num_dw, "BitLinear dW");
    assert_grad_close(bl.grad_pre_norm, num_dg, "BitLinear SubLN dgamma");

    // Verify STE identity when weight and activation quantization are active.
    bl.zero_grad();
    bl.forward_seq(x.data(), seq, y.data(), cache, true, true);
    bl.backward_seq(dy.data(), seq, dx.data(), cache, false);
    for (std::size_t r = 0; r < out_dim; ++r) {
        for (std::size_t c = 0; c < in_dim; ++c) {
            double expected = 0.0;
            for (std::size_t t = 0; t < seq; ++t) {
                expected += static_cast<double>(dy[t * out_dim + r]) * cache.x_eff[t * in_dim + c];
            }
            require(std::abs(bl.grad_weight[r * in_dim + c] - expected) < 1e-5,
                    "BitLinear STE grad_weight mismatch");
        }
    }
}

void test_gradcheck_ffn_relu_sq_and_swiglu() {
    for (auto act : {bitnet::FfnActivation::ReluSquared, bitnet::FfnActivation::SwiGLU}) {
        constexpr std::size_t seq = 2;
        constexpr std::size_t dim = 6;
        constexpr std::size_t hidden = 8;
        std::mt19937_64 rng(3301 + static_cast<std::uint64_t>(act));

        bitnet::TrainableBitLinear gate, up, down;
        gate.init(hidden, dim, false, 1e-5f, rng);
        up.init(hidden, dim, false, 1e-5f, rng);
        down.init(dim, hidden, true, 1e-5f, rng);

        const auto x = random_floats(seq * dim, 3310);
        const auto dout = random_floats(seq * dim, 3311);

        auto fwd = [&](const std::vector<float>& xv) {
            bitnet::LinearCache gc, uc, dc;
            std::vector<float> g(seq * hidden), u(seq * hidden), m(seq * hidden), out(seq * dim);
            gate.forward_seq(xv.data(), seq, g.data(), gc, false, false);
            up.forward_seq(xv.data(), seq, u.data(), uc, false, false);
            for (std::size_t i = 0; i < seq * hidden; ++i) {
                m[i] = bitnet::ffn_act(g[i], act) * u[i];
            }
            down.forward_seq(m.data(), seq, out.data(), dc, false, false);
            double s = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i) {
                s += static_cast<double>(out[i]) * static_cast<double>(dout[i]);
            }
            return s;
        };

        bitnet::LinearCache gc, uc, dc;
        std::vector<float> g(seq * hidden), u(seq * hidden), m(seq * hidden), out(seq * dim);
        gate.zero_grad();
        up.zero_grad();
        down.zero_grad();
        gate.forward_seq(x.data(), seq, g.data(), gc, false, false);
        up.forward_seq(x.data(), seq, u.data(), uc, false, false);
        for (std::size_t i = 0; i < seq * hidden; ++i) {
            m[i] = bitnet::ffn_act(g[i], act) * u[i];
        }
        down.forward_seq(m.data(), seq, out.data(), dc, false, false);

        std::vector<float> dm(seq * hidden), dg(seq * hidden), du(seq * hidden), dx(seq * dim);
        down.backward_seq(dout.data(), seq, dm.data(), dc, false);
        for (std::size_t i = 0; i < seq * hidden; ++i) {
            du[i] = dm[i] * bitnet::ffn_act(g[i], act);
            dg[i] = dm[i] * u[i] * bitnet::ffn_act_grad(g[i], act);
        }
        gate.backward_seq(dg.data(), seq, dx.data(), gc, false);
        up.backward_seq(du.data(), seq, dx.data(), uc, true);

        constexpr float h = 1e-3f;
        std::vector<float> num_dx(seq * dim);
        for (std::size_t i = 0; i < x.size(); ++i) {
            auto xp = x;
            auto xm = x;
            xp[i] += h;
            xm[i] -= h;
            num_dx[i] = static_cast<float>((fwd(xp) - fwd(xm)) / (2.0 * h));
        }
        assert_grad_close(dx, num_dx, "GatedFFN dx");
    }
}

void test_gradcheck_causal_gqa_attention() {
    constexpr std::size_t seq = 4;
    constexpr std::size_t n_heads = 4;
    constexpr std::size_t n_kv_heads = 2;
    constexpr std::size_t head_dim = 4;
    constexpr std::size_t dim = n_heads * head_dim;
    constexpr std::size_t kv_dim = n_kv_heads * head_dim;

    const auto q = random_floats(seq * dim, 3401);
    const auto k = random_floats(seq * kv_dim, 3402);
    const auto v = random_floats(seq * kv_dim, 3403);
    const auto dout = random_floats(seq * dim, 3404);

    std::vector<float> out(seq * dim), probs(n_heads * seq * seq);
    bitnet::causal_gqa_attention_forward(q.data(), k.data(), v.data(), seq, n_heads, n_kv_heads, head_dim,
                                         out.data(), probs.data());
    std::vector<float> dq(seq * dim), dk(seq * kv_dim), dv(seq * kv_dim);
    bitnet::causal_gqa_attention_backward(q.data(), k.data(), v.data(), probs.data(), dout.data(),
                                          seq, n_heads, n_kv_heads, head_dim, dq.data(), dk.data(), dv.data());

    auto loss_fn = [&](const std::vector<float>& qv, const std::vector<float>& kv, const std::vector<float>& vv) {
        std::vector<float> o(seq * dim), p(n_heads * seq * seq);
        bitnet::causal_gqa_attention_forward(qv.data(), kv.data(), vv.data(), seq, n_heads, n_kv_heads, head_dim,
                                             o.data(), p.data());
        double s = 0.0;
        for (std::size_t i = 0; i < o.size(); ++i) {
            s += static_cast<double>(o[i]) * static_cast<double>(dout[i]);
        }
        return s;
    };

    constexpr float h = 1e-3f;
    std::vector<float> ndq(dq.size()), ndk(dk.size()), ndv(dv.size());
    for (std::size_t i = 0; i < q.size(); ++i) {
        auto qp = q;
        auto qm = q;
        qp[i] += h;
        qm[i] -= h;
        ndq[i] = static_cast<float>((loss_fn(qp, k, v) - loss_fn(qm, k, v)) / (2.0 * h));
    }
    for (std::size_t i = 0; i < k.size(); ++i) {
        auto kp = k;
        auto km = k;
        kp[i] += h;
        km[i] -= h;
        ndk[i] = static_cast<float>((loss_fn(q, kp, v) - loss_fn(q, km, v)) / (2.0 * h));
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        auto vp = v;
        auto vm = v;
        vp[i] += h;
        vm[i] -= h;
        ndv[i] = static_cast<float>((loss_fn(q, k, vp) - loss_fn(q, k, vm)) / (2.0 * h));
    }
    assert_grad_close(dq, ndq, "Causal GQA dq");
    assert_grad_close(dk, ndk, "Causal GQA dk");
    assert_grad_close(dv, ndv, "Causal GQA dv");
}

void test_gradcheck_cross_entropy() {
    constexpr std::size_t seq = 3;
    constexpr std::size_t vocab = 11;
    const auto logits = random_floats(seq * vocab, 3501);
    const std::vector<std::uint32_t> targets = {2, 10, 0};

    std::vector<float> dlogits(seq * vocab);
    (void)bitnet::cross_entropy_forward_backward(logits.data(), targets.data(), seq, vocab, dlogits.data());

    constexpr float h = 1e-3f;
    std::vector<float> num(seq * vocab);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        auto lp = logits;
        auto lm = logits;
        lp[i] += h;
        lm[i] -= h;
        const float f1 = bitnet::cross_entropy_forward_backward(lp.data(), targets.data(), seq, vocab, nullptr);
        const float f0 = bitnet::cross_entropy_forward_backward(lm.data(), targets.data(), seq, vocab, nullptr);
        num[i] = (f1 - f0) / (2.0f * h);
    }
    assert_grad_close(dlogits, num, "Cross-entropy dlogits");
}

void test_qat_training_convergence_parity_and_generation() {
    const auto corpus = bitnet::load_corpus_bytes("examples/corpus.txt");
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 256;
    cfg.dim = 64;
    cfg.hidden_dim = 176;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.n_layers = 2;
    cfg.max_seq_len = 64;
    cfg.use_subln = true;
    cfg.ffn_activation = bitnet::FfnActivation::ReluSquared;

    bitnet::TrainConfig tcfg;
    tcfg.steps = 500;
    tcfg.batch_size = 4;
    tcfg.seq_len = 40;
    tcfg.lr = 0.01f;
    tcfg.min_lr = 0.001f;
    tcfg.warmup_steps = 40;
    tcfg.log_interval = 1000;
    tcfg.seed = 42;

    auto trainer = bitnet::TrainableBitNet::create(cfg, tcfg.seed);
    bitnet::BitNetModel packed;
    const auto summary = bitnet::train_model(trainer, corpus, tcfg,
                                             bitnet::PackingFormat::I2_S, packed, false);

    std::cout << std::fixed << std::setprecision(4)
              << "  [QAT] loss " << summary.initial_loss << " -> " << summary.final_loss
              << " | train PPL pre=" << summary.train_ppl_before_pack
              << " packed=" << summary.train_ppl_after_pack
              << " | val PPL pre=" << summary.val_ppl_before_pack
              << " packed=" << summary.val_ppl_after_pack
              << " (" << summary.elapsed_s << "s)\n";

    require(summary.final_loss < 0.35f * summary.initial_loss,
            "QAT failed to reach final_loss < 0.35 * initial_loss");

    const std::string path = "/tmp/test_bitnet_trained.b158";
    bitnet::save_model(packed, path);
    const auto reloaded = bitnet::load_model(path);
    std::remove(path.c_str());

    const std::string prompt = "The morning wind ";
    std::vector<std::uint32_t> tokens;
    for (unsigned char ch : prompt) {
        tokens.push_back(ch);
    }
    const auto qat_logits = trainer.forward_logits(tokens, true, true);
    const auto packed_logits = reloaded.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 1);
    const double parity_err = l2_rel_err(qat_logits, packed_logits);
    std::cout << std::scientific << std::setprecision(3)
              << "  [PARITY] QAT vs packed .b158 L2 rel err = " << parity_err << "\n";
    require(parity_err < 1e-2, "packed .b158 logits deviate too far from QAT model");

    bitnet::KVCache cache;
    cache.init(reloaded.config);
    bitnet::InferenceScratch scratch;
    scratch.init(reloaded.config);
    std::vector<float> logits(reloaded.config.vocab_size);
    std::mt19937_64 rng(7);
    std::size_t pos = 0;
    for (std::uint32_t tok : tokens) {
        reloaded.forward_token(tok, pos++, cache, scratch, logits.data(), bitnet::KernelMode::LutTL1, 1);
    }
    std::string generated;
    std::size_t printable = 0;
    for (int i = 0; i < 40 && pos < reloaded.config.max_seq_len; ++i) {
        const std::uint32_t nxt = bitnet::sample_next_token(logits.data(), 256, 0.0f, 1, 1.0f, rng);
        const char ch = static_cast<char>(static_cast<unsigned char>(nxt));
        generated.push_back(ch);
        if ((ch >= 32 && ch <= 126) || ch == '\n') {
            ++printable;
        }
        reloaded.forward_token(nxt, pos++, cache, scratch, logits.data(), bitnet::KernelMode::LutTL1, 1);
    }
    std::cout << "  [GEN] \"" << prompt << generated << "\"\n";
    require(printable == generated.size(), "generated text contains non-printable garbage bytes");
    require(generated.find(' ') != std::string::npos, "generated text lacks word spacing");
}

void test_benchmark_threadpool_and_avx2_speedup() {
    bitnet::ModelConfig cfg;
    cfg.dim = 512;
    cfg.hidden_dim = 1408;
    cfg.n_heads = 8;
    cfg.n_kv_heads = 8;
    cfg.n_layers = 2;
    cfg.vocab_size = 512;
    cfg.max_seq_len = 64;
    const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, 42);
    const auto& mat = model.layers[0].ffn.gate.weight;
    const auto q = random_int8(mat.cols, 4242);
    std::vector<std::int32_t> out(mat.rows);

    auto measure_ms = [&](auto&& fn, int iters) {
        fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    bitnet::KernelScratch scratch;
    scratch.reserve_for(mat.rows, mat.cols);
    bitnet::ThreadPool pool(4);
    const int iters = 200;
    const double sc_ms = measure_ms([&]() {
        bitnet::gemv_lut_tl1_scalar_raw(mat, q.data(), out.data(), 1, &pool, scratch.tl1_lut.data());
    }, iters);
    const double t1_ms = measure_ms([&]() {
        bitnet::gemv_lut_tl1_raw(mat, q.data(), out.data(), 1, &pool, &scratch);
    }, iters);
    const double t2_ms = measure_ms([&]() {
        bitnet::gemv_lut_tl1_raw(mat, q.data(), out.data(), 2, &pool, &scratch);
    }, iters);
    const double t4_ms = measure_ms([&]() {
        bitnet::gemv_lut_tl1_raw(mat, q.data(), out.data(), 4, &pool, &scratch);
    }, iters);

    std::cout << std::fixed << std::setprecision(4)
              << "  [BENCH] 1408x512 I2_S TL1: scalar=" << sc_ms << " ms"
              << " avx2(1t)=" << t1_ms << " ms"
              << " avx2(2t)=" << t2_ms << " ms"
              << " avx2(4t)=" << t4_ms << " ms"
              << " speedup(avx2/sc)=" << (sc_ms / t1_ms) << "x\n";
    require(sc_ms > 0.0 && t1_ms > 0.0 && t2_ms > 0.0 && t4_ms > 0.0, "invalid timing");
}

}

int main() {
    run_test("absmean_quantization_ternary", test_absmean_quantization_ternary);
    run_test("i2s_roundtrip_multiple_4", test_i2s_roundtrip_multiple_4);
    run_test("i2s_roundtrip_non_multiple_4", test_i2s_roundtrip_non_multiple_4);
    run_test("base3_all_243_combinations", test_base3_all_243_combinations);
    run_test("base3_roundtrip_non_multiple_5", test_base3_roundtrip_non_multiple_5);
    run_test("compression_ratios", test_compression_ratios);
    run_test("activation_quantization_int8", test_activation_quantization_int8);
    run_test("activation_quantization_nan_inf_sanitized", test_activation_quantization_nan_inf_sanitized);
    run_test("unpack_i2s_rejects_0b11", test_unpack_i2s_rejects_0b11);
    run_test("unpack_base3_rejects_ge_243", test_unpack_base3_rejects_ge_243);
    run_test("gemv_zero_mul_i2s_scalar_exact", test_gemv_zero_mul_i2s_scalar_exact);
    run_test("gemv_zero_mul_base3_scalar_exact", test_gemv_zero_mul_base3_scalar_exact);
    run_test("gemv_lut_tl1_i2s_scalar_exact", test_gemv_lut_tl1_i2s_scalar_exact);
    run_test("gemv_lut_tl1_base3_scalar_exact", test_gemv_lut_tl1_base3_scalar_exact);
    run_test("gemv_avx2_tl1_and_zeromul_bitexact", test_gemv_avx2_tl1_and_zeromul_bitexact);
    run_test("gemv_kernels_reject_invalid_bytes", test_gemv_kernels_reject_invalid_bytes);
    run_test("extreme_activations_no_overflow", test_extreme_activations_no_overflow);
    run_test("thread_pool_multithreaded_exact", test_thread_pool_multithreaded_exact);
    run_test("rmsnorm", test_rmsnorm);
    run_test("rope_cached_norm_and_relative_invariance", test_rope_cached_norm_and_relative_invariance);
    run_test("relu_squared_and_swiglu_reference", test_relu_squared_and_swiglu_reference);
    run_test("subln_applied_before_wo_and_down", test_subln_applied_before_wo_and_down);
    run_test("kv_cache_matches_full_sequence_and_zero_alloc", test_kv_cache_matches_full_sequence_and_zero_alloc);
    run_test("b158_v2_save_load_roundtrip", test_b158_v2_save_load_roundtrip);
    run_test("b158_fuzz_malformed_rejected", test_b158_fuzz_malformed_rejected);
    run_test("full_transformer_kernel_equivalence", test_full_transformer_kernel_equivalence);
    run_test("gradcheck_rmsnorm", test_gradcheck_rmsnorm);
    run_test("gradcheck_rope", test_gradcheck_rope);
    run_test("gradcheck_bitlinear_ste", test_gradcheck_bitlinear_ste);
    run_test("gradcheck_ffn_relu_sq_and_swiglu", test_gradcheck_ffn_relu_sq_and_swiglu);
    run_test("gradcheck_causal_gqa_attention", test_gradcheck_causal_gqa_attention);
    run_test("gradcheck_cross_entropy", test_gradcheck_cross_entropy);
    run_test("qat_training_convergence_parity_and_generation", test_qat_training_convergence_parity_and_generation);
    run_test("benchmark_threadpool_and_avx2_speedup", test_benchmark_threadpool_and_avx2_speedup);
    std::cout << "Passed " << g_passed << " tests.\n";
    return 0;
}
