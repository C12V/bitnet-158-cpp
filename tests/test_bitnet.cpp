#include "bitnet/kernels.hpp"
#include "bitnet/layers.hpp"
#include "bitnet/model_io.hpp"
#include "bitnet/packing.hpp"
#include "bitnet/transformer.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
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

void test_gemv_zero_mul_i2s_exact() {
    const auto w = random_floats(96 * 133, 701);
    const auto mat = bitnet::quantize_and_pack(w.data(), 96, 133, bitnet::PackingFormat::I2_S);
    const auto q = random_int8(133, 702);
    std::vector<std::int32_t> ref(96), out(96);
    bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
    bitnet::gemv_zero_mul_raw(mat, q.data(), out.data(), 1);
    require(ref == out, "gemv_zero_mul (I2_S) differs from reference");
}

void test_gemv_zero_mul_base3_exact() {
    const auto w = random_floats(96 * 133, 703);
    const auto mat = bitnet::quantize_and_pack(w.data(), 96, 133, bitnet::PackingFormat::Base3Packed);
    const auto q = random_int8(133, 704);
    std::vector<std::int32_t> ref(96), out(96);
    bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
    bitnet::gemv_zero_mul_raw(mat, q.data(), out.data(), 1);
    require(ref == out, "gemv_zero_mul (Base3Packed) differs from reference");
}

void test_gemv_lut_tl1_i2s_exact() {
    for (std::size_t cols : {4u, 64u, 128u, 13u, 127u, 133u}) {
        const auto w = random_floats(48 * cols, 800 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 48, cols, bitnet::PackingFormat::I2_S);
        const auto q = random_int8(cols, 900 + cols);
        std::vector<std::int32_t> ref(48), out(48);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_lut_tl1_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "gemv_lut_tl1 (I2_S) differs from reference");
    }
}

void test_gemv_lut_tl1_base3_exact() {
    for (std::size_t cols : {1u, 3u, 4u, 5u, 17u, 20u, 39u, 40u, 127u, 128u, 143u}) {
        const auto w = random_floats(48 * cols, 1000 + cols);
        const auto mat = bitnet::quantize_and_pack(w.data(), 48, cols, bitnet::PackingFormat::Base3Packed);
        const auto q = random_int8(cols, 1100 + cols);
        std::vector<std::int32_t> ref(48), out(48);
        bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
        bitnet::gemv_lut_tl1_raw(mat, q.data(), out.data(), 1);
        require(ref == out, "gemv_lut_tl1 (Base3Packed) differs from reference");
    }
}

void test_extreme_activations_no_overflow() {
    constexpr std::size_t rows = 32;
    constexpr std::size_t cols = 200;
    std::vector<std::int8_t> trits(rows * cols, 1);
    std::vector<float> scales(rows, 1.0f);
    for (std::size_t i = 0; i < trits.size(); i += 3) {
        trits[i] = -1;
    }
    const auto mat = bitnet::pack_trits(trits.data(), scales.data(), rows, cols,
                                        bitnet::PackingFormat::Base3Packed);
    std::vector<std::int8_t> q(cols);
    for (std::size_t i = 0; i < cols; ++i) {
        q[i] = (i % 2 == 0) ? std::int8_t(127) : std::int8_t(-127);
    }
    std::vector<std::int32_t> ref(rows), zm(rows), tl1(rows);
    bitnet::gemv_ref_int8_raw(mat, q.data(), ref.data());
    bitnet::gemv_zero_mul_raw(mat, q.data(), zm.data(), 1);
    bitnet::gemv_lut_tl1_raw(mat, q.data(), tl1.data(), 1);
    require(ref == zm && ref == tl1, "extreme INT8 activations caused mismatch/overflow");
}

void test_multithreaded_matches_singlethreaded() {
    const auto w = random_floats(256 * 256, 1212);
    const auto mat_b3 = bitnet::quantize_and_pack(w.data(), 256, 256, bitnet::PackingFormat::Base3Packed);
    const auto mat_i2 = bitnet::convert_packing(mat_b3, bitnet::PackingFormat::I2_S);
    const auto q = random_int8(256, 1213);

    std::vector<std::int32_t> zm1(256), zm4(256), tl1(256), tl4(256);
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm1.data(), 1);
    bitnet::gemv_zero_mul_raw(mat_b3, q.data(), zm4.data(), 4);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl1.data(), 1);
    bitnet::gemv_lut_tl1_raw(mat_i2, q.data(), tl4.data(), 4);
    require(zm1 == zm4, "multithreaded gemv_zero_mul differs from single-thread");
    require(tl1 == tl4, "multithreaded gemv_lut_tl1 differs from single-thread");
}

void test_rmsnorm() {
    const auto x = random_floats(128, 1313, 3.0f);
    std::vector<float> gamma(128, 1.0f);
    std::vector<float> out(128);
    bitnet::rms_norm(x.data(), gamma.data(), out.data(), 128, 1e-5f);
    double sum_sq = 0.0;
    for (float v : out) {
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double rms = std::sqrt(sum_sq / 128.0);
    require(std::abs(rms - 1.0) < 1e-4, "RMSNorm output RMS should be ~1.0");

    const std::vector<float> zeros(32, 0.0f);
    std::vector<float> zout(32);
    bitnet::rms_norm(zeros.data(), nullptr, zout.data(), 32, 1e-5f);
    for (float v : zout) {
        require(std::isfinite(v) && v == 0.0f, "RMSNorm on zeros must remain zero");
    }
}

void test_rope_norm_preservation() {
    constexpr std::size_t n_heads = 4;
    constexpr std::size_t head_dim = 16;
    const auto base = random_floats(n_heads * head_dim, 1414);
    for (std::size_t pos : {0u, 1u, 7u, 42u, 127u}) {
        auto v = base;
        bitnet::apply_rope(v.data(), n_heads, head_dim, pos, 10000.0f);
        for (std::size_t h = 0; h < n_heads; ++h) {
            double n0 = 0.0, n1 = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d) {
                const double a = base[h * head_dim + d];
                const double b = v[h * head_dim + d];
                n0 += a * a;
                n1 += b * b;
            }
            require(std::abs(std::sqrt(n0) - std::sqrt(n1)) < 1e-5,
                    "RoPE failed to preserve head Euclidean norm");
        }
    }
}

void test_rope_relative_position_invariance() {
    constexpr std::size_t head_dim = 32;
    const auto q0 = random_floats(head_dim, 1515);
    const auto k0 = random_floats(head_dim, 1516);

    auto dot_at = [&](std::size_t m, std::size_t n) {
        auto q = q0;
        auto k = k0;
        bitnet::apply_rope(q.data(), 1, head_dim, m, 10000.0f);
        bitnet::apply_rope(k.data(), 1, head_dim, n, 10000.0f);
        double d = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i) {
            d += static_cast<double>(q[i]) * static_cast<double>(k[i]);
        }
        return d;
    };

    const double d1 = dot_at(5, 2);
    const double d2 = dot_at(19, 16);
    const double d3 = dot_at(103, 100);
    require(std::abs(d1 - d2) < 1e-4 && std::abs(d1 - d3) < 1e-4,
            "RoPE inner product must depend only on relative offset");
}

void test_swiglu_reference() {
    constexpr std::size_t dim = 32;
    constexpr std::size_t hidden = 64;
    const auto x = random_floats(dim, 1616);
    bitnet::SwiGLU ffn;
    ffn.gate.weight = bitnet::quantize_and_pack(random_floats(hidden * dim, 1617).data(),
                                                hidden, dim, bitnet::PackingFormat::Base3Packed);
    ffn.up.weight = bitnet::quantize_and_pack(random_floats(hidden * dim, 1618).data(),
                                              hidden, dim, bitnet::PackingFormat::Base3Packed);
    ffn.down.weight = bitnet::quantize_and_pack(random_floats(dim * hidden, 1619).data(),
                                                dim, hidden, bitnet::PackingFormat::Base3Packed);

    std::vector<float> out(dim);
    ffn.forward(x.data(), out.data(), bitnet::KernelMode::LutTL1, 1);

    std::vector<float> g(hidden), u(hidden), ref(dim);
    bitnet::gemv_dispatch(ffn.gate.weight, x.data(), g.data(), bitnet::KernelMode::RefInt8, 1);
    bitnet::gemv_dispatch(ffn.up.weight, x.data(), u.data(), bitnet::KernelMode::RefInt8, 1);
    for (std::size_t i = 0; i < hidden; ++i) {
        g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    }
    bitnet::gemv_dispatch(ffn.down.weight, g.data(), ref.data(), bitnet::KernelMode::RefInt8, 1);

    for (std::size_t i = 0; i < dim; ++i) {
        require(std::abs(out[i] - ref[i]) < 1e-5f, "SwiGLU output differs from reference");
    }
}

void test_kv_cache_matches_full_sequence() {
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 64;
    cfg.dim = 64;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.hidden_dim = 128;
    cfg.max_seq_len = 32;

    const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::Base3Packed, 1717);
    const std::vector<std::uint32_t> tokens = {3, 17, 5, 42, 0, 19, 63, 8};

    const auto full_logits = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 1);

    bitnet::KVCache cache;
    cache.init(cfg);
    std::vector<float> step_logits(cfg.vocab_size);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        model.forward_token(tokens[t], t, cache, step_logits.data(), bitnet::KernelMode::LutTL1, 1);
        for (std::size_t v = 0; v < cfg.vocab_size; ++v) {
            const float diff = std::abs(step_logits[v] - full_logits[t * cfg.vocab_size + v]);
            require(diff < 1e-4f, "KV-cache step output differs from full causal forward");
        }
    }
}

void test_b158_save_load_roundtrip() {
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 48;
    cfg.dim = 32;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.hidden_dim = 80;
    cfg.max_seq_len = 16;

    for (auto fmt : {bitnet::PackingFormat::I2_S, bitnet::PackingFormat::Base3Packed}) {
        const std::string path = (fmt == bitnet::PackingFormat::I2_S)
            ? "/tmp/test_bitnet_i2s.b158"
            : "/tmp/test_bitnet_b3.b158";
        const auto model = bitnet::BitNetModel::create_random(cfg, fmt, 1818);
        bitnet::save_model(model, path);
        const auto loaded = bitnet::load_model(path);
        std::remove(path.c_str());

        const std::vector<std::uint32_t> tokens = {1, 7, 13, 29};
        const auto a = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 1);
        const auto b = loaded.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 1);
        require(a == b, "reloaded .b158 model logits differ");
    }
}

void test_b158_corrupted_rejected() {
    const std::string path = "/tmp/test_bitnet_bad.b158";
    bitnet::ModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.hidden_dim = 32;
    cfg.max_seq_len = 8;

    const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::Base3Packed, 1919);
    bitnet::save_model(model, path);

    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(16);
    const char bad = static_cast<char>(0xFE);
    f.write(&bad, 1);
    f.close();

    bool threw = false;
    try {
        (void)bitnet::load_model(path);
    } catch (const std::exception&) {
        threw = true;
    }
    std::remove(path.c_str());
    require(threw, "corrupted .b158 file must be rejected");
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

    const auto model = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::Base3Packed, 2026);
    const std::vector<std::uint32_t> tokens = {4, 12, 33, 7, 50};
    const auto a = model.forward_sequence(tokens, bitnet::KernelMode::ZeroMul, 1);
    const auto b = model.forward_sequence(tokens, bitnet::KernelMode::LutTL1, 2);
    const auto c = model.forward_sequence(tokens, bitnet::KernelMode::RefInt8, 1);
    require(a == b && b == c, "ZeroMul, LutTL1, and RefInt8 must produce identical Transformer logits");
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
    run_test("gemv_zero_mul_i2s_exact", test_gemv_zero_mul_i2s_exact);
    run_test("gemv_zero_mul_base3_exact", test_gemv_zero_mul_base3_exact);
    run_test("gemv_lut_tl1_i2s_exact", test_gemv_lut_tl1_i2s_exact);
    run_test("gemv_lut_tl1_base3_exact", test_gemv_lut_tl1_base3_exact);
    run_test("extreme_activations_no_overflow", test_extreme_activations_no_overflow);
    run_test("multithreaded_matches_singlethreaded", test_multithreaded_matches_singlethreaded);
    run_test("rmsnorm", test_rmsnorm);
    run_test("rope_norm_preservation", test_rope_norm_preservation);
    run_test("rope_relative_position_invariance", test_rope_relative_position_invariance);
    run_test("swiglu_reference", test_swiglu_reference);
    run_test("kv_cache_matches_full_sequence", test_kv_cache_matches_full_sequence);
    run_test("b158_save_load_roundtrip", test_b158_save_load_roundtrip);
    run_test("b158_corrupted_rejected", test_b158_corrupted_rejected);
    run_test("full_transformer_kernel_equivalence", test_full_transformer_kernel_equivalence);
    std::cout << "Passed " << g_passed << " tests.\n";
    return 0;
}
