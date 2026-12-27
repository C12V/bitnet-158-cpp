#include "bitnet/kernels.hpp"
#include "bitnet/model_io.hpp"
#include "bitnet/packing.hpp"
#include "bitnet/transformer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string get_opt(int argc, char** argv, const std::string& flag, const std::string& fallback) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (argv[i] == flag) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bitnet::PackingFormat parse_format(const std::string& s) {
    if (s == "i2s" || s == "I2_S") {
        return bitnet::PackingFormat::I2_S;
    }
    if (s == "base3" || s == "Base3Packed") {
        return bitnet::PackingFormat::Base3Packed;
    }
    throw std::invalid_argument("unknown format: " + s);
}

bitnet::KernelMode parse_kernel(const std::string& s) {
    if (s == "zero_mul") {
        return bitnet::KernelMode::ZeroMul;
    }
    if (s == "tl1") {
        return bitnet::KernelMode::LutTL1;
    }
    if (s == "ref") {
        return bitnet::KernelMode::RefInt8;
    }
    throw std::invalid_argument("unknown kernel: " + s);
}

std::vector<std::uint32_t> parse_tokens(const std::string& s) {
    std::vector<std::uint32_t> tokens;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            tokens.push_back(static_cast<std::uint32_t>(std::stoul(tok)));
        }
    }
    return tokens;
}

double max_relative_error(const std::vector<float>& ref, const std::vector<float>& est) {
    double max_rel = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double denom = std::max(1e-6, std::abs(static_cast<double>(ref[i])));
        const double err = std::abs(static_cast<double>(est[i]) - static_cast<double>(ref[i])) / denom;
        if (err > max_rel) {
            max_rel = err;
        }
    }
    return max_rel;
}

double l2_relative_error(const std::vector<float>& ref, const std::vector<float>& est) {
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

int cmd_bench(int argc, char** argv) {
    bitnet::ModelConfig cfg;
    cfg.dim = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--dim", "512")));
    cfg.hidden_dim = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--hidden", "1408")));
    cfg.n_heads = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--heads", "8")));
    cfg.n_kv_heads = cfg.n_heads;
    cfg.n_layers = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--layers", "2")));
    cfg.vocab_size = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--vocab", "512")));
    cfg.max_seq_len = 128;
    const std::size_t n_tokens = std::stoull(get_opt(argc, argv, "--tokens", "32"));
    const std::size_t threads = std::stoull(get_opt(argc, argv, "--threads", "1"));
    const auto fmt = parse_format(get_opt(argc, argv, "--format", "base3"));
    const auto kernel = parse_kernel(get_opt(argc, argv, "--kernel", "tl1"));
    const std::uint64_t seed = std::stoull(get_opt(argc, argv, "--seed", "42"));

    const auto model_i2s = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::I2_S, seed);
    const auto model_b3 = bitnet::BitNetModel::create_random(cfg, bitnet::PackingFormat::Base3Packed, seed);
    const auto& model = (fmt == bitnet::PackingFormat::I2_S) ? model_i2s : model_b3;

    std::mt19937_64 rng(seed + 7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> test_x(cfg.dim);
    for (float& v : test_x) {
        v = nd(rng);
    }

    const auto& sample_w = model.layers[0].ffn.gate.weight;
    std::vector<float> out_fp32(sample_w.rows);
    std::vector<float> out_zm(sample_w.rows);
    std::vector<float> out_tl1(sample_w.rows);
    bitnet::gemv_fp32_ternary_ref(sample_w, test_x.data(), out_fp32.data());
    bitnet::gemv_dispatch(sample_w, test_x.data(), out_zm.data(), bitnet::KernelMode::ZeroMul, threads);
    bitnet::gemv_dispatch(sample_w, test_x.data(), out_tl1.data(), bitnet::KernelMode::LutTL1, threads);

    bitnet::KVCache cache;
    cache.init(cfg);
    std::vector<float> logits(cfg.vocab_size);
    const std::size_t run_tokens = std::min<std::size_t>(n_tokens, cfg.max_seq_len);

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < run_tokens; ++t) {
        const std::uint32_t tok = static_cast<std::uint32_t>((t * 17 + 3) % cfg.vocab_size);
        model.forward_token(tok, t, cache, logits.data(), kernel, threads);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double tps = static_cast<double>(run_tokens) / elapsed_s;
    const double ops_per_token = 2.0 * static_cast<double>(model.linear_param_count());
    const double gops = (ops_per_token * tps) / 1e9;

    const double fp32_mib = static_cast<double>(model_i2s.fp32_linear_bytes()) / (1024.0 * 1024.0);
    const double i2s_mib = static_cast<double>(model_i2s.packed_linear_total_bytes()) / (1024.0 * 1024.0);
    const double b3_mib = static_cast<double>(model_b3.packed_linear_total_bytes()) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "BitNet b1.58 benchmark\n";
    std::cout << "  config:              dim=" << cfg.dim << " hidden=" << cfg.hidden_dim
              << " heads=" << cfg.n_heads << " layers=" << cfg.n_layers
              << " vocab=" << cfg.vocab_size << "\n";
    std::cout << "  runtime:             format="
              << (fmt == bitnet::PackingFormat::I2_S ? "I2_S" : "Base3Packed")
              << " kernel="
              << (kernel == bitnet::KernelMode::LutTL1 ? "tl1" :
                  (kernel == bitnet::KernelMode::ZeroMul ? "zero_mul" : "ref"))
              << " threads=" << threads << "\n";
    std::cout << "  linear params:       " << model.linear_param_count() << "\n";
    std::cout << "  FP32 linear RAM:     " << fp32_mib << " MiB (32.00 bits/w)\n";
    std::cout << "  I2_S linear RAM:     " << i2s_mib << " MiB ("
              << (fp32_mib / i2s_mib) << "x vs FP32, "
              << (static_cast<double>(model_i2s.packed_weight_bytes()) * 8.0 / model_i2s.linear_param_count())
              << " bits/w)\n";
    std::cout << "  Base3 linear RAM:    " << b3_mib << " MiB ("
              << (fp32_mib / b3_mib) << "x vs FP32, "
              << (static_cast<double>(model_b3.packed_weight_bytes()) * 8.0 / model_b3.linear_param_count())
              << " bits/w)\n";
    std::cout << "  throughput:          " << tps << " tokens/s (" << gops << " effective GOPS)\n";
    std::cout << "  elapsed (" << run_tokens << " tok):    " << (elapsed_s * 1000.0) << " ms\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  max rel err zm/fp32: " << max_relative_error(out_fp32, out_zm) << "\n";
    std::cout << "  max rel err tl1/fp32:" << " " << max_relative_error(out_fp32, out_tl1) << "\n";
    std::cout << "  l2 rel err zm/fp32:  " << l2_relative_error(out_fp32, out_zm) << "\n";
    std::cout << "  l2 rel err tl1/fp32: " << l2_relative_error(out_fp32, out_tl1) << "\n";
    std::cout << "  max rel err tl1/zm:  " << max_relative_error(out_zm, out_tl1) << "\n";
    return 0;
}

int cmd_quantize(int argc, char** argv) {
    const std::string output = get_opt(argc, argv, "--output", "");
    if (output.empty()) {
        std::cerr << "usage: bitnet quantize --output <model.b158> [--dim 256] [--hidden 704] "
                  << "[--heads 4] [--layers 2] [--vocab 512] [--format base3|i2s] [--seed 42]\n";
        return 1;
    }

    bitnet::ModelConfig cfg;
    cfg.dim = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--dim", "256")));
    cfg.hidden_dim = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--hidden", "704")));
    cfg.n_heads = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--heads", "4")));
    cfg.n_kv_heads = cfg.n_heads;
    cfg.n_layers = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--layers", "2")));
    cfg.vocab_size = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--vocab", "512")));
    cfg.max_seq_len = static_cast<std::uint32_t>(std::stoul(get_opt(argc, argv, "--seq", "128")));
    const auto fmt = parse_format(get_opt(argc, argv, "--format", "base3"));
    const std::uint64_t seed = std::stoull(get_opt(argc, argv, "--seed", "42"));

    const auto model = bitnet::BitNetModel::create_random(cfg, fmt, seed);
    bitnet::save_model(model, output);

    const double fp32_kib = static_cast<double>(model.fp32_linear_bytes()) / 1024.0;
    const double packed_kib = static_cast<double>(model.packed_linear_total_bytes()) / 1024.0;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "saved model: " << output << " (format="
              << (fmt == bitnet::PackingFormat::I2_S ? "I2_S" : "Base3Packed")
              << ", fp32=" << fp32_kib << " KiB, packed=" << packed_kib
              << " KiB, ratio=" << (fp32_kib / packed_kib) << "x)\n";
    return 0;
}

int cmd_forward(int argc, char** argv) {
    const std::string model_path = get_opt(argc, argv, "--model", "");
    const std::string tok_str = get_opt(argc, argv, "--tokens", "1,5,12,3");
    if (model_path.empty()) {
        std::cerr << "usage: bitnet forward --model <model.b158> [--tokens \"1,5,12,3\"] "
                  << "[--kernel zero_mul|tl1] [--threads 1] [--topk 5]\n";
        return 1;
    }

    const auto kernel = parse_kernel(get_opt(argc, argv, "--kernel", "tl1"));
    const std::size_t threads = std::stoull(get_opt(argc, argv, "--threads", "1"));
    const std::size_t topk = std::stoull(get_opt(argc, argv, "--topk", "5"));
    const auto tokens = parse_tokens(tok_str);
    if (tokens.empty()) {
        std::cerr << "no input tokens provided\n";
        return 1;
    }

    const auto model = bitnet::load_model(model_path);
    bitnet::KVCache cache;
    cache.init(model.config);
    std::vector<float> logits(model.config.vocab_size);

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        model.forward_token(tokens[i], i, cache, logits.data(), kernel, threads);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::pair<float, std::uint32_t>> ranked(model.config.vocab_size);
    for (std::uint32_t i = 0; i < model.config.vocab_size; ++i) {
        ranked[i] = {logits[i], i};
    }
    const std::size_t k = std::min(topk, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(k), ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "forward " << tokens.size() << " tokens in " << ms << " ms\n";
    for (std::size_t i = 0; i < k; ++i) {
        std::cout << (i + 1) << "\ttoken=" << ranked[i].second
                  << "\tlogit=" << ranked[i].first << "\n";
    }
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: bitnet <bench|quantize|forward> [options]\n";
        return 1;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "bench") {
            return cmd_bench(argc, argv);
        }
        if (cmd == "quantize") {
            return cmd_quantize(argc, argv);
        }
        if (cmd == "forward") {
            return cmd_forward(argc, argv);
        }
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
