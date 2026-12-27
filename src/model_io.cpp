#include "bitnet/model_io.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace bitnet {

namespace {

inline constexpr std::uint32_t kMagic = 0x38353142u;
inline constexpr std::uint32_t kFormatVersion = 2u;

class Checksum {
public:
    void feed(const void* data, std::size_t len) noexcept {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < len; ++i) {
            hash_ ^= p[i];
            hash_ *= 1099511628211ULL;
        }
    }
    std::uint64_t value() const noexcept { return hash_; }

private:
    std::uint64_t hash_ = 14695981039346656037ULL;
};

template <typename T>
void write_pod(std::ostream& out, Checksum& cs, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
    if (!out) {
        throw std::runtime_error("failed to write model stream");
    }
    cs.feed(&v, sizeof(T));
}

template <typename T>
void write_vec(std::ostream& out, Checksum& cs, const std::vector<T>& v) {
    if (v.empty()) {
        return;
    }
    const std::size_t bytes = v.size() * sizeof(T);
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(bytes));
    if (!out) {
        throw std::runtime_error("failed to write tensor payload");
    }
    cs.feed(v.data(), bytes);
}

template <typename T>
T read_pod(std::istream& in, Checksum& cs) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) {
        throw std::runtime_error("unexpected end of model stream");
    }
    cs.feed(&v, sizeof(T));
    return v;
}

template <typename T>
void read_vec(std::istream& in, Checksum& cs, std::vector<T>& v, std::size_t count) {
    v.resize(count);
    if (count == 0) {
        return;
    }
    const std::size_t bytes = count * sizeof(T);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("unexpected end of tensor payload");
    }
    cs.feed(v.data(), bytes);
}

void check_finite_vec(const std::vector<float>& v, const char* name) {
    for (float f : v) {
        if (!std::isfinite(f)) {
            throw std::runtime_error(std::string("non-finite float in ") + name);
        }
    }
}

void write_bitlinear(std::ostream& out, Checksum& cs, const BitLinear& bl) {
    const std::uint64_t rows = static_cast<std::uint64_t>(bl.weight.rows);
    const std::uint64_t cols = static_cast<std::uint64_t>(bl.weight.cols);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(bl.weight.row_bytes);
    const std::uint8_t fmt = static_cast<std::uint8_t>(bl.weight.format);
    const std::uint8_t pre = bl.use_pre_norm ? 1u : 0u;
    write_pod(out, cs, rows);
    write_pod(out, cs, cols);
    write_pod(out, cs, row_bytes);
    write_pod(out, cs, fmt);
    write_pod(out, cs, pre);
    write_pod(out, cs, bl.norm_eps);
    write_vec(out, cs, bl.weight.data);
    write_vec(out, cs, bl.weight.row_scales);
    if (pre) {
        write_vec(out, cs, bl.pre_norm_gamma);
    }
}

BitLinear read_bitlinear(std::istream& in, Checksum& cs,
                         std::size_t expected_rows, std::size_t expected_cols,
                         PackingFormat expected_fmt, bool expected_pre_norm) {
    const std::uint64_t rows = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t cols = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t row_bytes = read_pod<std::uint64_t>(in, cs);
    const std::uint8_t fmt_raw = read_pod<std::uint8_t>(in, cs);
    const std::uint8_t pre = read_pod<std::uint8_t>(in, cs);
    const float eps = read_pod<float>(in, cs);

    if (fmt_raw > 1u || pre > 1u || rows == 0 || cols == 0) {
        throw std::runtime_error("corrupted BitLinear header");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::runtime_error("invalid BitLinear norm_eps");
    }
    if (rows != expected_rows || cols != expected_cols) {
        throw std::runtime_error("BitLinear shape mismatch against model config");
    }
    const auto fmt = static_cast<PackingFormat>(fmt_raw);
    if (fmt != expected_fmt) {
        throw std::runtime_error("BitLinear packing format mismatch");
    }
    if ((pre != 0) != expected_pre_norm) {
        throw std::runtime_error("BitLinear SubLN flag mismatch against model config");
    }
    if (row_bytes != packed_row_bytes(fmt, static_cast<std::size_t>(cols))) {
        throw std::runtime_error("corrupted BitLinear row stride");
    }

    BitLinear bl;
    bl.weight.rows = static_cast<std::size_t>(rows);
    bl.weight.cols = static_cast<std::size_t>(cols);
    bl.weight.row_bytes = static_cast<std::size_t>(row_bytes);
    bl.weight.format = fmt;
    bl.use_pre_norm = (pre != 0);
    bl.norm_eps = eps;

    read_vec(in, cs, bl.weight.data, bl.weight.rows * bl.weight.row_bytes);
    read_vec(in, cs, bl.weight.row_scales, bl.weight.rows);
    validate_packed_matrix(bl.weight, expected_rows, expected_cols);

    if (pre) {
        read_vec(in, cs, bl.pre_norm_gamma, bl.weight.cols);
        check_finite_vec(bl.pre_norm_gamma, "pre_norm_gamma");
    }
    return bl;
}

}

void save_model(const BitNetModel& model, const std::string& path) {
    model.config.validate();
    const auto& cfg = model.config;
    const std::size_t kv_dim = cfg.kv_dim();
    if (model.tok_embeddings.size() != static_cast<std::size_t>(cfg.vocab_size) * cfg.dim ||
        model.layers.size() != cfg.n_layers ||
        model.final_norm.size() != cfg.dim) {
        throw std::invalid_argument("model tensor sizes do not match config");
    }
    for (const auto& blk : model.layers) {
        validate_packed_matrix(blk.wq.weight, cfg.dim, cfg.dim);
        validate_packed_matrix(blk.wk.weight, kv_dim, cfg.dim);
        validate_packed_matrix(blk.wv.weight, kv_dim, cfg.dim);
        validate_packed_matrix(blk.wo.weight, cfg.dim, cfg.dim);
        validate_packed_matrix(blk.ffn.gate.weight, cfg.hidden_dim, cfg.dim);
        validate_packed_matrix(blk.ffn.up.weight, cfg.hidden_dim, cfg.dim);
        validate_packed_matrix(blk.ffn.down.weight, cfg.dim, cfg.hidden_dim);
    }
    validate_packed_matrix(model.lm_head.weight, cfg.vocab_size, cfg.dim);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open model output: " + path);
    }

    Checksum cs;
    write_pod(out, cs, kMagic);
    write_pod(out, cs, kFormatVersion);
    write_pod(out, cs, static_cast<std::uint8_t>(model.format));
    write_pod(out, cs, static_cast<std::uint8_t>(cfg.ffn_activation));
    write_pod(out, cs, static_cast<std::uint8_t>(cfg.use_subln ? 1u : 0u));
    write_pod(out, cs, cfg.vocab_size);
    write_pod(out, cs, cfg.dim);
    write_pod(out, cs, cfg.n_layers);
    write_pod(out, cs, cfg.n_heads);
    write_pod(out, cs, cfg.n_kv_heads);
    write_pod(out, cs, cfg.hidden_dim);
    write_pod(out, cs, cfg.max_seq_len);
    write_pod(out, cs, cfg.rope_theta);
    write_pod(out, cs, cfg.norm_eps);

    write_vec(out, cs, model.tok_embeddings);
    for (const auto& blk : model.layers) {
        write_vec(out, cs, blk.attn_norm);
        write_bitlinear(out, cs, blk.wq);
        write_bitlinear(out, cs, blk.wk);
        write_bitlinear(out, cs, blk.wv);
        write_bitlinear(out, cs, blk.wo);
        write_vec(out, cs, blk.ffn_norm);
        write_bitlinear(out, cs, blk.ffn.gate);
        write_bitlinear(out, cs, blk.ffn.up);
        write_bitlinear(out, cs, blk.ffn.down);
    }
    write_vec(out, cs, model.final_norm);
    write_bitlinear(out, cs, model.lm_head);

    const std::uint64_t digest = cs.value();
    out.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
    if (!out) {
        throw std::runtime_error("failed to write model checksum");
    }
}

BitNetModel load_model(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open model file: " + path);
    }

    Checksum cs;
    if (read_pod<std::uint32_t>(in, cs) != kMagic) {
        throw std::runtime_error("invalid .b158 magic header");
    }
    if (read_pod<std::uint32_t>(in, cs) != kFormatVersion) {
        throw std::runtime_error("unsupported .b158 format version");
    }
    const std::uint8_t fmt_raw = read_pod<std::uint8_t>(in, cs);
    const std::uint8_t act_raw = read_pod<std::uint8_t>(in, cs);
    const std::uint8_t subln_raw = read_pod<std::uint8_t>(in, cs);
    if (fmt_raw > 1u) {
        throw std::runtime_error("invalid .b158 packing format");
    }
    if (act_raw > 1u) {
        throw std::runtime_error("invalid .b158 ffn activation");
    }
    if (subln_raw > 1u) {
        throw std::runtime_error("invalid .b158 subln flag");
    }

    BitNetModel m;
    m.format = static_cast<PackingFormat>(fmt_raw);
    m.config.ffn_activation = static_cast<FfnActivation>(act_raw);
    m.config.use_subln = (subln_raw != 0u);
    m.config.vocab_size = read_pod<std::uint32_t>(in, cs);
    m.config.dim = read_pod<std::uint32_t>(in, cs);
    m.config.n_layers = read_pod<std::uint32_t>(in, cs);
    m.config.n_heads = read_pod<std::uint32_t>(in, cs);
    m.config.n_kv_heads = read_pod<std::uint32_t>(in, cs);
    m.config.hidden_dim = read_pod<std::uint32_t>(in, cs);
    m.config.max_seq_len = read_pod<std::uint32_t>(in, cs);
    m.config.rope_theta = read_pod<float>(in, cs);
    m.config.norm_eps = read_pod<float>(in, cs);
    m.config.validate();

    const std::size_t dim = m.config.dim;
    const std::size_t kv_dim = m.config.kv_dim();
    const std::size_t hidden = m.config.hidden_dim;
    const std::size_t vocab = m.config.vocab_size;
    const bool subln = m.config.use_subln;

    read_vec(in, cs, m.tok_embeddings, vocab * dim);
    check_finite_vec(m.tok_embeddings, "tok_embeddings");

    m.layers.resize(m.config.n_layers);
    for (std::size_t l = 0; l < m.config.n_layers; ++l) {
        auto& blk = m.layers[l];
        read_vec(in, cs, blk.attn_norm, dim);
        check_finite_vec(blk.attn_norm, "attn_norm");
        blk.wq = read_bitlinear(in, cs, dim, dim, m.format, false);
        blk.wk = read_bitlinear(in, cs, kv_dim, dim, m.format, false);
        blk.wv = read_bitlinear(in, cs, kv_dim, dim, m.format, false);
        blk.wo = read_bitlinear(in, cs, dim, dim, m.format, subln);
        read_vec(in, cs, blk.ffn_norm, dim);
        check_finite_vec(blk.ffn_norm, "ffn_norm");
        blk.ffn.gate = read_bitlinear(in, cs, hidden, dim, m.format, false);
        blk.ffn.up = read_bitlinear(in, cs, hidden, dim, m.format, false);
        blk.ffn.down = read_bitlinear(in, cs, dim, hidden, m.format, subln);
    }
    read_vec(in, cs, m.final_norm, dim);
    check_finite_vec(m.final_norm, "final_norm");
    m.lm_head = read_bitlinear(in, cs, vocab, dim, m.format, false);

    std::uint64_t stored_digest = 0;
    in.read(reinterpret_cast<char*>(&stored_digest), sizeof(stored_digest));
    if (!in || stored_digest != cs.value()) {
        throw std::runtime_error(".b158 checksum mismatch");
    }
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected trailing bytes in .b158 file");
    }

    m.init_rope();
    return m;
}

}
