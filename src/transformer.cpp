#include "bitnet/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace bitnet {

namespace {

BitLinear make_random_bitlinear(std::size_t out_dim, std::size_t in_dim,
                                PackingFormat fmt, std::mt19937_64& rng) {
    const float std_dev = static_cast<float>(1.0 / std::sqrt(static_cast<double>(in_dim)));
    std::normal_distribution<float> dist(0.0f, std_dev);
    std::vector<float> w(out_dim * in_dim);
    for (float& v : w) {
        v = dist(rng);
    }
    BitLinear bl;
    bl.weight = quantize_and_pack(w.data(), out_dim, in_dim, fmt);
    bl.use_pre_norm = false;
    return bl;
}

void softmax_inplace(float* x, std::size_t len) noexcept {
    if (len == 0) {
        return;
    }
    float max_val = x[0];
    for (std::size_t i = 1; i < len; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const float e = std::exp(x[i] - max_val);
        x[i] = e;
        sum += static_cast<double>(e);
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (std::size_t i = 0; i < len; ++i) {
        x[i] *= inv;
    }
}

}

void ModelConfig::validate() const {
    if (vocab_size == 0 || dim == 0 || n_layers == 0 || n_heads == 0 ||
        n_kv_heads == 0 || hidden_dim == 0 || max_seq_len == 0) {
        throw std::invalid_argument("model dimensions must be greater than zero");
    }
    if (dim % n_heads != 0) {
        throw std::invalid_argument("dim must be divisible by n_heads");
    }
    if (n_heads % n_kv_heads != 0) {
        throw std::invalid_argument("n_heads must be divisible by n_kv_heads");
    }
    if (head_dim() % 2 != 0) {
        throw std::invalid_argument("head_dim must be even for RoPE");
    }
}

void KVCache::init(const ModelConfig& cfg) {
    cfg.validate();
    max_seq_len = cfg.max_seq_len;
    n_layers = cfg.n_layers;
    kv_dim = cfg.kv_dim();
    const std::size_t total = n_layers * max_seq_len * kv_dim;
    k.assign(total, 0.0f);
    v.assign(total, 0.0f);
}

void KVCache::clear() noexcept {
    std::fill(k.begin(), k.end(), 0.0f);
    std::fill(v.begin(), v.end(), 0.0f);
}

BitNetModel BitNetModel::create_random(const ModelConfig& cfg, PackingFormat fmt, std::uint64_t seed) {
    cfg.validate();
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> emb_dist(0.0f, 0.05f);

    BitNetModel m;
    m.config = cfg;
    m.format = fmt;
    m.tok_embeddings.resize(static_cast<std::size_t>(cfg.vocab_size) * cfg.dim);
    for (float& v : m.tok_embeddings) {
        v = emb_dist(rng);
    }

    m.layers.resize(cfg.n_layers);
    const std::size_t kv_dim = cfg.kv_dim();
    for (std::size_t l = 0; l < cfg.n_layers; ++l) {
        auto& blk = m.layers[l];
        blk.attn_norm.assign(cfg.dim, 1.0f);
        blk.wq = make_random_bitlinear(cfg.dim, cfg.dim, fmt, rng);
        blk.wk = make_random_bitlinear(kv_dim, cfg.dim, fmt, rng);
        blk.wv = make_random_bitlinear(kv_dim, cfg.dim, fmt, rng);
        blk.wo = make_random_bitlinear(cfg.dim, cfg.dim, fmt, rng);
        blk.ffn_norm.assign(cfg.dim, 1.0f);
        blk.ffn.gate = make_random_bitlinear(cfg.hidden_dim, cfg.dim, fmt, rng);
        blk.ffn.up = make_random_bitlinear(cfg.hidden_dim, cfg.dim, fmt, rng);
        blk.ffn.down = make_random_bitlinear(cfg.dim, cfg.hidden_dim, fmt, rng);
    }

    m.final_norm.assign(cfg.dim, 1.0f);
    m.lm_head = make_random_bitlinear(cfg.vocab_size, cfg.dim, fmt, rng);
    return m;
}

void BitNetModel::forward_token(std::uint32_t token_id, std::size_t pos, KVCache& cache,
                                float* logits_out, KernelMode mode,
                                std::size_t num_threads) const {
    if (token_id >= config.vocab_size) {
        throw std::out_of_range("token_id exceeds vocab_size");
    }
    if (pos >= config.max_seq_len || pos >= cache.max_seq_len) {
        throw std::out_of_range("position exceeds max_seq_len");
    }

    const std::size_t dim = config.dim;
    const std::size_t n_heads = config.n_heads;
    const std::size_t n_kv_heads = config.n_kv_heads;
    const std::size_t head_dim = config.head_dim();
    const std::size_t kv_dim = config.kv_dim();
    const std::size_t kv_group = n_heads / n_kv_heads;
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    std::vector<float> x(tok_embeddings.data() + static_cast<std::size_t>(token_id) * dim,
                         tok_embeddings.data() + static_cast<std::size_t>(token_id + 1) * dim);
    std::vector<float> xb(dim);
    std::vector<float> q(dim);
    std::vector<float> attn_out(dim);
    std::vector<float> proj(dim);
    std::vector<float> scores(pos + 1);

    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& blk = layers[l];
        rms_norm(x.data(), blk.attn_norm.data(), xb.data(), dim, config.norm_eps);

        float* kc = cache.k_ptr(l, pos);
        float* vc = cache.v_ptr(l, pos);
        blk.wq.forward(xb.data(), q.data(), mode, num_threads);
        blk.wk.forward(xb.data(), kc, mode, num_threads);
        blk.wv.forward(xb.data(), vc, mode, num_threads);

        apply_rope(q.data(), n_heads, head_dim, pos, config.rope_theta);
        apply_rope(kc, n_kv_heads, head_dim, pos, config.rope_theta);

        std::fill(attn_out.begin(), attn_out.end(), 0.0f);
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t kvh = h / kv_group;
            const float* qh = q.data() + h * head_dim;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float* kh = cache.k_ptr(l, t) + kvh * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
                scores[t] = static_cast<float>(dot) * attn_scale;
            }
            softmax_inplace(scores.data(), pos + 1);

            float* oh = attn_out.data() + h * head_dim;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float w = scores[t];
                const float* vh = cache.v_ptr(l, t) + kvh * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    oh[d] += w * vh[d];
                }
            }
        }

        blk.wo.forward(attn_out.data(), proj.data(), mode, num_threads);
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] += proj[i];
        }

        rms_norm(x.data(), blk.ffn_norm.data(), xb.data(), dim, config.norm_eps);
        blk.ffn.forward(xb.data(), proj.data(), mode, num_threads);
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] += proj[i];
        }
    }

    (void)kv_dim;
    rms_norm(x.data(), final_norm.data(), xb.data(), dim, config.norm_eps);
    lm_head.forward(xb.data(), logits_out, mode, num_threads);
}

std::vector<float> BitNetModel::forward_sequence(const std::vector<std::uint32_t>& tokens,
                                                 KernelMode mode,
                                                 std::size_t num_threads) const {
    if (tokens.empty()) {
        return {};
    }
    if (tokens.size() > config.max_seq_len) {
        throw std::out_of_range("sequence exceeds max_seq_len");
    }

    const std::size_t seq = tokens.size();
    const std::size_t dim = config.dim;
    const std::size_t n_heads = config.n_heads;
    const std::size_t n_kv_heads = config.n_kv_heads;
    const std::size_t head_dim = config.head_dim();
    const std::size_t kv_dim = config.kv_dim();
    const std::size_t kv_group = n_heads / n_kv_heads;
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    std::vector<float> states(seq * dim);
    for (std::size_t t = 0; t < seq; ++t) {
        const std::uint32_t tid = tokens[t];
        if (tid >= config.vocab_size) {
            throw std::out_of_range("token_id exceeds vocab_size");
        }
        std::copy_n(tok_embeddings.data() + static_cast<std::size_t>(tid) * dim,
                    dim, states.data() + t * dim);
    }

    std::vector<float> norm_buf(seq * dim);
    std::vector<float> q_all(seq * dim);
    std::vector<float> k_all(seq * kv_dim);
    std::vector<float> v_all(seq * kv_dim);
    std::vector<float> attn_all(seq * dim);
    std::vector<float> proj(dim);
    std::vector<float> scores(seq);

    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& blk = layers[l];
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(states.data() + t * dim, blk.attn_norm.data(),
                     norm_buf.data() + t * dim, dim, config.norm_eps);
            float* qt = q_all.data() + t * dim;
            float* kt = k_all.data() + t * kv_dim;
            float* vt = v_all.data() + t * kv_dim;
            blk.wq.forward(norm_buf.data() + t * dim, qt, mode, num_threads);
            blk.wk.forward(norm_buf.data() + t * dim, kt, mode, num_threads);
            blk.wv.forward(norm_buf.data() + t * dim, vt, mode, num_threads);
            apply_rope(qt, n_heads, head_dim, t, config.rope_theta);
            apply_rope(kt, n_kv_heads, head_dim, t, config.rope_theta);
        }

        std::fill(attn_all.begin(), attn_all.end(), 0.0f);
        for (std::size_t t = 0; t < seq; ++t) {
            for (std::size_t h = 0; h < n_heads; ++h) {
                const std::size_t kvh = h / kv_group;
                const float* qh = q_all.data() + t * dim + h * head_dim;
                for (std::size_t s = 0; s <= t; ++s) {
                    const float* kh = k_all.data() + s * kv_dim + kvh * head_dim;
                    double dot = 0.0;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                    }
                    scores[s] = static_cast<float>(dot) * attn_scale;
                }
                softmax_inplace(scores.data(), t + 1);
                float* oh = attn_all.data() + t * dim + h * head_dim;
                for (std::size_t s = 0; s <= t; ++s) {
                    const float w = scores[s];
                    const float* vh = v_all.data() + s * kv_dim + kvh * head_dim;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        oh[d] += w * vh[d];
                    }
                }
            }
        }

        for (std::size_t t = 0; t < seq; ++t) {
            blk.wo.forward(attn_all.data() + t * dim, proj.data(), mode, num_threads);
            float* st = states.data() + t * dim;
            for (std::size_t i = 0; i < dim; ++i) {
                st[i] += proj[i];
            }
            rms_norm(st, blk.ffn_norm.data(), norm_buf.data() + t * dim, dim, config.norm_eps);
            blk.ffn.forward(norm_buf.data() + t * dim, proj.data(), mode, num_threads);
            for (std::size_t i = 0; i < dim; ++i) {
                st[i] += proj[i];
            }
        }
    }

    std::vector<float> logits(seq * config.vocab_size);
    std::vector<float> last_norm(dim);
    for (std::size_t t = 0; t < seq; ++t) {
        rms_norm(states.data() + t * dim, final_norm.data(), last_norm.data(), dim, config.norm_eps);
        lm_head.forward(last_norm.data(), logits.data() + t * config.vocab_size, mode, num_threads);
    }
    return logits;
}

std::size_t BitNetModel::linear_param_count() const noexcept {
    std::size_t total = lm_head.weight.rows * lm_head.weight.cols;
    for (const auto& blk : layers) {
        total += blk.wq.weight.rows * blk.wq.weight.cols;
        total += blk.wk.weight.rows * blk.wk.weight.cols;
        total += blk.wv.weight.rows * blk.wv.weight.cols;
        total += blk.wo.weight.rows * blk.wo.weight.cols;
        total += blk.ffn.gate.weight.rows * blk.ffn.gate.weight.cols;
        total += blk.ffn.up.weight.rows * blk.ffn.up.weight.cols;
        total += blk.ffn.down.weight.rows * blk.ffn.down.weight.cols;
    }
    return total;
}

std::size_t BitNetModel::packed_weight_bytes() const noexcept {
    std::size_t total = lm_head.weight.weight_bytes();
    for (const auto& blk : layers) {
        total += blk.wq.weight.weight_bytes();
        total += blk.wk.weight.weight_bytes();
        total += blk.wv.weight.weight_bytes();
        total += blk.wo.weight.weight_bytes();
        total += blk.ffn.gate.weight.weight_bytes();
        total += blk.ffn.up.weight.weight_bytes();
        total += blk.ffn.down.weight.weight_bytes();
    }
    return total;
}

std::size_t BitNetModel::packed_linear_total_bytes() const noexcept {
    std::size_t total = lm_head.weight.total_bytes();
    for (const auto& blk : layers) {
        total += blk.wq.weight.total_bytes();
        total += blk.wk.weight.total_bytes();
        total += blk.wv.weight.total_bytes();
        total += blk.wo.weight.total_bytes();
        total += blk.ffn.gate.weight.total_bytes();
        total += blk.ffn.up.weight.total_bytes();
        total += blk.ffn.down.weight.total_bytes();
    }
    return total;
}

std::size_t BitNetModel::fp32_linear_bytes() const noexcept {
    return linear_param_count() * sizeof(float);
}

}
