#include "bitnet/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace bitnet {

namespace {

BitLinear make_random_bitlinear(std::size_t out_dim, std::size_t in_dim,
                                PackingFormat fmt, std::mt19937_64& rng,
                                bool use_pre_norm, float norm_eps) {
    const float std_dev = static_cast<float>(1.0 / std::sqrt(static_cast<double>(in_dim)));
    std::normal_distribution<float> dist(0.0f, std_dev);
    std::vector<float> w(out_dim * in_dim);
    for (float& v : w) {
        v = dist(rng);
    }
    BitLinear bl;
    bl.weight = quantize_and_pack(w.data(), out_dim, in_dim, fmt);
    bl.norm_eps = norm_eps;
    bl.use_pre_norm = use_pre_norm;
    if (use_pre_norm) {
        bl.pre_norm_gamma.assign(in_dim, 1.0f);
    }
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
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        throw std::invalid_argument("rope_theta must be positive and finite");
    }
    if (!std::isfinite(norm_eps) || norm_eps <= 0.0f) {
        throw std::invalid_argument("norm_eps must be positive and finite");
    }
    if (ffn_activation != FfnActivation::SwiGLU && ffn_activation != FfnActivation::ReluSquared) {
        throw std::invalid_argument("invalid FfnActivation value");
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

void InferenceScratch::init(const ModelConfig& cfg) {
    cfg.validate();
    const std::size_t dim = cfg.dim;
    const std::size_t hidden = cfg.hidden_dim;
    const std::size_t max_rows = std::max<std::size_t>({cfg.vocab_size, dim, hidden});
    const std::size_t max_cols = std::max<std::size_t>(dim, hidden);

    x.assign(dim, 0.0f);
    xb.assign(dim, 0.0f);
    q.assign(dim, 0.0f);
    attn_out.assign(dim, 0.0f);
    proj.assign(dim, 0.0f);
    scores.assign(cfg.max_seq_len, 0.0f);
    ffn_g.assign(hidden, 0.0f);
    ffn_u.assign(hidden, 0.0f);
    norm_tmp.assign(max_cols, 0.0f);
    kernel.reserve_for(max_rows, max_cols);
}

void BitNetModel::init_rope() {
    config.validate();
    rope_table.init(config.max_seq_len, config.head_dim(), config.rope_theta);
}

BitNetModel BitNetModel::create_random(const ModelConfig& cfg, PackingFormat fmt, std::uint64_t seed) {
    cfg.validate();
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> emb_dist(0.0f, 0.05f);

    BitNetModel m;
    m.config = cfg;
    m.format = fmt;
    m.init_rope();
    m.tok_embeddings.resize(static_cast<std::size_t>(cfg.vocab_size) * cfg.dim);
    for (float& v : m.tok_embeddings) {
        v = emb_dist(rng);
    }

    m.layers.resize(cfg.n_layers);
    const std::size_t kv_dim = cfg.kv_dim();
    for (std::size_t l = 0; l < cfg.n_layers; ++l) {
        auto& blk = m.layers[l];
        blk.attn_norm.assign(cfg.dim, 1.0f);
        blk.wq = make_random_bitlinear(cfg.dim, cfg.dim, fmt, rng, false, cfg.norm_eps);
        blk.wk = make_random_bitlinear(kv_dim, cfg.dim, fmt, rng, false, cfg.norm_eps);
        blk.wv = make_random_bitlinear(kv_dim, cfg.dim, fmt, rng, false, cfg.norm_eps);
        blk.wo = make_random_bitlinear(cfg.dim, cfg.dim, fmt, rng, cfg.use_subln, cfg.norm_eps);
        blk.ffn_norm.assign(cfg.dim, 1.0f);
        blk.ffn.gate = make_random_bitlinear(cfg.hidden_dim, cfg.dim, fmt, rng, false, cfg.norm_eps);
        blk.ffn.up = make_random_bitlinear(cfg.hidden_dim, cfg.dim, fmt, rng, false, cfg.norm_eps);
        blk.ffn.down = make_random_bitlinear(cfg.dim, cfg.hidden_dim, fmt, rng, cfg.use_subln, cfg.norm_eps);
    }

    m.final_norm.assign(cfg.dim, 1.0f);
    m.lm_head = make_random_bitlinear(cfg.vocab_size, cfg.dim, fmt, rng, false, cfg.norm_eps);
    return m;
}

void BitNetModel::forward_token(std::uint32_t token_id, std::size_t pos, KVCache& cache,
                                InferenceScratch& scratch, float* logits_out,
                                KernelMode mode, std::size_t num_threads,
                                ThreadPool* pool) const {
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
    const std::size_t kv_group = n_heads / n_kv_heads;
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    std::copy_n(tok_embeddings.data() + static_cast<std::size_t>(token_id) * dim,
                dim, scratch.x.data());

    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& blk = layers[l];
        rms_norm(scratch.x.data(), blk.attn_norm.data(), scratch.xb.data(), dim, config.norm_eps);

        float* kc = cache.k_ptr(l, pos);
        float* vc = cache.v_ptr(l, pos);
        blk.wq.forward(scratch.xb.data(), scratch.q.data(), mode, num_threads,
                       pool, &scratch.kernel, scratch.norm_tmp.data());
        blk.wk.forward(scratch.xb.data(), kc, mode, num_threads,
                       pool, &scratch.kernel, scratch.norm_tmp.data());
        blk.wv.forward(scratch.xb.data(), vc, mode, num_threads,
                       pool, &scratch.kernel, scratch.norm_tmp.data());

        apply_rope_cached(scratch.q.data(), n_heads, head_dim, pos, rope_table);
        apply_rope_cached(kc, n_kv_heads, head_dim, pos, rope_table);

        std::fill_n(scratch.attn_out.data(), dim, 0.0f);
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t kvh = h / kv_group;
            const float* qh = scratch.q.data() + h * head_dim;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float* kh = cache.k_ptr(l, t) + kvh * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
                scratch.scores[t] = static_cast<float>(dot) * attn_scale;
            }
            softmax_inplace(scratch.scores.data(), pos + 1);

            float* oh = scratch.attn_out.data() + h * head_dim;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float w = scratch.scores[t];
                const float* vh = cache.v_ptr(l, t) + kvh * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    oh[d] += w * vh[d];
                }
            }
        }

        blk.wo.forward(scratch.attn_out.data(), scratch.proj.data(), mode, num_threads,
                       pool, &scratch.kernel, scratch.norm_tmp.data());
        for (std::size_t i = 0; i < dim; ++i) {
            scratch.x[i] += scratch.proj[i];
        }

        rms_norm(scratch.x.data(), blk.ffn_norm.data(), scratch.xb.data(), dim, config.norm_eps);
        blk.ffn.forward(scratch.xb.data(), scratch.proj.data(), config.ffn_activation,
                        mode, num_threads, pool, &scratch.kernel,
                        scratch.ffn_g.data(), scratch.ffn_u.data(), scratch.norm_tmp.data());
        for (std::size_t i = 0; i < dim; ++i) {
            scratch.x[i] += scratch.proj[i];
        }
    }

    rms_norm(scratch.x.data(), final_norm.data(), scratch.xb.data(), dim, config.norm_eps);
    lm_head.forward(scratch.xb.data(), logits_out, mode, num_threads,
                    pool, &scratch.kernel, scratch.norm_tmp.data());
}

void BitNetModel::forward_token(std::uint32_t token_id, std::size_t pos, KVCache& cache,
                                float* logits_out, KernelMode mode,
                                std::size_t num_threads, ThreadPool* pool) const {
    InferenceScratch scratch;
    scratch.init(config);
    forward_token(token_id, pos, cache, scratch, logits_out, mode, num_threads, pool);
}

std::vector<float> BitNetModel::forward_sequence(const std::vector<std::uint32_t>& tokens,
                                                 KernelMode mode,
                                                 std::size_t num_threads,
                                                 ThreadPool* pool) const {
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

    InferenceScratch scratch;
    scratch.init(config);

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

    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& blk = layers[l];
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(states.data() + t * dim, blk.attn_norm.data(),
                     norm_buf.data() + t * dim, dim, config.norm_eps);
            float* qt = q_all.data() + t * dim;
            float* kt = k_all.data() + t * kv_dim;
            float* vt = v_all.data() + t * kv_dim;
            blk.wq.forward(norm_buf.data() + t * dim, qt, mode, num_threads,
                           pool, &scratch.kernel, scratch.norm_tmp.data());
            blk.wk.forward(norm_buf.data() + t * dim, kt, mode, num_threads,
                           pool, &scratch.kernel, scratch.norm_tmp.data());
            blk.wv.forward(norm_buf.data() + t * dim, vt, mode, num_threads,
                           pool, &scratch.kernel, scratch.norm_tmp.data());
            apply_rope_cached(qt, n_heads, head_dim, t, rope_table);
            apply_rope_cached(kt, n_kv_heads, head_dim, t, rope_table);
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
                    scratch.scores[s] = static_cast<float>(dot) * attn_scale;
                }
                softmax_inplace(scratch.scores.data(), t + 1);
                float* oh = attn_all.data() + t * dim + h * head_dim;
                for (std::size_t s = 0; s <= t; ++s) {
                    const float w = scratch.scores[s];
                    const float* vh = v_all.data() + s * kv_dim + kvh * head_dim;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        oh[d] += w * vh[d];
                    }
                }
            }
        }

        for (std::size_t t = 0; t < seq; ++t) {
            blk.wo.forward(attn_all.data() + t * dim, scratch.proj.data(), mode, num_threads,
                           pool, &scratch.kernel, scratch.norm_tmp.data());
            float* st = states.data() + t * dim;
            for (std::size_t i = 0; i < dim; ++i) {
                st[i] += scratch.proj[i];
            }
            rms_norm(st, blk.ffn_norm.data(), norm_buf.data() + t * dim, dim, config.norm_eps);
            blk.ffn.forward(norm_buf.data() + t * dim, scratch.proj.data(), config.ffn_activation,
                            mode, num_threads, pool, &scratch.kernel,
                            scratch.ffn_g.data(), scratch.ffn_u.data(), scratch.norm_tmp.data());
            for (std::size_t i = 0; i < dim; ++i) {
                st[i] += scratch.proj[i];
            }
        }
    }

    std::vector<float> logits(seq * config.vocab_size);
    for (std::size_t t = 0; t < seq; ++t) {
        rms_norm(states.data() + t * dim, final_norm.data(), scratch.xb.data(), dim, config.norm_eps);
        lm_head.forward(scratch.xb.data(), logits.data() + t * config.vocab_size,
                        mode, num_threads, pool, &scratch.kernel, scratch.norm_tmp.data());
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

std::uint32_t sample_next_token(const float* logits, std::size_t vocab_size,
                                float temperature, std::size_t top_k, float top_p,
                                std::mt19937_64& rng) {
    if (vocab_size == 0) {
        throw std::invalid_argument("empty vocabulary for sampling");
    }
    if (temperature <= 0.0f) {
        std::uint32_t best = 0;
        float best_val = logits[0];
        for (std::size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = static_cast<std::uint32_t>(i);
            }
        }
        return best;
    }

    const std::size_t k = (top_k == 0 || top_k > vocab_size) ? vocab_size : top_k;
    std::vector<std::uint32_t> idx(vocab_size);
    std::iota(idx.begin(), idx.end(), 0u);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                      [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
    idx.resize(k);

    const float max_logit = logits[idx[0]];
    const double inv_t = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(k);
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const double p = std::exp((static_cast<double>(logits[idx[i]]) - static_cast<double>(max_logit)) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return idx[0];
    }
    for (double& p : probs) {
        p /= sum;
    }

    std::size_t keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    double renorm = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        renorm += probs[i];
    }
    std::uniform_real_distribution<double> u01(0.0, renorm);
    const double target = u01(rng);
    double acc = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) {
            return idx[i];
        }
    }
    return idx[keep - 1];
}

}
