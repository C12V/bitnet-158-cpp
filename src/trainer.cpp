#include "bitnet/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace bitnet {

namespace {

constexpr double kPi = 3.14159265358979323846;

void quantize_dequant_weights_rowwise(const float* src, std::size_t rows, std::size_t cols,
                                      float* dst) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        float* drow = dst + r * cols;
        const float gamma = absmean_scale(srow, cols);
        const float inv = 1.0f / gamma;
        for (std::size_t c = 0; c < cols; ++c) {
            const float q = std::isfinite(srow[c])
                ? std::clamp(std::round(srow[c] * inv), -1.0f, 1.0f)
                : 0.0f;
            drow[c] = q * gamma;
        }
    }
}

void quantize_dequant_acts_token(const float* src, std::size_t len, float* dst,
                                 std::vector<std::int8_t>& tmp) {
    tmp.resize(len);
    const float scale = quantize_activations_int8_into(src, len, tmp.data());
    for (std::size_t i = 0; i < len; ++i) {
        dst[i] = static_cast<float>(tmp[i]) * scale;
    }
}

double grad_sq_sum(const std::vector<float>& g) noexcept {
    double s = 0.0;
    for (float v : g) {
        const double dv = static_cast<double>(v);
        s += dv * dv;
    }
    return s;
}

void scale_vec(std::vector<float>& g, float f) noexcept {
    for (float& v : g) {
        v *= f;
    }
}

void adamw_update(std::vector<float>& p, const std::vector<float>& g,
                  std::vector<float>& m, std::vector<float>& v,
                  float lr, float beta1, float beta2, float bc1, float bc2,
                  float wd, float eps = 1e-8f) noexcept {
    const std::size_t n = p.size();
    const float decay = 1.0f - lr * wd;
    for (std::size_t i = 0; i < n; ++i) {
        const float gi = g[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        const float m_hat = m[i] / bc1;
        const float v_hat = v[i] / bc2;
        p[i] = p[i] * decay - lr * m_hat / (std::sqrt(v_hat) + eps);
    }
}

float cosine_lr(std::size_t step, const TrainConfig& cfg) noexcept {
    if (cfg.warmup_steps > 0 && step < cfg.warmup_steps) {
        return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(cfg.warmup_steps);
    }
    if (cfg.steps <= cfg.warmup_steps) {
        return cfg.lr;
    }
    const double progress = std::min(1.0,
        static_cast<double>(step - cfg.warmup_steps) /
        static_cast<double>(cfg.steps - cfg.warmup_steps));
    const double cos_factor = 0.5 * (1.0 + std::cos(kPi * progress));
    return cfg.min_lr + static_cast<float>(cos_factor) * (cfg.lr - cfg.min_lr);
}

struct BlockCache {
    std::vector<float> state_in;
    std::vector<float> attn_norm_out;
    LinearCache wq_c;
    LinearCache wk_c;
    LinearCache wv_c;
    LinearCache wo_c;
    std::vector<float> q_rot;
    std::vector<float> k_rot;
    std::vector<float> v;
    std::vector<float> probs;
    std::vector<float> attn_out;
    std::vector<float> state_mid;
    std::vector<float> ffn_norm_out;
    LinearCache gate_c;
    LinearCache up_c;
    LinearCache down_c;
    std::vector<float> gate_out;
    std::vector<float> up_out;
    std::vector<float> ffn_mid;
};

}

void TrainableBitLinear::init(std::size_t out_dim, std::size_t in_dim,
                              bool pre_norm, float eps, std::mt19937_64& rng) {
    rows = out_dim;
    cols = in_dim;
    use_pre_norm = pre_norm;
    norm_eps = eps;

    const float std_dev = static_cast<float>(1.0 / std::sqrt(static_cast<double>(in_dim)));
    std::normal_distribution<float> dist(0.0f, std_dev);
    weight.resize(rows * cols);
    for (float& w : weight) {
        w = dist(rng);
    }
    grad_weight.assign(rows * cols, 0.0f);
    m_weight.assign(rows * cols, 0.0f);
    v_weight.assign(rows * cols, 0.0f);

    if (use_pre_norm) {
        pre_norm_gamma.assign(cols, 1.0f);
        grad_pre_norm.assign(cols, 0.0f);
        m_pre_norm.assign(cols, 0.0f);
        v_pre_norm.assign(cols, 0.0f);
    } else {
        pre_norm_gamma.clear();
        grad_pre_norm.clear();
        m_pre_norm.clear();
        v_pre_norm.clear();
    }
}

void TrainableBitLinear::zero_grad() noexcept {
    std::fill(grad_weight.begin(), grad_weight.end(), 0.0f);
    std::fill(grad_pre_norm.begin(), grad_pre_norm.end(), 0.0f);
}

void TrainableBitLinear::forward_seq(const float* x, std::size_t seq, float* out,
                                     LinearCache& cache, bool quant_w, bool quant_x) const {
    const std::size_t n_in = seq * cols;
    cache.x_raw.assign(x, x + n_in);

    const float* x_for_quant = cache.x_raw.data();
    if (use_pre_norm) {
        cache.x_norm.resize(n_in);
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(cache.x_raw.data() + t * cols, pre_norm_gamma.data(),
                     cache.x_norm.data() + t * cols, cols, norm_eps);
        }
        x_for_quant = cache.x_norm.data();
    }

    if (quant_x) {
        cache.x_eff.resize(n_in);
        std::vector<std::int8_t> tmp;
        for (std::size_t t = 0; t < seq; ++t) {
            quantize_dequant_acts_token(x_for_quant + t * cols, cols,
                                        cache.x_eff.data() + t * cols, tmp);
        }
    } else {
        cache.x_eff.assign(x_for_quant, x_for_quant + n_in);
    }

    cache.w_eff.resize(rows * cols);
    if (quant_w) {
        quantize_dequant_weights_rowwise(weight.data(), rows, cols, cache.w_eff.data());
    } else {
        std::copy(weight.begin(), weight.end(), cache.w_eff.begin());
    }

    for (std::size_t t = 0; t < seq; ++t) {
        const float* xt = cache.x_eff.data() + t * cols;
        float* yt = out + t * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            const float* wr = cache.w_eff.data() + r * cols;
            float acc = 0.0f;
            for (std::size_t c = 0; c < cols; ++c) {
                acc += wr[c] * xt[c];
            }
            yt[r] = acc;
        }
    }
}

// Straight-through estimator passes dL/dw_eff directly into grad_weight and dL/dx_eff into dx.
void TrainableBitLinear::backward_seq(const float* dy, std::size_t seq, float* dx,
                                      const LinearCache& cache, bool accumulate_dx) {
    std::vector<float> dx_eff(seq * cols, 0.0f);

    for (std::size_t t = 0; t < seq; ++t) {
        const float* dyt = dy + t * rows;
        const float* xt = cache.x_eff.data() + t * cols;
        float* dxt = dx_eff.data() + t * cols;
        for (std::size_t r = 0; r < rows; ++r) {
            const float g = dyt[r];
            float* gw = grad_weight.data() + r * cols;
            const float* wr = cache.w_eff.data() + r * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                gw[c] += g * xt[c];
                dxt[c] += g * wr[c];
            }
        }
    }

    if (use_pre_norm) {
        std::vector<float> dx_tok(cols);
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm_backward(cache.x_raw.data() + t * cols, pre_norm_gamma.data(),
                              dx_eff.data() + t * cols, dx_tok.data(),
                              grad_pre_norm.data(), cols, norm_eps);
            float* dst = dx + t * cols;
            if (accumulate_dx) {
                for (std::size_t c = 0; c < cols; ++c) {
                    dst[c] += dx_tok[c];
                }
            } else {
                std::copy_n(dx_tok.data(), cols, dst);
            }
        }
    } else if (accumulate_dx) {
        for (std::size_t i = 0; i < seq * cols; ++i) {
            dx[i] += dx_eff[i];
        }
    } else {
        std::copy(dx_eff.begin(), dx_eff.end(), dx);
    }
}

PackedMatrix TrainableBitLinear::pack(PackingFormat fmt) const {
    return quantize_and_pack(weight.data(), rows, cols, fmt);
}

void causal_gqa_attention_forward(const float* q, const float* k, const float* v,
                                  std::size_t seq, std::size_t n_heads,
                                  std::size_t n_kv_heads, std::size_t head_dim,
                                  float* out, float* probs_out) {
    const std::size_t dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t kv_group = n_heads / n_kv_heads;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    std::fill_n(out, seq * dim, 0.0f);
    std::fill_n(probs_out, n_heads * seq * seq, 0.0f);

    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kvh = h / kv_group;
        for (std::size_t t = 0; t < seq; ++t) {
            const float* qh = q + t * dim + h * head_dim;
            float* pr = probs_out + (h * seq + t) * seq;
            float max_s = -1e30f;
            for (std::size_t s = 0; s <= t; ++s) {
                const float* kh = k + s * kv_dim + kvh * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                }
                const float sc = static_cast<float>(dot) * scale;
                pr[s] = sc;
                if (sc > max_s) {
                    max_s = sc;
                }
            }
            double sum = 0.0;
            for (std::size_t s = 0; s <= t; ++s) {
                const float e = std::exp(pr[s] - max_s);
                pr[s] = e;
                sum += static_cast<double>(e);
            }
            const float inv = static_cast<float>(1.0 / sum);
            float* oh = out + t * dim + h * head_dim;
            for (std::size_t s = 0; s <= t; ++s) {
                const float p = pr[s] * inv;
                pr[s] = p;
                const float* vh = v + s * kv_dim + kvh * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    oh[d] += p * vh[d];
                }
            }
        }
    }
}

void causal_gqa_attention_backward(const float* q, const float* k, const float* v,
                                   const float* probs, const float* dout,
                                   std::size_t seq, std::size_t n_heads,
                                   std::size_t n_kv_heads, std::size_t head_dim,
                                   float* dq, float* dk, float* dv) {
    const std::size_t dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t kv_group = n_heads / n_kv_heads;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    std::fill_n(dq, seq * dim, 0.0f);
    std::fill_n(dk, seq * kv_dim, 0.0f);
    std::fill_n(dv, seq * kv_dim, 0.0f);

    std::vector<float> dprobs(seq);
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kvh = h / kv_group;
        for (std::size_t t = 0; t < seq; ++t) {
            const float* pr = probs + (h * seq + t) * seq;
            const float* doh = dout + t * dim + h * head_dim;
            double dot_dp = 0.0;
            for (std::size_t s = 0; s <= t; ++s) {
                const float* vh = v + s * kv_dim + kvh * head_dim;
                float* dvh = dv + s * kv_dim + kvh * head_dim;
                double dp = 0.0;
                const float p = pr[s];
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dp += static_cast<double>(doh[d]) * static_cast<double>(vh[d]);
                    dvh[d] += p * doh[d];
                }
                dprobs[s] = static_cast<float>(dp);
                dot_dp += static_cast<double>(p) * dp;
            }

            const float* qh = q + t * dim + h * head_dim;
            float* dqh = dq + t * dim + h * head_dim;
            for (std::size_t s = 0; s <= t; ++s) {
                const float ds = static_cast<float>(
                    static_cast<double>(pr[s]) * (static_cast<double>(dprobs[s]) - dot_dp)) * scale;
                const float* kh = k + s * kv_dim + kvh * head_dim;
                float* dkh = dk + s * kv_dim + kvh * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dqh[d] += ds * kh[d];
                    dkh[d] += ds * qh[d];
                }
            }
        }
    }
}

float cross_entropy_forward_backward(const float* logits, const std::uint32_t* targets,
                                     std::size_t seq, std::size_t vocab_size,
                                     float* dlogits) {
    if (seq == 0 || vocab_size == 0) {
        return 0.0f;
    }
    const float inv_seq = 1.0f / static_cast<float>(seq);
    double total_loss = 0.0;

    for (std::size_t t = 0; t < seq; ++t) {
        const float* row = logits + t * vocab_size;
        float* drow = dlogits ? (dlogits + t * vocab_size) : nullptr;
        const std::uint32_t y = targets[t];
        if (y >= vocab_size) {
            throw std::out_of_range("target token exceeds vocab_size");
        }

        float max_v = row[0];
        for (std::size_t v = 1; v < vocab_size; ++v) {
            if (row[v] > max_v) {
                max_v = row[v];
            }
        }
        double sum = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            const double e = std::exp(static_cast<double>(row[v] - max_v));
            sum += e;
            if (drow) {
                drow[v] = static_cast<float>(e);
            }
        }
        const double log_sum = std::log(sum);
        total_loss += (log_sum - static_cast<double>(row[y] - max_v));
        if (drow) {
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (std::size_t v = 0; v < vocab_size; ++v) {
                drow[v] = (drow[v] * inv_sum) * inv_seq;
            }
            drow[y] -= inv_seq;
        }
    }
    return static_cast<float>(total_loss / static_cast<double>(seq));
}

TrainableBitNet TrainableBitNet::create(const ModelConfig& cfg, std::uint64_t seed) {
    cfg.validate();
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> emb_dist(0.0f, 0.04f);

    TrainableBitNet m;
    m.config = cfg;
    m.rope_table.init(cfg.max_seq_len, cfg.head_dim(), cfg.rope_theta);

    const std::size_t emb_sz = static_cast<std::size_t>(cfg.vocab_size) * cfg.dim;
    m.tok_embeddings.resize(emb_sz);
    for (float& e : m.tok_embeddings) {
        e = emb_dist(rng);
    }
    m.grad_tok_embeddings.assign(emb_sz, 0.0f);
    m.m_tok_embeddings.assign(emb_sz, 0.0f);
    m.v_tok_embeddings.assign(emb_sz, 0.0f);

    const std::size_t kv_dim = cfg.kv_dim();
    m.layers.resize(cfg.n_layers);
    for (std::size_t l = 0; l < cfg.n_layers; ++l) {
        auto& blk = m.layers[l];
        blk.attn_norm.assign(cfg.dim, 1.0f);
        blk.grad_attn_norm.assign(cfg.dim, 0.0f);
        blk.m_attn_norm.assign(cfg.dim, 0.0f);
        blk.v_attn_norm.assign(cfg.dim, 0.0f);

        blk.wq.init(cfg.dim, cfg.dim, false, cfg.norm_eps, rng);
        blk.wk.init(kv_dim, cfg.dim, false, cfg.norm_eps, rng);
        blk.wv.init(kv_dim, cfg.dim, false, cfg.norm_eps, rng);
        blk.wo.init(cfg.dim, cfg.dim, cfg.use_subln, cfg.norm_eps, rng);

        blk.ffn_norm.assign(cfg.dim, 1.0f);
        blk.grad_ffn_norm.assign(cfg.dim, 0.0f);
        blk.m_ffn_norm.assign(cfg.dim, 0.0f);
        blk.v_ffn_norm.assign(cfg.dim, 0.0f);

        blk.gate.init(cfg.hidden_dim, cfg.dim, false, cfg.norm_eps, rng);
        blk.up.init(cfg.hidden_dim, cfg.dim, false, cfg.norm_eps, rng);
        blk.down.init(cfg.dim, cfg.hidden_dim, cfg.use_subln, cfg.norm_eps, rng);
    }

    m.final_norm.assign(cfg.dim, 1.0f);
    m.grad_final_norm.assign(cfg.dim, 0.0f);
    m.m_final_norm.assign(cfg.dim, 0.0f);
    m.v_final_norm.assign(cfg.dim, 0.0f);

    m.lm_head.init(cfg.vocab_size, cfg.dim, false, cfg.norm_eps, rng);
    return m;
}

void TrainableBitNet::zero_grad() noexcept {
    std::fill(grad_tok_embeddings.begin(), grad_tok_embeddings.end(), 0.0f);
    for (auto& blk : layers) {
        std::fill(blk.grad_attn_norm.begin(), blk.grad_attn_norm.end(), 0.0f);
        blk.wq.zero_grad();
        blk.wk.zero_grad();
        blk.wv.zero_grad();
        blk.wo.zero_grad();
        std::fill(blk.grad_ffn_norm.begin(), blk.grad_ffn_norm.end(), 0.0f);
        blk.gate.zero_grad();
        blk.up.zero_grad();
        blk.down.zero_grad();
    }
    std::fill(grad_final_norm.begin(), grad_final_norm.end(), 0.0f);
    lm_head.zero_grad();
}

std::vector<float> TrainableBitNet::forward_logits(const std::vector<std::uint32_t>& tokens,
                                                   bool quant_w, bool quant_x) const {
    if (tokens.empty()) {
        return {};
    }
    if (tokens.size() > config.max_seq_len) {
        throw std::out_of_range("sequence exceeds max_seq_len");
    }
    const std::size_t seq = tokens.size();
    const std::size_t dim = config.dim;
    const std::size_t kv_dim = config.kv_dim();
    const std::size_t hidden = config.hidden_dim;
    const std::size_t head_dim = config.head_dim();

    std::vector<float> state(seq * dim);
    for (std::size_t t = 0; t < seq; ++t) {
        std::copy_n(tok_embeddings.data() + static_cast<std::size_t>(tokens[t]) * dim,
                    dim, state.data() + t * dim);
    }

    std::vector<float> norm_buf(seq * dim);
    std::vector<float> q(seq * dim);
    std::vector<float> k(seq * kv_dim);
    std::vector<float> v(seq * kv_dim);
    std::vector<float> attn_out(seq * dim);
    std::vector<float> probs(config.n_heads * seq * seq);
    std::vector<float> proj(seq * dim);
    std::vector<float> gate_out(seq * hidden);
    std::vector<float> up_out(seq * hidden);
    std::vector<float> mid(seq * hidden);
    LinearCache lc;

    for (const auto& blk : layers) {
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(state.data() + t * dim, blk.attn_norm.data(),
                     norm_buf.data() + t * dim, dim, config.norm_eps);
        }
        blk.wq.forward_seq(norm_buf.data(), seq, q.data(), lc, quant_w, quant_x);
        blk.wk.forward_seq(norm_buf.data(), seq, k.data(), lc, quant_w, quant_x);
        blk.wv.forward_seq(norm_buf.data(), seq, v.data(), lc, quant_w, quant_x);
        for (std::size_t t = 0; t < seq; ++t) {
            apply_rope_cached(q.data() + t * dim, config.n_heads, head_dim, t, rope_table);
            apply_rope_cached(k.data() + t * kv_dim, config.n_kv_heads, head_dim, t, rope_table);
        }
        causal_gqa_attention_forward(q.data(), k.data(), v.data(), seq,
                                     config.n_heads, config.n_kv_heads, head_dim,
                                     attn_out.data(), probs.data());
        blk.wo.forward_seq(attn_out.data(), seq, proj.data(), lc, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * dim; ++i) {
            state[i] += proj[i];
        }

        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(state.data() + t * dim, blk.ffn_norm.data(),
                     norm_buf.data() + t * dim, dim, config.norm_eps);
        }
        blk.gate.forward_seq(norm_buf.data(), seq, gate_out.data(), lc, quant_w, quant_x);
        blk.up.forward_seq(norm_buf.data(), seq, up_out.data(), lc, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * hidden; ++i) {
            mid[i] = ffn_act(gate_out[i], config.ffn_activation) * up_out[i];
        }
        blk.down.forward_seq(mid.data(), seq, proj.data(), lc, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * dim; ++i) {
            state[i] += proj[i];
        }
    }

    for (std::size_t t = 0; t < seq; ++t) {
        rms_norm(state.data() + t * dim, final_norm.data(),
                 norm_buf.data() + t * dim, dim, config.norm_eps);
    }
    std::vector<float> logits(seq * config.vocab_size);
    lm_head.forward_seq(norm_buf.data(), seq, logits.data(), lc, quant_w, quant_x);
    return logits;
}

float TrainableBitNet::forward_backward(const std::uint32_t* inputs, const std::uint32_t* targets,
                                        std::size_t seq, bool quant_w, bool quant_x) {
    if (seq == 0 || seq > config.max_seq_len) {
        throw std::out_of_range("invalid training sequence length");
    }

    const std::size_t dim = config.dim;
    const std::size_t kv_dim = config.kv_dim();
    const std::size_t hidden = config.hidden_dim;
    const std::size_t head_dim = config.head_dim();
    const std::size_t vocab = config.vocab_size;

    std::vector<float> state(seq * dim);
    for (std::size_t t = 0; t < seq; ++t) {
        std::copy_n(tok_embeddings.data() + static_cast<std::size_t>(inputs[t]) * dim,
                    dim, state.data() + t * dim);
    }

    std::vector<BlockCache> caches(config.n_layers);
    std::vector<float> proj(seq * dim);

    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& blk = layers[l];
        auto& bc = caches[l];
        bc.state_in = state;
        bc.attn_norm_out.resize(seq * dim);
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(bc.state_in.data() + t * dim, blk.attn_norm.data(),
                     bc.attn_norm_out.data() + t * dim, dim, config.norm_eps);
        }

        bc.q_rot.resize(seq * dim);
        bc.k_rot.resize(seq * kv_dim);
        bc.v.resize(seq * kv_dim);
        blk.wq.forward_seq(bc.attn_norm_out.data(), seq, bc.q_rot.data(), bc.wq_c, quant_w, quant_x);
        blk.wk.forward_seq(bc.attn_norm_out.data(), seq, bc.k_rot.data(), bc.wk_c, quant_w, quant_x);
        blk.wv.forward_seq(bc.attn_norm_out.data(), seq, bc.v.data(), bc.wv_c, quant_w, quant_x);

        for (std::size_t t = 0; t < seq; ++t) {
            apply_rope_cached(bc.q_rot.data() + t * dim, config.n_heads, head_dim, t, rope_table);
            apply_rope_cached(bc.k_rot.data() + t * kv_dim, config.n_kv_heads, head_dim, t, rope_table);
        }

        bc.attn_out.resize(seq * dim);
        bc.probs.resize(config.n_heads * seq * seq);
        causal_gqa_attention_forward(bc.q_rot.data(), bc.k_rot.data(), bc.v.data(), seq,
                                     config.n_heads, config.n_kv_heads, head_dim,
                                     bc.attn_out.data(), bc.probs.data());

        blk.wo.forward_seq(bc.attn_out.data(), seq, proj.data(), bc.wo_c, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * dim; ++i) {
            state[i] += proj[i];
        }

        bc.state_mid = state;
        bc.ffn_norm_out.resize(seq * dim);
        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm(bc.state_mid.data() + t * dim, blk.ffn_norm.data(),
                     bc.ffn_norm_out.data() + t * dim, dim, config.norm_eps);
        }

        bc.gate_out.resize(seq * hidden);
        bc.up_out.resize(seq * hidden);
        bc.ffn_mid.resize(seq * hidden);
        blk.gate.forward_seq(bc.ffn_norm_out.data(), seq, bc.gate_out.data(), bc.gate_c, quant_w, quant_x);
        blk.up.forward_seq(bc.ffn_norm_out.data(), seq, bc.up_out.data(), bc.up_c, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * hidden; ++i) {
            bc.ffn_mid[i] = ffn_act(bc.gate_out[i], config.ffn_activation) * bc.up_out[i];
        }
        blk.down.forward_seq(bc.ffn_mid.data(), seq, proj.data(), bc.down_c, quant_w, quant_x);
        for (std::size_t i = 0; i < seq * dim; ++i) {
            state[i] += proj[i];
        }
    }

    std::vector<float> final_norm_out(seq * dim);
    for (std::size_t t = 0; t < seq; ++t) {
        rms_norm(state.data() + t * dim, final_norm.data(),
                 final_norm_out.data() + t * dim, dim, config.norm_eps);
    }

    LinearCache lm_c;
    std::vector<float> logits(seq * vocab);
    lm_head.forward_seq(final_norm_out.data(), seq, logits.data(), lm_c, quant_w, quant_x);

    std::vector<float> dlogits(seq * vocab);
    const float loss = cross_entropy_forward_backward(logits.data(), targets, seq, vocab, dlogits.data());

    std::vector<float> d_final_norm(seq * dim);
    lm_head.backward_seq(dlogits.data(), seq, d_final_norm.data(), lm_c, false);

    std::vector<float> d_state(seq * dim);
    for (std::size_t t = 0; t < seq; ++t) {
        rms_norm_backward(state.data() + t * dim, final_norm.data(),
                          d_final_norm.data() + t * dim, d_state.data() + t * dim,
                          grad_final_norm.data(), dim, config.norm_eps);
    }

    std::vector<float> d_mid(seq * hidden);
    std::vector<float> d_gate(seq * hidden);
    std::vector<float> d_up(seq * hidden);
    std::vector<float> d_norm_in(seq * dim);
    std::vector<float> d_attn_out(seq * dim);
    std::vector<float> dq_rot(seq * dim);
    std::vector<float> dk_rot(seq * kv_dim);
    std::vector<float> dv(seq * kv_dim);
    std::vector<float> dq(seq * dim);
    std::vector<float> dk(seq * kv_dim);
    std::vector<float> d_res(seq * dim);

    for (std::size_t li = config.n_layers; li-- > 0;) {
        auto& blk = layers[li];
        const auto& bc = caches[li];

        blk.down.backward_seq(d_state.data(), seq, d_mid.data(), bc.down_c, false);
        for (std::size_t i = 0; i < seq * hidden; ++i) {
            const float g = bc.gate_out[i];
            const float u = bc.up_out[i];
            const float dm = d_mid[i];
            d_up[i] = dm * ffn_act(g, config.ffn_activation);
            d_gate[i] = dm * u * ffn_act_grad(g, config.ffn_activation);
        }
        blk.gate.backward_seq(d_gate.data(), seq, d_norm_in.data(), bc.gate_c, false);
        blk.up.backward_seq(d_up.data(), seq, d_norm_in.data(), bc.up_c, true);

        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm_backward(bc.state_mid.data() + t * dim, blk.ffn_norm.data(),
                              d_norm_in.data() + t * dim, d_res.data() + t * dim,
                              blk.grad_ffn_norm.data(), dim, config.norm_eps);
        }
        for (std::size_t i = 0; i < seq * dim; ++i) {
            d_state[i] += d_res[i];
        }

        blk.wo.backward_seq(d_state.data(), seq, d_attn_out.data(), bc.wo_c, false);
        causal_gqa_attention_backward(bc.q_rot.data(), bc.k_rot.data(), bc.v.data(),
                                      bc.probs.data(), d_attn_out.data(), seq,
                                      config.n_heads, config.n_kv_heads, head_dim,
                                      dq_rot.data(), dk_rot.data(), dv.data());
        for (std::size_t t = 0; t < seq; ++t) {
            apply_rope_backward_cached(dq_rot.data() + t * dim, dq.data() + t * dim,
                                       config.n_heads, head_dim, t, rope_table);
            apply_rope_backward_cached(dk_rot.data() + t * kv_dim, dk.data() + t * kv_dim,
                                       config.n_kv_heads, head_dim, t, rope_table);
        }

        blk.wq.backward_seq(dq.data(), seq, d_norm_in.data(), bc.wq_c, false);
        blk.wk.backward_seq(dk.data(), seq, d_norm_in.data(), bc.wk_c, true);
        blk.wv.backward_seq(dv.data(), seq, d_norm_in.data(), bc.wv_c, true);

        for (std::size_t t = 0; t < seq; ++t) {
            rms_norm_backward(bc.state_in.data() + t * dim, blk.attn_norm.data(),
                              d_norm_in.data() + t * dim, d_res.data() + t * dim,
                              blk.grad_attn_norm.data(), dim, config.norm_eps);
        }
        for (std::size_t i = 0; i < seq * dim; ++i) {
            d_state[i] += d_res[i];
        }
    }

    for (std::size_t t = 0; t < seq; ++t) {
        float* ge = grad_tok_embeddings.data() + static_cast<std::size_t>(inputs[t]) * dim;
        const float* ds = d_state.data() + t * dim;
        for (std::size_t c = 0; c < dim; ++c) {
            ge[c] += ds[c];
        }
    }
    return loss;
}

void TrainableBitNet::scale_grads(float factor) noexcept {
    scale_vec(grad_tok_embeddings, factor);
    for (auto& blk : layers) {
        scale_vec(blk.grad_attn_norm, factor);
        scale_vec(blk.wq.grad_weight, factor);
        scale_vec(blk.wk.grad_weight, factor);
        scale_vec(blk.wv.grad_weight, factor);
        scale_vec(blk.wo.grad_weight, factor);
        scale_vec(blk.wo.grad_pre_norm, factor);
        scale_vec(blk.grad_ffn_norm, factor);
        scale_vec(blk.gate.grad_weight, factor);
        scale_vec(blk.up.grad_weight, factor);
        scale_vec(blk.down.grad_weight, factor);
        scale_vec(blk.down.grad_pre_norm, factor);
    }
    scale_vec(grad_final_norm, factor);
    scale_vec(lm_head.grad_weight, factor);
}

float TrainableBitNet::clip_grad_norm(float max_norm) noexcept {
    double sum_sq = grad_sq_sum(grad_tok_embeddings);
    for (const auto& blk : layers) {
        sum_sq += grad_sq_sum(blk.grad_attn_norm);
        sum_sq += grad_sq_sum(blk.wq.grad_weight);
        sum_sq += grad_sq_sum(blk.wk.grad_weight);
        sum_sq += grad_sq_sum(blk.wv.grad_weight);
        sum_sq += grad_sq_sum(blk.wo.grad_weight);
        sum_sq += grad_sq_sum(blk.wo.grad_pre_norm);
        sum_sq += grad_sq_sum(blk.grad_ffn_norm);
        sum_sq += grad_sq_sum(blk.gate.grad_weight);
        sum_sq += grad_sq_sum(blk.up.grad_weight);
        sum_sq += grad_sq_sum(blk.down.grad_weight);
        sum_sq += grad_sq_sum(blk.down.grad_pre_norm);
    }
    sum_sq += grad_sq_sum(grad_final_norm);
    sum_sq += grad_sq_sum(lm_head.grad_weight);

    const float norm = static_cast<float>(std::sqrt(sum_sq));
    if (max_norm > 0.0f && norm > max_norm) {
        scale_grads(max_norm / (norm + 1e-6f));
    }
    return norm;
}

void TrainableBitNet::adamw_step(std::size_t step, float lr, const TrainConfig& tcfg) noexcept {
    const double t = static_cast<double>(step);
    const float bc1 = static_cast<float>(1.0 - std::pow(static_cast<double>(tcfg.beta1), t));
    const float bc2 = static_cast<float>(1.0 - std::pow(static_cast<double>(tcfg.beta2), t));

    adamw_update(tok_embeddings, grad_tok_embeddings, m_tok_embeddings, v_tok_embeddings,
                 lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
    for (auto& blk : layers) {
        adamw_update(blk.attn_norm, blk.grad_attn_norm, blk.m_attn_norm, blk.v_attn_norm,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
        adamw_update(blk.wq.weight, blk.wq.grad_weight, blk.wq.m_weight, blk.wq.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        adamw_update(blk.wk.weight, blk.wk.grad_weight, blk.wk.m_weight, blk.wk.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        adamw_update(blk.wv.weight, blk.wv.grad_weight, blk.wv.m_weight, blk.wv.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        adamw_update(blk.wo.weight, blk.wo.grad_weight, blk.wo.m_weight, blk.wo.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        if (blk.wo.use_pre_norm) {
            adamw_update(blk.wo.pre_norm_gamma, blk.wo.grad_pre_norm, blk.wo.m_pre_norm, blk.wo.v_pre_norm,
                         lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
        }
        adamw_update(blk.ffn_norm, blk.grad_ffn_norm, blk.m_ffn_norm, blk.v_ffn_norm,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
        adamw_update(blk.gate.weight, blk.gate.grad_weight, blk.gate.m_weight, blk.gate.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        adamw_update(blk.up.weight, blk.up.grad_weight, blk.up.m_weight, blk.up.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        adamw_update(blk.down.weight, blk.down.grad_weight, blk.down.m_weight, blk.down.v_weight,
                     lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
        if (blk.down.use_pre_norm) {
            adamw_update(blk.down.pre_norm_gamma, blk.down.grad_pre_norm, blk.down.m_pre_norm, blk.down.v_pre_norm,
                         lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
        }
    }
    adamw_update(final_norm, grad_final_norm, m_final_norm, v_final_norm,
                 lr, tcfg.beta1, tcfg.beta2, bc1, bc2, 0.0f);
    adamw_update(lm_head.weight, lm_head.grad_weight, lm_head.m_weight, lm_head.v_weight,
                 lr, tcfg.beta1, tcfg.beta2, bc1, bc2, tcfg.weight_decay);
}

BitNetModel TrainableBitNet::export_packed(PackingFormat fmt) const {
    auto pack_bl = [&](const TrainableBitLinear& src) {
        BitLinear bl;
        bl.weight = src.pack(fmt);
        bl.use_pre_norm = src.use_pre_norm;
        bl.norm_eps = src.norm_eps;
        if (src.use_pre_norm) {
            bl.pre_norm_gamma = src.pre_norm_gamma;
        }
        return bl;
    };

    BitNetModel m;
    m.config = config;
    m.format = fmt;
    m.init_rope();
    m.tok_embeddings = tok_embeddings;
    m.layers.resize(config.n_layers);
    for (std::size_t l = 0; l < config.n_layers; ++l) {
        const auto& src = layers[l];
        auto& dst = m.layers[l];
        dst.attn_norm = src.attn_norm;
        dst.wq = pack_bl(src.wq);
        dst.wk = pack_bl(src.wk);
        dst.wv = pack_bl(src.wv);
        dst.wo = pack_bl(src.wo);
        dst.ffn_norm = src.ffn_norm;
        dst.ffn.gate = pack_bl(src.gate);
        dst.ffn.up = pack_bl(src.up);
        dst.ffn.down = pack_bl(src.down);
    }
    m.final_norm = final_norm;
    m.lm_head = pack_bl(lm_head);
    return m;
}

float eval_trainable_loss(const TrainableBitNet& model, const std::vector<std::uint8_t>& data,
                          std::size_t seq_len, std::size_t max_windows,
                          bool quant_w, bool quant_x) {
    if (data.size() < 2) {
        return 0.0f;
    }
    const std::size_t eff_seq = std::min<std::size_t>(seq_len, data.size() - 1);
    const std::size_t total_windows = std::max<std::size_t>(1, (data.size() - 1) / eff_seq);
    const std::size_t n_win = std::min<std::size_t>(max_windows, total_windows);

    std::vector<std::uint32_t> inputs(eff_seq);
    std::vector<std::uint32_t> targets(eff_seq);
    double sum_loss = 0.0;

    for (std::size_t w = 0; w < n_win; ++w) {
        const std::size_t off = (w * (data.size() - 1 - eff_seq)) / std::max<std::size_t>(1, n_win - 1);
        for (std::size_t t = 0; t < eff_seq; ++t) {
            inputs[t] = data[off + t];
            targets[t] = data[off + t + 1];
        }
        const auto logits = model.forward_logits(inputs, quant_w, quant_x);
        sum_loss += cross_entropy_forward_backward(logits.data(), targets.data(),
                                                   eff_seq, model.config.vocab_size, nullptr);
    }
    return static_cast<float>(sum_loss / static_cast<double>(n_win));
}

float eval_packed_loss(const BitNetModel& model, const std::vector<std::uint8_t>& data,
                       std::size_t seq_len, std::size_t max_windows,
                       KernelMode mode, std::size_t num_threads) {
    if (data.size() < 2) {
        return 0.0f;
    }
    const std::size_t eff_seq = std::min<std::size_t>(seq_len, data.size() - 1);
    const std::size_t total_windows = std::max<std::size_t>(1, (data.size() - 1) / eff_seq);
    const std::size_t n_win = std::min<std::size_t>(max_windows, total_windows);

    std::vector<std::uint32_t> inputs(eff_seq);
    std::vector<std::uint32_t> targets(eff_seq);
    double sum_loss = 0.0;

    for (std::size_t w = 0; w < n_win; ++w) {
        const std::size_t off = (w * (data.size() - 1 - eff_seq)) / std::max<std::size_t>(1, n_win - 1);
        for (std::size_t t = 0; t < eff_seq; ++t) {
            inputs[t] = data[off + t];
            targets[t] = data[off + t + 1];
        }
        const auto logits = model.forward_sequence(inputs, mode, num_threads);
        sum_loss += cross_entropy_forward_backward(logits.data(), targets.data(),
                                                   eff_seq, model.config.vocab_size, nullptr);
    }
    return static_cast<float>(sum_loss / static_cast<double>(n_win));
}

std::vector<std::uint8_t> load_corpus_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("cannot open corpus file: " + path);
    }
    const auto sz = in.tellg();
    if (sz <= 1) {
        throw std::runtime_error("corpus file is too small: " + path);
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), sz);
    if (!in) {
        throw std::runtime_error("failed to read corpus file: " + path);
    }
    return bytes;
}

TrainSummary train_model(TrainableBitNet& model, const std::vector<std::uint8_t>& corpus,
                         const TrainConfig& tcfg, PackingFormat export_fmt,
                         BitNetModel& packed_out, bool verbose) {
    if (corpus.size() < 4) {
        throw std::invalid_argument("corpus must contain at least 4 bytes");
    }
    const std::size_t seq = std::min<std::size_t>(tcfg.seq_len, model.config.max_seq_len);
    const std::size_t split = std::max<std::size_t>(
        seq + 2, std::min<std::size_t>(corpus.size() - 2, (corpus.size() * 9) / 10));
    std::vector<std::uint8_t> train_data(corpus.begin(), corpus.begin() + static_cast<std::ptrdiff_t>(split));
    std::vector<std::uint8_t> val_data(corpus.begin() + static_cast<std::ptrdiff_t>(split), corpus.end());
    if (val_data.size() < seq + 2) {
        val_data = train_data;
    }

    const std::size_t eff_seq = std::min<std::size_t>(seq, train_data.size() - 1);
    std::mt19937_64 rng(tcfg.seed);
    std::uniform_int_distribution<std::size_t> pos_dist(0, train_data.size() - 1 - eff_seq);
    std::vector<std::uint32_t> inputs(eff_seq);
    std::vector<std::uint32_t> targets(eff_seq);

    TrainSummary summary;
    const auto t0 = std::chrono::steady_clock::now();

    for (std::size_t step = 0; step < tcfg.steps; ++step) {
        model.zero_grad();
        double batch_loss = 0.0;
        for (std::size_t b = 0; b < tcfg.batch_size; ++b) {
            const std::size_t off = pos_dist(rng);
            for (std::size_t t = 0; t < eff_seq; ++t) {
                inputs[t] = train_data[off + t];
                targets[t] = train_data[off + t + 1];
            }
            batch_loss += model.forward_backward(inputs.data(), targets.data(), eff_seq,
                                                 tcfg.quantize_weights, tcfg.quantize_acts);
        }
        const float avg_loss = static_cast<float>(batch_loss / static_cast<double>(tcfg.batch_size));
        if (step == 0) {
            summary.initial_loss = avg_loss;
        }
        summary.final_loss = avg_loss;

        model.scale_grads(1.0f / static_cast<float>(tcfg.batch_size));
        model.clip_grad_norm(tcfg.max_grad_norm);
        const float lr = cosine_lr(step, tcfg);
        model.adamw_step(step + 1, lr, tcfg);

        if (verbose && (step == 0 || (step + 1) % tcfg.log_interval == 0 || step + 1 == tcfg.steps)) {
            std::cout << std::fixed << std::setprecision(4)
                      << "step " << (step + 1) << "/" << tcfg.steps
                      << "  loss=" << avg_loss
                      << "  ppl=" << std::exp(std::min(20.0f, avg_loss))
                      << "  lr=" << std::scientific << std::setprecision(2) << lr << "\n";
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    summary.elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    const float tr_loss_pre = eval_trainable_loss(model, train_data, eff_seq, 12,
                                                  tcfg.quantize_weights, tcfg.quantize_acts);
    const float va_loss_pre = eval_trainable_loss(model, val_data, eff_seq, 8,
                                                  tcfg.quantize_weights, tcfg.quantize_acts);
    summary.train_ppl_before_pack = std::exp(std::min(20.0f, tr_loss_pre));
    summary.val_ppl_before_pack = std::exp(std::min(20.0f, va_loss_pre));

    packed_out = model.export_packed(export_fmt);

    const float tr_loss_post = eval_packed_loss(packed_out, train_data, eff_seq, 12,
                                                KernelMode::LutTL1, 1);
    const float va_loss_post = eval_packed_loss(packed_out, val_data, eff_seq, 8,
                                                KernelMode::LutTL1, 1);
    summary.train_ppl_after_pack = std::exp(std::min(20.0f, tr_loss_post));
    summary.val_ppl_after_pack = std::exp(std::min(20.0f, va_loss_post));

    return summary;
}

}
