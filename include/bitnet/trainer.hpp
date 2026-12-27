#pragma once

#include "bitnet/transformer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bitnet {

struct TrainConfig {
    std::size_t steps = 800;
    std::size_t batch_size = 4;
    std::size_t seq_len = 48;
    float lr = 8e-3f;
    float min_lr = 8e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;
    std::size_t warmup_steps = 60;
    std::size_t log_interval = 100;
    bool quantize_weights = true;
    bool quantize_acts = true;
    std::uint64_t seed = 42;
};

struct LinearCache {
    std::vector<float> x_raw;
    std::vector<float> x_norm;
    std::vector<float> x_eff;
    std::vector<float> w_eff;
};

struct TrainableBitLinear {
    std::size_t rows = 0;
    std::size_t cols = 0;
    bool use_pre_norm = false;
    float norm_eps = 1e-5f;
    std::vector<float> weight;
    std::vector<float> grad_weight;
    std::vector<float> m_weight;
    std::vector<float> v_weight;
    std::vector<float> pre_norm_gamma;
    std::vector<float> grad_pre_norm;
    std::vector<float> m_pre_norm;
    std::vector<float> v_pre_norm;

    void init(std::size_t out_dim, std::size_t in_dim, bool pre_norm, float eps, std::mt19937_64& rng);
    void zero_grad() noexcept;
    void forward_seq(const float* x, std::size_t seq, float* out, LinearCache& cache,
                     bool quant_w, bool quant_x) const;
    void backward_seq(const float* dy, std::size_t seq, float* dx, const LinearCache& cache,
                      bool accumulate_dx = false);
    PackedMatrix pack(PackingFormat fmt) const;
};

struct TrainableBlock {
    std::vector<float> attn_norm, grad_attn_norm, m_attn_norm, v_attn_norm;
    TrainableBitLinear wq;
    TrainableBitLinear wk;
    TrainableBitLinear wv;
    TrainableBitLinear wo;
    std::vector<float> ffn_norm, grad_ffn_norm, m_ffn_norm, v_ffn_norm;
    TrainableBitLinear gate;
    TrainableBitLinear up;
    TrainableBitLinear down;
};

struct TrainableBitNet {
    ModelConfig config;
    RopeTable rope_table;
    std::vector<float> tok_embeddings, grad_tok_embeddings, m_tok_embeddings, v_tok_embeddings;
    std::vector<TrainableBlock> layers;
    std::vector<float> final_norm, grad_final_norm, m_final_norm, v_final_norm;
    TrainableBitLinear lm_head;

    static TrainableBitNet create(const ModelConfig& cfg, std::uint64_t seed);
    void zero_grad() noexcept;
    std::vector<float> forward_logits(const std::vector<std::uint32_t>& tokens,
                                      bool quant_w, bool quant_x) const;
    float forward_backward(const std::uint32_t* inputs, const std::uint32_t* targets,
                           std::size_t seq, bool quant_w, bool quant_x);
    void scale_grads(float factor) noexcept;
    float clip_grad_norm(float max_norm) noexcept;
    void adamw_step(std::size_t step, float lr, const TrainConfig& tcfg) noexcept;
    BitNetModel export_packed(PackingFormat fmt) const;
};

struct TrainSummary {
    float initial_loss = 0.0f;
    float final_loss = 0.0f;
    float train_ppl_before_pack = 0.0f;
    float val_ppl_before_pack = 0.0f;
    float train_ppl_after_pack = 0.0f;
    float val_ppl_after_pack = 0.0f;
    double elapsed_s = 0.0;
};

void causal_gqa_attention_forward(const float* q, const float* k, const float* v,
                                  std::size_t seq, std::size_t n_heads,
                                  std::size_t n_kv_heads, std::size_t head_dim,
                                  float* out, float* probs_out);

void causal_gqa_attention_backward(const float* q, const float* k, const float* v,
                                   const float* probs, const float* dout,
                                   std::size_t seq, std::size_t n_heads,
                                   std::size_t n_kv_heads, std::size_t head_dim,
                                   float* dq, float* dk, float* dv);

float cross_entropy_forward_backward(const float* logits, const std::uint32_t* targets,
                                     std::size_t seq, std::size_t vocab_size,
                                     float* dlogits);

float eval_trainable_loss(const TrainableBitNet& model, const std::vector<std::uint8_t>& data,
                          std::size_t seq_len, std::size_t max_windows,
                          bool quant_w, bool quant_x);

float eval_packed_loss(const BitNetModel& model, const std::vector<std::uint8_t>& data,
                       std::size_t seq_len, std::size_t max_windows,
                       KernelMode mode = KernelMode::LutTL1, std::size_t num_threads = 1);

std::vector<std::uint8_t> load_corpus_bytes(const std::string& path);

TrainSummary train_model(TrainableBitNet& model, const std::vector<std::uint8_t>& corpus,
                         const TrainConfig& tcfg, PackingFormat export_fmt,
                         BitNetModel& packed_out, bool verbose = true);

}
