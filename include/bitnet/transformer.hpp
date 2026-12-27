#pragma once

#include "bitnet/layers.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace bitnet {

struct ModelConfig {
    std::uint32_t vocab_size = 256;
    std::uint32_t dim = 128;
    std::uint32_t n_layers = 2;
    std::uint32_t n_heads = 4;
    std::uint32_t n_kv_heads = 4;
    std::uint32_t hidden_dim = 352;
    std::uint32_t max_seq_len = 128;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;
    bool use_subln = true;
    FfnActivation ffn_activation = FfnActivation::ReluSquared;

    std::uint32_t head_dim() const noexcept { return dim / n_heads; }
    std::uint32_t kv_dim() const noexcept { return n_kv_heads * head_dim(); }
    void validate() const;
};

struct KVCache {
    std::size_t max_seq_len = 0;
    std::size_t n_layers = 0;
    std::size_t kv_dim = 0;
    std::vector<float> k;
    std::vector<float> v;

    void init(const ModelConfig& cfg);
    void clear() noexcept;

    float* k_ptr(std::size_t layer, std::size_t pos) noexcept {
        return k.data() + (layer * max_seq_len + pos) * kv_dim;
    }
    const float* k_ptr(std::size_t layer, std::size_t pos) const noexcept {
        return k.data() + (layer * max_seq_len + pos) * kv_dim;
    }
    float* v_ptr(std::size_t layer, std::size_t pos) noexcept {
        return v.data() + (layer * max_seq_len + pos) * kv_dim;
    }
    const float* v_ptr(std::size_t layer, std::size_t pos) const noexcept {
        return v.data() + (layer * max_seq_len + pos) * kv_dim;
    }
};

struct InferenceScratch {
    std::vector<float> x;
    std::vector<float> xb;
    std::vector<float> q;
    std::vector<float> attn_out;
    std::vector<float> proj;
    std::vector<float> scores;
    std::vector<float> ffn_g;
    std::vector<float> ffn_u;
    std::vector<float> norm_tmp;
    KernelScratch kernel;

    void init(const ModelConfig& cfg);
};

struct TransformerBlock {
    std::vector<float> attn_norm;
    BitLinear wq;
    BitLinear wk;
    BitLinear wv;
    BitLinear wo;
    std::vector<float> ffn_norm;
    GatedFFN ffn;
};

struct BitNetModel {
    ModelConfig config;
    PackingFormat format = PackingFormat::Base3Packed;
    RopeTable rope_table;
    std::vector<float> tok_embeddings;
    std::vector<TransformerBlock> layers;
    std::vector<float> final_norm;
    BitLinear lm_head;

    static BitNetModel create_random(const ModelConfig& cfg, PackingFormat fmt, std::uint64_t seed);
    void init_rope();

    void forward_token(std::uint32_t token_id, std::size_t pos, KVCache& cache,
                       InferenceScratch& scratch, float* logits_out,
                       KernelMode mode = KernelMode::LutTL1,
                       std::size_t num_threads = 1,
                       ThreadPool* pool = nullptr) const;

    void forward_token(std::uint32_t token_id, std::size_t pos, KVCache& cache,
                       float* logits_out,
                       KernelMode mode = KernelMode::LutTL1,
                       std::size_t num_threads = 1,
                       ThreadPool* pool = nullptr) const;

    std::vector<float> forward_sequence(const std::vector<std::uint32_t>& tokens,
                                        KernelMode mode = KernelMode::LutTL1,
                                        std::size_t num_threads = 1,
                                        ThreadPool* pool = nullptr) const;

    std::size_t linear_param_count() const noexcept;
    std::size_t packed_weight_bytes() const noexcept;
    std::size_t packed_linear_total_bytes() const noexcept;
    std::size_t fp32_linear_bytes() const noexcept;
};

std::uint32_t sample_next_token(const float* logits, std::size_t vocab_size,
                                float temperature, std::size_t top_k, float top_p,
                                std::mt19937_64& rng);

}
