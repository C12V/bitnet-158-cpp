# bitnet-158-cpp

[![CI](https://github.com/C12V/bitnet-158-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/C12V/bitnet-158-cpp/actions/workflows/ci.yml)

Motor de treinamento QAT (Straight-Through Estimator) e inferência ternária em C++20 sem dependências externas, seguindo **BitNet b1.58** (Ma et al., 2024; 2B4T 2025) e kernels sem multiplicadores no estilo **bitnet.cpp** (Wang et al., 2024).

## Arquitetura v2

- **SubLN:** RMSNorm antes de `wo` (pós-atenção) e `ffn.down` (pós-FFN), ativável via `ModelConfig::use_subln` e persistido no cabeçalho binário `.b158` v2.
- **FFN configurável:** suporte a **ReLU²** (`max(0, x)^2` com gating, BitNet b1.58 2B4T 2025) e **SwiGLU**.
- **Zero-allocation inference:** `InferenceScratch` pré-alocado concentra ativações, buffers de atenção, LUTs TL1 e quantização INT8 sem nenhuma alocação de heap dentro de `forward_token`.
- **ThreadPool persistente:** `include/bitnet/thread_pool.hpp` mantém workers reutilizáveis com despacho síncrono livre de `std::function`, eliminando criação de threads por GEMV.
- **RoPE pré-computado:** tabela `RopeTable` de `cos`/`sin` gerada uma única vez na criação ou carregamento do modelo, com rotação inversa exata para backpropagation.

## Aritmética ternária e empacotamento

1. **Quantização absmean por linha:** cada linha $W_r$ é escalada por $\gamma_r = \mathrm{mean}(|W_r|) + \epsilon$ ($\epsilon = 10^{-8}$) e arredondada para $\{-1, 0, +1\}$:

   $$\tilde{W}_{rj} = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{W_{rj}}{\gamma_r}\right), -1, +1\right)$$

2. **Formatos compactos:**
   - **`I2_S` (4 trits/byte):** codifica $\{-1, 0, +1\}$ como $\{0, 1, 2\}$ em 2 bits (2.00 bits/peso). O código `0b11` é rejeitado na decodificação, nos kernels e no loader `.b158`.
   - **`Base3Packed` (5 trits/byte):** codifica 5 dígitos em base 3 em um único byte ($3^5 = 243 \le 256$), atingindo ~1.61 bits/peso incluindo padding de linha. Bytes `>= 243` são rejeitados.

3. **Quantização dinâmica de ativações (INT8 absmax):** entradas não finitas são sanitizadas antes do cálculo de escala (`NaN` -> `0`, `+Inf`/`-Inf` -> `+127`/`-127`, escala sempre finita e positiva). A saída linear é recuperada por:

   $$y_r = \gamma_r \cdot s_x \cdot \sum_{j=0}^{K-1} \tilde{W}_{rj} q_j$$

## Kernels AVX2 e fallback escalar

Todos os kernels possuem fallback escalar compilável sem `-mavx2` e produzem resultados bit-a-bit idênticos (`max_diff == 0`) à referência `int32_t`:

- **`gemv_lut_tl1_avx2_raw` (`vpshufb` / `_mm256_shuffle_epi8`):** LUT 2-trits dividida em bytes `lo`/`hi` em registradores YMM processando 16 linhas por passo. Acumula em `int16_t` com flush para `int32_t` a cada 64 bytes (sem overflow) e verifica códigos `0b11` via tabela de validação.
- **`gemv_zero_mul_avx2_raw` (bit-plane sem multiplicação):** extrai máscaras de `+1` e `-1` a partir dos 2 bits de cada código `I2_S` usando apenas `_mm256_and_si256`, `_mm256_cmpeq_epi16`, `_mm256_add_epi16` e `_mm256_sub_epi16`, sem `imul`, `pmullw`, `pmaddwd` ou `pmaddubsw`.
- **`gemv_lut_tl1_scalar_raw` / `gemv_zero_mul_scalar_raw`:** caminho portável para `I2_S` e `Base3Packed`, incluindo validação estrita de bytes inválidos.

## Treinamento QAT (STE) em C++20

- Pesos latentes FP32 com quantização ternária absmean no forward e **Straight-Through Estimator (STE)** no backward.
- Backpropagation analítico completo por Cross-Entropy, `lm_head`, `RMSNorm`/`SubLN`, `ReLU²`/`SwiGLU`, `Causal GQA Attention`, `RoPE` inverso e embeddings.
- Otimizador **AdamW** com warmup linear, cosine LR decay e gradient clipping por norma L2 global.
- Exportação direta para `.b158` v2 (`I2_S` ou `Base3Packed`) com avaliação de **Train/Val Perplexity (PPL)** antes e depois do empacotamento.
- Validação numérica por diferenças finitas (`l2_rel_err < 1e-3`) em cada camada do grafo.

## Estrutura do projeto

- `include/bitnet/thread_pool.hpp`: pool persistente de threads.
- `include/bitnet/packing.hpp`, `src/packing.cpp`: quantização absmean, sanitização `NaN`/`Inf`, empacotamento/validação `I2_S` e `Base3Packed`.
- `include/bitnet/kernels.hpp`, `src/kernels.cpp`: kernels AVX2 TL1 (`vpshufb`), AVX2 `I2_S` bit-plane zero-mul, fallback escalar e `KernelScratch`.
- `include/bitnet/layers.hpp`, `src/layers.cpp`: `RMSNorm` + backward, `RopeTable` + backward, `BitLinear` com SubLN, `GatedFFN` (`ReluSquared` e `SwiGLU`).
- `include/bitnet/transformer.hpp`, `src/transformer.cpp`: `ModelConfig`, `KVCache`, `InferenceScratch`, `BitNetModel` e amostragem `temperature`/`top-k`/`top-p`.
- `include/bitnet/model_io.hpp`, `src/model_io.cpp`: serialização `.b158` v2 com checksum FNV-1a 64-bit e checagem estrita de dimensões, flags SubLN, enum de ativação, códigos ternários e escalas finitas.
- `include/bitnet/trainer.hpp`, `src/trainer.cpp`: treinamento QAT/STE, AdamW, avaliação de PPL e exportação `.b158`.
- `examples/corpus.txt`: corpus textual de domínio próprio (6288 bytes) para treino byte-level.
- `src/main.cpp`: CLI com `bench`, `quantize`, `forward`, `train` e `generate`.
- `tests/test_bitnet.cpp`: 34 testes unitários, adversariais, gradient checks, convergência QAT e benchmark.

## Compilação e testes

Requer `g++` com suporte a C++20 e `make`. O `Makefile` detecta suporte a AVX2 e compila com `-std=c++20 -O3 -Wall -Wextra -pthread` (com `-mavx2` quando disponível).

```bash
make
make test
```

Para validar o fallback escalar puro:

```bash
make clean && make AVX_FLAGS="" && make AVX_FLAGS="" test
```

## Uso da CLI

Benchmark de inferência:

```bash
./build/bitnet bench --format i2s --kernel tl1 --threads 4
./build/bitnet bench --format i2s --kernel zero_mul --threads 4
./build/bitnet bench --format base3 --kernel tl1 --threads 1
```

Treinamento QAT e exportação para `.b158` v2:

```bash
./build/bitnet train --corpus examples/corpus.txt --out model.b158 \
  --dim 64 --hidden 176 --heads 4 --layers 2 --seq 64 --train-seq 48 \
  --batch 4 --steps 1500 --lr 0.01 --format i2s --act relu2 --subln 1 --seed 42
```

Geração de texto exclusivamente com kernels ternários sem multiplicadores:

```bash
./build/bitnet generate --model model.b158 --prompt "The morning wind " \
  --max-tokens 100 --temp 0.5 --top-k 10 --top-p 0.9 --kernel tl1 --threads 1
```

Quantização e forward isolado:

```bash
./build/bitnet quantize --output modelo.b158 --dim 256 --hidden 704 --heads 4 --layers 2 --vocab 512 --format i2s --act relu2 --subln 1
./build/bitnet forward --model modelo.b158 --tokens "1,5,12,3" --kernel tl1 --threads 2 --topk 5
```

## Resultados medidos

Ambiente: GCC 14.2.0, `-std=c++20 -O3 -mavx2`, modelo sintético 2 camadas (`dim=512`, `hidden=1408`, `heads=8`, `vocab=512`, `act=relu2`, `subln=on`, 6.684.672 parâmetros lineares, 64 tokens):

| Configuração | RAM linear | Razão vs FP32 | bits/peso | Throughput | GOPS efetivos |
| --- | --- | --- | --- | --- | --- |
| FP32 referência | 25.5000 MiB | 1.00x | 32.0000 | - | - |
| `I2_S` + `tl1_scalar` (1t) | 1.6367 MiB | 15.58x | 2.0000 | 931.36 tokens/s | 12.45 |
| `I2_S` + `tl1` AVX2 (1t) | 1.6367 MiB | 15.58x | 2.0000 | 1730.50 tokens/s | 23.14 |
| `I2_S` + `tl1` AVX2 (2t) | 1.6367 MiB | 15.58x | 2.0000 | 2128.02 tokens/s | 28.45 |
| `I2_S` + `tl1` AVX2 (4t) | 1.6367 MiB | 15.58x | 2.0000 | 2607.89 tokens/s | 34.87 |
| `I2_S` + `zero_mul` AVX2 (1t) | 1.6367 MiB | 15.58x | 2.0000 | 1914.58 tokens/s | 25.60 |
| `I2_S` + `zero_mul` AVX2 (4t) | 1.6367 MiB | 15.58x | 2.0000 | 3070.30 tokens/s | 41.05 |
| `Base3Packed` + `tl1` (1t) | 1.3242 MiB | 19.26x | 1.6078 | 476.53 tokens/s | 6.37 |

Microbenchmark isolado da matriz `1408x512` (`I2_S`, TL1): `scalar=0.1004 ms`, `avx2(1t)=0.0514 ms` (`1.95x`), `avx2(2t)=0.0413 ms`, `avx2(4t)=0.0259 ms`.

Paridade numérica:

- `l2 rel err zm/fp32`: `7.447e-03`
- `l2 rel err tl1/fp32`: `7.447e-03`
- `max rel err tl1/zm`: `0.000e+00`
- `max rel err tl1/sc`: `0.000e+00`

Treinamento QAT em `examples/corpus.txt` (6288 bytes, `dim=64`, `hidden=176`, `heads=4`, `layers=2`, `act=relu2`, `subln=on`, `format=I2_S`, `steps=1500`, `batch=4`, `train_seq=48`, 29.43s):

- `loss`: `5.9239` -> `1.2030`
- `train PPL`: `3.2194` (pré-pack) / `3.2193` (packed `.b158`)
- `val PPL`: `12.9220` (pré-pack) / `12.9170` (packed `.b158`)
- Paridade de logits QAT vs `.b158` recarregado (teste de 500 steps): `L2 rel err = 1.504e-07`
- Tamanho empacotado: `34.75 KiB` (`13.12x` vs FP32 linear incluindo escalas de linha)

Amostras geradas exclusivamente pelos kernels `I2_S` + `tl1` após o treino de 1500 steps:

```text
prompt: "The morning wind " (temp=0.0 greedy)
The morning wind the mark baster roof the clout the spass of slow the sader the mark wingle basthe packes strat the c

prompt: "Every binary file " (temp=0.5 top-k=10 top-p=0.9)
Every binary file share beach and the mills the packes silver the spare the pare shass lows pald.
The hark paser the s
```

## Licença

Apache License 2.0 — Copyright (c) 2026 Carlos (C12V). Consulte [LICENSE](LICENSE) e [NOTICE](NOTICE).
