# bitnet-158-cpp

Motor de inferencia ternario em C++20 (zero dependencias externas) seguindo **BitNet b1.58** (Ma et al., 2024) e os kernels de multiplicacao de matriz sem multiplicadores do **bitnet.cpp** (Wang et al., 2024).

## Aritmetica ternaria e empacotamento

1. **Quantizacao absmean por linha:** cada linha $W_r$ e escalada por $\gamma_r = \mathrm{mean}(|W_r|) + \epsilon$ ($\epsilon = 10^{-8}$) e arredondada para o conjunto ternario:

   $$\tilde{W}_{rj} = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{W_{rj}}{\gamma_r}\right), -1, +1\right) \in \{-1, 0, +1\}$$

2. **Formatos compactos de armazenamento:**
   - **`I2_S` (4 trits/byte):** codifica cada trit $t \in \{-1, 0, +1\}$ como $u = t + 1 \in \{0, 1, 2\}$ em 2 bits, empacotando 4 pesos por `uint8_t` (**2.00 bits/peso**, compressao de **16x** sobre FP32 excluindo escalas de linha).
   - **`Base3Packed` (5 trits/byte):** explora $3^5 = 243 \le 256$ codificando 5 digitos em base 3 em um unico byte:

     $$b = d_0 + 3 d_1 + 9 d_2 + 27 d_3 + 81 d_4 \in [0, 242]$$

     Alcanca **1.60 bits/peso** (proximo do limite teorico $\log_2 3 \approx 1.585$ bits/peso, ~**20x** sobre FP32 excluindo escalas).

3. **Quantizacao dinamica de ativacoes (INT8 absmax):** por token, $s_x = \max_j |x_j| / 127$ e $q_j = \mathrm{clip}(\mathrm{round}(x_j / s_x), -127, 127)$. A saida linear e recuperada por:

   $$y_r = \gamma_r \cdot s_x \cdot \sum_{j=0}^{K-1} \tilde{W}_{rj} q_j$$

## Kernels mpGEMM sem multiplicadores

- **`gemv_zero_mul`:** desempacota cada trit e acumula em `int32_t` apenas com soma condicional (`+1`), subtracao (`-1`) ou salto (`0`). Nenhuma multiplicacao no loop interno.
- **`gemv_lut_tl1` (padrao TL1):** divide as ativacoes INT8 em grupos de 4 elementos e constroi uma tabela de lookup com todas as $3^4 = 81$ combinacoes lineares ternarias possiveis. A construcao da tabela usa apenas adicoes e subtracoes por expansao em base 3. Como a soma maxima em modulo de 4 valores em $[-127, 127]$ e $508$, cada entrada cabe em `int16_t` (162 bytes por grupo de 4 ativacoes). No formato `I2_S`, cada byte representa exatamente 4 trits e indexa a tabela diretamente via mapeamento estatico `kI2SToLut81[256]`.
- Ambos os kernels suportam despacho paralelo por blocos de linhas com `std::thread` e produzem resultados bit-a-bit identicos a referencia `int32_t`.

## Arquitetura do Transformer

- `include/bitnet/packing.hpp`, `src/packing.cpp`: quantizacao absmean, empacotamento `I2_S` e `Base3Packed`, conversao entre formatos e quantizacao INT8 de ativacoes.
- `include/bitnet/kernels.hpp`, `src/kernels.cpp`: tabela TL1, kernels `gemv_zero_mul`, `gemv_lut_tl1`, referencia INT8/FP32 e execucao multi-thread.
- `include/bitnet/layers.hpp`, `src/layers.cpp`: `RMSNorm`, `RoPE` (Rotary Positional Embeddings), `BitLinear` e FFN `SwiGLU`.
- `include/bitnet/transformer.hpp`, `src/transformer.cpp`: blocos Transformer causais com suporte a GQA (`n_kv_heads`), KV-Cache e `forward_token` / `forward_sequence`.
- `include/bitnet/model_io.hpp`, `src/model_io.cpp`: serializacao binaria `.b158` com checksum FNV-1a 64-bit e validacao de bytes em base 3.
- `src/main.cpp`: CLI com subcomandos `bench`, `quantize` e `forward`.
- `tests/test_bitnet.cpp`: 21 testes unitarios e de integracao.

## Compilacao e testes

Requer `g++` com suporte a C++20 e `make`.

```bash
make
make test
```

## Uso da CLI

Benchmark completo (modelo sintetico 2 camadas, `dim=512`, `hidden=1408`, 6.68M parametros lineares):

```bash
./build/bitnet bench --format base3 --kernel tl1 --threads 1
./build/bitnet bench --format i2s --kernel tl1 --threads 1
./build/bitnet bench --format base3 --kernel zero_mul --threads 4
```

Quantizacao e salvamento em `.b158`:

```bash
./build/bitnet quantize --output modelo.b158 --dim 256 --hidden 704 --heads 4 --layers 2 --vocab 512 --format base3 --seed 42
```

Inferencia causal com KV-Cache:

```bash
./build/bitnet forward --model modelo.b158 --tokens "1,5,12,3" --kernel tl1 --threads 2 --topk 5
```

## Resultados observados

Saida de `./build/bitnet bench` (GCC 14.2.0, `-std=c++20 -O2`, single-thread, 6.684.672 parametros lineares):

| Configuracao | RAM linear | Razao vs FP32 | bits/peso | Throughput | GOPS efetivos |
| --- | --- | --- | --- | --- | --- |
| FP32 referencia | 25.5000 MiB | 1.00x | 32.0000 | - | - |
| `I2_S` + `tl1` | 1.6367 MiB | 15.58x | 2.0000 | 987.77 tokens/s | 13.21 |
| `Base3Packed` + `tl1` | 1.3242 MiB | 19.26x | 1.6078 | 476.67 tokens/s | 6.37 |

Precisao observada em relacao ao kernel ternario FP32 de referencia (com ativacoes INT8 dinamicas):

- `l2 rel err zm/fp32`: `7.447e-03`
- `l2 rel err tl1/fp32`: `7.447e-03`
- `max rel err zm/fp32`: `1.980e+00` (dominado por saidas proximas de zero onde ha cancelamento de sinais)
- `max rel err tl1/zm`: `0.000e+00` (equivalencia exata bit-a-bit entre `gemv_lut_tl1` e `gemv_zero_mul`)

`I2_S` oferece throughput mais alto no lookup TL1 porque cada byte alinha exatamente com um grupo de 4 trits, enquanto `Base3Packed` prioriza densidade de memoria (~1.61 bits/peso incluindo padding de linha de matrizes com largura nao multipla de 5).

## Licenca

MIT - 2026 Carlos.
