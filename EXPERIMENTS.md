# Problem 3 experiment log

All runs use the same data, fixed BPE tokenizer (512 tokens), context length 128,
batch size 16 and 5,000 training steps, so every model sees the same number of
training tokens (10.24M, about 3 passes over the 3.46M-token training split).
Validation PPL is the best value selected by `train.py` (it was always the last
step, 5,000). Seed 2026 unless noted. Hardware: RTX 4060 Ti, about 75-90 s per run.

Seed noise: the baseline trained with seeds 2026 / 1 / 2 gives val PPL
8.177 / 8.081 / 8.195 (spread about ±0.06), so differences smaller than about
0.1 PPL should not be read as real.

Variants are trained without editing files via `scripts/run_variant.py`, which
overrides fields of `model_refined_config.GPTConfig`, for example:

```bash
python scripts/run_variant.py --set norm=post -- --config configs/refined.json --out runs/p3/post_ln
```

## 1. Starting point

| Run | Val PPL | Params |
| :--- | ---: | ---: |
| Baseline (`model.py`, seed 2026) | 8.177 | 4,902,400 |
| Baseline, seed 1 | 8.081 | 4,902,400 |
| Baseline, seed 2 | 8.195 | 4,902,400 |
| `model_refined.py` copy of baseline | 8.177 | 4,902,400 |

## 2. Pre-LN instead of Post-LN

Post-LN (`x = LN(x + f(x))`) puts a LayerNorm on the residual path, so gradients
to early layers pass through every normalization. Pre-LN (`x = x + f(LN(x))`,
plus a final LayerNorm) keeps an identity residual path (Xiong et al., 2020).

| Run | lr | Val PPL | Params |
| :--- | ---: | ---: | ---: |
| Post-LN (baseline) | 3e-4 | 8.177 | 4,902,400 |
| Post-LN | 6e-4 | 6.244 | 4,902,400 |
| Post-LN | 1e-3 | 140.6 (collapsed) | 4,902,400 |
| Pre-LN | 3e-4 | 6.859 | 4,902,912 |

The Post-LN run at lr 1e-3 fell to PPL about 185 (near a unigram model) within
500 steps and never recovered.

## 3. Learning rate and warmup (Pre-LN)

The baseline validation PPL was still falling at step 5,000, so the model is
under-trained for this budget and a larger step size should help.

| lr | warmup | Val PPL |
| ---: | ---: | ---: |
| 3e-4 | 50 | 6.859 |
| 6e-4 | 50 | 5.973 |
| 1e-3 | 50 | 5.621 |
| 2e-3 | 50 | 5.444 |
| 3e-3 | 50 | 5.479 |
| 4e-3 | 50 | 5.664 |
| 2e-3 | 200 | **5.408** |
| 3e-3 | 200 | 5.455 |

Chosen: lr 2e-3, warmup 200 (`configs/refined.json`).

## 4. Rotary position embedding (RoPE)

RoPE (Su et al., 2021) rotates each query/key pair by an angle proportional to
its position, so the attention score depends on the relative offset between two
tokens instead of on two independent absolute positions. It also removes the
128 x 256 learned position table (-32,768 parameters).

| Run | Val PPL | Params |
| :--- | ---: | ---: |
| Pre-LN, learned positions | 5.408 | 4,902,912 |
| Pre-LN, RoPE | **5.216** | 4,870,144 |

## 5. Dropout

With only about 3 passes over the training data in 5,000 steps, the model is
not overfitting: the training loss at the end (about 1.59-1.73) is close to the
validation NLL (ln 5.05 = 1.62). Dropout then mostly slows learning.

| Run | Dropout | Val PPL |
| :--- | ---: | ---: |
| Pre-LN, learned positions | 0.1 | 5.408 |
| Pre-LN, learned positions | 0.05 | 5.220 |
| Pre-LN, learned positions | 0.0 | 5.091 |
| Pre-LN, RoPE | 0.1 | 5.216 |
| Pre-LN, RoPE | 0.0 | **5.051** |

## 6. SwiGLU FeedForward (not adopted)

SwiGLU (Shazeer, 2020) replaces `W2 GELU(W1 x)` with `W2 (SiLU(Wg x) * (Wu x))`.
The hidden size is set to 684 (about 8/3 x 256) so the gated MLP has the same
number of weights as the 4 x 256 GELU MLP. Single runs differed by less than
the seed noise, so both were repeated with three seeds (2026 / 1 / 2):

| Run (Pre-LN, RoPE, dropout 0) | Val PPL per seed | Mean ± sd | Params |
| :--- | :--- | ---: | ---: |
| GELU MLP | 5.051 / 4.967 / 5.028 | **5.015 ± 0.043** | 4,870,144 |
| SwiGLU MLP | 5.022 / 5.023 / 5.005 | 5.017 ± 0.010 | 4,868,608 |

No measurable gain at this size and budget, so the GELU MLP is kept. The code
remains available with `--set mlp=swiglu`.

## 7. Number of attention heads (not adopted)

The head count changes how the 256 dimensions are split (head size 64 / 32 / 16)
but not the parameter count.

| Run | Heads | Val PPL | Params |
| :--- | ---: | ---: | ---: |
| Pre-LN, learned positions, dropout 0.1 | 4 | 5.451 | 4,902,912 |
| Pre-LN, learned positions, dropout 0.1 | 8 | **5.408** | 4,902,912 |
| Pre-LN, learned positions, dropout 0.1 | 16 | 5.542 | 4,902,912 |
| Pre-LN, RoPE, dropout 0 | 4 (3 seeds) | 5.012 / 5.099 / 5.004 = 5.038 ± 0.053 | 4,870,144 |
| Pre-LN, RoPE, dropout 0 | 8 (3 seeds) | **5.015 ± 0.043** | 4,870,144 |
| Pre-LN, RoPE, dropout 0 | 16 | 5.069 | 4,870,144 |

Sixteen heads of size 16 are consistently worse; 4 and 8 heads are tied within
noise. The baseline's 8 heads are kept.

## 8. Depth versus width (not adopted)

Same recipe (Pre-LN, RoPE, dropout 0, lr 2e-3), different shapes under 5M
parameters; head size is `n_embd / 8` and must be even for RoPE.

| Layers x width | Val PPL | Params | Train time |
| :--- | ---: | ---: | ---: |
| 4 x 304 | 5.004 | 4,608,032 | 79 s |
| 5 x 272 | 5.028 | 4,596,528 | 75 s |
| 6 x 256 (current, 3 seeds) | **5.015 ± 0.043** | 4,870,144 | 88 s |
| 7 x 240 (3 seeds) | 4.971 / 5.096 / 5.004 = 5.024 ± 0.065 | 4,983,600 | 107 s |
| 8 x 224 | 5.009 | 4,955,328 | 133 s |
| 10 x 192 | 5.078 | 4,547,328 | 140 s |

All shapes from 4 to 8 layers land within the seed noise of each other, so at
this parameter count and token budget the shape matters much less than the
training recipe. The 6 x 256 shape is kept (fewer parameters than 7 x 240 and
faster to train).
