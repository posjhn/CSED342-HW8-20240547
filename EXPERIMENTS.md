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

Pre-LN was adopted at this point. Section 9 shows that this conclusion only
held with the provided 50-step warmup: with a 200-step warmup Post-LN trains
stably and ends up better, so the final model returns to Post-LN.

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

## 9. Post-LN revisited with a fair warmup (adopted)

A leave-one-out check of the final recipe (Pre-LN, RoPE, dropout 0, lr 2e-3,
warmup 200) switched the blocks back to Post-LN and, unexpectedly, improved
validation PPL. Repeated with three seeds:

| Run (RoPE, dropout 0, lr 2e-3, warmup 200) | Val PPL per seed | Mean ± sd | Params |
| :--- | :--- | ---: | ---: |
| Pre-LN | 5.051 / 4.967 / 5.028 | 5.015 ± 0.043 | 4,870,144 |
| Post-LN | 4.877 / 4.932 / 4.902 | **4.904 ± 0.028** | 4,869,632 |

The gap (0.11) is about three standard deviations, so it is not seed noise.
To find what made Post-LN collapse in Section 2, the collapsed setting was
changed one factor at a time:

| Post-LN run | Positions | Dropout | lr | Warmup | Val PPL |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Section 2 run (seed 2026) | learned | 0.1 | 1e-3 | 50 | 140.6 (collapsed) |
| Same, seed 1 | learned | 0.1 | 1e-3 | 50 | 182.7 (collapsed) |
| Longer warmup | learned | 0.1 | 1e-3 | 200 | 5.475 |
| Longer warmup, higher lr | learned | 0.1 | 2e-3 | 200 | 5.273 |
| Dropout 0 | learned | 0.0 | 2e-3 | 200 | 4.946 |
| RoPE | RoPE | 0.1 | 2e-3 | 200 | 5.070 |
| RoPE, dropout 0, short warmup | RoPE | 0.0 | 2e-3 | 50 | 4.886 |
| RoPE, dropout 0, lr 3e-3 | RoPE | 0.0 | 3e-3 | 200 | 4.949 |

The collapse is reproducible across seeds and disappears as soon as the warmup
is 200 steps, even for the baseline architecture. This matches the known
behaviour of Post-LN: at initialization its gradients near the output are large,
so a high learning rate without enough warmup destabilizes training, while
Pre-LN tolerates a short warmup (Xiong et al., 2020). Once training is stable,
Post-LN reaches a lower loss here, in line with reports that Post-LN tends to
perform better than Pre-LN when it can be trained (Liu et al., 2020).

With the same fair warmup the comparison at the baseline architecture also
favours Post-LN (5.273 vs 5.408 for Pre-LN, learned positions, dropout 0.1).
The final model therefore uses Post-LN.

## 10. Leave-one-out check of the final model

Final recipe: Post-LN, RoPE, dropout 0, GELU MLP, 6 layers x 256, 8 heads,
lr 2e-3, warmup 200 (`model_refined_config.py`, `configs/refined.json`).
Each row changes one thing (seed 2026):

| Run | Val PPL | Change vs final |
| :--- | ---: | ---: |
| Final model | **4.877** | |
| Learned positions instead of RoPE | 4.946 | +0.07 |
| Dropout 0.1 | 5.070 | +0.19 |
| Pre-LN | 5.051 | +0.17 |
| lr 3e-3 | 4.949 | +0.07 |
| Pre-LN and lr 3e-4 (two changes) | 5.710 | +0.83 |

## Summary

| Step | Val PPL | Params |
| :--- | ---: | ---: |
| Baseline (Problem 2) | 8.177 | 4,902,400 |
| + Pre-LN | 6.859 | 4,902,912 |
| + lr 2e-3, warmup 200 | 5.408 | 4,902,912 |
| + RoPE | 5.216 | 4,870,144 |
| + dropout 0 | 5.051 | 4,870,144 |
| Post-LN again (final) | **4.877** (test 4.844) | 4,869,632 |

Most of the improvement comes from training the model harder within the fixed
budget (learning rate, warmup and no dropout); the architectural changes (RoPE,
norm placement) add a smaller but repeatable gain. SwiGLU, the head count and
the depth/width trade-off made no difference beyond seed noise.

## References

- R. Xiong et al. On Layer Normalization in the Transformer Architecture. ICML 2020.
- L. Liu et al. Understanding the Difficulty of Training Transformers. EMNLP 2020.
- J. Su et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021.
- N. Shazeer. GLU Variants Improve Transformer. 2020.
- A. Radford et al. Language Models are Unsupervised Multitask Learners. 2019.
