# gemma-4-e4b

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.010296 [0.008475, 0.012936]
- c4: 0.011079 [0.008974, 0.014162]
- python: 0.004944 [0.003318, 0.010717]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.4273 [0.4083, 0.4463] | 41.5x | above noise | 0.764 [0.756, 0.771] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.1392 | 3.9230 | 7.6389 | 19.0954 | -49.833 [-65.988, -35.008] | - |

![mean KL](kl_wikitext2.png)

## c4

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.4021 [0.3760, 0.4294] | 36.3x | above noise | 0.773 [0.765, 0.781] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.1309 | 3.6970 | 7.6842 | 16.7257 | -186.581 [-215.730, -155.927] | - |

![mean KL](kl_c4.png)

## python

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.1908 [0.1743, 0.2068] | 38.6x | above noise | 0.894 [0.887, 0.903] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.0032 | 2.8143 | 6.4738 | 18.7796 | 0.205 [-0.015, 0.386] | - |

![mean KL](kl_python.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | wikitext2 | 16 | 0.435895 | 0.442275 | 6.38e-03 |
| unsloth-bnb-4bit | c4 | 16 | 0.417156 | 0.424551 | 7.40e-03 |
| unsloth-bnb-4bit | python | 16 | 0.198659 | 0.201772 | 3.11e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 61651bcbd632bd93d9c90d2daf660ae97674b45e
