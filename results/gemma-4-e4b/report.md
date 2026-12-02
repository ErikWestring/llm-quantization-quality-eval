# gemma-4-e4b

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.010370 [0.008533, 0.013036]
- c4: 0.011165 [0.009042, 0.014267]
- python: 0.004969 [0.003340, 0.010737]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.4302 [0.4111, 0.4492] | 41.5x | above noise | 0.772 [0.764, 0.779] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.1409 | 3.9253 | 7.6502 | 19.0955 | -49.833 [-65.988, -35.008] | - |

![mean KL](kl_wikitext2.png)

## c4

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.4050 [0.3788, 0.4325] | 36.3x | above noise | 0.781 [0.773, 0.789] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.1322 | 3.7078 | 7.6851 | 16.7303 | -186.581 [-215.730, -155.927] | - |

![mean KL](kl_c4.png)

## python

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 9.31 | 10.64 | 0.1918 [0.1751, 0.2079] | 38.6x | above noise | 0.898 [0.891, 0.907] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | 0.0032 | 2.8176 | 6.4752 | 18.7800 | 0.205 [-0.015, 0.386] | - |

![mean KL](kl_python.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| unsloth-bnb-4bit | wikitext2 | 16 | 0.438451 | 0.442275 | 3.82e-03 |
| unsloth-bnb-4bit | c4 | 16 | 0.420038 | 0.424551 | 4.51e-03 |
| unsloth-bnb-4bit | python | 16 | 0.199738 | 0.201772 | 2.03e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.
- KL is the fast top-128 estimate (the reference's 128 most likely tokens plus one lumped tail bucket), a lower bound on the full-vocabulary KL. Set kl_method = "full" for the exact value.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 4c93b8906e58be967533181fcc41540b8739e50b
