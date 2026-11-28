# qwen3.5-4b-wikitext

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.001048 [0.000812, 0.001607]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 13.62 | 0.0086 [0.0075, 0.0111] | 8.2x | above noise | 0.969 [0.967, 0.970] |
| gptq-w4a16 | 4.52 | 8.98 | 0.0553 [0.0517, 0.0612] | 52.8x | above noise | 0.904 [0.901, 0.907] |
| autoround-int4 | 3.65 | 7.24 | 0.0447 [0.0408, 0.0507] | 42.6x | above noise | 0.918 [0.915, 0.921] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0037 | 0.0513 | 0.5176 | 13.3103 | 0.040 [0.018, 0.064] | - |
| gptq-w4a16 | 0.0257 | 0.4595 | 2.5442 | 22.1599 | 0.386 [0.338, 0.437] | - |
| autoround-int4 | 0.0190 | 0.3701 | 2.7985 | 18.1275 | 0.374 [0.316, 0.432] | - |

![mean KL](kl_wikitext2.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| fp8-dynamic | wikitext2 | 16 | 0.008159 | 0.008834 | 6.75e-04 |
| gptq-w4a16 | wikitext2 | 16 | 0.053769 | 0.059454 | 5.68e-03 |
| autoround-int4 | wikitext2 | 16 | 0.042878 | 0.047010 | 4.13e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 61651bcbd632bd93d9c90d2daf660ae97674b45e
