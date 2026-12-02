# qwen3.5-4b-wikitext

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.001064 [0.000827, 0.001624]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 13.62 | 0.0088 [0.0077, 0.0113] | 8.3x | above noise | 0.981 [0.979, 0.982] |
| gptq-w4a16 | 4.52 | 8.98 | 0.0573 [0.0537, 0.0631] | 53.9x | above noise | 0.918 [0.916, 0.921] |
| autoround-int4 | 3.65 | 7.24 | 0.0461 [0.0422, 0.0522] | 43.3x | above noise | 0.932 [0.929, 0.934] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0039 | 0.0527 | 0.5311 | 13.3126 | 0.040 [0.018, 0.064] | - |
| gptq-w4a16 | 0.0272 | 0.4663 | 2.5973 | 22.1646 | 0.386 [0.338, 0.437] | - |
| autoround-int4 | 0.0201 | 0.3763 | 2.8898 | 18.1464 | 0.374 [0.316, 0.432] | - |

![mean KL](kl_wikitext2.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| fp8-dynamic | wikitext2 | 16 | 0.008379 | 0.008834 | 4.56e-04 |
| gptq-w4a16 | wikitext2 | 16 | 0.055606 | 0.059454 | 3.85e-03 |
| autoround-int4 | wikitext2 | 16 | 0.044213 | 0.047010 | 2.80e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.
- KL is the fast top-128 estimate (the reference's 128 most likely tokens plus one lumped tail bucket), a lower bound on the full-vocabulary KL. Set kl_method = "full" for the exact value.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 4c93b8906e58be967533181fcc41540b8739e50b
