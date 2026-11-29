# qwen3.5-4b

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.001064 [0.000827, 0.001624]
- c4: 0.000594 [0.000576, 0.000640]
- python: 0.000389 [0.000361, 0.000421]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 13.62 | 0.0088 [0.0077, 0.0113] | 8.3x | above noise | 0.969 [0.967, 0.970] |
| gptq-w4a16 | 4.52 | 8.98 | 0.0573 [0.0537, 0.0631] | 53.9x | above noise | 0.905 [0.902, 0.908] |
| autoround-int4 | 3.65 | 7.24 | 0.0461 [0.0422, 0.0522] | 43.3x | above noise | 0.918 [0.915, 0.921] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0039 | 0.0527 | 0.5311 | 13.3126 | 0.040 [0.018, 0.064] | - |
| gptq-w4a16 | 0.0272 | 0.4663 | 2.5973 | 22.1646 | 0.386 [0.338, 0.437] | - |
| autoround-int4 | 0.0201 | 0.3763 | 2.8898 | 18.1464 | 0.374 [0.316, 0.432] | - |

![mean KL](kl_wikitext2.png)

## c4

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 13.62 | 0.0051 [0.0048, 0.0061] | 8.6x | above noise | 0.970 [0.968, 0.971] |
| gptq-w4a16 | 4.52 | 8.98 | 0.0418 [0.0385, 0.0522] | 70.3x | above noise | 0.902 [0.897, 0.906] |
| autoround-int4 | 3.65 | 7.24 | 0.0297 [0.0266, 0.0407] | 50.0x | above noise | 0.920 [0.914, 0.924] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0035 | 0.0295 | 0.1259 | 0.6958 | 0.064 [0.052, 0.078] | - |
| gptq-w4a16 | 0.0248 | 0.3214 | 1.3697 | 5.0403 | 0.620 [0.557, 0.768] | - |
| autoround-int4 | 0.0163 | 0.2386 | 1.1889 | 4.1389 | 0.420 [0.367, 0.536] | - |

![mean KL](kl_c4.png)

## python

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 13.62 | 0.0045 [0.0040, 0.0061] | 11.6x | above noise | 0.983 [0.982, 0.985] |
| gptq-w4a16 | 4.52 | 8.98 | 0.0332 [0.0300, 0.0378] | 85.3x | above noise | 0.947 [0.942, 0.952] |
| autoround-int4 | 3.65 | 7.24 | 0.0261 [0.0237, 0.0299] | 67.1x | above noise | 0.955 [0.950, 0.959] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0009 | 0.0370 | 0.1389 | 21.2895 | 0.009 [0.007, 0.011] | - |
| gptq-w4a16 | 0.0064 | 0.3408 | 1.1868 | 6.6337 | 0.090 [0.080, 0.105] | - |
| autoround-int4 | 0.0048 | 0.2665 | 1.0134 | 14.0269 | 0.064 [0.054, 0.076] | - |

![mean KL](kl_python.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| fp8-dynamic | wikitext2 | 16 | 0.008379 | 0.008834 | 4.56e-04 |
| fp8-dynamic | c4 | 16 | 0.005339 | 0.005820 | 4.81e-04 |
| fp8-dynamic | python | 16 | 0.005164 | 0.005463 | 2.99e-04 |
| gptq-w4a16 | wikitext2 | 16 | 0.055606 | 0.059454 | 3.85e-03 |
| gptq-w4a16 | c4 | 16 | 0.045086 | 0.049669 | 4.58e-03 |
| gptq-w4a16 | python | 16 | 0.035475 | 0.038198 | 2.72e-03 |
| autoround-int4 | wikitext2 | 16 | 0.044213 | 0.047010 | 2.80e-03 |
| autoround-int4 | c4 | 16 | 0.032936 | 0.036222 | 3.29e-03 |
| autoround-int4 | python | 16 | 0.027861 | 0.029813 | 1.95e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.
- KL is the fast top-128 estimate (the reference's 128 most likely tokens plus one lumped tail bucket), a lower bound on the full-vocabulary KL. Set kl_method = "full" for the exact value.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git f919631ce1ed0778239275e81381b04add41f1a0
