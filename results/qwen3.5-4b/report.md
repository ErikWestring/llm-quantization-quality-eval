# qwen3.5-4b

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

Protocol: context length 2048, stride 2048, 65536 tokens, precision bf16
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.001047 [0.000811, 0.001607]
- c4: 0.000579 [0.000560, 0.000623]
- python: 0.000382 [0.000355, 0.000414]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 7.48 | 13.79 | 0.0086 [0.0075, 0.0111] | 8.2x | above noise | 0.969 [0.967, 0.970] |
| gptq-w4a16 | 5.14 | 9.48 | 0.0553 [0.0517, 0.0612] | 52.8x | above noise | 0.904 [0.901, 0.907] |
| autoround-int4 | 4.27 | 7.87 | 0.0447 [0.0408, 0.0507] | 42.6x | above noise | 0.918 [0.915, 0.920] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0037 | 0.0513 | 0.5176 | 13.3103 | 0.040 [0.018, 0.064] | - |
| gptq-w4a16 | 0.0257 | 0.4595 | 2.5443 | 22.1599 | 0.386 [0.338, 0.437] | - |
| autoround-int4 | 0.0190 | 0.3701 | 2.7985 | 18.1275 | 0.374 [0.316, 0.432] | - |

![mean KL](kl_wikitext2.png)

## c4

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 7.48 | 13.79 | 0.0049 [0.0046, 0.0058] | 8.4x | above noise | 0.970 [0.969, 0.972] |
| gptq-w4a16 | 5.14 | 9.48 | 0.0397 [0.0366, 0.0499] | 68.7x | above noise | 0.903 [0.898, 0.907] |
| autoround-int4 | 4.27 | 7.87 | 0.0283 [0.0253, 0.0390] | 48.9x | above noise | 0.920 [0.914, 0.924] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0033 | 0.0287 | 0.1233 | 0.6942 | 0.064 [0.052, 0.078] | - |
| gptq-w4a16 | 0.0230 | 0.3119 | 1.3445 | 5.0401 | 0.621 [0.557, 0.767] | - |
| autoround-int4 | 0.0152 | 0.2293 | 1.1685 | 4.1228 | 0.420 [0.367, 0.535] | - |

![mean KL](kl_c4.png)

## python

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 7.48 | 13.79 | 0.0044 [0.0039, 0.0060] | 11.5x | above noise | 0.983 [0.981, 0.985] |
| gptq-w4a16 | 5.14 | 9.48 | 0.0322 [0.0291, 0.0367] | 84.2x | above noise | 0.947 [0.942, 0.952] |
| autoround-int4 | 4.27 | 7.87 | 0.0254 [0.0231, 0.0291] | 66.5x | above noise | 0.955 [0.950, 0.958] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 0.0009 | 0.0365 | 0.1380 | 21.2831 | 0.009 [0.007, 0.011] | - |
| gptq-w4a16 | 0.0063 | 0.3355 | 1.1807 | 6.6337 | 0.090 [0.080, 0.105] | - |
| autoround-int4 | 0.0048 | 0.2624 | 1.0051 | 14.0205 | 0.064 [0.054, 0.076] | - |

![mean KL](kl_python.png)

## Exact KL check

The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the KL over the whole vocabulary. On the first windows of each corpus the reference's full log-probs were kept and both were computed, so the last column is what top-k leaves out.

| quant | corpus | windows | top-k KL | exact KL | exact - top-k |
| --- | --- | --- | --- | --- | --- |
| fp8-dynamic | wikitext2 | 4 | 0.009899 | 0.010677 | 7.78e-04 |
| fp8-dynamic | c4 | 4 | 0.004632 | 0.005287 | 6.56e-04 |
| fp8-dynamic | python | 4 | 0.006446 | 0.006864 | 4.19e-04 |
| gptq-w4a16 | wikitext2 | 4 | 0.055732 | 0.062369 | 6.64e-03 |
| gptq-w4a16 | c4 | 4 | 0.034866 | 0.040894 | 6.03e-03 |
| gptq-w4a16 | python | 4 | 0.027161 | 0.030596 | 3.44e-03 |
| autoround-int4 | wikitext2 | 4 | 0.043949 | 0.048550 | 4.60e-03 |
| autoround-int4 | c4 | 4 | 0.024076 | 0.028126 | 4.05e-03 |
| autoround-int4 | python | 4 | 0.024813 | 0.027378 | 2.56e-03 |

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 1d08fd93c5b80c51f6b4e06e0b9213609eafdfb5
