# demo-cpu

Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.

Reference: `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`

Protocol: context length 128, stride 128, 4096 tokens, precision fp32
Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 0

Noise floor (mean KL, reference vs itself), per corpus:

- wikitext2: 0.000000 [0.000000, 0.000000]

## wikitext2

| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| rtn-int4 | 0.40 | 3.91 | 0.1912 [0.1818, 0.2016] | >10,000x | above noise | 0.716 [0.697, 0.733] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| rtn-int4 | 0.1325 | 1.2198 | 2.9512 | 5.7090 | 13.122 [11.684, 14.735] | - |

![mean KL](kl_wikitext2.png)

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu NVIDIA GeForce RTX 4090, git 8ff9be59fde3cefd56346286b72595b181ab217e
