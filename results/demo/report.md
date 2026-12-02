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
| rtn-int4 | n/a | n/a | 0.2041 [0.1946, 0.2148] | >10,000x | above noise | 0.717 [0.699, 0.733] |

Tail of the KL distribution and perplexity:

| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |
| --- | --- | --- | --- | --- | --- | --- |
| rtn-int4 | 0.1432 | 1.2069 | 3.0735 | 5.7842 | 13.198 [11.747, 14.849] | - |

![mean KL](kl_wikitext2.png)

## Caveats

- Noise floor: the reference scored at batch size 1 and 2 (same weights and tokens, different kernels). Resolution 1e-07 nats: a deterministic re-run scores 0.
- KL is the fast top-128 estimate (the reference's 128 most likely tokens plus one lumped tail bucket), a lower bound on the full-vocabulary KL. Set kl_method = "full" for the exact value.

## Environment

python 3.12.13, torch 2.14.0, transformers 5.17.0, gpu none, git 4c93b8906e58be967533181fcc41540b8739e50b
