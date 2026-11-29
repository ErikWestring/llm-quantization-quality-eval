# ADR-0004: Top-128 KL as the default, full-vocabulary KL on a switch

## Context and problem statement
ADR-0001 item 3 chose the top-k plus one tail bucket estimate of KL(P||Q) over the full vocabulary. That estimate is a lower bound on the true KL: it cannot see how the student reshapes probability inside the tail. The textbook quantity (and what llama.cpp `--kl-divergence` reports) is the sum over the whole vocabulary.

Forces: one window's float32 reference log-probs are about 2 GB (248k to 262k tokens x 2048 positions x 4 bytes), so 32 windows of one corpus are about 64 to 69 GB and all three corpora about 190 GB, against 121 GB of free disk. Recipes must run on a 12 GiB GPU and finish in reasonable time. Comparable quantization-evaluation work stores 60 to 256 entries per position: top-128 plus one tail class in "Optimal Formats for Weight Quantisation" (arXiv 2505.12988), top-256 in the mlx-kld tool, which reports a 3 to 5 percent underestimate of absolute KL with the rank order of models kept.

## Considered options
- A. Full KL by default: exact, but about 69 GB of scratch disk per corpus and one model load per quant per corpus.
- B. Top-k by default, full KL on a switch (chosen).
- C. Top-k only: no way to state how much the estimate leaves out.
- D. uint16-quantized full trace: precision near the 1e-5 A/A floor, so the floor would measure the quantizer.

## Decision
We will use option B. `EvalProtocol.kl_method` is `KlMethod.TOPK` by default, with `top_k = 128` in every config: the reference's 128 most likely tokens are kept exactly and every other token goes into one tail bucket. Setting `kl_method = "full"` scores every window with `full_kl` against float32 reference traces written one corpus at a time and dropped before the next corpus (option C of CDBT-2009: about 69 GB of scratch disk at a time, one load per quant per corpus). The A/A floor is measured in the chosen method.

- A top-k run says in its caveats that its KL is a lower bound on the full-vocabulary KL, and `exact_windows = N` adds an `ExactCheck` (full against top-k KL on the first N windows) so the gap is measured, not argued.
- Results carry `config.protocol.kl_method` (results schema 5), so a top-k number is never read as a full one.
- This amends ADR-0001 item 3 (the other items stand); the earlier draft of this ADR made full the default and was reversed by the maintainer on 2026-11-28.

## Consequences
- Ranking runs are cheap: a recipe's cache is about 0.2 GB, and each model loads once.
- Headline KL is a lower bound; how far below the full value it sits is measured per run by `exact_windows` (the `ExactCheck`), not assumed. An earlier note quoted a 1.4% to 13.5% gap at k=64; no file in the repo holds those figures, so they are not repeated here.
- Exact KL is one switch away at a known disk cost.
- Published results before this change used k=64 and are regenerated at k=128 on the 4090 as a separate step.

## Confirmation
- `tests/unit/test_full_kl_default.py` -- the default is TOPK, FULL is selectable and matches scipy.
- `tests/unit/test_full_kl_run.py` -- a full run scores every window exactly and frees the traces.
- `tests/property/test_kl_properties.py` -- top-k KL never exceeds exact KL.
Run: `nice -n 19 make check`.
