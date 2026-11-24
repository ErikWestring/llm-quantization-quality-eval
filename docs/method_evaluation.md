# Evaluation method

How `qeval` measures the quality a quantized checkpoint loses against its BF16 reference, and how
to read the numbers.

## Question and decision

Question: how far does a quantized model's next-token distribution move from the BF16 model's, on
the same text, and is that move larger than the measurement's own noise?

Decision rule: a quant is reported as "above noise" only when the lower end of its mean-KL
confidence interval lies above the upper end of the noise floor's interval (below). Quants are never ranked, because they are tuned for different goals (size,
speed, calibration data). The report states the distance and how certain it is, and the reader
decides.

## Reference, corpora and protocol

The reference is the BF16 model. It is run once per corpus and its output distributions are stored
in `cache/`, so every quant is scored against the same stored traces and a rerun never needs the
reference model again. The cache is never deleted by a run.

How much to store. The common convention (llama.cpp `llama-perplexity --kl-divergence`) scores the
whole Wikitext-2 test set against an FP16 reference and stores the full vocabulary of logits, 16-bit
scaled. For a 248k-vocabulary model that file is tens of GiB. This tool scores 65,536 tokens per
corpus (32 windows of 2,048) and stores the top 64 probabilities per position plus the remaining
tail mass as one bucket. Full 248k-token logits would take about 32 GB per corpus at 65,536 positions in 16 bit. Numbers from the two are comparable in
kind but not in value, since llama.cpp results depend on its implementation details.

Corpora are Wikitext-2, C4 and Python source in the configs; each config pins the model
and corpus revisions by full hash. Text is scored raw, not chat-formatted.

## Metrics

- **KL divergence**, KL(reference || quant) per position, over the reference's cached top 64
  probabilities plus the tail bucket. Reported as mean, median, p99, p99.9 and max.
- **Top-1 agreement**: the share of positions where both models pick the same next token.
- **Delta token perplexity**: the quant's perplexity minus the reference's, a secondary number. It can be negative: a quant that is far from the reference in KL
  can still score a lower perplexity on raw text, for instance when an instruction-tuned reference
  is over-confident there. Read it next to the KL, never instead of it.
- **Size**: GiB of the checkpoint files, and effective bits per weight: 8 x file bytes / the reference model's weight count, so scales and 16-bit tensors (embeddings, vision tower) are included.

## Noise floor and statistics

The same BF16 weights give slightly different logits at different batch sizes, so a measured KL is
never exactly zero. Each run measures that wobble: the reference scored at batch size 1 (the cache)
against batch size 2. This is the noise floor, and every mean KL is also shown as a multiple of it.

Each mean carries a 95% BCa bootstrap confidence interval that resamples whole windows, because
positions inside a window are correlated. Quants are each measured against the reference only; the
report does not compare them with one another.
The floor is a proxy: it comes from one batch-size pair, so a floor of nearly zero means the two
batch sizes share a kernel path, not that the measurement is exact.

## Windows, cache and bootstrap

```mermaid
flowchart LR
    text["corpus text"] --> win["32 windows of 2,048 tokens"]
    win --> ref["reference forward (batch 1)"] --> cache["cache: top-64 + tail per position"]
    win --> aa["reference forward (batch 2)"] --> floor["noise floor"]
    win --> q["quant forward"] --> kl["KL per position"]
    cache --> kl
    kl --> boot["bootstrap: resample whole windows"] --> ci["mean KL and 95% interval"]
    cache --> floor
```

The reference runs once per corpus and its cache is reused by every quant. Resampling whole
windows, not single positions, keeps the interval honest about the correlation inside a window.

## Worked example: one position

Illustrative numbers, not from a run. At one position the reference gives the next token these
probabilities: `the` 0.60, `a` 0.30, `an` 0.05, and 0.05 spread over all other tokens (the tail
bucket). The quant gives `the` 0.50, `a` 0.35, `an` 0.05, tail 0.10. With KL(reference || quant) =
sum of p_ref x ln(p_ref / p_quant) over those four buckets:

    0.60 ln(0.60/0.50) + 0.30 ln(0.30/0.35) + 0.05 ln(1) + 0.05 ln(0.05/0.10) = 0.0285

Both models agree on the top-1 token (`the`), so this position counts as agreeing. The run averages
this quantity over 65,536 positions. Because the tail is one bucket, differences inside the tail are
invisible, which is why the top-k figure is a lower bound on the full-vocabulary KL.

## Glossary

- **Tail bucket**: the probability mass outside the reference's top 64 tokens, treated as one token.
- **A/A**: the reference compared with itself under a different batch size; it yields the noise floor.
- **BCa**: bias-corrected and accelerated bootstrap, the confidence interval used on every mean.
- **NMSE (dB)**: ||h_quant - h_ref||^2 / ||h_ref||^2 of a layer's output, shown as 10 log10 of that
  ratio; more negative is closer to the reference.
- **Local vs propagated error**: local feeds the layer the reference's input; propagated lets the
  quant's earlier error flow in.

## Per-layer views

`qeval run` and `qeval demo` also measure where in the network the drift comes from
(`--no-layers` turns this off):

- **NMSE per decoder layer**, local and propagated, in `layers.md` and `layers.csv`.
- **Layer-swap KL**: the reference with exactly one layer taken from the quant build; the KL of that
  hybrid shows what that single layer costs.
- **Heatmap** (`heatmap.png`): weight-type error across layers, the quants side by side; GDN and full-attention layers in separate rows.

Excerpts and the file list are in the README ("What a run writes").

## Results

The run reports are under `results/`; each `report.md` holds the tables for one config.

## Limitations

- KL measures drift from the reference, not task accuracy.
- Only the top 64 probabilities plus a tail bucket are kept, so KL is a lower bound on the
  full-vocabulary value, not equal to it. Setting `exact_windows = N` in the protocol keeps the
  full-vocabulary reference for the first N windows of each corpus (about 2 GB per window for a
  248k-token vocabulary in float32, freed when the run ends) and the report then prints top-k KL, exact KL
  and the gap between them.
- 65,536 scored tokens per corpus; small differences between quants need the confidence intervals
  to be read, not only the means.
- A quant calibrated on the scored text is flagged, since its score is optimistic.
