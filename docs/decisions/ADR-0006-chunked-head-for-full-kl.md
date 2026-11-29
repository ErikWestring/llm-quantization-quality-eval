# ADR-0006: Full-vocabulary KL runs the lm_head in position chunks

## Context and problem statement
ADR-0004 keeps full-vocabulary KL available on a switch, and layer analysis (ADR-0009) needs it for every layer. At 2k positions and a 262k vocabulary one window's float32 log-probs are about 2 GB per model, and a reference, a build and the log-softmax together do not fit beside the models on a 24 GB card.

## Considered options
- A. Hold full `[T, V]` log-probs for both sides: exact, out of memory on large vocabularies.
- B. Store the full reference trace on disk: avoids recompute, costs tens of GB (rejected in ADR-0004 for the default path).
- C. Run the decoder once, keep the post-norm hidden states `[T, H]`, and run the lm_head, final-logit softcap and log-softmax per chunk of positions (chosen).

## Decision
We will use option C in `adapters/quantize/chunked_head.py`. `final_hidden` runs the model body (`model.model`) once per window and returns the hidden states of every position that predicts a next token. `chunked_full_kl` then applies the head, the softcap and `log_softmax` per chunk of `CHUNK_POSITIONS = 128` positions on the model's device, and sums `full_kl` from `core/scoring/divergence.py`. This is exact because each of those steps acts on every position independently, so the result does not depend on the chunk size.

- A model without a `.model` decoder raises `TypeError`; there is no silent fallback.
- 128 was chosen as the largest chunk that fits beside a 4B reference and a build on a 24 GB card (512 ran out of memory). The measurement conditions (exact model, build and other processes on the card) are not recorded, so 128 is a tuned constant to re-measure on a different card or model.

## Consequences
- Peak memory for the head is about 0.4 GB per side instead of 2 GB.
- The code assumes the Hugging Face `*ForCausalLM` / `*ForConditionalGeneration` layout; a model outside it fails with a named error.
- The same function serves the full-KL run and the layer-swap measurement, so the two share one code path; they can differ only by floating-point summation order.

## Confirmation
- `tests/unit/test_full_kl_run.py` -- a full run scores every window exactly.
- `tests/unit/test_coverage_gaps_core.py` -- mismatched hidden states are refused; equal hidden states give zero KL across several chunks.
- `tests/unit/test_layer_swap.py` -- layer swap scores through the chunked head.
- `tests/unit/test_layer_swap.py::test_the_chunked_kl_matches_the_whole_window_kl` -- chunked equals whole-window KL on a tiny model pair.
- Gap: that comparison is not run at full vocabulary scale.
Run: `nice -n 19 make check`.
