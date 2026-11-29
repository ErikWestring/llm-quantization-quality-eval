# ADR-0009: Layer cost is the KL of the reference with one layer swapped in

## Context and problem statement
A whole-model KL says a build lost quality, not where. The per-layer question is how much each decoder layer of the build costs on its own. Comparing each layer's weights or activations in isolation misses how errors interact, and measuring the build with one layer restored would mix every other layer's error into the answer.

## Considered options
- A. Weight error per layer: cheap, ignores the effect on output probabilities.
- B. Build with one layer restored to the reference: the answer contains the other layers' error.
- C. The reference model with exactly one decoder layer replaced by the build's layer, scored by KL against the reference's own output (chosen).

## Decision
We will use option C in `app/layer_swap.py`. `layer_swap_kl` copies decoder layer `index` of the build into the reference, scores `KL(teacher || reference with that layer)` on a window with the chunked head (ADR-0006), and restores the reference layer afterwards in a `finally`, so it is restored when scoring raises (that path is untested, see Confirmation). A failed restore would corrupt every later layer's KL in the run.

- The build's layer is read back as the dense weights the build applies (packed or scaled weights are unpacked by `dense_layer_state` in `adapters/quantize/prefix_nmse.py`) and loaded with `strict=True`.
- A layer that does not have the reference's tensors (a packed layout that cannot be read back) raises `LayoutMismatch`; nothing is estimated.
- The donor layer is read on the device where its quantized kernels run (`on_device`), then returned to the host (`held_on_host`).

## Consequences
- Each layer's cost is local to that layer and in the same unit as the headline KL, so the per-layer view can sit beside the total. It is a diagnostic, not a decomposition: errors interact across layers, so the per-layer costs are not expected to sum to the whole-model KL, and at the minimum of 30 windows each per-layer interval is wide.
- A run costs one scoring pass per layer; this is why layer analysis is a separate view that can be switched off (`--no-layers`).
- Builds whose layers cannot be read back are refused for the layer view instead of getting an approximate one.

## Reversibility and revisit condition
- Reversible: the layer view is a separate, switchable step (`--no-layers`); dropping it leaves the headline numbers unchanged.
- Revisit if a build layout appears whose layers cannot be read back with the current swap, or if per-layer scores must add up to the whole-model score (they are a diagnostic and do not).

## Confirmation
- `tests/unit/test_layer_swap.py` -- the swap, the reference restored after scoring, the reference left intact after a refused layout (`LayoutMismatch`).
- `tests/unit/test_layer_diff.py` -- per-layer local error and cosine; the tables are covered in `tests/integration/test_prd003_gaps.py` and `tests/unit/shell_extra/test_layer_views_extra.py`.
- Gap: no test makes scoring raise inside the swap, so the `finally` restore on a scoring error is untested.
Run: `nice -n 19 make check`.
