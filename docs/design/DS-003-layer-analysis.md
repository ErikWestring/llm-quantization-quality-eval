---
ds_id: DS-003
status: Approved
implements: PRD-003
requirement_mappings:
  - {ref: "PRD-003 AC-1.1", design_sections: ["DS-003 Sec 3"], component: "DS-003 C-2"}
  - {ref: "PRD-003 AC-1.2", design_sections: ["DS-003 Sec 3"], component: "DS-003 C-2"}
  - {ref: "PRD-003 AC-2.1", design_sections: ["DS-003 Sec 3"], component: "DS-003 C-2"}
  - {ref: "PRD-003 AC-3.1", design_sections: ["DS-003 DSN-1"], component: "DS-003 C-3"}
  - {ref: "PRD-003 AC-3.2", design_sections: ["DS-003 DSN-1"], component: "DS-003 C-3"}
  - {ref: "PRD-003 AC-4.1", design_sections: ["DS-003 DSN-2", "DS-003 Sec 9"], component: "none"}
  - {ref: "PRD-003 AC-7.1", design_sections: ["DS-003 DSN-2", "DS-003 Sec 6"], component: "DS-003 C-3"}
  - {ref: "PRD-003 AC-5.1", design_sections: ["DS-003 Sec 9"], component: "none"}
  - {ref: "PRD-003 AC-6.1", design_sections: ["DS-003 Sec 3"], component: "DS-003 C-5"}
  - {ref: "PRD-003 AC-6.2", design_sections: ["DS-003 DSN-3"], component: "DS-003 C-5"}
components:
  - {id: C-2, name: BlockErrorMeter, responsibility: "adapters/analysis/layer_diff.py (measure_layer_diff, measure_linear_diff; called at app/layer_views.py): per decoder layer an isolated error (LOCAL: the layer fed the reference input) and an accumulated error (PROPAGATED: run freely), plus a cosine statistic (the mean over tokens of the cosine between the quantized and BF16 output vectors, a direction error that rel-L2 mixes with magnitude error: LOCAL_COS and PROPAGATED_COS, layer_diff.py; extra, no PRD-003 AC asks for it; the plots use LOCAL only (adapters/report.py) and the layers.md worst-modules table prints the local and propagated relative L2 and also the LOCAL_COS and PROPAGATED_COS cells (render_layers, adapters/report.py; adapters/layer_tables.py:147-148)); per Linear (per_linear), grouped by module path into weight types for the plots (adapters/report_plots.py), on PROBE_WINDOWS = 4 windows of the first corpus (`app/layer_views.py`-37)"}
  - {id: C-5, name: HeatmapWriter, responsibility: "adapters/report.py with adapters/report_plots.py: layers.png (`layer_line_chart` in adapters/report_plots.py: one line per quant, the LOCAL statistic averaged over weight types by decoder layer, gaps skipped), one heatmap.png with all quants side by side in dB (nmse_db, floor -200 dB) on one shared scale (adapters/report.py:38, :230). Swap results are rendered as a table, never as a heatmap"}
interfaces:
  - {name: _measurer, kind: function, signature: "app/layer_views.py:75-109 (measures each quant inside run_eval_detailed; no function layer_diffs exists); it writes nothing, and `run_report` (app/layer_views.py:139-161) then writes the headline report, per_window.parquet and verify_written, and calls `FileReport.write(results, diffs)` (app/layer_views.py), which re-writes results.json and report.md from the same in-memory results; the layer views land only in layers.md and the PNGs (adapters/report.py); no test compares the headline files before and after the layer pass, so the guarantee that headline numbers are unchanged rests on `render_markdown` and `model_dump_json` being deterministic over the same results object"}
  - {name: layer_swap_kl, kind: function, signature: "app/layer_swap.py:62 (reference, build, windows) -> dict[int, float]; raises LayoutMismatch (a ValueError defined in app), which _swap_kl in app/layer_views.py (not in layer_swap.py) catches"}
data_models:
  - {name: LayerDiff, stored_or_sent: false, on_shape_change: "frozen dataclass in adapters/analysis/layer_diff.py (probe_sha, source_sha, build_sha, per_module, per_linear, swap_kl); `check_fresh` (layer_diff.py) raises StaleMeasurement when a hash differs, but it is implemented and not wired: no production caller (only tests/unit/test_layer_diff.py), and since a LayerDiff is rendered immediately and never persisted, the hashes computed at `app/layer_views.py` guard nothing; not persisted by name, only rendered into the report"}
decisions:
  - id: DSN-1
    question: "how the cost of one layer is isolated"
    reversibility: type-2
    options:
      - {name: "swap one quant layer into the reference and measure divergence", wins_if: "layers share tensor names with the reference (checked at swap time by load_state_dict)"}
      - {name: "infer from block error only", wins_if: "the layer tensors do not match so no swap can run (the FR-7 case; this is also the fallback of DSN-2); the swap is judged, not measured, to say more about output divergence"}
    chosen: "swap one quant layer into the reference and measure divergence"
    trade_offs: "the swap scores full-vocabulary logits, but it keeps only the final hidden states ([T, H]) per window; the full-vocabulary log-probs exist one position chunk at a time through chunked_full_kl (app/layer_swap.py:57, :77-84) (no measured figure; no test exercises the OOM path); cost is linear in layer count x windows; it measures the KL added by swapping that one layer alone, not propagation (C-2 already measures accumulated error); the alternative of block error alone was not measured, only judged to say less about output divergence; skipped with a warning when layer tensors differ"
  - id: DSN-2
    question: "what happens to a quant with a different layout"
    reversibility: type-2
    options:
      - {name: "skip only the layer-swap result for it and keep its headline results and block-error views", wins_if: "a mismatch makes only the swap numbers meaningless; block errors come from the quant's own forward pass and do not depend on tensor names"}
      - {name: "refuse all layer views for it with an error naming both layouts (PRD-003 AC-4.1)", wins_if: "a half-populated layer view would mislead more than none"}
      - {name: "fail the whole run", wins_if: "layer views are the main product"}
    chosen: "skip only the layer-swap result for it and keep its headline results and block-error views"
    trade_offs: "the reader sees a swap section that says \"Layer-swap KL: not measured (the build's layers do not share the reference's tensors)\" (adapters/report.py), so a skipped swap is distinguishable from a zero KL; the message names the layer index and the key difference, not both layouts; this keeps block-error views for a mismatched quant: PRD-003 constraint 1 now gates the swap view alone and says block-error views are not gated, citing this decision, so there is no open conflict; AC-4.1 stays unmet (Sec 9); there is no layout check before the work, so on a mismatch at layer k the k completed swap forward passes are spent and their results are discarded with the empty swap result (reverse if the wasted passes matter: add a pre-swap layout check); a packed-format quant, whose layer tensors cannot be swapped in (PRD-003 FR-7), takes the same skip path"
  - id: DSN-3
    question: "how the images share a scale"
    reversibility: type-2
    options:
      - {name: "one colour scale across all quants of the run", wins_if: "images are compared side by side"}
      - {name: "a scale per image", wins_if: "only one quant is shown"}
    chosen: "one colour scale across all quants of the run"
    trade_offs: "a quiet quant looks pale next to a noisy one, which is the point; the comparison heatmap keeps its own scale"
failure_modes:
  - {interface: layer_swap_kl, trigger: "layer tensors differ from the reference", detection: "load_state_dict(strict=True) inside the swap (no layout check before the block-error passes)", behaviour: "warning, empty swap result; block-error tables still written", blast_radius: "that quant's swap result"}
  - {interface: layer_swap_kl (called from _measurer in app/layer_views.py), trigger: "not enough GPU memory in the swap pass", detection: "torch.OutOfMemoryError (and LayoutMismatch) is caught around layer_swap_kl in app/layer_views.py; no size check before the allocation", behaviour: "a warning is logged and that quant gets no swap numbers (swap column not measured); the block errors and the headline report stand", blast_radius: "the swap column of the quant that ran out of memory"}
nfr_mechanisms:
  - {nfr_id: NFR-1, mechanism: "PROBE_WINDOWS = 4 windows from the first corpus; swap cost still grows linearly with layer count, and block errors cost three cache-free forwards per window (the reference recording each block's input and output, the quant fed those inputs for the local error, the quant run freely for the propagated error; adapters/analysis/layer_diff.py); no timing is recorded and no test or hook checks it, so the bound (PRD-003 NFR-1: at most 25 % of the whole run's time for a two-quant run, not of the headline report write) is a design bound only; PROBE_WINDOWS limits the cost and checks nothing"}
dependencies: ["torch", "numpy", "matplotlib", "core.scoring.divergence.full_kl", "ModelPort.forward_logprobs", "adapters.quantize.prefix_nmse.decoder_layer_list"]
observability_hooks: ["_LOG.info and _LOG.warning per layer and per skipped swap (app/layer_swap.py, `app/layer_views.py`)"]
testing_hooks: ["--layers/--no-layers CLI flag (cli/main.py; the commands default it to on, the `--layers` option in cli/main.py) and ctx.layer_views (default off, app/context.py) toggle the whole step; PRD-003 OQ-1 says layer views are produced only on request, so the CLI default departs from it (accepted or to be fixed: open question (a) in the review log)"]
spawns: [ADR-0009]
verified_by: [TS-003]
---
# Layer analysis design (DS-003)

## 1. Implements

PRD-003: show where in the network each quant loses quality. This is a diagnostic only and never changes the headline numbers.

## 2. AC coverage map

| AC id | Design answer (section) |
|---|---|
| AC-1.1, AC-1.2, AC-2.1 | block error meter, Sec 3 |
| AC-3.1, AC-3.2 | layer swap, DSN-1 |
| AC-7.1 | swap skipped with a warning, block-error tables kept, DSN-2, Sec 6 |
| AC-6.1, AC-6.2 | heatmap writer, DSN-3. layers.png is the line chart AC-6.1 names; its PRD `verified_by` checks the file set exists and tests/unit/test_report_plots.py checks the chart is written with gaps in a layer |

## 3. Proposed design

The layer views are measured during the evaluation, not after it: `_measurer` (app/layer_views.py:75-109) measures each quant on the PROBE_WINDOWS probe windows while `run_eval_detailed` scores it. `run_report` (app/layer_views.py:139-161) then writes the headline report, then per_window.parquet, then calls verify_written, and only then re-writes the report with the layer diffs. The headline files are complete on disk before that second write (each file lands atomically: atomic_write_text at adapters/report.py calls write_bytes_atomic, adapters/platform/atomic_write.py), so a failure in the layer views leaves them intact. A failure is caught per quant: it goes into `failures` and the quants that did measure keep their views (app/layer_views.py:99-105, :154-158); only when no quant measured is the whole layer view skipped (:150-153). The second write re-writes results.json and report.md from the same in-memory results and they carry no layer views; those land only in layers.md and the PNGs (layers.png, heatmap.png). The headline numbers stay unchanged because those two renderings are deterministic, not because the layer pass avoids writing them.

```mermaid
flowchart LR
  head([headline report on disk]) --> C2["C-2 BlockErrorMeter"]
  C2 --> C3["C-3 LayerSwapMeter"]
  C2 --> C5["C-5 HeatmapWriter"]
  C3 --> T["swap table in the report"]
```

The diagram shows what feeds what, not run order. In the run, `_measurer` does C-2 then C-3 for one quant while that quant is scored, then the next quant; C-5 runs only when `run_report` re-writes the report after all quants are scored.

The top-N error table is rendered from the C-2 results (render_layers), not by C-4. The heatmap is rendered from the block-error results when the report is re-written by `run_report`, after the measuring and the swap pass (app/layer_views.py, adapters/report.py).

## 4. Interfaces & data shapes

| Name | Kind | Shape |
|---|---|---|
| _measurer | function | one quant's model in; its LayerDiff out (app/layer_views.py:75-109) |
| layer_swap_kl | function | models, reference, build and probe windows in; KL per layer index out |
| LayerDiff | frozen dataclass | per-module and per-linear error, swap KL per layer, probe, source and build hashes |

## 5. Decisions

DSN-1 how one layer's cost is isolated: Pick a layer swap because it measures that layer's marginal effect on output divergence.
DSN-2 a different layout: Pick skipping the swap for that quant and keeping everything else.
DSN-3 image scale: Pick one scale across all quants. heatmap.png (dB) is one image with the quants side by side on one shared scale; layers.png is a line chart and needs no shared colour scale.

## 6. Failure modes

| Interface | Trigger | Detection | Behaviour | Blast radius |
|---|---|---|---|---|
| layer_swap_kl | layer tensors differ | load_state_dict(strict=True) raising RuntimeError (or ValueError), converted by `_swap_in` to LayoutMismatch | warning, empty swap result; the layers already scored are discarded with it; the quant's headline results and block-error tables are still written | that quant's swap result |
| layer_swap_kl | build has a different decoder layer count | `_swap_in` converts RuntimeError, IndexError and ValueError to LayoutMismatch (app/layer_swap.py), so a layer lookup past the end raises LayoutMismatch; no test makes a build with fewer decoder layers | warning, empty swap result as for a tensor mismatch; the quant's headline results and block-error tables are still written | the quant's swap column |
| _measurer | out of memory | torch.OutOfMemoryError in the swap pass is caught per quant (swap column "not measured"); any other layer-view failure is caught in `FileReport._write_layers` (`adapters/report.py`) | the run degrades: the headline report stands and layers.md names the error. Two ~16 GiB models (Gemma 4 E4B reference plus build) do not fit a 24 GiB card, so there the layer views are skipped; they need a larger GPU | per-layer views only |

The all-or-nothing loss is accepted; reverse if layer runs become long: write layers.md incrementally per quant or guard the swap per quant after the block errors.

Failure path: The layer-swap pass meets a layer mismatch.

```mermaid
sequenceDiagram
    participant V as layer_views
    participant K as layer_swap_kl
    participant Q as _swap_in
    V->>K: reference plus one quant layer at a time
    K->>Q: load_state_dict(strict=True)
    Q--xK: LayoutMismatch
    K-->>V: empty swap result, warning
    Note over V: the headline report is already written
```

## 7. Cross-cutting

| NFR (PRD id) | Mechanism | Where measured |
|---|---|---|
| NFR-1 | PROBE_WINDOWS = 4 | not measured and no mechanism checks it; no timing is recorded. The PRD bound is 25 % of total run time for a two-quant run, so the denominator is the whole run, not the headline report write; no log line gives either figure |

## 8. Risks & assumptions

| Item | Owner | Blocking? | Resolve-by |
|---|---|---|---|
| Swap pass needs memory for full-vocabulary logits; gc.collect and empty_cache run once before it (app/layer_views.py) and the reference stays resident; the swap then allocates unconditionally and relies on the OOM error as the failure mode (no size estimate or guard) | DS-003 C-3 | no | tests/unit/test_failure_paths.py covers the degraded run |

## 9. Boundaries -- NOT touched

Headline numbers, quantization, mixed-precision recommendations. Surface owned by this design: the per_linear measurements, the top-N error table, the swap table, the heatmaps (layers.png and one heatmap per quant, adapters/report.py) and the --layers/--no-layers flag.


## 10. Spawned: ADR-0009
