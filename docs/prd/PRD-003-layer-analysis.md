# Layer analysis of a quantized model (PRD-003)
## Problem in context
A quant's divergence says how much was lost, not where. Quantization damage is uneven: some layers and weight types carry most of it, and a recipe can be repaired by treating them differently. This PRD therefore describes diagnostic views of where the error sits. They explain the headline numbers of PRD-002 and never replace them. The FR, AC, NFR and SM fields are in `PRD-003-layer-analysis.spec.yaml`; "Approved" there approves the specification, and the implementation state is per FR. The umbrella is PRD-001; placement in the report is PRD-004.
## Evidence
Key terms:
- Isolated error: output error of one layer when it alone is quantized and fed the reference input.
- Accumulated error: output error of a layer when the quantized build runs freely, so it includes all upstream error.
- Weight type: a module group inside a layer. The rendered views use the groups `self_attn` and `mlp`; per-linear values (for example `mlp.down_proj`) are measured and stored but not rendered.
- Swap divergence: the KL divergence of PRD-002 (mean over windows, against the reference's cached distribution) of the reference after one of its layers is replaced by the quant's layer.
- Layer module: one decoder layer's `self_attn` or `mlp` block, keyed `layers.<i>.<type>`; the unit of the block-error views.
- Layer layout: the number and order of decoder layers and their weight types.
- Packed format: a storage format whose layer tensors cannot be loaded into the reference's layers even when the layout above matches; it is refused by the layer swap, so it gets the FR-7 warning and no swap result.
## Alternatives
Reading the weak layers off the aggregate divergence alone is not done: the aggregate cannot localise damage. Non-goal: any recommendation of a recipe, which stays a non-goal.

<!-- requirements:start (generated from the spec file) -->

## Requirements at a glance

| id | priority | requirement |
|---|---|---|
| FR-1 | SHOULD | For each quant the run reports the output error of every decoder layer, both in isolation and accumulated through the preceding layers. (Goal 4 - Limits first) |
| FR-2 | SHOULD | For each quant the run reports the output error per weight type, per layer. (Goal 4 - Limits first) |
| FR-3 | SHOULD | For each quant the run reports the divergence cost of swapping one layer at a time, in a column titled 'KL with only this layer from the build' (the exact title is load-bearing: it says the figure is the KL divergence of PRD-002 measured with one layer swapped, not a headline value). No label beyond that title marks the figure as a diagnostic. (Goal 4 - Limits first) |
| FR-4 | SHOULD | A quant with fewer decoder layers than the reference is refused for layer views with an error naming the first reference modules its forward pass never reached, and its headline results are still present, with layers.md stating that the views were not measured. (Goal 4 - Limits first) |
| FR-5 | SHOULD | The report holds a table of the largest layer errors per quant, and a layer-swap table. The table of the largest errors is ordered by isolated error, largest first, and names each module (layer and weight type). (Goal 4 - Limits first) |
| FR-6 | SHOULD | The run folder holds a line chart of per-layer error, one layer-by-weight-type heatmap per quant on a colour scale shared by those heatmaps, and one comparison heatmap (quant by weight type, the mean of the per-layer squared relative error over layers with gaps left out, in dB) on its own scale. (Goal 4 - Limits first) |
| FR-7 | SHOULD | A quant stored in a packed format (one whose layer tensors cannot be loaded into the reference's layers even when the layer count, order and weight types match) gets no layer-swap result, with a warning naming its repository and the first mismatch; its other layer views and headline results are still produced. (Goal 4 - Limits first) |
| NFR-1 |  | Layer analysis runs on a small number of windows so that it adds a bounded share of the run time. The test measures the part that can be measured: the analysis reads exactly 4 windows of the first corpus, far fewer than a run scores. The share of total run time is a design bound; no timing is recorded and no check enforces it. |

| AC | requirement | criterion |
|---|---|---|
| AC-1.1 | FR-1 | given a quant of a model with L decoder layers, when layer analysis completes, then the results hold, per layer module (one decoder layer's self_attn or mlp block, key `layers.<i>.<type>`), an isolated (LOCAL) and an accumulated (PROPAGATED) error value for the quant |
| AC-1.2 | FR-1 | given a model whose weights are a deep copy of the reference's, passed to `measure_layer_diff` (the function every real quant goes through), when layer analysis completes, then the isolated and accumulated errors per module equal 0 exactly (the same weights through the same kernels in the same order are bit-identical; AC-3.2 allows 1e-12 because its scoring path reduces over tokens) |
| AC-2.1 | FR-2 | given a quant with W weight types per layer and L layers, when layer analysis completes, then the results hold an error value per layer and weight type, with NaN (left out of means and images) where a layer has no such type |
| AC-3.1 | FR-3 | given a quant of a model with L decoder layers whose layers can be swapped into the reference (otherwise AC-7.1 applies), when layer analysis completes, then the results hold L swap divergence values |
| AC-3.2 | FR-3 | given a layer swapped in from a build identical to the reference, when its swap divergence is measured, then the value is 0 within 1e-12 |
| AC-4.1 | FR-4 | given a quant with fewer layers than the reference, when layer analysis starts, then an error names the first reference modules the quant's forward pass never reached, and the run still writes report.md and results.json with the quant's headline row, with layers.md stating that the views were not measured |
| AC-7.1 | FR-7 | given a quant whose decoder layers do not hold the reference's tensors, when layer analysis runs, then the layer-swap result for the quant is empty, a warning names the quant's repository and the first mismatch (not both layouts), and its per-layer error tables are still written |
| AC-5.1 | FR-5 | given a completed layer analysis, when the layer table is read, then it lists the modules (layer and weight type) per quant ordered by isolated error, the largest first |
| AC-6.1 | FR-6 | given a run with two quants, when the run folder is listed, then it holds the line chart, two per-quant heatmaps and one comparison heatmap |
| AC-6.2 | FR-6 | given two quants with different error ranges, when their images are generated, then both per-quant heatmaps use the same colour scale limits |

<!-- requirements:end -->
