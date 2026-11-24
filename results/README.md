# Results

Each folder is one run, named after its configuration. `qeval run-all` also writes an `INDEX.md` that lists the folders holding a report.

## Files in a run folder

| file | holds |
| --- | --- |
| `report.md` | The comparison: a table per corpus with confidence intervals, the noise floor, caveats and the environment. |
| `results.json` | The full record behind the report, with `schema_version` 3. A report is rebuilt from it. |
| `per_window.parquet` | Every window's KL, top-1 agreement and NLL for each arm and corpus. |
| `kl_<corpus>.png` | Mean KL per quant with its interval, one chart per corpus. |
| `layers.md` | Per-module and layer-swap error tables, or the reason the layer views were not measured. |
| `layers.png` | Error by layer for every quant. |
| `heatmap.png` | Layer by weight-type error, the quants side by side; GDN and full-attention layers in separate rows. |
| `env.json` | Python, torch, transformers, GPU and git revision of the run. |
| `run.jsonl` | One JSON record per log event, including every resolved model revision. |
| `FAILED.md` | Present only when a run stopped early: the error and traceback. |

## Regenerating a report

No GPU and no download are needed:

```bash
qeval report results/<run>
```

It reads `results.json` and `per_window.parquet`, and refuses a folder where either is missing, damaged or disagrees with the other.

## Exceptions

- `qwen3.5-4b-wikitext`: `layers.md` has the per-module error and the heatmap, but says the layer-swap KL was not measured. It was run before that measurement existed and has not been re-run; `qwen3.5-4b` and `gemma-4-e4b` carry it for every layer.
