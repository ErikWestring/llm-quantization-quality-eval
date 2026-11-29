# Licences

qeval itself is MIT licensed (see `LICENSE`). It does not redistribute any model weights or corpus
text: a run downloads each pinned model and corpus from the Hugging Face Hub, and the files a run
writes hold numbers (scores, per-window divergences, per-layer errors) and plots only.

Each model and corpus keeps its own licence. The table lists what the Hub reports for the pinned
repositories; read the model or dataset card before reusing a checkpoint or corpus.

## Models

| Repository | Used as | Licence on the Hub |
|---|---|---|
| `Qwen/Qwen3.5-4B` | reference | Apache-2.0 |
| `Qwen/Qwen3.5-0.8B` | reference (small config) | Apache-2.0 |
| `google/gemma-4-E4B-it` | reference | Apache-2.0 |
| `RedHatAI/Qwen3.5-4B-FP8-dynamic` | quant | Apache-2.0 |
| `RedHatAI/Qwen3.5-4B-quantized.w4a16` | quant | Apache-2.0 |
| `Intel/Qwen3.5-4B-int4-AutoRound` | quant | none declared on the card; it derives from the Apache-2.0 reference |
| `Intel/Qwen3.5-0.8B-int4-AutoRound` | quant (small config) | none declared on the card; it derives from the Apache-2.0 reference |
| `kaitchup/Qwen3.5-0.8B-autoround-W4A16` | quant (small config) | Apache-2.0 |
| `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit` | quant | Apache-2.0 |

## Corpora

| Repository | Licence on the Hub |
|---|---|
| `Salesforce/wikitext` | CC BY-SA 3.0 and GFDL |
| `allenai/c4` | ODC-By |
| `codeparrot/codeparrot-clean-valid` | none declared; the text is code from public repositories under their own licences |

## Dependencies

The direct runtime dependencies are under permissive licences: torch (BSD-style and Apache-2.0),
numpy and scipy (BSD-3-Clause), pydantic, typer and bitsandbytes (MIT), pyarrow, safetensors,
huggingface-hub, datasets, accelerate, transformers, compressed-tensors and auto-round
(Apache-2.0), httpx (BSD-3-Clause) and matplotlib (a BSD-compatible licence). `uv.lock` pins the
exact versions.
