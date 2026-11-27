# Troubleshooting

If a run does not work, go down this list in order: the most likely cause comes first. Each entry
gives the symptom, one command that confirms it and the fix.

Start every time with the dry run. It loads the config, checks that every pinned repository is
reachable and checks the GPU, and it downloads nothing:

```sh
uv run qeval run configs/qwen3.5-4b.toml --dry-run
```

Its first line names the GPU it will use, or says the run will use the CPU. A real run that fails
after it starts writes `FAILED.md` in its report folder with the cause.

## 1. The environment is not the locked one

Symptom: `qeval: command not found`, an `ImportError` or `ModuleNotFoundError` at start, or a
traceback from inside a dependency.

Check: `uv run python --version` prints `Python 3.12.x`, and `uv sync --locked` reports no change.

Fix: install [uv](https://docs.astral.sh/uv/), then run `uv sync --locked --extra recipes` from the
repository root. uv fetches Python 3.12 itself when it is missing. Do not install into a system
Python or an existing virtualenv: every version is pinned in `uv.lock`, and a different torch or
transformers changes the numbers or breaks the loaders.

## 2. The checkpoint format's extra is missing

Symptom: loading a quantized checkpoint fails with an `ImportError` that names
`compressed_tensors`, `auto_round` or `bitsandbytes`.

Check: the table in [recipes.md](recipes.md#install) lists which extra each format needs.

Fix: `uv sync --locked --extra recipes` installs all of them; `--extra ct`, `--extra autoround` or
`--extra bnb` installs only one.

## 3. The GPU check refuses the card

Symptom: the dry run stops with one `error:` line about the GPU. The line says which check failed
and how to fix it:

| The line says | Cause | Fix |
| --- | --- | --- |
| `NVIDIA driver … found; … needs driver R580 or newer` | CUDA 13 needs NVIDIA driver 580 or newer | upgrade the driver; `nvidia-smi` shows the version in its header |
| `NVML could not start` or `NVML could not read the GPU` | the driver library is installed but does not answer (no permission, a half-finished driver update) | check that `nvidia-smi` runs; after a driver update, reboot |
| `cannot read the NVIDIA driver version` | NVML answered, but with no usable version | reinstall the driver |
| `this torch is built for …, not CUDA 13` | torch in the environment is not the locked `+cu130` wheel | `uv sync --locked` |
| `present but torch cannot use them` | the driver and torch disagree, or the device nodes are not visible (containers) | check that `nvidia-smi` runs; in Docker, start with `--gpus all` |
| `has compute capability …; CUDA 13 needs 7.5 or newer` | the GPU is older than Turing; the CUDA 13 wheel has no kernels for it | use a newer GPU, or the CPU demo |
| `the GPU failed a one-tensor test` | the card cannot run a kernel at all | reboot; look for Xid errors in `dmesg` |

A first line of `gpu: none` means the run will use the CPU. That is right on a machine without a
GPU. On a machine with one, check `CUDA_VISIBLE_DEVICES`: empty or `-1` hides every GPU. Only
`demo-cpu` is sized for the CPU; a 4B recipe there takes many hours.

A GPU of compute capability 7.5 (Turing) passes, but bf16 is emulated there: the run is slower and
its numbers need not match `results/` bit for bit.

## 4. The GPU runs out of memory

Symptom: `torch.OutOfMemoryError` (`CUDA out of memory`) during a run, or a report whose layer
views are missing and a warning that the layer-swap KL was skipped.

Check: `nvidia-smi` before the run. Memory used by other processes (a desktop session, a second
job) is not available to the run.

Fix: free the card, or use a GPU with more memory than the recipe's Hardware column in
[recipes.md](recipes.md#shipped-recipes) asks for. `--no-layers` skips the per-layer pass, which is
the part with the highest peak.

## 5. The Hugging Face Hub cannot be reached

Symptom: an `error:` line that says `the Hub could not be read`, sometimes with `offline mode is
enabled`, or, with `HF_HUB_OFFLINE` set, `not on the Hub and not in the local cache` for a corpus
that was never downloaded.

Check: `echo $HF_HUB_OFFLINE` and `curl -sI https://huggingface.co | head -1`.

Fix: unset `HF_HUB_OFFLINE` for the first run, which has to download the models and corpora. Once
the cache holds them, a rerun works offline. Behind a proxy, set `HTTPS_PROXY`. An HTTP 429 means
the Hub is rate-limiting anonymous downloads: wait, or log in with `hf auth login` (a token raises
the limit; no shipped recipe needs one for access).

## 6. A repository is gated

Symptom: an `error:` line that says the repository `is gated on the Hub`, with its licence page.

Cause: qeval scores only public, ungated checkpoints, so anyone can rerun a result without a token
([ADR-0003](decisions/ADR-0003-eval-only-pinned-public-checkpoints.md)). Every shipped recipe is
ungated; this comes from a config you wrote.

Fix: pick an ungated copy of the model pinned by commit hash, or leave that model out.

## 7. The disk is full

Symptom: `error: the Hub cache <dir> has N GiB free; this run downloads M GiB, K GiB short` before
anything loads, or `error: no space left on device writing <file>` later.

Check: `df -h ~/.cache/huggingface` (or `$HF_HOME`) and the folders given to `--cache` and `--out`.

Fix: free space, or point `HF_HOME` (or `HF_HUB_CACHE`) at a larger disk. A 4B recipe downloads the BF16 reference and
each quantized checkpoint, several GB each, plus the corpora.

## 8. The process is killed

Symptom: the run ends with `Killed` and exit status 137, and no `FAILED.md`.

Cause: the kernel's out-of-memory killer. During the per-layer pass the reference's decoder layers,
and the build while its layers are swapped in, are held in host memory, so a run needs host RAM
for about one copy of each model on top of the usual load. Measured peak host RSS was about 19 GiB
for the Qwen3.5-4B recipes (32 GB of RAM is enough) and 35 GiB for Gemma-4-E4B-it (plan for 48 GB).

Check: `dmesg | tail` or `journalctl -k | tail` shows an `oom-kill` line.

Fix: close other programs, add RAM, or run with `--no-layers`.

## 9. The platform is not supported

qeval supports Linux on x86_64 with Python 3.12. The locked torch wheel has no build for macOS or
for Linux on aarch64, and Windows is not tested; WSL 2 with the NVIDIA WSL driver may work but is
not tested either.

## 10. The numbers differ from `results/`

A rerun on the same GPU model, driver and locked environment reproduces `results/`. A different GPU
generation, an emulated bf16 (compute capability below 8.0) or a changed environment can move the
numbers by small amounts. Compare `env.json` from your run with the one in `results/<recipe>/` to
see what differs. How large a difference matters: the noise floor in
[method_evaluation.md](method_evaluation.md).
