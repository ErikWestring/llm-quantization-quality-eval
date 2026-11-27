# ADR-0003: Evaluation only, on public checkpoints pinned by commit

## Context and problem statement
Quantizing models and measuring them are different jobs with different dependencies, and mixing them makes results hard to reproduce. Readers need to rerun a result and get the same weights. If a published row came from the repo's own quantizer, the quantization recipe would become part of that result.

The repo does contain quantizer code (`adapters/quantize/{rtn_int4,prefix_nmse,prefix_layer_nmse}.py`), used by the demo (`app/demo.py`) and the layer-swap analysis (`app/layer_swap.py`). That is a carve-out by design: the demo and the layer-swap analysis exercise the pipeline and the per-layer views, and their output is never a published row (DS-001 Sec 5 says the same). Scope: Hugging Face repositories only; a local path or another hub is not addressed. `repo_id` is an unvalidated string (`core/schema.py`), only the revision is checked, so the schema does not reject a local path; it fails later at the Hub call. A published row is a row in a results file or report that the repo publishes (`results/`); demo and layer-swap output is not one. This ADR relates to ADR-0001: scoring against a BF16 reference means that reference must itself be a pinned checkpoint.

PRD-001 has no FR or AC for pinning, public-only or not-gated checkpoints; this decision supplies the requirement. The sidecar's `implements: PRD-001` names the PRD this decision serves; it does not claim PRD-001 holds the requirement.

Forces: reproducibility of every number, and keeping published rows independent of any quantization recipe.

Flip conditions: if a published row's claim is about a quantization recipe (the recipe is the variable under test, not the checkpoint), the option "quantize and evaluate in one tool" is the right shape and a new ADR supersedes this one. If reproducibility stops being a requirement (a "latest weights are fine" use), the option "evaluate checkpoints by branch name" wins and a new ADR supersedes this one. If configs should name a tag or branch and the SHA be recorded at run time, the option "resolve a tag or branch to a SHA" wins (it needs a run path that calls `resolve_revision` and writes the SHA into the results) and a new ADR supersedes this one.

## Considered options
- **Quantize and evaluate in one tool** -- one install; wins when the recipe is the thing under test.
- **Evaluate checkpoints by branch name** -- always the newest; wins when freshness matters more than repeatability. Rejected: the weights behind a name change.
- **Accept a tag or branch and resolve it to a SHA at run time, recording the SHA** -- `adapters/hf_model.py` has `resolve_revision` for this. Rejected for configs: the pin is then not visible in the config that names the run. `resolve_revision` is defined and tested (`tests/integration/test_hf_model.py`) but no run path calls it; it is a helper for looking up a SHA to put in a config by hand.
- **Pin by SHA and allow gated models with a token** -- widens the model set; rejected because a reader would need the same licence acceptance and token to rerun.
- **Evaluate public checkpoints pinned by full commit SHA** -- fixed weights; wins when results must be reproducible by anyone.

## Decision
For published rows we will evaluate only, never quantize: every model in a config is a Hugging Face repository pinned to a full commit SHA (40 hex, `core/schema.py`), not gated, and every quant in a published row is built and published by another tool. Only the pin and the gated flag are checked by code; the "public" (not private) half and the "no quantizer in a published row" rule are conventions that no code gate enforces (see the list below and the Confirmation gap).

- Enforced: the 40-hex pin, checked when a config is loaded.
- Enforced for one case only: "not gated" is what `check_gated` tests (the Hub gated flag). It runs in two code paths: as a pre-flight (`check_repo_access`) in `qeval smoke` with a config and in `qeval run-all`, which smokes every config first, and on every model load, because `HfModel.load` calls it as its first line before `snapshot_download` (`adapters/hf_model.py`), so `qeval run` and `qeval demo` refuse a gated repo too, at load time and without a pre-flight (so a reference may already be cached). A private repo, and a licence that is restricted but not gated on the Hub, pass the check;
- No schema field, test or import rule rejects a repo-quantized model in a published row.

Pinning makes a result rerunnable only while the repository exists and its pinned commit is still reachable (see Consequences). That a stale pin is found only at download is an accepted limitation;

## Consequences
**Positive:**
- A result names the exact weights it measured.
- By convention (unenforced), no quantizer produces a published row, so the recipe is never part of a result.

**Negative:**
- A new quant must be built and published elsewhere first.
- A gated checkpoint stops `qeval smoke` and `qeval run-all` with a one-line `GatedModel` error that names the licence page and says gated repos are out of scope (raised before any model loads; accepting the licence does not lift it), and stops `qeval run` and `qeval demo` with the same error when the model is loaded, before its weights are downloaded. Gemma- and Llama-class gated bases are excluded until then. How many of the wanted checkpoints this excludes is not counted.
- Every pin in `configs/*.toml` is maintained by hand. There is no pre-run check that a pin still resolves: a force-rewritten or missing SHA is found only when the weights are downloaded (`snapshot_download`), and the recovery is to re-pin the config to a new SHA and rerun. The code sets no offline flag, mirror or cache path, so the default Hugging Face cache is the only thing that can help a machine that already holds that commit.
- A repository that disappears makes its row unreproducible, which defeats the goal of this ADR; the row stays but no one can rerun it.
- its row would not be reproducible by others.

**Reversibility (type-2):** reversing this decision, to allow in-repo quantized rows or unpinned names, only changes which future rows are produced and how a config names a model. Published rows stay valid as records of what was measured, because each is pinned to a commit SHA that does not change; they stay rerunnable only while that commit is reachable (see Negative). The cost of reversal is a new ADR plus a provenance field recording how the quant was made.

## Confirmation
Named tests that fail if the pin or the gated check changes (four; none covers the no-quantizer rule):

- `tests/unit/test_schema.py::test_unpinned_revision_is_refused` -- 40-hex pins only.
- `tests/unit/test_wiring.py::test_check_repo_access_passes_a_gated_refusal_through` -- a gated repo is refused.
- `tests/e2e/test_smoke.py::test_smoke_refuses_a_gated_quant_before_loading_anything` -- smoke raises `GatedModel` and loads nothing.
- `tests/integration/test_hf_model.py::test_gated_repo_is_refused_before_any_download` -- `HfModel.load` refuses a gated repo and no download happens (the load path that `qeval run` and `qeval demo` both go through; no test drives `run` or `demo` itself with a gated repo).

no runnable check exists for either. `nice -n 19 make check` runs lint, types, layers, semgrep and the whole test suite, so it includes the four tests above (runs at G4, the PR gate).
