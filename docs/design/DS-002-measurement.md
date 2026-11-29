---
ds_id: DS-002
status: Approved
implements: PRD-002
requirement_mappings:
  - {ref: "PRD-002 AC-1.1", design_sections: ["DS-002 Sec 6"], component: "DS-002 C-2"}
  - {ref: "PRD-002 AC-1.2", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-2"}
  - {ref: "PRD-002 AC-1.3", design_sections: ["DS-002 Sec 6"], component: "DS-002 C-1"}
  - {ref: "PRD-002 AC-2.1", design_sections: ["DS-002 Sec 3", "DS-002 DSN-1"], component: "DS-002 C-3"}
  - {ref: "PRD-002 AC-2.2", design_sections: ["DS-002 DSN-1"], component: "DS-002 C-3"}
  - {ref: "PRD-002 AC-3.1", design_sections: ["DS-002 Sec 3", "DS-002 DSN-2"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-3.2", design_sections: ["DS-002 DSN-2"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-4.1", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-4.2", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-4.3", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-5.1", design_sections: ["DS-002 Sec 3", "DS-002 DSN-3"], component: "DS-002 C-2"}
  - {ref: "PRD-002 AC-6.1", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-3"}
  - {ref: "PRD-002 AC-7.1", design_sections: ["DS-002 Sec 6"], component: "DS-002 C-1"}
  - {ref: "PRD-002 AC-8.1", design_sections: ["DS-002 DSN-4"], component: "DS-002 C-6"}
  - {ref: "PRD-002 AC-8.2", design_sections: ["DS-002 DSN-4"], component: "DS-002 C-6"}
  - {ref: "PRD-002 AC-8.3", design_sections: ["DS-002 DSN-4", "DS-002 Sec 6"], component: "DS-002 C-6"}
  - {ref: "PRD-002 AC-9.1", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-4"}
  - {ref: "PRD-002 AC-10.1", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-1"}
  - {ref: "PRD-002 AC-11.1", design_sections: ["DS-002 Sec 6"], component: "DS-002 C-2"}
  - {ref: "PRD-002 AC-12.1", design_sections: ["DS-002 Sec 3"], component: "DS-002 C-2"}
components:
  - {id: C-1, name: ScoringInputGate, responsibility: "two schema refusals before any model loads: an unpinned revision (`_require_sha`, core/schema.py) and fewer than 30 windows (`RunConfig._distinct_arms`, core/schema.py); calibration overlap is recorded per quant and shown in the report table column (app/run_eval.py, adapters/report.py), and no warning or failure is raised. The identical-quant refusal is not a pre-scoring gate: it is part of C-2 and fires after scoring"}
  - {id: C-2, name: DivergenceMeter, responsibility: "per-token KL (top-k plus one tail bucket by default, TAIL_FLOOR=1e-6; opt-in full vocabulary `full_kl`; `protocol.kl_method`; ADR-0004, core/scoring/divergence.py), tie-aware top-1 agreement, perplexity change, and median/p99/p99.9/max per-token divergence (core/stats.py); refuses non-finite values naming window indices (app/score_quant.py); refuses an identical quant after scoring it, by comparing its per-window divergence with the reference (`corpus_score`, app/score_quant.py, core/stats.py)"}
  - {id: C-3, name: IntervalEstimator, responsibility: "BCa bootstrap interval of a mean over windows (scipy bootstrap, 10,000 resamples, seeded); fewer than 30 windows raises TooFewSubsets; constant data takes an explicit branch returning (mean, mean, mean), so lower == mean == upper (AC-2.2; `bootstrap_mean_ci`, core/scoring/bootstrap_ci.py; tests/unit/test_bootstrap_ci.py::test_constant_values_give_point_interval)"}
  - {id: C-4, name: NoiseFloorMeter, responsibility: "reference cache (batch 1) rescored at AA_BATCH_SIZE=2 (app/eval_stages.py:81) gives the floor; the multiple is split between two places: core `times_floor` (core/stats.py) only raises ValueError on a floor of zero or below, and the clamp lives at the one call site (app/run_eval.py, `max(floors[name].mean, FLOOR_RESOLUTION_NATS)`, constant FLOOR_RESOLUTION_NATS=1e-7 at app/run_eval.py), applied to the floor's point estimate, not to the interval's upper bound; any other caller of `times_floor` gets the raise. The label, not the multiple, is what the report reads: it is computed in the report adapter (adapters/report.py) and not stored in the results"}
  - {id: C-6, name: ReferenceReuse, responsibility: "reuse a stored reference result only when its identity matches; the noise-floor rescoring is still performed on reuse (app/run_eval.py)"}
interfaces:
  - {name: score_windows, kind: function, signature: "app/score_quant.py; per-window scores of one quant over the shared windows; raises ValueError on non-finite values"}
  - {name: corpus_score, kind: function, signature: "app/score_quant.py; intervals and per-token quantiles from the window scores; same seed and the same model files, same numbers"}
  - {name: TeacherCacheBuilder, kind: class, signature: "adapters/teacher/teacher_cache.py: build (:307) and lookup (:345); load_shard reads a stored shard; a shard whose metadata contradicts its key raises CacheMismatch (raise sites :191, :217, :232, :241, :260, :266, :270, :359; NoTeacherCache at :255 and :348)"}
data_models:
  - {name: CachedPosition, stored_or_sent: true, on_shape_change: reject}
decisions:
  - id: DSN-1
    question: "how to put a confidence interval on a mean over windows"
    reversibility: type-2
    options:
      - {name: "BCa bootstrap over windows", wins_if: "per-window means are the unit of independence and the distribution may be skewed"}
      - {name: "normal approximation", wins_if: "the window count is large and the distribution is symmetric"}
    chosen: "BCa bootstrap over windows (scipy bootstrap, 10,000 resamples, MIN_SUBSETS=30)"
    trade_offs: "costs resampling time; the normal approximation loses because symmetry of per-window divergence is not assumed (skew is not measured here); reverse if the window count makes resampling the dominant cost. Overlapping windows are a known risk to the independence assumption"
  - id: DSN-2
    question: "how to avoid a zero or tiny noise floor in the multiple"
    reversibility: type-2
    options:
      - {name: "clamp the floor at a fixed resolution", wins_if: "kernels can agree exactly so the measured floor can be zero"}
      - {name: "report the multiple as undefined", wins_if: "a zero floor never occurs"}
    chosen: "clamp the floor divisor at FLOOR_RESOLUTION_NATS=1e-7 nats"
    trade_offs: "only the divisor is clamped (the stored floor is unchanged; times_floor raises on a floor <= 0, core/stats.py); a very large multiple is shown as the bound `>10,000x` above _FLOOR_MULTIPLE_CAP=10_000 (adapters/report.py); the stored float32 cache sets the 1e-7 resolution; undefined loses because the report would have a hole; reverse if real runs often measure a floor below the clamp, because the 1e-7 resolution would then cap every multiple"
  - id: DSN-3
    question: "whether quants are compared with one another"
    reversibility: type-1
    options:
      - {name: "no: each quant is measured against the reference only", wins_if: "the tool shows how to run a recipe and measure a model, not rank models"}
      - {name: "paired differences for every pair of quants", wins_if: "readers want a ranking and accept multiplicity risk"}
    chosen: "no comparison between quants; each is scored against the reference only (DS-001 DSN-3)"
    trade_offs: "the stored results hold one score per quant and corpus, so a report cannot print a winner; a reader who wants a ranking compares the rows and their intervals; reverse only if a ranking becomes a product goal, which PRD-001 lists as a non-goal"
  - id: DSN-4
    question: "when a stored reference result is reused"
    reversibility: type-2
    options:
      - {name: "reuse only when model, text, window settings and precision all match", wins_if: "a wrong reuse would silently corrupt every score"}
      - {name: "reuse by file name", wins_if: "cache files are never shared between runs"}
    chosen: "reuse only when model, text, window settings and precision all match"
    trade_offs: "the cache key hashes the four TeacherIdentity fields (model, corpus_version, tokenizer_hash and model_hash) plus top_k and tokens_sha256, the digest of the shard's windowed prompts (`tokens_digest`, teacher_cache.py); the PRD identity elements map as: model to `model` and `model_hash`; text to `corpus_version` and `tokens_sha256`; window settings (ctx, stride) to `tokens_sha256` only, through the token ids they cut; precision (dtype) to `model_hash`, which is a composite string `revision:dtype:stack` (built from the revision, the dtype value and the stack, app/eval_stages.py:150), not a hash; the GDN kernel path is not an identity field and is checked separately (`_check_gdn_kernel`, teacher_cache.py), and a shard written before the kernel path was recorded carries no kernel metadata and passes that check, so such a shard may have been built on a different kernel path (a difference of about 9e-4 KL, per the docstring of `gdn_kernel_path`, teacher_cache.py); a changed field gives a different key, so the reference is rebuilt; a same-key shard with different metadata raises CacheMismatch; the quant stage cannot rebuild (`no_forward` in `app/eval_stages.py` raises RuntimeError); file-name reuse loses because it can serve stale numbers. ADR-0001 covers the KL form; no ADR owns the reuse rule, so the decision is recorded here as type-2 (a stale cache is rebuilt, so it is reversible); reverse if legacy shards without kernel metadata must be refused (reject instead of accept), because that silent hole is the known weakness of the pick"
failure_modes:
  - {interface: score_windows, trigger: "quant identical to the reference", detection: "after scoring (app/score_quant.py, core/stats.py)", behaviour: "refused with an error", blast_radius: "that quant"}
  - {interface: RunConfig, trigger: "fewer than 30 windows", detection: "RunConfig validator `_distinct_arms` (core/schema.py)", behaviour: "configuration refused before any model loads", blast_radius: "the run"}
  - {interface: RunConfig, trigger: "revision is not a full 40-character identifier", detection: "validator `_require_sha` (core/schema.py)", behaviour: "refused naming the revision", blast_radius: "the run"}
  - {interface: score_windows, trigger: "non-finite divergence, top-1 or perplexity", detection: "app/score_quant.py", behaviour: "error naming metric, window indices and count; nothing stored", blast_radius: "that quant and corpus"}
  - {interface: TeacherCacheBuilder, trigger: "stored shard metadata contradicts its key", detection: "`load_shard` and `TeacherCacheBuilder.lookup` in teacher_cache.py", behaviour: "CacheMismatch raised", blast_radius: "the run"}
  - {interface: TeacherCacheBuilder, trigger: "teacher and window counts differ", detection: "count check at scoring", behaviour: "error, nothing stored", blast_radius: "that corpus"}
  - {interface: corpus_score, trigger: "corpus yields fewer than 30 windows after the cut", detection: "`require_bootstrap_windows` (core/schema.py:36-45) in `_load_windows` (app/run_eval.py:82-90), before any model loads", behaviour: "ConfigError naming the corpus and the count; no model is loaded; `TooFewSubsets` stays as the bootstrap's own guard", blast_radius: "the run"}
  - {interface: TeacherCacheBuilder, trigger: "host storage shortage for the cache", detection: "preflight `require_host_storage` before the build (app/eval_stages.py:179; defined adapters/teacher/teacher_runner.py:25)", behaviour: "error raised before any cache is built; atomic-write behaviour of the shard write is not claimed here", blast_radius: "the run"}
nfr_mechanisms:
  - {nfr_id: NFR-1, mechanism: "a fixed seed gives the same numbers on rerun (determinism); agreement of widths across different seeds is expected from the fixed 10,000 resamples, within the 5 % relative width difference of PRD-002 NFR-1, but no test checks that tolerance"}
dependencies: []
observability_hooks: []
testing_hooks: []
spawns: [ADR-0002, ADR-0005, ADR-0006, ADR-0007]
verified_by: [TS-002]
---

# Measurement design (DS-002)

## 1. Implements

PRD-002: report how far each quantized checkpoint moved from the reference, with uncertainty and a noise floor.

## 2. AC coverage map

| AC id | Design answer (section) |
|---|---|
| AC-1.3, AC-7.1 | schema validators before any load, Sec 6 |
| AC-1.1 | identical quant refused after scoring inside C-2 (a wasted scoring pass), Sec 6 |
| AC-10.1 | calibration name recorded with the quant in the stored configuration (core/schema.py) and its overlap with an evaluation corpus stored per quant (core/results.py); the overlap is recorded per quant and shown in the report table column; no warning or failure is raised (PRD AC-10.1), Sec 3 |
| AC-1.2 | divergence meter over the shared windows, Sec 3 |
| AC-11.1 | non-finite refusal naming windows, Sec 6 |
| AC-12.1 | per-token median, p99, p99.9 and max stored, Sec 3 |
| AC-2.1 | seeded BCa bootstrap interval, DSN-1 |
| AC-2.2 | constant data returns lower == mean == upper through an explicit branch of C-3, DSN-1 (test_constant_values_give_point_interval) |
| AC-3.1, AC-3.2 | noise floor from a second scoring of the reference, clamped at a resolution at the app call site (core `times_floor` raises on a floor of zero or below), DSN-2 |
| AC-4.1 to AC-4.3 | label when the interval's lower bound is at or below the upper bound of the floor's interval, Sec 3 |
| AC-5.1 | one score per quant against the reference, no field that relates quants to each other, DSN-3 |
| AC-6.1 | two halves. Resampling: the seed and the fixed resample count make the bootstrap repeat exactly (`test_unweighted_is_plain_mean_and_seed_is_deterministic`). Model scoring: equal values on rerun rest on pinned revisions and the same hardware; no mechanism forces it and no test checks it, Sec 3 |
| AC-8.1, AC-8.2 | identity-checked reuse of the stored reference, DSN-4; the noise-floor rescoring is still performed on reuse |
| AC-8.3 | a shard whose metadata contradicts its key raises CacheMismatch (`load_shard` and `TeacherCacheBuilder.lookup` in teacher_cache.py), DSN-4 |
| AC-9.1 | every quant is stored whatever its numbers, Sec 3 |

## 3. Proposed design

The reference is the configured BF16 checkpoint that every quant is measured against (DS-001 DSN-1). Every quant is scored on the same windows as the reference. The per-window means go into a seeded bootstrap that gives each interval. A second scoring of the reference gives the noise floor.

Windows are cut from the corpus by the protocol's `ctx` and `stride`, and the protocol requires stride equal to ctx (core/schema.py), so windows never overlap and the bootstrap's independence assumption holds. The reference and the quants are scored on exactly the windows built once per corpus (`windows[ref.name]`, app/run_eval.py), so the two cannot end up with different window sets.

The noise floor is the reference's cached log-probabilities (scored at batch size 1) against a second scoring of the same weights on the same windows and cached tokens at `AA_BATCH_SIZE`=2. Batch size is the only configured difference; it can change the kernel path the backend picks, so the floor is a batch-composition contrast, not a general noise bound (DS-001 DSN-2). A quant is labelled "within noise" when its divergence interval's lower bound is at or below the floor's upper bound (the raw bootstrap bound, not clamped; a touch counts as within noise), and "above noise" otherwise (adapters/report.py; PRD-002 OQ-1). This label is derived at report time and not stored, so a consumer of the stored results recomputes it from the interval and the floor. The "times the floor" multiple (abs(mean) divided by the clamped floor mean; `times_floor` applies `abs`, core/stats.py, so the multiple is unsigned) is a separate display figure. It can disagree with the label, because the label compares interval bounds and the multiple compares point estimates.

C-2 stores the per-window means and, per quant and corpus, the median, 99th and 99.9th percentile and maximum of per-token divergence (core/stats.py; `CorpusScore`). If any window yields a non-finite divergence, top-1 or perplexity value, the run raises an error that names the metric, the first window indices and the count, and nothing is stored for that quant and corpus (app/score_quant.py). The seed is `config.protocol.seed`, set in each config (the configs use 0), and the resample count is 10,000 for every interval; the determinism claim holds for one seed.

```mermaid
flowchart LR
  run([run]) --> C1["C-1 ScoringInputGate"]
  C1 -->|"schema checks only"| C2["C-2 DivergenceMeter"]
  C6["C-6 ReferenceReuse"] --> C2
  C2 --> C3["C-3 IntervalEstimator"]
  C2 --> C4["C-4 NoiseFloorMeter"]
  C4 --> result([stored results])
```

The C-6 arrow is a decision, not a data pass-through. C-6 decides whether to reuse or recompute. On a mismatch it rebuilds the reference through the model port (out of scope, Sec 9) and stores it before C-2 reads it.

## 4. Interfaces & data shapes

| Name | Kind | Shape |
|---|---|---|
| score_windows, corpus_score | functions (`score_windows` in app/score_quant.py) | quant and shared windows in; per-window scores, then intervals and quantiles out; same seed, same numbers |
| TeacherCacheBuilder | class (`TeacherCacheBuilder` in adapters/teacher/teacher_cache.py) | identity in; stored shard (build, lookup, load_shard); the quant stage cannot rebuild |
| C-3 bootstrap_mean_ci | function (core/scoring/bootstrap_ci.py) | per-window sums, optional weights and a seed in; `MeanCi` (estimate, BCa low, high) out; raises `TooFewSubsets` under 30 windows |
| C-4 times_floor | function (core/stats.py) | a delta and the floor in; the delta as a multiple of the floor out; raises on a floor of zero or below |
| CorpusScore | stored (core/results.py) | mean_kl, same_top_p and delta_ppl as intervals; median, p99, p99.9 and max per-token KL; times_floor; all required |
| CachedPosition | stored (safetensors) | ids, logprobs and tail per position; a changed shape is rejected (each position must hold exactly k ids, where k is the `top_k` constructor argument of TeacherCacheBuilder; k is hashed into the cache key, `load_shard` in teacher_cache.py) |
| TeacherIdentity | frozen dataclass (core/scoring/judge_models.py) | exactly four fields: model, corpus_version, tokenizer_hash, model_hash; the cache key also hashes `top_k` and a digest of the token ids (teacher_cache.py) |

## 5. Decisions

DSN-1 how to put an interval on a mean: Pick BCa bootstrap because it corrects bias and skew without assuming symmetry.
DSN-2 how to avoid a zero noise floor: Pick a clamp at 1e-7 nats (FLOOR_RESOLUTION_NATS) because kernels can agree exactly.
DSN-3 whether quants are compared with one another: Pick no, because every quant is measured against the reference only;
DSN-4 when a stored reference is reused: Pick all identity fields matching because a wrong reuse corrupts every score. -> ADR-0002 records the noise-floor decision; the reuse contract is DSN-4, and ADR-0007 records the self-validating cache that enforces it.
DSN-5 how much of the vocabulary KL covers: ADR-0004 amends this note. The default is the top-128 plus one tail bucket estimator (`KlMethod.TOPK`, `top_k = 128`) described below, a lower bound on the full-vocabulary KL. `KlMethod.FULL` is the exact switch: per corpus, the reference's float32 log-prob traces go to disk (about 64 to 69 GB for 32 windows), every quant is scored against them with `full_kl`, then the traces are dropped before the next corpus; the A/A floor is measured the same way. Every top-k report says in its caveats that its KL is a lower bound, and `exact_windows` measures the gap. Original rationale of the top-k estimator: Pick KL(reference || quant) over the teacher's cached top-k plus one lumped tail bin (`topk_kl`), because storing the full next-token distribution costs hundreds of KB per position. By the log-sum inequality this is a lower bound on the full-vocabulary KL, short by tail mass times the KL between the conditional tail distributions ( the same top-k plus tail estimator and its bias are stated in arXiv 2607.28026 and 2503.16870; arXiv 2505.12988 and 2606.19558 use top-k KL for quantization for the same storage reason; the direction reference || quant follows arXiv 2407.09141). The exact path is opt-in: with `protocol.exact_windows = N` the first N windows of each corpus also keep the reference's whole float32 log-prob matrix on disk (`FullTraceStore`, adapters/teacher/full_trace.py; ~1 GB per 1024-token window at a 262k vocabulary, refused up front when the disk is short, dropped when the run ends), and each quant is scored on those windows both ways (app/exact_check.py). The report prints top-k KL, exact KL and their gap per quant and corpus (`ExactCheck` in results.json), so the lower-bound claim is measured rather than argued. The layer-swap probe is the other exact full-vocabulary path (`full_kl`, app/layer_swap.py), and `full_kl` is the reference `topk_kl` is tested against.

## 6. Failure modes

| Interface | Trigger | Detection | Behaviour | Blast radius |
|---|---|---|---|---|
| score_windows | identical quant | after scoring (app/score_quant.py, core/stats.py) | refused with an error | that quant |
| score_windows | non-finite divergence, top-1 or perplexity | app/score_quant.py | error naming metric, window indices and count; nothing stored | that quant and corpus |
| RunConfig | fewer than 30 windows, unpinned revision | schema validators `_distinct_arms`, `_require_sha` (core/schema.py) | refused before any load | the run |
| TeacherCacheBuilder | identity differs | different key | reference rebuilt | run time |
| TeacherCacheBuilder | same key, contradicting metadata (AC-8.3); count mismatch | CacheMismatch, count check | error raised | the run or corpus |
| corpus cut | corpus yields fewer than 30 windows after the cut | `require_bootstrap_windows` in `_load_windows` (app/run_eval.py:82-90), before any model loads | ConfigError naming the corpus and the count; no model is scored | the run |
| TeacherCacheBuilder | host storage shortage | preflight `require_host_storage` (app/eval_stages.py:179) | error raised before the build | the run |

The identical-quant check runs inside `corpus_score` (app/score_quant.py) and compares the quant's per-window divergence with the reference's, so it can only fire after the quant has been scored; there is no earlier check, and a full scoring pass is spent before the refusal. Reverse if wasted passes become costly: add a pre-scoring comparison of the quant's identity with the reference.

"Window" and "subset" are one unit: the bootstrap's `sums` argument is the per-window array (`bootstrap_mean_ci(arm.kl, ...)`), so its `MIN_SUBSETS=30` equals the 30-window validator (`RunConfig._distinct_arms`). The validator counts windows from the configured token budget, `(tokens - ctx) // stride + 1`, but the corpus adapter keeps only the tokens it actually read (the text is cut by a characters-per-token estimate, `_CHARS_PER_TOKEN` in adapters/corpus.py), so a short corpus yields fewer windows than the validator assumed. `_load_windows` (app/run_eval.py:82-90) therefore calls `require_bootstrap_windows` (core/schema.py:36-45) on the cut windows of every corpus before any model loads, and a count below 30 raises `ConfigError`; a corpus with fewer tokens than one window is refused earlier still (`ConfigError`, adapters/corpus.py). The bootstrap module's docstring says "disjoint subsets"; with overlapping windows they are not disjoint (see Sec 8).

Failure path: A quant produces a non-finite metric.

```mermaid
sequenceDiagram
    participant S as score_quant
    participant C as stats checks
    participant R as results store
    S->>C: per-window divergence, top-1, perplexity
    C--xS: error naming the metric, window indices and count
    S--xR: nothing stored for that quant and corpus
    Note over S,R: other quants and corpora are unaffected
```

## 7. Cross-cutting

| NFR (PRD id) | Mechanism | Where measured |
|---|---|---|
| NFR-1 | fixed seed and resample count | interval width agreement across seeds, within 5 % relative width difference (PRD-002 NFR-1; not measured: the same-seed determinism is tested, the 5 % tolerance across seeds is not) |

## 8. Risks & assumptions

| Item | Owner | Blocking? | Resolve-by |
|---|---|---|---|
| PRD-002 OQ-1 floor boundary decided: touching the floor is not distinguishable | maintainers | no | done |
| Overlapping windows weaken the independence assumption of the bootstrap | maintainers | yes | the schema refuses a stride below ctx |
| Float32 cache resolution (1e-7 nats) bounds the smallest floor | maintainers | no | done (clamp) |

## 9. Boundaries -- NOT touched

Model loading and corpus tokenization (ports), the report layout, layer analysis.

## 10. Spawned: ADR-0002, ADR-0005, ADR-0006, ADR-0007 (ADR-0001 and ADR-0004 are cited, not spawned here)

DSN-2 records the decision it spawns: measure an A/A noise floor in every run and label each quant within or above it.
