# ADR-0007: The teacher cache is safetensors shards that refuse stale or damaged data

## Context and problem statement
The BF16 reference is scored once and every quantized build is compared against its stored output. A cache that silently serves data from another model, commit, corpus or protocol would make every KL number wrong without any error, and a half-written or bit-flipped shard would do the same.

## Considered options
- A. Recompute the reference for every build: always right, doubles the GPU time per build.
- B. A cache keyed only by file name: fast, cannot tell a stale shard from a good one.
- C. Shards that carry their own identity and a checksum, verified on load (chosen).

## Decision
We will use option C in `adapters/teacher/teacher_cache.py`. One safetensors file per shard lives under `<root>/<key>/` with tensors `<i>.ids`, `<i>.logprobs` and `<i>.tail` per prompt i: the teacher's top-k token ids, their log-probs and the tail mass. The file metadata holds the identity fields and a `tensors_sha256` checksum of the tensor bytes.

- A shard whose identity differs from the request (the `TeacherIdentity` fields model, corpus_version, tokenizer_hash and model_hash, plus `top_k` and the digest of the windowed token ids) raises `CacheMismatch`; a missing cache raises `NoTeacherCache`. Nothing is reused on a mismatch.
- A shard whose bytes do not match its checksum is refused. Older shards without a checksum still load.
- Shards are written through `partial_path` and swept with `sweep_dead_partials` (ADR-0008), so a killed build leaves no usable half shard.
- `topk_kl` scores a student against a cached shard over the teacher's top-k plus one tail bucket, which is exact when teacher and student are the same distribution (ADR-0004).

## Consequences
- The reference is computed once per corpus and protocol; every build reads about 0.2 GB per recipe.
- Changing the model commit, the corpus or the protocol invalidates the cache loudly, never quietly.
- The backward-compatible load of checksum-less shards is the one path where a damaged shard written before checksums could load without error; identity is still compared, so a shard of another model, corpus or protocol is refused. It is a known weakness, not a design goal: rebuilding such a shard adds the checksum.

## Confirmation
- `tests/unit/test_teacher_cache.py` -- rebuild reuses a shard, a mismatch raises, a killed write leaves no shard, a cache built on other kernels, another top-k or other tokens is refused, a malformed shard becomes `CacheMismatch`.
- `tests/unit/test_teacher_runner.py` -- the storage preflight refuses too little or unreadable storage.
- `tests/integration/extra/test_cache_behaviour.py` -- a live writer's partial is kept and a dead one's is swept, a fresh partial of an unknown pid is kept, a partial older than the age limit is swept (`sweep_dead_partials` through `build()`); a shard written before checksums still loads.
- Gap: no test flips tensor bytes against `tensors_sha256`.
Run: `nice -n 19 make check`.
