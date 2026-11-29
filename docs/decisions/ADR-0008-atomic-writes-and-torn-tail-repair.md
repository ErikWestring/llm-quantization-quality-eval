# ADR-0008: Every durable file is written atomically; append-only files repair a torn tail

## Context and problem statement
Runs take hours and are killed: out-of-memory, a shared card taken back, a lost shell. A killed write must never leave a file that a later run or a report reads as complete. Append-only logs have the same problem on their last line.

## Considered options
- A. Plain `write_text` / `open("w")`: simple, a kill leaves a truncated file.
- B. A lock file around every write: needs cleanup of stale locks and a lock protocol.
- C. Write to a unique temp file in the target directory, then atomic rename; for append-only files, drop an unterminated last line (chosen).

## Decision
We will use option C in `adapters/platform/atomic_write.py`.

- `write_bytes_atomic(path, data)` writes a unique temp file beside the target and renames it over the target, so a reader sees the old file or the whole new one. The temp file is removed when the write or the rename fails.
- `partial_path` names in-progress shard files with a `.partial` suffix; `sweep_dead_partials` removes those whose writer is gone. A partial is kept for a 600 s grace period (its writer may be a live process in another container, so a missing pid is not proof), and any partial older than 86 400 s is abandoned whatever its pid.
- `read_whole_lines` returns the complete lines of an append-only file without its torn last line and never writes, so a concurrent appender loses nothing.
- `drop_torn_tail` cuts a torn last line by atomic replace; only the file's single writer calls it, right before it appends.

## Consequences
- A killed run leaves either complete files or `.partial` files that are swept; a resumed run never trusts a half file. A hard kill (SIGKILL) inside `write_bytes_atomic` skips its cleanup and can leave an orphaned `<stem>.*.tmp` beside the target; no reader opens such a file, and nothing sweeps it.
- The pid and age rules are heuristics with named constants; a writer slower than a day would lose its partial.
- No lock files to leak.

## Confirmation
- `tests/unit/test_atomic_write.py` -- atomic create and replace, a failed rename keeps the old file and removes the temp, torn-tail read and repair.
- `tests/unit/test_teacher_cache.py::test_a_killed_write_leaves_no_shard` -- a killed shard write leaves no usable shard.
- `tests/integration/extra/test_cache_behaviour.py` -- the sweep rules through `build()`: dead pid swept, live pid kept, unknown pid kept within the grace period, old partial swept despite a live pid.
Run: `nice -n 19 make check`.
