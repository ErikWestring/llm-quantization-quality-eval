# ADR-0011: The hardware room is checked once, before any download

## Context and problem statement
A recipe can need tens of gigabytes of snapshots and a card with enough memory. Finding out after an hour of downloading that the disk is full, or that the card is too small, wastes the hour and can leave a half-downloaded cache.

## Considered options
- A. Let the run fail where it runs out: no check code to maintain and no stale estimate to trust; the cost is that the failure comes late, after downloads and scoring time are spent.
- B. Refuse on every shortfall: safe, but blocks runs that would finish (a shared card frees up; part of the RAM peak is reclaimable page cache).
- C. Refuse on the shortfalls that make a run impossible, warn on the rest, all before any download (chosen).

## Decision
We will use option C in `adapters/platform/resources.py`. `check_room` reads the recipe's `[hardware]` table (`HardwareNeed`: the peak GPU memory and host RAM of a real run) and the list of `ModelRef`s, and is asked once before any model is fetched.

- Refuse with `ResourceShortfall`: total card memory below the need, and free disk below the size of the snapshots still to download. Snapshots already in the Hugging Face cache are not counted (`try_to_load_from_cache`); remote sizes come from `HfApi`.
- Warn only: free GPU memory below the need (a shared card frees up, and the run waits for it on out-of-memory) and available RAM below the measured peak.
- A dry run reports every line and refuses nothing.
- A network error while sizing a snapshot refuses the run: it raises `ResourceShortfall` like a disk shortfall, so an unknown size is never read as enough room.

## Consequences
- A run doomed by a known shortfall stops in seconds, before it writes anything. A recipe whose `HardwareNeed` was measured too low passes the check; nothing enforces re-measurement.
- The need is a measured number from a real run, so recipes must be re-measured when a model or protocol changes.
- Warnings can still end in an out-of-memory failure on a busy card; that is accepted for a shared machine.

## Confirmation
- `tests/unit/test_resources.py` -- refusal and warning cases, the dry run, the network-error case.
- `tests/unit/test_gpu_check.py` -- the card checks.
Run: `nice -n 19 make check`.
