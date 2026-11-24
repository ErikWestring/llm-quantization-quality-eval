"""Fail when a change adds, removes or renames a module under src/ without updating the docs.

Compares the working tree and index against HEAD. A structural change must touch
docs/architecture.md and docs/arch_module_view.txt in the same commit. Run by `make check`.
"""

from __future__ import annotations

import subprocess
import sys

_MAP_FILES = ("docs/architecture.md", "docs/arch_module_view.txt")


def _changes() -> list[tuple[str, str]]:
    out = subprocess.run(
        ["git", "diff", "--name-status", "--no-renames", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = [tuple(line.split("\t", 1)) for line in out.splitlines()]
    return [(status, path) for status, path in rows] + [("A", p) for p in untracked.splitlines()]


def main() -> int:
    changes = _changes()
    structural = [
        path
        for status, path in changes
        if status in ("A", "D") and path.startswith("src/") and path.endswith(".py")
    ]
    touched = {path for _, path in changes}
    missing = [f for f in _MAP_FILES if f not in touched]
    if structural and missing:
        print(f"modules added or removed: {structural}", file=sys.stderr)
        print(f"update in the same commit: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
