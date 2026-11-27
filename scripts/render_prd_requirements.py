"""Render each PRD's requirements from its `.spec.yaml` into the PRD's markdown, between markers.

Usage: uv run python scripts/render_prd_requirements.py [--check]

Without `--check` the block is rewritten in place; with it, a stale block exits 1 and names the file.
"""

import re
import sys
from pathlib import Path
from typing import cast

import yaml

_PRD_DIR = Path(__file__).resolve().parents[1] / "docs" / "prd"
_START = "<!-- requirements:start (generated from the spec file) -->"
_END = "<!-- requirements:end -->"
_BLOCK = re.compile(re.escape(_START) + r".*?" + re.escape(_END), re.DOTALL)

Row = dict[str, str]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows)
    return lines


def render(spec: dict[str, list[Row]]) -> str:
    """The generated block for one spec: functional and non-functional requirements, then ACs."""
    out = [_START, "", "## Requirements at a glance", ""]
    reqs = [
        (r["id"], r.get("priority", ""), r["text"])
        for key in ("functional_requirements", "non_functional_requirements")
        for r in spec.get(key, [])
    ]
    out += [*_table(("id", "priority", "requirement"), reqs), ""]
    acs = [
        (
            a["id"],
            a["parent_fr"],
            f"given {a['given']}, when {a['when']}, then {a['then']}",
        )
        for a in spec.get("acceptance_criteria", [])
    ]
    out += _table(("AC", "requirement", "criterion"), acs)
    return "\n".join([*out, "", _END])


def _load(spec_path: Path) -> dict[str, list[Row]]:
    loaded = cast(object, yaml.safe_load(spec_path.read_text(encoding="utf-8")))
    if not isinstance(loaded, dict):
        raise ValueError(f"{spec_path}: not a mapping")
    return cast(dict[str, list[Row]], loaded)


def updated_text(md_path: Path) -> str:
    """The PRD markdown with its generated block replaced, appended if it is not there yet."""
    spec_path = md_path.with_suffix(".spec.yaml")
    block = render(_load(spec_path))
    text = md_path.read_text(encoding="utf-8")
    if _BLOCK.search(text):
        return _BLOCK.sub(lambda _m: block, text)
    return text.rstrip("\n") + "\n\n" + block + "\n"


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print(f"usage: render_prd_requirements.py [--check], got {argv}", file=sys.stderr)
        return 2
    check = argv == ["--check"]
    stale: list[str] = []
    for md_path in sorted(_PRD_DIR.glob("PRD-*.md")):
        new = updated_text(md_path)
        if new == md_path.read_text(encoding="utf-8"):
            continue
        stale.append(md_path.name)
        if not check:
            _ = md_path.write_text(new, encoding="utf-8")
    if check and stale:
        print("stale requirements block:", ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
