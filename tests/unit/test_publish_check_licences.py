"""The licence table must name every repository a shipped config downloads."""

import subprocess
from pathlib import Path

from publish_check_rules.allow import Allow
from publish_check_rules.context import Context
from publish_check_rules.licences import LICENCE_DOC, repo_ids, scan_licence_table

_CONFIG = """
[reference]
repo_id = "org/base"

[[quants]]
repo_id = "org/quant"

[[quants]]
repo_id = "local/rtn-int4"

[[corpora]]
repo_id = "org/text"
"""


def _repo(root: Path, table: str | None) -> Context:
    _ = subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "configs").mkdir()
    _ = (root / "configs" / "run.toml").write_text(_CONFIG, encoding="utf-8")
    if table is not None:
        (root / "docs").mkdir()
        _ = (root / LICENCE_DOC).write_text(table, encoding="utf-8")
    _ = subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return Context(root, Allow())


def test_repo_ids_skips_local_stand_ins() -> None:
    parsed = {
        "reference": {"repo_id": "a/b"},
        "quants": [{"repo_id": "local/x"}, {"repo_id": "c/d"}],
    }
    assert repo_ids(parsed) == {"a/b", "c/d"}


def test_missing_table_is_reported(tmp_path: Path) -> None:
    hits = scan_licence_table(_repo(tmp_path, None)).hits
    assert [h.rule for h in hits] == ["LICENCE-MISSING"]


def test_unlisted_repository_is_reported(tmp_path: Path) -> None:
    hits = scan_licence_table(_repo(tmp_path, "`org/base` `org/quant`\n")).hits
    assert [h.text.split()[0] for h in hits] == ["org/text"]


def test_complete_table_is_clean(tmp_path: Path) -> None:
    ctx = _repo(tmp_path, "`org/base` `org/quant` `org/text`\n")
    assert scan_licence_table(ctx).hits == ()
