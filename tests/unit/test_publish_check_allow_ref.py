"""An allowlist entry can name one commit by id prefix, so a past commit is excused alone."""

from pathlib import Path

import pytest
from publish_check_rules.allow import Allow, AllowEntry, load_allow
from publish_check_rules.model import PublishCheckError

_RULE = "COMMIT-SUBJECT-FORMAT"


def _allow(ref: str) -> Allow:
    return Allow(entries=[AllowEntry(rule=_RULE, file="commit", reason="one-off", ref=ref)])


def test_an_entry_with_a_ref_excuses_only_that_commit() -> None:
    allow = _allow("7dbdb365")
    assert allow.permits(_RULE, "commit", "7dbdb365") is True
    assert allow.permits(_RULE, "commit", "7dbdb365ab12") is True
    assert allow.permits(_RULE, "commit", "aaaaaaaa") is False


def test_an_entry_with_a_ref_never_excuses_a_hit_without_one() -> None:
    assert _allow("7dbdb365").permits(_RULE, "commit", "") is False


def test_an_entry_without_a_ref_excuses_every_commit_of_the_rule() -> None:
    allow = _allow("")
    assert allow.permits(_RULE, "commit", "aaaaaaaa") is True
    assert allow.permits(_RULE, "commit") is True


def test_the_rule_and_path_still_have_to_match() -> None:
    allow = _allow("7dbdb365")
    assert allow.permits("COMMIT-SUBJECT-DUP", "commit", "7dbdb365") is False
    assert allow.permits(_RULE, "README.md", "7dbdb365") is False


def test_an_unmatched_ref_entry_is_reported_as_unused() -> None:
    allow = _allow("7dbdb365")
    assert allow.permits(_RULE, "commit", "aaaaaaaa") is False
    assert [e.ref for e in allow.unused({_RULE})] == ["7dbdb365"]


def test_the_loader_reads_the_optional_ref(tmp_path: Path) -> None:
    toml = tmp_path / "allow.toml"
    lines = ["[[allow]]", 'rule = "COMMIT-SUBJECT-FORMAT"', 'file = "commit"']
    lines += ['ref = "7dbdb365"', 'reason = "one-off"']
    _ = toml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert [e.ref for e in load_allow(toml).entries] == ["7dbdb365"]


@pytest.mark.parametrize("bad", ['ref = ""', "ref = 7"])
def test_the_loader_rejects_a_blank_or_non_text_ref(tmp_path: Path, bad: str) -> None:
    toml = tmp_path / "allow.toml"
    _ = toml.write_text(
        f'[[allow]]\nrule = "COMMIT-SUBJECT-FORMAT"\nfile = "commit"\n{bad}\nreason = "r"\n',
        encoding="utf-8",
    )
    with pytest.raises(PublishCheckError, match="'ref' must be a non-empty string"):
        _ = load_allow(toml)
