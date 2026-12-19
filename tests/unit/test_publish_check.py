"""Unit tests for the publication gate: a clean throwaway repo passes, each planted leak fires its rule."""

import os
import re
import struct
import subprocess
import sys
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "publish_check.py"
_HIT_LINE = re.compile(r"^\S.*?:\d+: ([A-Z0-9-]+): ", re.MULTILINE)
_REQUIRED_IGNORES = [
    *(".claude/", "CLAUDE.md", "SESSION_LOG.md", ".SESSION.md", "files_too_long.md*", "_digest.md"),
    *("docs/index/", "docs/plans/", ".hypothesis/", ".pytest_cache/", ".ruff_cache/"),
    *(".grimp_cache/", ".import_linter_cache/", ".coverage*", "htmlcov/", "coverage.xml"),
    *("mutants/", ".benchmarks/", "*.log", "cache/", ".venv/", "*.lock", "!uv.lock"),
]

_NOREPLY = "1+adalovelace@users.noreply.github.com"
_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "Ada Lovelace",
    "GIT_COMMITTER_NAME": "Ada Lovelace",
    "GIT_AUTHOR_EMAIL": _NOREPLY,
    "GIT_COMMITTER_EMAIL": _NOREPLY,
}
_MIT = (
    "MIT License\n\nCopyright (c) The demo authors\n\nPermission is hereby granted, free of charge, "
    "to any person obtaining a copy of this software.\n"
)
_CLEAN_FILES = {
    "README.md": (
        "# Demo\n\nScores text files and prints one number per file, with a confidence interval.\n\n"
        "## Install\n\nRun `pip install demo`. Read [the guides](docs/) for more.\n"
    ),
    "docs/guide.md": "# Guide\n\nHow to read the scores.\n",
    "LICENSE": _MIT,
    "CONTRIBUTING.md": "# Contributing\n\nRun the checks before opening a pull request.\n",
    "SECURITY.md": "# Security\n\nReport vulnerabilities through a private advisory.\n",
    "CODE_OF_CONDUCT.md": "# Code of conduct\n\nBe kind and specific.\n",
    "CHANGELOG.md": "# Changelog\n\n## 0.1.0\n\n- First release.\n",
    "src/pkg/__init__.py": "",
    "src/pkg/mod.py": '"""A module."""\n\nVALUE = 1\n',
    ".gitignore": "\n".join(_REQUIRED_IGNORES) + "\n",
}


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **_GIT_ENV, **(env or {})},
    )
    return done.stdout


def _write(root: Path, files: dict[str, str | bytes]) -> None:
    for name, content in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            _ = target.write_bytes(content)
        else:
            _ = target.write_text(content, encoding="utf-8")


def _commit(root: Path, files: dict[str, str | bytes], message: str = "fix: adjust things") -> None:
    _write(root, files)
    _ = _git(root, "add", "-f", "--", *files)
    _ = _git(root, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _ = _git(tmp_path, "init", "-q", "-b", "main")
    _ = _git(tmp_path, "config", "user.name", "Ada Lovelace")
    _ = _git(tmp_path, "config", "user.email", _NOREPLY)
    _commit(tmp_path, dict(_CLEAN_FILES), "feat: add the demo module")
    return tmp_path


def _run(root: Path, group: str = "all", *extra: str) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, str(_SCRIPT), group, "--root", str(root), "--no-external", *extra]
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def test_without_user_name_the_head_author_feeds_the_name_rules(repo: Path) -> None:
    _plant_name(repo)
    _ = _git(repo, "config", "--unset", "user.name")
    argv = [sys.executable, str(_SCRIPT), "all", "--root", str(repo), "--no-external"]
    done = subprocess.run(
        argv, capture_output=True, text=True, check=False, env={**os.environ, **_GIT_ENV}
    )
    assert "TEXT-NAME" in set(_HIT_LINE.findall(done.stdout)), done.stdout + done.stderr


def test_the_project_author_feeds_the_name_rules_whoever_committed_last(repo: Path) -> None:
    _plant_name(repo)
    _commit(repo, {"pyproject.toml": '[project]\nauthors = [{ name = "Ada Lovelace" }]\n'})
    bot = "--author=dependabot[bot] <bot@users.noreply.github.com>"
    _ = _git(repo, "commit", "-q", "--amend", "--no-edit", bot)
    _ = _git(repo, "config", "--unset", "user.name")
    argv = [sys.executable, str(_SCRIPT), "all", "--root", str(repo), "--no-external"]
    done = subprocess.run(
        argv, capture_output=True, text=True, check=False, env={**os.environ, **_GIT_ENV}
    )
    assert "TEXT-NAME" in set(_HIT_LINE.findall(done.stdout)), done.stdout + done.stderr


def _fired(root: Path, group: str = "all") -> set[str]:
    return set(_HIT_LINE.findall(_run(root, group).stdout))


def _allow_file(root: Path, body: str) -> None:
    _write(root, {"scripts/publish_check_allow.toml": body})


def _plant_email(root: Path) -> None:
    _commit(root, {"src/pkg/contact.py": f'OWNER = "dev{"@"}example.org"\n'})


def _plant_name(root: Path) -> None:
    _commit(root, {"docs/notes.md": "Written by Lovelace.\n"})


def _plant_date(root: Path) -> None:
    _commit(root, {"docs/notes.md": f"Released {'-'.join(['2024', '05', '17'])}.\n"})


def _plant_home_path(root: Path) -> None:
    _commit(root, {"src/pkg/paths.py": f'ROOT = "/{"home"}/someone/data"\n'})


def _plant_secret(root: Path) -> None:
    _commit(root, {"src/pkg/keys.py": f'TOKEN = "ghp_{"a1B2c3D4e5" * 4}"\n'})


def _plant_big_blob(root: Path) -> None:
    _commit(root, {"data/big.txt": "x" * 600_000 + "\n"})


def _plant_trailer(root: Path) -> None:
    trailer = "Co-Authored-" + "By: Helper <h@users.noreply.github.com>"
    _commit(root, {"src/pkg/more.py": "MORE = 2\n"}, f"fix: tweak\n\n{trailer}\n")


def _plant_copyright(root: Path) -> None:
    body = "Keeps the parser strict. Copyright (c) The demo authors"
    _commit(root, {"src/pkg/strict.py": "STRICT = 1\n"}, f"fix: tighten the parser\n\n{body}\n")


def _plant_deleted_private_path(root: Path) -> None:
    _commit(root, {".claude/notes.md": "scratch\n"})
    _ = _git(root, "rm", "-q", "-r", "--", ".claude")
    _ = _git(root, "commit", "-q", "-m", "fix: tidy")


def test_clean_repo_passes_every_check(repo: Path) -> None:
    assert _fired(repo) == set()


def test_cli_exits_zero_on_clean_repo_and_prints_a_summary(repo: Path) -> None:
    done = _run(repo)
    assert done.returncode == 0, done.stdout
    assert "TEXT-EMAIL" in done.stdout
    assert "files=" in done.stdout
    assert "checks, 0 hits" in done.stdout


@pytest.mark.parametrize(
    ("plant", "expected"),
    [
        (_plant_email, {"TEXT-EMAIL", "HIST-EMAIL"}),
        (_plant_name, {"TEXT-NAME", "HIST-NAME"}),
        (_plant_date, {"TEXT-DATE-ISO"}),
        (_plant_home_path, {"TEXT-PATH-HOME", "HIST-PATH-HOME"}),
        (_plant_secret, {"TEXT-SECRET-PREFIX", "HIST-SECRET-PREFIX"}),
        (_plant_big_blob, {"TREE-SIZE-MAX", "HIST-BLOB-MAX"}),
        (_plant_trailer, {"COMMIT-BODY-COAUTHOR"}),
        (_plant_copyright, {"COMMIT-BODY-COPYRIGHT"}),
        (_plant_deleted_private_path, {"HIST-PRIVATE-PATH"}),
    ],
)
def test_planted_leak_fires_exactly_its_rules(
    repo: Path,
    plant: Callable[[Path], None],
    expected: set[str],
) -> None:
    plant(repo)
    fired = _fired(repo)
    assert expected <= fired
    assert fired - expected <= {"TEXT-SECRET-ENTROPY", "HIST-SECRET-ENTROPY"}


def test_hit_lines_use_file_line_rule_text_format(repo: Path) -> None:
    _plant_home_path(repo)
    done = _run(repo, "tree")
    assert done.returncode == 1
    assert "src/pkg/paths.py:1: TEXT-PATH-HOME:" in done.stdout


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be"])
def test_an_email_in_a_utf16_file_fires_in_tree_and_history(repo: Path, encoding: str) -> None:
    text = f'OWNER = "dev{"@"}example.org"\n'
    bom = b"\xfe\xff" if encoding == "utf-16-be" else b""  # Python's utf-16 writes its own BOM
    _commit(repo, {"logs/export.txt": bom + text.encode(encoding)})
    assert {"TEXT-EMAIL", "HIST-EMAIL"} <= _fired(repo)


def test_a_dependabot_branch_is_not_scanned_as_history(repo: Path) -> None:
    """Dependabot's branches carry GitHub as committer and a support address in the message."""
    _ = _git(repo, "checkout", "-q", "-b", "bot")
    _commit(
        repo, {"bump.txt": "1\n"}, f"build: bump a dependency\n\nAsk {'support' + '@'}github.com"
    )
    sha = _git(repo, "rev-parse", "HEAD").strip()
    _ = _git(repo, "checkout", "-q", "main")
    _ = _git(repo, "branch", "-D", "bot")
    _ = _git(repo, "update-ref", "refs/remotes/origin/dependabot/uv/bump-1", sha)
    assert _fired(repo) == set()


def test_another_remote_branch_still_fires_hist_refs(repo: Path) -> None:
    _ = _git(repo, "update-ref", "refs/remotes/origin/feature/x", "HEAD")
    assert "HIST-REFS" in _fired(repo)


def test_noreply_email_is_allowed(repo: Path) -> None:
    _commit(repo, {"docs/who.md": f"Contact {_NOREPLY}\n"})
    assert "TEXT-EMAIL" not in _fired(repo)


def test_name_is_allowed_in_license_and_citation(repo: Path) -> None:
    _commit(repo, {"LICENSE": "Copyright Ada Lovelace\n", "CITATION.cff": "authors: Lovelace\n"})
    assert "TEXT-NAME" not in _fired(repo)


def test_deleted_private_path_is_not_a_tree_hit(repo: Path) -> None:
    _plant_deleted_private_path(repo)
    assert "PATH-CLAUDE-DIR" not in _fired(repo)


def test_tracked_private_files_fire_path_rules(repo: Path) -> None:
    _commit(
        repo, {".claude/x.md": "a\n", "CLAUDE.md": "b\n", "run.log": "c\n", "w.safetensors": "d\n"}
    )
    assert {"PATH-CLAUDE-DIR", "PATH-CLAUDE-MD", "PATH-LOG-LOCK", "PATH-WEIGHTS"} <= _fired(repo)


def test_uv_lock_is_not_a_forbidden_lock_file(repo: Path) -> None:
    _commit(repo, {"uv.lock": "version = 1\n"})
    assert "PATH-LOG-LOCK" not in _fired(repo)


def test_docs_wording_and_process_words_fire(repo: Path) -> None:
    _commit(repo, {"docs/a.md": "This is not yet done; see the ledger.\n"})
    assert {"DOCS-STATUS", "DOCS-PROCESS"} <= _fired(repo)


def test_code_ids_and_markers_fire(repo: Path) -> None:
    _commit(repo, {"src/pkg/ids.py": f"# {'TASK'}-12 and {'DS'}-001\n# {'TO'}{'DO'} later\n"})
    assert {"CODE-TASK-ID", "CODE-SPEC-ID", "CODE-MARKER"} <= _fired(repo)


def test_broken_relative_link_fires_and_valid_one_does_not(repo: Path) -> None:
    _commit(repo, {"docs/a.md": "[ok](../README.md) [bad](missing.md) [web](https://x.org)\n"})
    out = _run(repo, "docs").stdout
    assert "docs/a.md:1: DOCS-LINKS: broken relative link: missing.md" in out
    assert out.count("DOCS-LINKS:") == 1


def test_commit_subject_and_email_rules_fire(repo: Path) -> None:
    _ = _git(
        repo,
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "Updated stuff",
        env={"GIT_AUTHOR_EMAIL": f"a{'@'}b.org"},
    )
    assert {"COMMIT-SUBJECT-FORMAT", "COMMIT-AUTHOR-EMAIL"} <= _fired(repo)


def test_a_dependabot_commit_made_on_github_is_allowed(repo: Path) -> None:
    message = f"build(deps): bump x\n\nSigned-off-by: dependabot[bot] <support{'@'}github.com>"
    env = {"GIT_COMMITTER_EMAIL": f"noreply{'@'}github.com"}
    _ = _git(repo, "commit", "-q", "--allow-empty", "-m", message, env=env)
    assert not {"COMMIT-COMMITTER-EMAIL", "COMMIT-MSG-PRIVATE"} & _fired(repo)


def test_the_github_committer_address_is_not_accepted_as_an_author(repo: Path) -> None:
    env = {"GIT_AUTHOR_EMAIL": f"noreply{'@'}github.com"}
    _ = _git(repo, "commit", "-q", "--allow-empty", "-m", "fix: adjust", env=env)
    assert "COMMIT-AUTHOR-EMAIL" in _fired(repo)


def test_unpinned_dependency_and_ci_action_fire(repo: Path) -> None:
    pyproject = '[project]\nname = "x"\ndependencies = ["numpy>=1.0"]\n'
    workflow = "name: ci\njobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n"
    _commit(repo, {"pyproject.toml": pyproject, ".github/workflows/ci.yml": workflow})
    assert {"DEPS-PIN", "CI-USES-PINNED", "CI-PERMISSIONS", "CI-CHECKOUT-CREDENTIALS"} <= _fired(
        repo
    )


def test_results_missing_files_fire(repo: Path) -> None:
    _commit(repo, {"configs/a.toml": 'x = "1"\n', "results/a/report.md": "ok\n"})
    assert "RESULTS-FILES" in _fired(repo)


def test_readme_number_missing_from_results_fires(repo: Path) -> None:
    _commit(repo, {"README.md": "KL is 0.12345 here.\n", "results/a/report.md": "0.99999\n"})
    assert "README-NUMBERS" in _fired(repo)


@pytest.mark.parametrize("claim", ["0.1234567", "0.1234", "10.123"])
def test_readme_number_that_is_only_a_prefix_or_tail_of_a_result_fires(
    repo: Path, claim: str
) -> None:
    results = '{"mean_kl": 0.12345678912345678, "big": 110.1234}'
    files: dict[str, str | bytes] = {
        "README.md": f"KL is {claim} here.\n",
        "results/a/results.json": results,
    }
    _commit(repo, files | {"results/a/report.md": "| q | 0.1235 |\n"})
    assert "README-NUMBERS" in _fired(repo)


@pytest.mark.parametrize("claim", ["0.1235", "0.123457", "110.123"])
def test_readme_number_that_rounds_a_result_or_matches_the_table_passes(
    repo: Path, claim: str
) -> None:
    results = '{"mean_kl": 0.12345678912345678, "big": 110.1234}'
    files: dict[str, str | bytes] = {
        "README.md": f"KL is {claim} here.\n",
        "results/a/results.json": results,
    }
    _commit(repo, files | {"results/a/report.md": "| q | 0.1235 |\n"})
    assert "README-NUMBERS" not in _fired(repo)


def test_retired_terms_come_from_the_allowlist_file(repo: Path) -> None:
    _commit(repo, {"docs/a.md": "Uses oldtool here.\n"})
    assert "TEXT-RETIRED" not in _fired(repo)
    _allow_file(repo, '[retired]\nterms = ["oldtool"]\n')
    assert "TEXT-RETIRED" in _fired(repo)


def test_allowlist_entry_silences_a_hit(repo: Path) -> None:
    _commit(repo, {"data/big.txt": "x" * 200_000})
    assert "TREE-SIZE-MEDIUM" in _fired(repo)
    entry = '[[allow]]\nrule = "TREE-SIZE-MEDIUM"\nfile = "data/big.txt"\nreason = "generated by a script"\n'
    _allow_file(repo, entry)
    done = _run(repo)
    assert "TREE-SIZE-MEDIUM:" not in done.stdout
    assert "ALLOW-STALE" not in done.stdout


def test_stale_allowlist_entry_is_an_error(repo: Path) -> None:
    _allow_file(repo, '[[allow]]\nrule = "TEXT-EMAIL"\nfile = "gone.md"\nreason = "was needed"\n')
    done = _run(repo, "tree")
    assert done.returncode == 1
    assert "ALLOW-STALE" in done.stdout


def test_allowlist_for_a_rule_outside_the_selected_group_is_not_stale(repo: Path) -> None:
    _allow_file(repo, '[[allow]]\nrule = "DOCS-STATUS"\nfile = "gone.md"\nreason = "was needed"\n')
    assert "ALLOW-STALE" not in _run(repo, "tree").stdout


def test_allowlist_entry_without_reason_stops_the_run(repo: Path) -> None:
    _allow_file(repo, '[[allow]]\nrule = "TEXT-EMAIL"\nfile = "a.md"\nreason = " "\n')
    done = _run(repo)
    assert done.returncode == 2
    assert "reason" in done.stderr


_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png(*text_chunks: tuple[str, str]) -> bytes:
    """A 1x1 PNG with the given tEXt (key, value) chunks."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    texts = b"".join(chunk(b"tEXt", f"{k}\0{v}".encode("latin-1")) for k, v in text_chunks)
    pixels = chunk(b"IDAT", zlib.compress(b"\0\0"))
    return _PNG_SIG + header + texts + pixels + chunk(b"IEND", b"")


_MARK_OPEN, _MARK_CLOSE = "<" * 7, ">" * 7
_PYPROJECT_FULL = (
    '[project]\nname = "demo"\nversion = "0.1.0"\n'
    'description = "Scores text files with confidence intervals."\nreadme = "README.md"\n'
    'requires-python = ">=3.12"\nlicense = "MIT"\nauthors = [{ name = "Demo" }]\n'
    'keywords = ["demo"]\nclassifiers = ["Programming Language :: Python :: 3.12"]\n'
    'dependencies = []\n\n[project.urls]\nRepository = "https://example.org/demo"\n\n'
    '[tool.ruff.lint]\nselect = ["E", "F", "W", "I", "B", "UP", "SIM", "RUF", "PT", "S", "T20", '
    '"PGH", "PL", "ERA"]\n'
)

# (files to commit, the one rule that must fire, the group to run)
_RULE_PLANTS: list[tuple[dict[str, str | bytes], str, str]] = [
    ({"src/pkg/c.py": f"{_MARK_OPEN} HEAD\nA = 1\n{_MARK_CLOSE} other\n"}, "FMT-CONFLICT", "format"),
    ({"src/pkg/c.py": b"A = 1\r\nB = 2\r\n"}, "FMT-CRLF", "format"),
    ({"src/pkg/c.py": b"\xef\xbb\xbfA = 1\n"}, "FMT-BOM", "format"),
    ({"src/pkg/c.py": "A = 1  \n"}, "FMT-TRAILING-WS", "format"),
    ({"src/pkg/c.py": "A = 1"}, "FMT-FINAL-NEWLINE", "format"),
    ({"src/pkg/c.py": "if True:\n\tA = 1\n"}, "FMT-TAB-INDENT", "format"),
    ({"data/empty.txt": ""}, "TREE-EMPTY-FILE", "tree"),
    ({"src/pkg/Mod.py": "B = 2\n"}, "TREE-CASE-COLLISION", "tree"),
    ({"docs/my notes.txt": "notes\n"}, "TREE-FILENAME", "tree"),
    ({"docs/plot.png": _png(("Author", "someone"))}, "TREE-IMAGE-METADATA", "tree"),
    ({"docs/photo.jpg": b"\xff\xd8\xff\xe1\x00\x10Exif\x00\x00rest"}, "TREE-IMAGE-METADATA", "tree"),
    ({"src/pkg/d.py": "def f() -> None:\n    break" + "point()\n"}, "CODE-DEBUGGER", "code"),
    ({"docs/a.md": "# A\n\n" + "Lorem " + "ipsum dolor.\n"}, "DOCS-PLACEHOLDER-URL", "docs"),
    ({"docs/a.md": "# A\n\nSee [b](guide.md#nowhere).\n"}, "DOCS-ANCHORS", "docs"),
    ({"docs/a.md": "# A\n\n![](../docs/guide.md)\n"}, "DOCS-IMAGE-ALT", "docs"),
    ({"docs/a.md": '# A\n\n<img src="x.png">\n'}, "DOCS-IMAGE-ALT", "docs"),
    ({"docs/a.md": "# A\n\n### Deep\n"}, "DOCS-HEADINGS", "docs"),
    ({"docs/a.md": "# A\n\n# B\n"}, "DOCS-HEADINGS", "docs"),
    ({"docs/a.md": "# A\n\n```\nls\n```\n"}, "DOCS-FENCE-LANG", "docs"),
    ({"docs/a.md": "# A\n\nRead the the guide.\n"}, "DOCS-REPEATED-WORD", "docs"),
    ({"docs/deep/x.md": "# X\n\nText.\n"}, "DOCS-ORPHAN", "docs"),
    ({"LICENSE": "Copyright [year] [fullname]\n"}, "REPO-LICENSE", "repo"),
    ({"pyproject.toml": _PYPROJECT_FULL.replace('"MIT"', '"Apache-2.0"')}, "REPO-LICENSE", "repo"),
    ({"pyproject.toml": _PYPROJECT_FULL.replace("0.1.0", "0.2.0")}, "REPO-VERSION", "repo"),
    ({"src/pkg/__init__.py": '__version__ = "0.3.0"\n'}, "REPO-VERSION", "repo"),
    ({"CITATION.cff": "cff-version: 1.2.0\ntitle: demo\n"}, "REPO-CITATION", "repo"),
    ({"pyproject.toml": '[project]\nname = "demo"\n'}, "REPO-METADATA", "repo"),
    ({"README.md": "Scores text files and prints numbers for every one of them.\n"}, "REPO-README", "repo"),
    ({"README.md": "# Demo\n\nShort.\n\n## Install\n\nRun it.\n"}, "REPO-README", "repo"),
    ({"README.md": _CLEAN_FILES["README.md"] + "\n![ci](https://github.com/o/demo/actions/workflows/gone.yml/badge.svg)\n"}, "REPO-BADGES", "repo"),
    ({"README.md": _CLEAN_FILES["README.md"] + "\nClone https://github.com/o/other-project.git\n"}, "REPO-BADGES", "repo"),
    ({"CHANGELOG.md": "# Changelog\n\n## Recent stuff\n\n- Things.\n"}, "REPO-CHANGELOG", "repo"),
]  # fmt: skip


@pytest.mark.parametrize(("files", "rule", "group"), _RULE_PLANTS)
def test_planted_problem_fires_its_rule(
    repo: Path, files: dict[str, str | bytes], rule: str, group: str
) -> None:
    _commit(repo, files)
    assert rule in _fired(repo, group)


def test_missing_community_file_fires(repo: Path) -> None:
    _ = _git(repo, "rm", "-q", "--", "SECURITY.md")
    _ = _git(repo, "commit", "-q", "-m", "docs: drop the policy")
    assert "REPO-FILES" in _fired(repo, "repo")


def test_executable_bit_without_shebang_and_symlink_fire(repo: Path) -> None:
    _commit(repo, {"data/table.csv": "a,b\n", "scripts/run.sh": "#!/bin/sh\necho ok\n"})
    _ = _git(repo, "update-index", "--chmod=+x", "data/table.csv", "scripts/run.sh")
    (repo / "docs" / "link.md").symlink_to("guide.md")
    _ = _git(repo, "add", "docs/link.md")
    _ = _git(repo, "commit", "-q", "-m", "chore: modes")
    out = _run(repo, "tree").stdout
    assert "data/table.csv:0: TREE-MODE: executable bit without a shebang" in out
    assert "docs/link.md:0: TREE-MODE: symbolic link" in out
    assert "scripts/run.sh" not in out


_CLEAN_PLANTS: list[dict[str, str | bytes]] = [
    {"docs/plot.png": _png(("Software", "matplotlib"))},
    {"Makefile": "check:\n\tpytest\n"},
    {"docs/guide.md": "# Guide\n\n## Run\n\n## Run\n\nSee [again](#run-1) and [`code` part](#code-part).\n\n## `code` part\n"},
    {"docs/guide.md": "# Guide\n\n````markdown\n```\nnested\n```\n````\n\nWe saw that that works.\n"},
    {"docs/guide.md": "# Guide\n\n![a plot](plot.png)\n", "docs/plot.png": _png()},
    {"pyproject.toml": _PYPROJECT_FULL},
    {"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - first\n\n- First release.\n"},
    {"README.md": _CLEAN_FILES["README.md"] + "\nSee [Actions](https://github.com/actions/checkout).\n"},
]  # fmt: skip


@pytest.mark.parametrize("files", _CLEAN_PLANTS)
def test_clean_variants_fire_nothing(repo: Path, files: dict[str, str | bytes]) -> None:
    _commit(repo, files)
    assert _fired(repo) == set()


def test_llm_group_is_not_part_of_all_and_fails_loudly_without_a_server(repo: Path) -> None:
    rules = _run(repo, "all", "--list").stdout
    assert " llm " not in rules
    done = _run(repo, "llm", "--llm-url", "http://127.0.0.1:9", "--llm-out", "/tmp/pc_llm_test.md")
    assert done.returncode == 2
    assert "not usable" in done.stderr


def test_rule_ids_are_unique_and_numerous(repo: Path) -> None:
    rules = [line.split()[1] for line in _run(repo, "all", "--list").stdout.splitlines()]
    assert len(rules) == len(set(rules))
    assert len(rules) >= 50
