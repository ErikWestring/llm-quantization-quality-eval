"""Edge cases of the publish-check rules, the hero figure and the exact check."""

import re
import subprocess
from pathlib import Path
from typing import cast

import make_hero
import matplotlib.pyplot as plt
import pytest
import torch
from publish_check_rules import gitio, patterns, policy
from publish_check_rules.allow import Allow
from publish_check_rules.context import Context, Identity
from publish_check_rules.engine import identity_patterns
from publish_check_rules.results import scan_json_valid
from publish_check_rules.tree import scan_notebooks

from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.app.exact_check import TraceSet, exact_check
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId


def _git(root: Path, *args: str) -> None:
    _ = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@users.noreply.github.com",
            *args,
        ],
        check=True,
        capture_output=True,
    )


def _repo(root: Path) -> Context:
    _git(root, "init", "-q")
    return Context(root, Allow())


def test_full_name_pattern_matches_a_multi_word_name() -> None:
    patterns_found = identity_patterns(Identity("Jo Li", (), ""))
    assert any(p.search("written by Jo  Li") for p in patterns_found)


def test_read_blobs_of_nothing_is_empty(tmp_path: Path) -> None:
    _ = _repo(tmp_path)
    assert gitio.read_blobs(tmp_path, []) == {}


def test_history_paths_keep_non_ascii_names_unquoted(tmp_path: Path) -> None:
    _ = _repo(tmp_path)
    _ = (tmp_path / "café.txt").write_text("x", encoding="utf-8")
    _git(tmp_path, "add", "café.txt")
    _git(tmp_path, "commit", "-q", "-m", "feat: add")
    assert "café.txt" in gitio.history_paths(tmp_path)


def test_a_broken_notebook_is_a_hit_not_a_crash(tmp_path: Path) -> None:
    _ = (tmp_path / "a.ipynb").write_text("{broken", encoding="utf-8")
    scan = scan_notebooks(_repo(tmp_path))
    assert [h.rule for h in scan.hits] == ["TREE-NOTEBOOK-OUTPUT"]


def test_nbformat3_worksheet_outputs_are_found(tmp_path: Path) -> None:
    raw = '{"worksheets":[{"cells":[{"cell_type":"code","outputs":[{"x":1}]}]}]}'
    _ = (tmp_path / "a.ipynb").write_text(raw, encoding="utf-8")
    assert len(scan_notebooks(_repo(tmp_path)).hits) == 1


def test_nan_is_not_valid_result_json(tmp_path: Path) -> None:
    run = tmp_path / "results" / "x"
    run.mkdir(parents=True)
    _ = (run / "results.json").write_text('{"kl": NaN}\n', encoding="utf-8")
    scan = scan_json_valid(_repo(tmp_path))
    assert [h.rule for h in scan.hits] == ["RESULTS-JSON-VALID"]


def test_project_scoped_openai_keys_match_a_prefix_rule() -> None:
    body = "aB3-_" * 24
    line = f"key = sk-proj-{body}T3BlbkFJ{body}"
    assert any(re.search(rx, line) for rx in patterns.SECRET_PREFIXES)


def test_the_opencode_directory_is_denied() -> None:
    by_rule = {rule: rx for rule, _, rx in policy.DENY_PATHS}
    assert re.search(by_rule["PATH-CLAUDE-DIR"], ".opencode/state.json")


def test_hero_layer_strip_puts_each_layer_at_its_index() -> None:
    fig, ax = plt.subplots()
    make_hero._layers({"q": {0: 0.1, 5: 0.2}}, ax, ["#000000"], 1.0, 1.0)
    assert [int(x) for x in cast(list[float], ax.get_lines()[0].get_xdata())] == [0, 5]
    plt.close(fig)


def test_hero_variants_needs_at_least_one_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["make_hero.py", "--variants", "out"])
    with pytest.raises(SystemExit):
        make_hero.main()


def test_exact_check_refuses_zero_windows(tmp_path: Path) -> None:
    traces = TraceSet(FullTraceStore(tmp_path), CacheKey("k"), ShardId("s"), 0, 5)
    models = cast(ModelPort, object())
    model = cast(LoadedModel, object())
    with pytest.raises(ValueError, match="at least one window"):
        _ = exact_check(models, model, torch.zeros((0, 4), dtype=torch.long), traces)
