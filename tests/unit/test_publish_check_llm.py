"""Unit tests for the optional LLM review: fake transport, budget, retries and quote verification."""

import json
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
from publish_check_rules.allow import Allow
from publish_check_rules.context import Context
from publish_check_rules.llm_parts import Part, chunk, collect_parts
from publish_check_rules.llm_prompts import Criterion, Severity
from publish_check_rules.llm_report import _check_out, rank, render
from publish_check_rules.llm_review import (
    MAX_ATTEMPTS,
    MAX_CALLS,
    MAX_PARALLEL,
    probe_model,
    quote_line,
    review_parts,
)
from publish_check_rules.model import PublishCheckError

_TEXT = "# Demo\n\nThis tool is the best quantizer ever made.\nIt scores “quants” fast.\n"
_PART = Part("README.md", "front page", _TEXT, "README.md", 1)


def _finding(quote: str, severity: str = "high") -> dict[str, str]:
    return {"criterion": "tone", "severity": severity, "quote": quote,
            "problem": "an unsupported ranking claim", "fix": "state the measured number instead"}  # fmt: skip


def _reply(findings: list[dict[str, str]]) -> str:
    return json.dumps({"scores": {c.value: 3 for c in Criterion}, "findings": findings})


def _completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url="http://llm.test", transport=handler)


def _replying(*contents: str) -> tuple[httpx.MockTransport, list[dict[str, object]]]:
    """Transport that answers chat calls with `contents` in turn (the last one repeats)."""
    seen: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _completion(contents[min(len(seen), len(contents)) - 1])

    return httpx.MockTransport(handle), seen


def test_probe_picks_the_first_served_model() -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})
    )
    assert probe_model(_client(transport), "") == "m1"
    assert probe_model(_client(transport), "m2") == "m2"
    with pytest.raises(PublishCheckError, match="not served"):
        _ = probe_model(_client(transport), "m3")


def test_probe_fails_loudly_when_the_server_is_down() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(PublishCheckError, match="not usable"):
        _ = probe_model(_client(httpx.MockTransport(refuse)), "")


def test_invented_quotes_are_dropped_and_real_ones_kept() -> None:
    transport, _ = _replying(
        _reply([_finding("the best quantizer ever made"), _finding("the fastest tool on earth")])
    )
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert [f.quote for f in result.kept] == ["the best quantizer ever made"]
    assert [f.quote for f in result.dropped] == ["the fastest tool on earth"]
    assert result.calls == 1


@pytest.mark.parametrize(
    "quote",
    [
        'scores "quants" fast',
        "This tool is ... ever made.",
        "**the best quantizer** ever made",
        "IT SCORES",
    ],
)
def test_quote_matching_tolerates_typography_ellipses_and_markup(quote: str) -> None:
    transport, _ = _replying(_reply([_finding(quote)]))
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert len(result.kept) == 1


def test_too_short_quote_is_not_trusted() -> None:
    transport, _ = _replying(_reply([_finding("tool")]))
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert result.kept == []


def test_malformed_reply_is_retried_with_the_error() -> None:
    transport, seen = _replying(
        "not json at all", _reply([_finding("the best quantizer ever made")])
    )
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert result.calls == 2
    assert result.error == ""
    assert len(result.kept) == 1
    retry_messages = seen[1]["messages"]
    assert isinstance(retry_messages, list)
    assert "could not be used" in json.dumps(retry_messages[-1])


def test_schema_violation_counts_as_malformed() -> None:
    bad = json.dumps({"scores": {"tone": 9}, "findings": []})
    transport, _ = _replying(bad)
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert result.calls == MAX_ATTEMPTS
    assert result.review is None
    assert result.error.startswith("malformed reply")


def test_thinking_and_code_fences_around_the_json_are_stripped() -> None:
    wrapped = (
        "<think>{ draft }</think>\n```json\n"
        + _reply([_finding("the best quantizer ever made")])
        + "\n```"
    )
    transport, _ = _replying(wrapped)
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert len(result.kept) == 1


def test_http_error_is_reported_per_part_not_raised() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500, text="boom"))
    [result] = review_parts(_client(transport), "m", "demo", [_PART])
    assert result.error.startswith("request failed")


def test_call_budget_caps_the_run() -> None:
    transport, seen = _replying("never valid")
    parts = [Part(f"p{i}", "doc", _TEXT) for i in range(MAX_CALLS)]
    results = review_parts(_client(transport), "m", "demo", parts)
    assert len(seen) == MAX_CALLS
    assert sum(r.calls for r in results) == MAX_CALLS
    assert any(r.error == "call budget spent" for r in results)


def test_parallel_calls_never_exceed_the_cap() -> None:
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def handle(_: httpx.Request) -> httpx.Response:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return _completion(_reply([]))

    parts = [Part(f"p{i}", "doc", _TEXT) for i in range(3 * MAX_PARALLEL)]
    _ = review_parts(_client(httpx.MockTransport(handle)), "m", "demo", parts)
    assert 1 < state["peak"] <= MAX_PARALLEL


def test_rank_orders_by_severity_then_visibility_and_locates_the_line() -> None:
    transport, _ = _replying(
        _reply([_finding("It scores", "low"), _finding("the best quantizer ever made", "high")])
    )
    results = review_parts(_client(transport), "m", "demo", [_PART])
    ranked = rank(results)
    assert [r.finding.severity for r in ranked] == [Severity.HIGH, Severity.LOW]
    assert ranked[0].where == "README.md:3"
    assert quote_line(_PART, "It scores") == 4
    report = render(results, ["a note"], "m")
    assert "1. [high] tone: README.md:3" in report
    assert "- note: a note" in report


def test_report_path_inside_the_repo_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PublishCheckError, match="inside the repository"):
        _ = _check_out(tmp_path, tmp_path / "report.md")


def test_chunk_keeps_every_line_and_respects_the_cap() -> None:
    lines = [f"line {i} " + "x" * 30 for i in range(100)]
    pieces = chunk(lines, 500)
    assert all(len(text) <= 500 for _, text in pieces)
    assert "\n".join(text for _, text in pieces) == "\n".join(lines)


def test_parts_start_with_the_readme_front_screen(tmp_path: Path) -> None:
    files = {"README.md": _TEXT, "docs/README.md": "# Docs\n", "pyproject.toml": '[project]\nname = "demo"\ndescription = "Scores things."\n',
             "src/pkg/mod.py": '"""Scores one file."""\n\ndef run() -> None:\n    """Run it."""\n'}  # fmt: skip
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        _ = (tmp_path / name).write_text(body, encoding="utf-8")
    _ = subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _ = subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    parts, notes = collect_parts(Context(tmp_path, Allow()))
    labels = [p.label for p in parts]
    assert labels[0] == "README.md first screen"
    assert (
        labels.index("docs/README.md")
        < labels.index("docstring sample")
        < labels.index("pyproject metadata")
    )
    assert "Run it." in parts[labels.index("docstring sample")].text
    assert notes == []
