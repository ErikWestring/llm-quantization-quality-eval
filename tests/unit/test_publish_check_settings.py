"""The post-flip settings rule judges the API payloads; no network is used."""

from publish_check_rules.settings import settings_problems

_ON = {"status": "enabled"}
_GOOD_REPO: dict[str, object] = {
    "description": "KL drift of quantized LLMs",
    "topics": ["llm"],
    "has_wiki": False,
    "has_projects": False,
    "security_and_analysis": {"secret_scanning": _ON, "secret_scanning_push_protection": _ON},
}
_GOOD_PROTECTION: dict[str, object] = {
    "required_status_checks": {"contexts": ["check"]},
    "allow_force_pushes": {"enabled": False},
}


def test_complete_settings_have_no_problems() -> None:
    assert settings_problems(_GOOD_REPO, _GOOD_PROTECTION) == []


def test_unprotected_default_repo_lists_every_gap() -> None:
    problems = settings_problems({"has_wiki": True, "has_projects": True}, None)
    assert problems == [
        "no description",
        "no topics",
        "wiki is on",
        "projects are on",
        "secret scanning is off",
        "push protection is off",
        "main has no branch protection",
    ]


def test_protection_without_ci_or_with_force_push_is_reported() -> None:
    weak: dict[str, object] = {"allow_force_pushes": {"enabled": True}}
    assert settings_problems(_GOOD_REPO, weak) == [
        "main does not require CI",
        "main allows force pushes",
    ]
