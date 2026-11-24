"""The wheel and sdist content rules, on file lists (no build needed)."""

from publish_check_rules.package import sdist_problems, wheel_problems

_PKG = "llm_quantization_quality_eval"


def test_clean_wheel_has_no_problems() -> None:
    members = [f"{_PKG}/__init__.py", f"{_PKG}/py.typed", f"{_PKG}-1.0.dist-info/METADATA"]
    assert wheel_problems(members, _PKG) == []


def test_wheel_with_tests_and_no_marker_is_reported() -> None:
    problems = wheel_problems([f"{_PKG}/__init__.py", "tests/test_x.py"], _PKG)
    assert problems == ["wheel contains tests/test_x.py", "wheel lacks py.typed"]


def test_wheel_without_the_package_is_reported() -> None:
    assert "wheel lacks the pkg package" in wheel_problems(["pkg-1.0.dist-info/METADATA"], "pkg")


def test_clean_sdist_has_no_problems() -> None:
    members = {"p-1/LICENSE": 10, "p-1/README.md": 10, "p-1/pyproject.toml": 10}
    assert sdist_problems(members) == []


def test_sdist_with_results_missing_licence_and_huge_member_is_reported() -> None:
    members = {
        "p-1/README.md": 10,
        "p-1/pyproject.toml": 10,
        "p-1/results/a/report.md": 5,
        "p-1/big.bin": 6_000_000,
    }
    assert sdist_problems(members) == [
        "sdist contains results/a/report.md",
        "sdist lacks LICENSE",
        "sdist member p-1/big.bin is 6000000 bytes",
    ]
