"""qeval supports exactly one Python: every place that states it must say the same version."""

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SUPPORTED = "3.12"


def _pyproject() -> dict[str, object]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_requires_python_admits_only_the_supported_minor() -> None:
    project = _pyproject()["project"]
    assert isinstance(project, dict)
    assert project["requires-python"] == f">={_SUPPORTED},<3.13"


def test_python_version_file_names_the_supported_minor() -> None:
    assert (_ROOT / ".python-version").read_text(encoding="utf-8").strip() == _SUPPORTED


def test_classifiers_name_only_the_supported_minor() -> None:
    project = _pyproject()["project"]
    assert isinstance(project, dict)
    classifiers = project["classifiers"]
    assert isinstance(classifiers, list)
    minors = {
        c.rsplit("::", 1)[1].strip()
        for c in classifiers
        if re.match(r"Programming Language :: Python :: 3\.\d+$", str(c))
    }
    assert minors == {_SUPPORTED}


def test_readme_badge_states_the_supported_minor() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        f"![python {_SUPPORTED}](https://img.shields.io/badge/python-{_SUPPORTED}-blue)" in readme
    )
    assert f"python {_SUPPORTED}+" not in readme
