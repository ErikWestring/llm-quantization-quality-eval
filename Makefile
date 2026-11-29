.PHONY: sync dev-tools lint types layers deps semgrep map-sync test test-full check quality demo publish-gate publish-check publish-review
RUN = uv run --frozen

sync:
	uv sync --locked --extra dev

lint:
	$(RUN) ruff check . && $(RUN) ruff format --check .

types:
	$(RUN) basedpyright

layers:
	$(RUN) lint-imports

# semgrep runs in its own uvx environment: its pinned deps carry open CVEs, so it stays out of uv.lock.
SEMGREP = uvx --from semgrep==1.186.0 semgrep

# deptry runs inside the project venv: it maps installed distributions (nvidia-ml-py) to their
# import names (pynvml) only when it sees them.
deps:
	$(RUN) --with deptry==0.25.1 deptry src

semgrep:
	$(SEMGREP) --config .semgrep/silent_errors.yml --config .semgrep/arch_rules.yml --error --quiet src

# A new or removed src module must update docs/architecture.md and the module view in the same change.
map-sync:
	$(RUN) python scripts/check_map_co_update.py

# The everyday run (part of make check): unit tests only, -n 6 from pyproject. The integration and e2e
# tests take more than 5 s each and run under test-full; the full suite holds the 99% coverage line.
test:
	$(RUN) pytest -m "not gpu and not slow and not integration and not e2e" -q --cov=llm_quantization_quality_eval --cov-fail-under=99

test-full:
	$(RUN) pytest -m "not gpu and not slow" -q --cov=llm_quantization_quality_eval --cov-fail-under=99

# Fail fast with the fix when the venv was synced without the dev extra.
dev-tools:
	@$(RUN) python -c "import hypothesis, pytest_cov, ruff, basedpyright" 2>/dev/null || { echo "make check needs the dev extra: run make sync (or uv sync --locked --extra dev --extra recipes)" >&2; exit 1; }

# The gate: every step must pass.
check: dev-tools lint types layers deps semgrep map-sync test publish-gate

# The publish-check groups that do not depend on git history or generated results.
publish-gate:
	for group in docs code config repo format; do $(RUN) python scripts/publish_check.py $$group --no-external || exit 1; done

# Regenerate docs/quality.md; run it after any change to src, tests or pyproject.toml.
quality:
	$(RUN) python scripts/make_quality.py

demo:
	$(RUN) qeval demo

# Pre-publication gate: scans the tree and the full git history; not part of `check`.
# Optional spelling check: install codespell on PATH (`uv tool install codespell`).
publish-check:
	$(RUN) python scripts/publish_check.py all

# Advisory editorial review by a local OpenAI-compatible LLM server; never part of a gate.
publish-review:
	$(RUN) python scripts/publish_check.py llm
