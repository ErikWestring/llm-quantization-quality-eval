# pyright: reportCallInDefaultInitializer=false
# (Typer declares options as parameter defaults)
"""qeval: the command line. Each command parses arguments and calls one app function."""

import errno
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from importlib.metadata import version
from importlib.resources import as_file, files
from pathlib import Path
from typing import Annotated, cast

import typer

from llm_quantization_quality_eval.app.catalog import describe_configs
from llm_quantization_quality_eval.app.demo import run_demo, run_selfcheck, with_demo_quant
from llm_quantization_quality_eval.app.logging_setup import configure_logging
from llm_quantization_quality_eval.app.plan import render_plan
from llm_quantization_quality_eval.app.regenerate import regenerate_report
from llm_quantization_quality_eval.app.run_all import run_suite
from llm_quantization_quality_eval.app.smoke import (
    SMOKE_TOKENS,
    check_repos,
    smoke,
    smoke_comparison,
)
from llm_quantization_quality_eval.app.summary import headline_of_run
from llm_quantization_quality_eval.app.wiring import (
    build_context,
    build_suite_context,
    check_repo_access,
    check_resources,
    describe_gpu,
    load_config,
    load_suite,
    prepare_dirs,
    run_and_write,
)
from llm_quantization_quality_eval.core.platform.errors import PipelineError
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["app"]

app = typer.Typer(
    name="qeval", no_args_is_help=True, add_completion=False, help="LLM quantization quality eval."
)

_CONFIG = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Run TOML.")]
_OUT = Annotated[
    Path, typer.Option("--out", help="Results root; each run writes <out>/<config name>/.")
]
_DEMO_OUT = Annotated[Path, typer.Option("--out", help="Report directory (written directly).")]
_CACHE = Annotated[Path, typer.Option("--cache", help="Teacher cache directory.")]
_LAYERS = Annotated[
    bool, typer.Option("--layers/--no-layers", help="Also measure per-layer error.")
]
_DRY_RUN = Annotated[
    bool,
    typer.Option(
        "--dry-run", help="Validate the config and repo access, print the plan, run nothing."
    ),
]


class _LogLevel(StrEnum):
    """The levels `--log-level` accepts; Click refuses anything else as a usage error."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


_CONFIGS_DIR = Path("configs")
_FULL_DISK_FIX = (
    "free space, or point HF_HOME (the model download cache), --cache or --out at a larger disk"
)


@contextmanager
def _reported_errors() -> Generator[None]:
    """Turn a pipeline error, or a full disk, into one message and exit code 1, not a traceback."""
    try:
        yield
    except PipelineError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(1) from err
    except OSError as err:
        if err.errno != errno.ENOSPC:
            raise
        filename = cast(str | None, err.filename)  # typeshed types it Any
        where = "" if filename is None else f" writing {filename}"
        typer.echo(f"error: no space left on device{where}: {_FULL_DISK_FIX}", err=True)
        raise typer.Exit(1) from err


def _echo_finished(report: Path) -> None:
    """Print where the report is, then the headline numbers, so a run pays off at once."""
    typer.echo(str(report))
    typer.echo(headline_of_run(report.parent))


def _show_version(is_requested: bool) -> None:
    if is_requested:
        typer.echo(f"qeval {version('llm-quantization-quality-eval')}")
        raise typer.Exit()


@app.callback()
def main_callback(
    log_level: Annotated[
        _LogLevel, typer.Option(case_sensitive=False, help="Log verbosity.")
    ] = _LogLevel.INFO,
    log_file: Annotated[Path | None, typer.Option(help="Also write the log here.")] = None,
    show_version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Print the version and exit."
        ),
    ] = False,
) -> None:
    del show_version  # handled eagerly by its callback
    configure_logging(log_level.value, log_file)


@app.command("list")
def list_configs(directory: Annotated[Path, typer.Argument()] = _CONFIGS_DIR) -> None:
    """List the run configs in a directory, with reference, quants and corpora.

    Example: qeval list configs
    """
    with _reported_errors():
        for line in describe_configs(directory):
            typer.echo(line)


def _load_demo_config(config_path: Path | None) -> RunConfig:
    """`config_path`, else the demo config packaged with qeval, so no working directory is assumed."""
    if config_path is not None:
        return load_config(config_path)
    packaged = files("llm_quantization_quality_eval") / "configs" / "demo-cpu.toml"
    with as_file(packaged) as path:
        return load_config(path)


def _selfcheck(cache: Path) -> None:
    """Run the demo into a temp directory and check KL(ref||ref)=0, KL(ref||quant)>0, schema, report."""
    config = _load_demo_config(None)
    with tempfile.TemporaryDirectory(prefix="qeval-smoke-") as tmp:
        run_selfcheck(config, build_context(config, cache), Path(tmp))
    typer.echo("smoke: ok")


@app.command("smoke")
def smoke_cmd(
    config_path: Annotated[
        Path | None,
        typer.Argument(exists=True, dir_okay=False, help="Run TOML; omit for the CPU self-test."),
    ] = None,
    gpu: Annotated[
        bool, typer.Option("--gpu", help="Also run one real 2k-token comparison.")
    ] = False,
    cache: _CACHE = Path("cache"),
) -> None:
    """Without a config: the CPU self-test (four checks). With one: check it can run.

    Example: qeval smoke configs/qwen3.5-4b.toml
    """
    with _reported_errors():
        prepare_dirs(None, cache)
        if config_path is None:
            _selfcheck(cache)
            return
        config = load_config(config_path)
        ctx = with_demo_quant(config, build_context(config, cache))
        report = smoke(config, ctx.models, ctx.corpora, check_repo_access)
        typer.echo(f"ok: {report.positions} positions, vocab {report.vocab}")
        if gpu:
            results = smoke_comparison(config, ctx)
            typer.echo(f"ok: {results.quants[0].quant.name} compared on {SMOKE_TOKENS} tokens")


@app.command("run")
def run_cmd(
    config_path: _CONFIG,
    out: _OUT = Path("results"),
    cache: _CACHE = Path("cache"),
    layers: _LAYERS = True,
    dry_run: _DRY_RUN = False,
) -> None:
    """Run one comparison and write its report.

    Example: qeval run configs/demo-cpu.toml --dry-run
    """
    with _reported_errors():
        if not dry_run:
            prepare_dirs(out, cache)
        config = load_config(config_path)
        check_repos(config, check_repo_access)
        room = check_resources(config, dry_run)
        if dry_run:
            typer.echo(describe_gpu())
            typer.echo("\n".join(room))
            typer.echo(render_plan(config))
            return
        ctx = with_demo_quant(config, build_context(config, cache, layers))
        report = run_and_write(config, ctx, out)
        _echo_finished(report)


@app.command("run-all")
def run_all_cmd(
    suite: _CONFIG = Path("configs/suite.toml"),
    out: _OUT = Path("results"),
    cache: _CACHE = Path("cache"),
    layers: _LAYERS = True,
    dry_run: _DRY_RUN = False,
) -> None:
    """Smoke, then run every config of a suite: one report directory each, plus an index.

    Example: qeval run-all configs/suite.toml --dry-run
    """
    with _reported_errors():
        configs = load_suite(suite)
        if dry_run:
            typer.echo(describe_gpu())
            for config in configs:
                check_repos(config, check_repo_access)
                typer.echo("\n".join(check_resources(config, dry_run=True)))
                typer.echo(render_plan(config))
            return
        for config in configs:
            _ = check_resources(config)
        prepare_dirs(out, cache)
        ctx = build_suite_context(configs, cache, layers)
        index = run_suite(configs, ctx, out, check_repo_access)
    typer.echo(str(index))


@app.command("report")
def report_cmd(
    run_dir: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="Run directory with results.json.")
    ],
) -> None:
    """Regenerate a run's report from its results.json and per_window.parquet, no GPU.

    Example: qeval report results/demo
    """
    with _reported_errors():
        report = regenerate_report(run_dir)
        _echo_finished(report)


@app.command("demo")
def demo_cmd(
    config_path: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            dir_okay=False,
            help="Run TOML; omit for the demo config shipped with qeval.",
        ),
    ] = None,
    out: _DEMO_OUT = Path("results/demo"),
    cache: _CACHE = Path("cache"),
    layers: _LAYERS = True,
    dry_run: _DRY_RUN = False,
) -> None:
    """CPU demo: score a local int4 round-trip of the reference.

    Example: qeval demo
    """
    with _reported_errors():
        config = _load_demo_config(config_path)
        if dry_run:
            check_repos(config, check_repo_access)
            typer.echo(render_plan(config))
            return
        prepare_dirs(out, cache)
        report = run_demo(config, build_context(config, cache, layers), out)
        _echo_finished(report)
