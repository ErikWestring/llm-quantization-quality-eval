# Contributing

Bug reports and small fixes are welcome. For anything larger, open an issue first so we can agree on
the shape of the change.

## Set up

```sh
uv sync --locked --extra dev
make check     # ruff, basedpyright, import-linter, semgrep, pytest, publish-gate
```

`make check` has to pass before a change is merged. CI runs the same command. GPU tests are marked
`gpu` and `slow` and are skipped by default.

## Ground rules

- The code is layered `core` <- `adapters` <- `app` <- `cli`, and `import-linter` enforces it.
  `core` does no file I/O and reads no environment. [docs/architecture.md](../docs/architecture.md)
  shows where things live.
- Every function is typed. Errors are raised, not swallowed.
- New behaviour comes with a test. A bug fix comes with a test that fails without the fix.
- The tool measures each quantized model against its reference. It does not rank or compare
  quantized models with one another, and changes that add that will not be accepted.
- Commit messages are short plain sentences that say what changed and why.

## Adding a recipe

A recipe is a TOML file in `configs/` that pins every model and corpus by full revision hash. See
[docs/recipes.md](../docs/recipes.md). Include the committed `results/<name>/` folder from a real run,
and say which GPU you used.
