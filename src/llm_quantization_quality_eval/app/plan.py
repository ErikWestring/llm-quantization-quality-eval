"""What a run would do, as text, for `qeval run --dry-run`."""

from llm_quantization_quality_eval.core.schema import KlMethod, RunConfig

__all__ = ["render_plan"]


def render_plan(config: RunConfig) -> str:
    """The reference, quants, corpora and scoring size of `config`; loads and writes nothing."""
    protocol = config.protocol
    size = f"{protocol.tokens} tokens per corpus = {protocol.n_windows} windows of {protocol.ctx}"
    lines = [
        f"run: {config.name}",
        f"reference: {config.reference.repo_id}@{config.reference.revision}",
        f"protocol: {size}, top-{protocol.top_k}, {protocol.dtype}, seed {protocol.seed}",
        f"quants ({len(config.quants)}):",
    ]
    if protocol.kl_method is KlMethod.FULL:
        lines.insert(
            3,
            "KL: full-vocabulary on every window; float32 reference traces (about 64 GB per"
            + " corpus) are written one corpus at a time and freed after it",
        )
    elif protocol.exact_windows:
        lines.insert(
            3, f"exact KL: full-vocabulary check on the first {protocol.exact_windows} windows"
        )
    lines += [f"  {q.name}: {q.model.repo_id}@{q.model.revision}" for q in config.quants]
    lines.append(f"corpora ({len(config.corpora)}):")
    lines += [f"  {c.name}: {c.config or '-'} / {c.split}" for c in config.corpora]
    lines.append("dry run: nothing was loaded or written")
    return "\n".join(lines)
