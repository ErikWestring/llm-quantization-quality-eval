"""`python -m llm_quantization_quality_eval` runs the qeval CLI."""

from llm_quantization_quality_eval.cli.main import app

if __name__ == "__main__":
    app(prog_name="qeval")
