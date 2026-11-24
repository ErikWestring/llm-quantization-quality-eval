"""Example: make an int4 round-trip of any Hugging Face causal LM and score it like a real quant.

The CPU demo (`qeval demo`) does exactly this internally; this script shows the two calls.
Run: uv run python examples/int4_stub.py Qwen/Qwen3.5-0.8B
"""

import sys

from transformers import AutoModelForCausalLM

from llm_quantization_quality_eval.adapters.quantize.rtn_int4 import fake_quantize_int4


def main(repo_id: str) -> None:
    model = AutoModelForCausalLM.from_pretrained(repo_id)
    changed = fake_quantize_int4(model)
    print(f"{repo_id}: {changed} Linear layers rounded to int4 (lm_head kept)")


if __name__ == "__main__":
    main(sys.argv[1])
