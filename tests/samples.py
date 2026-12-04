"""Sample catalog entries and TOML helpers shared by the test modules."""

import json
from collections.abc import Mapping

VLLM = {
    "name": "vLLM",
    "repo": "vllm-project/vllm",
    "license": "Apache-2.0",
    "description": "High-throughput LLM serving engine.",
}
LLAMA_CPP = {
    "name": "llama.cpp",
    "repo": "ggml-org/llama.cpp",
    "license": "MIT",
    "description": "LLM inference in C/C++.",
}


def toml_table(header: str, values: Mapping[str, object]) -> str:
    # JSON strings, integers and booleans are valid TOML values.
    pairs = (f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in values.items())
    return "\n".join([header, *pairs])
