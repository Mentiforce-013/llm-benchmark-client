from functools import lru_cache
from typing import Optional

# Try tiktoken first (fast for OpenAI/vLLM), fall back to HF
try:
    import tiktoken
except Exception:
    tiktoken = None

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None  # optional dependency

@lru_cache(maxsize=8)
def _get_hf_tokenizer(model_name: str):
    if AutoTokenizer is None:
        raise RuntimeError("transformers not installed")
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)

@lru_cache(maxsize=8)
def _get_tiktoken(enc_name: str = "cl100k_base"):
    if tiktoken is None:
        raise RuntimeError("tiktoken not installed")
    return tiktoken.get_encoding(enc_name)

def count_tokens(text: str, model: Optional[str] = None, backend: Optional[str] = None) -> int:
    """
    Count tokens for a prompt. Use tiktoken for OpenAI/vLLM-style models,
    otherwise fall back to HF tokenizer if model is provided.
    """
    # heuristic: vLLM/OpenAI backends → tiktoken
    if backend in {"vllm", "openai"} and tiktoken:
        enc = _get_tiktoken()
        return len(enc.encode(text))

    # HF path if model is specified
    if model and AutoTokenizer:
        tok = _get_hf_tokenizer(model)
        return len(tok(text).input_ids)

    # last resort: whitespace split (won't match true tokens)
    return len(text.split())
