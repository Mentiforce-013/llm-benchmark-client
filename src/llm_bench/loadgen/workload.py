from typing import List, Optional
import random
import pathlib

from llm_bench.utils.tokens import count_tokens


def _sample_by_token_window(
    texts: List[str],
    n: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
    model: Optional[str] = None,
    backend: Optional[str] = None,
) -> List[str]:
    rnd = random.Random(seed)
    pool = [t.strip() for t in texts if t and t.strip()]
    pool = [t for t in pool if min_tokens <= count_tokens(t, model, backend) <= max_tokens]
    rnd.shuffle(pool)
    return pool[:n]

def _load_demo_prompts() -> List[str]:
    """Loads a set of predefined demo prompts."""
    return [
        "Hello, What's your name?",
        "Tell me a detailed story about a brave knight and a dragon.",
        "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
        "Explain quantum entanglement in simple terms.",
        "The capital of France is",
        "Write a concise but technically sound overview of convolutional neural networks and their historical context.",
        "Summarize the plot of Moby Dick in 3 sentences.",
        "What are the pros and cons of using vLLM’s continuous batching for small prompts?",
    ]

def _load_short_prompts(num_prompts: int) -> List[str]:
    """Generates a list of short, repetitive prompts."""
    return ["What is 2+2?"] * num_prompts

def _load_long_prompts(num_prompts: int) -> List[str]:
    """Generates a list of long, repetitive prompts."""
    base = "Write a thorough analysis of transformers, attention, and scaling laws. Include citations and discuss tradeoffs. " * 20
    return [base for _ in range(num_prompts)]

def _load_mixed_prompts(num_prompts: int, seed: int) -> List[str]:
    """Loads a mix of demo, short, and long prompts."""
    # num_prompts for short/long are hardcoded here for simplicity based on original mixed behavior
    return (
        _load_demo_prompts()
        + _load_short_prompts(num_prompts=8)
        + _load_long_prompts(num_prompts=8)
    )

def _load_file_prompts(
    path: str, num_prompts: int, min_prompt_toks: int, max_prompt_toks: int, seed: int,
    model: Optional[str] = None, backend: Optional[str] = None,
) -> List[str]:
    """Loads prompts from a specified file, filtering by token length."""
    if not path:
        raise ValueError("--workload file requires --workload-file")
    
    text = pathlib.Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return _sample_by_token_window(lines, num_prompts, min_prompt_toks, max_prompt_toks, seed, model, backend)

def _load_dataset_prompts(
    dataset_name: str,
    dataset_config: Optional[str],
    dataset_split: str,
    num_prompts: int,
    min_prompt_toks: int,
    max_prompt_toks: int,
    seed: int,
    model: Optional[str] = None,
    backend: Optional[str] = None,
) -> List[str]:
    """Loads prompts from a Hugging Face dataset, filtering and shuffling."""
    from datasets import load_dataset

    print(f"[INFO] Loading {dataset_name} split='{dataset_split}' (this may take a while)...", flush=True)
    if dataset_config:
        ds = load_dataset(dataset_name, dataset_config, split=dataset_split)
    else:
        ds = load_dataset(dataset_name, split=dataset_split)
    ds = ds.filter(lambda x: min_prompt_toks <= count_tokens(x["text"], model, backend) <= max_prompt_toks)
    ds = ds.shuffle(seed=seed) # important to shuffle before selecting / avoids bias
    return [x["text"] for x in ds.select(range(min(num_prompts, len(ds))))]


def load_prompts(
    *,
    mode: str,
    workload_file: Optional[str],
    seed: int,
    num_prompts: int,
    min_prompt_toks: int,
    max_prompt_toks: int,
    dataset_split: Optional[str] = None,
    model: Optional[str] = None,
    backend: Optional[str] = None,
) -> List[str]:
    """
    Return a list of prompts for the requested workload `mode`.

    Parameters
    ----------
    mode : {"demo","short","long","mixed","file","wikitext","lambada"}
        Workload source.
    workload_file : str | None
        Path to a newline-delimited text file (used only for mode="file").
    seed : int
        Deterministic seed used for sampling/shuffling.
    num_prompts : int
        Max number of prompts to return after filtering.
    min_prompt_toks, max_prompt_toks : int
        Inclusive token-length bounds (after tokenization). Only used for filtering
        in "file", "wikitext", and "lambada" modes. Ignored for "demo", "short",
        "long", and "mixed" modes.
    dataset_split : str
        Split identifier for dataset-backed modes (e.g., "validation", "test").
        Used only for "wikitext" and "lambada" modes.
    model, backend : str | None
        Hints for token counting (e.g., backend in {"vllm","openai","hf"} and model name).
        Used only when token filtering is applied ("file", "wikitext", "lambada" modes).

    Notes
    -----
    - Token length filtering is only applied for "file", "wikitext", and "lambada" modes.
      For "demo", "short", "long", and "mixed" modes, prompts are returned as-is without
      token-based filtering (these modes already provide controlled prompt lengths).
    - Token counting is centralized via llm_bench.utils.tokens.count_tokens.
    - Prompts are deterministically shuffled and truncated to `num_prompts`.
    """
    rng = random.Random(seed)

    # 1) Get candidate prompts for the mode
    if mode == "demo":
        candidates = _load_demo_prompts()
    elif mode == "short":
        candidates = _load_short_prompts(num_prompts)
    elif mode == "long":
        candidates = _load_long_prompts(num_prompts)
    elif mode == "mixed":
        candidates = _load_mixed_prompts(num_prompts, seed)
    elif mode == "file":
        candidates = _load_file_prompts(workload_file, num_prompts, min_prompt_toks, max_prompt_toks, seed, model, backend)
    elif mode == "wikitext":
        candidates = _load_dataset_prompts("wikitext", "wikitext-103-v1", dataset_split or "train", num_prompts, min_prompt_toks, max_prompt_toks, seed, model, backend)
    elif mode == "lambada":
        candidates = _load_dataset_prompts("lambada", None, dataset_split or "test", num_prompts, min_prompt_toks, max_prompt_toks, seed, model, backend)
    else:
        raise ValueError(f"Unknown workload mode: {mode}")
    
    # 2) Deterministic shuffle & cap to num_prompts
    rng.shuffle(candidates)
    return candidates[: max(num_prompts, 0)]
