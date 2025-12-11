from typing import List, Optional
from datasets import load_dataset
from datasets.utils.logging import set_verbosity_info, set_verbosity_debug, set_verbosity_warning
from transformers import AutoTokenizer
import random
import pathlib

from llm_bench.utils.tokens import count_tokens

set_verbosity_info()
# set_verbosity_debug()
# set_verbosity_warning

def _sample_by_token_window(
    texts: List[str],
    n: int,
    min_tokens: int,
    max_tokens: int,
    seed: int
) -> List[str]:
    rnd = random.Random(seed)
    pool = [t.strip() for t in texts if t and t.strip()]
    pool = [t for t in pool if min_tokens <= count_tokens(t) <= max_tokens]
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
    path: str, num_prompts: int, min_prompt_toks: int, max_prompt_toks: int, seed: int
) -> List[str]:
    """Loads prompts from a specified file, filtering by token length."""
    if not path:
        raise ValueError("--workload file requires --workload-file")
    
    text = pathlib.Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return _sample_by_token_window(lines, num_prompts, min_prompt_toks, max_prompt_toks, seed)

def _load_dataset_prompts(
    dataset_name: str,
    dataset_config: str,
    dataset_split: str,
    num_prompts: int,
    min_prompt_toks: int,
    max_prompt_toks: int,
    seed: int
) -> List[str]:
    """Loads prompts from a Hugging Face dataset, filtering and shuffling."""
    print(f"[INFO] Loading {dataset_name} split='{dataset_split}' (this may take a while)...", flush=True)
    ds = load_dataset(dataset_name, dataset_config, split=dataset_split)
    ds = ds.filter(lambda x: min_prompt_toks <= count_tokens(x["text"]) <= max_prompt_toks)
    ds = ds.shuffle(seed=seed) # important to shuffle before selecting / avoids bias
    return [x["text"] for x in ds.select(range(num_prompts))]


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
    Return a list of prompts for the requested workload `mode`, filtered by token length.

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
        Inclusive token-length bounds (after tokenization).
    dataset_split : str
        Split identifier for dataset-backed modes (e.g., "validation", "test"). (Optional for non-dataset modes.)
    model, backend : str | None
        Hints for token counting (e.g., backend in {"vllm","openai","hf"} and model name).

    Notes
    -----
    - Token counting is centralized via llm_bench.utils.tokens.count_tokens.
    - After filtering by token length, prompts are deterministically shuffled and truncated to `num_prompts`.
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
        candidates = _load_file_prompts(workload_file, num_prompts, min_prompt_toks, max_prompt_toks, seed)
    elif mode == "wikitext":
        candidates = _load_dataset_prompts("wikitext", dataset_split, rng)
    elif mode == "lambada":
        candidates = _load_dataset_prompts("lambada", dataset_split, rng)
    else:
        raise ValueError(f"Unknown workload mode: {mode}")
    
    # 2) Filter by token length using centralized tokenizer
    # def _keep(p: str) -> bool:
    #     t = count_tokens(p, model=model, backend=backend)
    #     return (t >= min_prompt_toks) and (t <= max_prompt_toks)

    # filtered = [p for p in candidates if _keep(p)]
    filtered = [p for p in candidates]

    # 3) Deterministic shuffle & cap to num_prompts
    rng.shuffle(filtered)
    return filtered[: max(num_prompts, 0)]
