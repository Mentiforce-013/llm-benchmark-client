from typing import List, Optional
from datasets import load_dataset
from datasets.utils.logging import set_verbosity_info, set_verbosity_debug, set_verbosity_warning
from transformers import AutoTokenizer
import random
import pathlib

set_verbosity_info()
# set_verbosity_debug()
# set_verbosity_warning

tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
def count_tokens(text: str) -> int:
    """
    Counts the number of tokens in a given text string using the pre-loaded tokenizer.

    text (str): The input string to tokenize.

    Return (int): The number of tokens in the input string.
    """
    return len(tokenizer.encode(text))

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

def load_prompts(
    mode: str,
    path: Optional[str],
    seed: int,
    num_prompts: int = 20,
    min_prompt_toks: int = 128,
    max_prompt_toks: int = 2048,
    dataset_split: str = "train",
) -> List[str]:
    """
    Loads or generates a list of prompts based on the specified mode and parameters.
    It supports various workload types including demo, short, long, mixed, file-based, and dataset-backed prompts.

    mode (str): The workload mode (e.g., "demo", "short", "long", "mixed", "file", "wikitext", "lambada").
    path (Optional[str]): Path to a file for "file" mode, or None otherwise.
    seed (int): Random seed for reproducibility.
    num_prompts (int): The desired number of prompts to load/generate.
    min_prompt_toks (int): Minimum token length for sampled prompts.
    max_prompt_toks (int): Maximum token length for sampled prompts.
    dataset_split (str): Dataset split (e.g., "train", "validation") for dataset-backed modes.

    Return (List[str]): A list of prompt strings.
    """
    random.seed(seed)

    if mode == "demo":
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
    if mode == "short":
        return ["What is 2+2?"] * num_prompts
    if mode == "long":
        base = "Write a thorough analysis of transformers, attention, and scaling laws. Include citations and discuss tradeoffs. " * 20
        return [base for _ in range(num_prompts)]
    if mode == "mixed":
        return load_prompts("demo", None, seed) + load_prompts("short", None, seed, num_prompts=8) + load_prompts("long", None, seed, num_prompts=8)
    if mode == "file":
        if not path:
            raise ValueError("--workload file requires --workload-file")
        
        text = pathlib.Path(path).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return _sample_by_token_window(lines, num_prompts, min_prompt_toks, max_prompt_toks, seed)

    # NEW: dataset-backed modes
    if mode == "wikitext":
        print(f"[INFO] Loading WikiText split='{dataset_split}' (this may take a while)...", flush=True)
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=dataset_split)
        ds = ds.filter(lambda x: min_prompt_toks <= count_tokens(x["text"]) <= max_prompt_toks)
        ds = ds.shuffle(seed=seed) # important to shuffle before selecting / avoids bias
        return [x["text"] for x in ds.select(range(num_prompts))]

        

    if mode == "lambada":
        print(f"[INFO] Loading LAMBADA split='{dataset_split}'...", flush=True)
        ds = load_dataset("lambada", "en", split=dataset_split)
        ds = ds.filter(lambda x: min_prompt_toks <= count_tokens(x["text"]) <= max_prompt_toks)
        ds = ds.shuffle(seed=seed) # important to shuffle before selecting / avoids bias
        return [x["text"] for x in ds.select(range(num_prompts))]

    raise ValueError(f"Unknown workload mode: {mode}")
