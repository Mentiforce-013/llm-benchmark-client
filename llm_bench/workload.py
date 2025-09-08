from typing import List
import random
import pathlib

def load_prompts(mode: str, path: str | None, seed: int) -> List[str]:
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
        return ["What is 2+2?"] * 8
    if mode == "long":
        base = "Write a thorough analysis of transformers, attention, and scaling laws. Include citations and discuss tradeoffs."
        return [base for _ in range(8)]
    if mode == "mixed":
        return load_prompts("demo", None, seed) + load_prompts("short", None, seed) + load_prompts("long", None, seed)
    if mode == "file":
        if not path:
            raise ValueError("--workload file requires --workload-file")
        text = pathlib.Path(path).read_text(encoding="utf-8")
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    raise ValueError(f"Unknown workload mode: {mode}")
