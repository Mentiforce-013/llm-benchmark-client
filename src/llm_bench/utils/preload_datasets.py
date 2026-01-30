"""
Utility script to preload and cache HuggingFace datasets for benchmarking.

This script downloads and caches datasets (wikitext, lambada) so they're ready
for use in benchmark runs, avoiding download delays during actual runs.
"""
import argparse
from datasets import load_dataset
from llm_bench.utils.tokens import count_tokens


def preload_wikitext(split: str = "train", min_tokens: int = 128, max_tokens: int = 2048, num_samples: int = 100):
    """
    Preload and cache the wikitext dataset.
    
    Parameters
    ----------
    split : str
        Dataset split to load (default: "train")
    min_tokens : int
        Minimum token count for filtering (default: 128)
    max_tokens : int
        Maximum token count for filtering (default: 2048)
    num_samples : int
        Number of samples to process for caching (default: 100)
    """
    print(f"[INFO] Preloading wikitext dataset (split='{split}')...")
    print(f"[INFO] This will download and cache the dataset if not already cached.")
    print(f"[INFO] Processing {num_samples} samples for token filtering...")
    
    # Load dataset (this triggers download/caching)
    ds = load_dataset("wikitext", "wikitext-103-v1", split=split)
    print(f"[INFO] Dataset loaded: {len(ds)} examples")
    
    # Process a sample to trigger token counting and filtering logic
    # This ensures tokenizers are also cached
    filtered_count = 0
    for i, example in enumerate(ds.select(range(min(num_samples, len(ds))))):
        text = example.get("text", "")
        if text and text.strip():
            token_count = count_tokens(text)
            if min_tokens <= token_count <= max_tokens:
                filtered_count += 1
    
    print(f"[INFO] Processed {min(num_samples, len(ds))} samples")
    print(f"[INFO] {filtered_count} samples match token filter ({min_tokens}-{max_tokens} tokens)")
    print(f"[OK] wikitext dataset cached and ready for use")


def preload_lambada(split: str = "test", min_tokens: int = 128, max_tokens: int = 2048, num_samples: int = 100):
    """
    Preload and cache the lambada dataset.
    
    Parameters
    ----------
    split : str
        Dataset split to load (default: "test")
    min_tokens : int
        Minimum token count for filtering (default: 128)
    max_tokens : int
        Maximum token count for filtering (default: 2048)
    num_samples : int
        Number of samples to process for caching (default: 100)
    """
    print(f"[INFO] Preloading lambada dataset (split='{split}')...")
    print(f"[INFO] This will download and cache the dataset if not already cached.")
    print(f"[INFO] Processing {num_samples} samples for token filtering...")
    
    # Load dataset (this triggers download/caching)
    ds = load_dataset("lambada", split=split)
    print(f"[INFO] Dataset loaded: {len(ds)} examples")
    
    # Process a sample to trigger token counting and filtering logic
    filtered_count = 0
    for i, example in enumerate(ds.select(range(min(num_samples, len(ds))))):
        text = example.get("text", "")
        if text and text.strip():
            token_count = count_tokens(text)
            if min_tokens <= token_count <= max_tokens:
                filtered_count += 1
    
    print(f"[INFO] Processed {min(num_samples, len(ds))} samples")
    print(f"[INFO] {filtered_count} samples match token filter ({min_tokens}-{max_tokens} tokens)")
    print(f"[OK] lambada dataset cached and ready for use")


def main():
    """CLI entry point for preloading datasets."""
    parser = argparse.ArgumentParser(
        description="Preload and cache HuggingFace datasets for benchmarking"
    )
    parser.add_argument(
        "dataset",
        choices=["wikitext", "lambada", "all"],
        help="Dataset to preload (wikitext, lambada, or all)"
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split to load (default: 'train' for wikitext, 'test' for lambada)"
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=128,
        help="Minimum token count for filtering (default: 128)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum token count for filtering (default: 2048)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to process for caching (default: 100)"
    )
    
    args = parser.parse_args()
    
    if args.dataset == "wikitext" or args.dataset == "all":
        split = args.split or "train"
        preload_wikitext(split, args.min_tokens, args.max_tokens, args.num_samples)
    
    if args.dataset == "lambada" or args.dataset == "all":
        split = args.split or "test"
        preload_lambada(split, args.min_tokens, args.max_tokens, args.num_samples)
    
    print(f"\n[OK] Dataset preloading complete!")
    print(f"[INFO] Datasets are cached at: ~/.cache/huggingface/datasets/")


if __name__ == "__main__":
    main()