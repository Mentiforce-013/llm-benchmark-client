from dataclasses import dataclass
from datetime import datetime
import argparse
import os
import uuid

def build_parser() -> argparse.ArgumentParser:
    """
    Constructs and returns an ArgumentParser configured for the LLM benchmark harness.
    It defines all available command-line arguments for controlling benchmark behavior.

    No input.

    Return (argparse.ArgumentParser): An ArgumentParser instance with all benchmark-related arguments defined.
    """
    p = argparse.ArgumentParser(description="LLM benchmark harness")
    p.add_argument("--api-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--prompt-format", choices=["auto", "raw", "chat"], default="auto",
                   help="Auto uses chat for the TinyLlama Chat demo and raw otherwise")
    p.add_argument("--tokenizer", help="Tokenizer ID or local directory, defaults to the model")
    p.add_argument("--tokenizer-revision", help="Pin the template and input tokenizer")
    p.add_argument("--preflight", action="store_true", help="Check every distinct prompt before a single run")
    p.add_argument("--preflight-only", action="store_true", help="Check the prompt pool and exit without a benchmark")
    p.add_argument("--verify-token-ids", action="store_true",
                   help="Require /v1/tokenize and matching prompt usage during preflight")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--max-concurrent", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--outdir", default=None)
    p.add_argument("--metrics-interval", type=float, default=0.5)
    p.add_argument("--workload", choices=["short","long","mixed","demo","file","wikitext","lambada"], default="demo")
    p.add_argument("--workload-file", default=None, help="Path to a newline-delimited prompts file if --workload file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--num-prompts", type=int, default=20)
    p.add_argument("--min-prompt-toks", type=int, default=128)
    p.add_argument("--max-prompt-toks", type=int, default=2048)
    p.add_argument("--dataset-split", default="train")
    p.add_argument("--arrival", choices=["closed", "poisson"], default="poisson")
    p.add_argument("--lambda-rps", type=float, default=5.0)
    p.add_argument("--horizon-s", type=int, default=60)
    p.add_argument("--request-budget", type=int, default=0)
    p.add_argument("--warmup-s", type=int, default=0)
    p.add_argument("--cooldown-s", type=int, default=0)
    p.add_argument("--retry-attempts", type=int, default=1, help="Total SDK attempts (1 disables retries)")
    p.add_argument("--retry-backoff-s", type=float, default=0.5, help="Legacy option. The SDK controls retry delays.")
    p.add_argument("--sweep", action="store_true", help="Run multiple experiments across λ values and aggregate results")
    p.add_argument("--sweep-lambdas", type=float, nargs="+", help="List of λ (requests/sec) values to sweep")
    p.add_argument("--sweep-repeats", type=int, default=3, help="Number of runs to repeat per λ")
    p.add_argument("--window-s", type=float, default=1.0, help="Window size in seconds for throughput/latency aggregation")
    return p

@dataclass
class RunContext:
    run_id: str
    outdir: str
    args: argparse.Namespace

def prepare_run(args: argparse.Namespace) -> RunContext:
    """
    Prepares the context for a benchmark run by generating a unique run ID and setting up the output directory.

    args (argparse.Namespace): The parsed command-line arguments.

    Return (RunContext): A dataclass containing the generated run ID, output directory path, and the original arguments.
    """
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{ts}-{uuid.uuid4().hex[:6]}"
    outdir = args.outdir or os.path.join("runs", run_id)
    os.makedirs(outdir, exist_ok=True)
    return RunContext(run_id=run_id, outdir=outdir, args=args)
