import asyncio
import time
import csv
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tiktoken
from openai import AsyncOpenAI

# --- Server Configuration ---
API_URL = "http://127.0.0.1:8000/v1"
MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
API_KEY = "EMPTY"  # vLLM doesn’t need an API key, but the client requires a placeholder

# --- Prompts and Test Settings ---
PROMPTS = [
    "Hello, What's your name?",
    "Tell me a detailed story about a brave knight and a dragon.",
    "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
    "Explain quantum entanglement in simple terms.",
    "The capital of France is"
]

ITERATIONS = 10  # number of times to repeat each prompt
MAX_CONCURRENT = 10  # max concurrent requests
OUTPUT_CSV_FILE = "vllm_performance_metrics.csv"
PLOT_OUTPUT_FILE = "vllm_performance_plots.png"

# --- Tokenizer ---
ENC = tiktoken.get_encoding("cl100k_base")
def count_tokens(text):
    return len(ENC.encode(text))

# --- Concurrency limiter ---
semaphore = asyncio.Semaphore(MAX_CONCURRENT)

# --- Send single request ---
async def send_request(client, prompt):
    async with semaphore:
        metrics = {
            "prompt": prompt,
            "prompt_tokens": count_tokens(prompt),
            "ttft_s": None,
            "tpot_ms": None,
            "total_latency_s": None,
            "completion_tokens": 0,
            "output": "",
            "error": None
        }

        start_time = time.perf_counter()
        first_token_time = None
        last_token_time = None

        try:
            response = await client.completions.create(
                model=MODEL,
                prompt=prompt,
                max_tokens=50,
                stream=True
            )

            async for chunk in response:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                    metrics["ttft_s"] = first_token_time - start_time

                token_text = chunk.choices[0].text
                if token_text:
                    metrics["output"] += token_text
                    metrics["completion_tokens"] += 1
                    last_token_time = time.perf_counter()

            if last_token_time:
                total_latency = last_token_time - start_time
                metrics["total_latency_s"] = total_latency
                if metrics["completion_tokens"] > 1:
                    metrics["tpot_ms"] = (
                        (last_token_time - first_token_time) /
                        (metrics["completion_tokens"] - 1)
                    ) * 1000

        except Exception as e:
            metrics["error"] = str(e)

        return metrics

# --- Run load test ---
async def run_load_test():
    client = AsyncOpenAI(base_url=API_URL, api_key=API_KEY)
    tasks = []
    for prompt in PROMPTS:
        for _ in range(ITERATIONS):
            tasks.append(send_request(client, prompt))

    results = await asyncio.gather(*tasks)

    # Save to CSV
    keys = results[0].keys()
    file_exists = os.path.exists(OUTPUT_CSV_FILE)
    with open(OUTPUT_CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    print(f"Results appended to {OUTPUT_CSV_FILE}")

    # Plot results
    df = pd.DataFrame([r for r in results if not r["error"]])

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    sns.boxplot(ax=axes[0], data=df, x="prompt", y="ttft_s", palette="viridis")
    axes[0].set_title("Time to First Token (TTFT) by Prompt")
    axes[0].tick_params(axis='x', rotation=15)

    sns.boxplot(ax=axes[1], data=df, x="prompt", y="tpot_ms", palette="magma")
    axes[1].set_title("Time Per Output Token (TPOT) by Prompt")
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT_FILE)
    plt.show()

    print(f"Plots saved to {PLOT_OUTPUT_FILE}")

if __name__ == "__main__":
    asyncio.run(run_load_test())
