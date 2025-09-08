import asyncio
import csv
import time
from openai import AsyncOpenAI
from typing import List, Dict, Any
import os

PROMPTS = [
    "Hello, What's your name?",
    "Tell me a detailed story about a brave knight and a dragon.",
    "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
    "Explain quantum entanglement in simple terms.",
    "The capital of France is"
]

# --- Configuration ---
# VLLM server address, compatible with OpenAI API
# Modify this address if the VLLM server runs on a different host or port
BASE_URL = "http://localhost:8000/v1"
API_KEY = "vllm"  # VLLM server typically doesn't need an API key, but the openai library requires a value

# Model name for testing
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Replace with the actual model name loaded in your VLLM

# List of prompts for testing
PROMPTS = [
    "Hello, What's your name?",
    "The president of the United States is",
    "The capital of France is",
    "There's a dog on the field name",
    "How to kill virus?",
]

# Number of repetitions for each prompt
NUM_ITERATIONS = 30

# Output CSV file name
OUTPUT_CSV_FILE = "vllm_performance_metrics.csv"
PLOT_OUTPUT_FILE = "vllm_performance_plots.png"

# --- Plotting Function ---
def plot_results(csv_filename: str):
    """
    Reads performance metrics from a CSV file and generates plots.
    """
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("\n--- Plotting Skipped ---")
        print("Please install pandas, matplotlib, and seaborn to generate plots:")
        print("pip install pandas matplotlib seaborn")
        return

    if not os.path.exists(csv_filename):
        print(f"CSV file not found: {csv_filename}")
        return

    print(f"\n--- Generating plots from {csv_filename} ---")
    df = pd.read_csv(csv_filename)

    # Ensure correct data types
    numeric_cols = ["ttft_s", "tpot_ms", "total_latency_s", "throughput_tokens_per_s"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(subset=numeric_cols, inplace=True)

    # Create a figure with multiple subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 18))
    fig.suptitle(f'VLLM Performance Metrics for Model: {df["model"].iloc[0]}', fontsize=16)
    
    # Use a color palette
    palette = sns.color_palette("viridis", n_colors=df['prompt'].nunique())

    # 1. TTFT (Time to First Token) Box Plot
    sns.boxplot(ax=axes[0], data=df, x='prompt', y='ttft_s', palette=palette)
    axes[0].set_title('Time to First Token (TTFT) per Prompt')
    axes[0].set_ylabel('TTFT (seconds)')
    axes[0].set_xlabel('Prompt')
    axes[0].tick_params(axis='x', rotation=15)

    # 2. TPOT (Time Per Output Token) Box Plot
    sns.boxplot(ax=axes[1], data=df, x='prompt', y='tpot_ms', palette=palette)
    axes[1].set_title('Time Per Output Token (TPOT) per Prompt')
    axes[1].set_ylabel('TPOT (milliseconds)')
    axes[1].set_xlabel('Prompt')
    axes[1].tick_params(axis='x', rotation=15)

    # 3. Throughput Bar Plot (Average)
    avg_throughput = df.groupby('prompt')['throughput_tokens_per_s'].mean().reset_index()
    sns.barplot(ax=axes[2], data=avg_throughput, x='prompt', y='throughput_tokens_per_s', palette=palette)
    axes[2].set_title('Average Throughput per Prompt')
    axes[2].set_ylabel('Throughput (tokens/second)')
    axes[2].set_xlabel('Prompt')
    axes[2].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Save the figure
    try:
        plt.savefig(PLOT_OUTPUT_FILE)
        print(f"Plots saved to '{PLOT_OUTPUT_FILE}'")
    except Exception as e:
        print(f"Error saving plots: {e}")

# --- Client Implementation ---

async def send_request(client: AsyncOpenAI, prompt: str) -> Dict[str, Any]:
    """
    Sends a single streaming request to the VLLM server and measures performance metrics.

    Returns:
        A dictionary containing performance metrics.
    """
    metrics = {
        "prompt": prompt,
        "output": "",
        "ttft_s": 0.0,
        "tpot_ms": 0.0,
        "total_latency_s": 0.0,
        "output_tokens": 0,
        "throughput_tokens_per_s": 0.0,
        "error": None
    }

    request_start_time = time.perf_counter()
    first_token_time = None
    last_token_time = None
    output_tokens = 0
    output_text = ""

    try:
        stream = await client.completions.create(
            model=MODEL_NAME,
            prompt=prompt,
            max_tokens=256,
            stream=True,
            temperature=0.7,
        )

        async for chunk in stream:
            if first_token_time is None:
                first_token_time = time.perf_counter()
                metrics["ttft_s"] = first_token_time - request_start_time
            
            token_text = chunk.choices[0].text
            if token_text:
                output_tokens += 1
                output_text += token_text
                last_token_time = time.perf_counter()

        if output_tokens > 0 and last_token_time is not None:
            metrics["output_tokens"] = output_tokens
            total_latency = last_token_time - request_start_time
            metrics["total_latency_s"] = total_latency
            metrics["throughput_tokens_per_s"] = output_tokens / total_latency if total_latency > 0 else float('inf')

            if output_tokens > 1:
                # Calculate average time between tokens
                time_between_tokens = (last_token_time - first_token_time) / (output_tokens - 1)
                metrics["tpot_ms"] = time_between_tokens * 1000

    except Exception as e:
        metrics["error"] = str(e)
        print(f"Error during request for prompt '{prompt}': {e}")
    
    metrics["output"] = output_text
    return metrics

async def main():
    """
    Main function to run the tests and save results.
    """
    print("--- VLLM Performance Testing Client ---")
    print(f"Server Address: {BASE_URL}")
    print(f"Model: {MODEL_NAME}")
    print(f"Number of Prompts: {len(PROMPTS)}")
    print(f"Iterations per Prompt: {NUM_ITERATIONS}")
    print("-" * 30)

    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
    
    tasks = []
    for i, prompt in enumerate(PROMPTS):
        for j in range(NUM_ITERATIONS):
            print(f"Queuing Prompt {i+1}/{len(PROMPTS)} (Iteration {j+1}/{NUM_ITERATIONS}): \"{prompt[:50]}...\"")
            tasks.append(send_request(client, prompt))

    print("\n--- Sending all requests concurrently ---")
    all_results = await asyncio.gather(*tasks)
    print("---" * 10)
    print("All requests completed ---")

    # --- Save Results to CSV ---
    if not all_results:
        print("No results collected.")
        return

    file_exists = os.path.exists(OUTPUT_CSV_FILE)
    with open(OUTPUT_CSV_FILE, mode='a', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            "timestamp", "model", "prompt", "output", "output_tokens",
            "ttft_s", "tpot_ms", "total_latency_s",
            "throughput_tokens_per_s", "error"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for result in all_results:
            row = {
                "timestamp": timestamp,
                "model": MODEL_NAME,
                **result
            }
            writer.writerow(row)

    print("-" * 30)
    print(f"Testing complete! Results appended to '{OUTPUT_CSV_FILE}'")
    
    # --- Generate Plots ---
    plot_results(OUTPUT_CSV_FILE)


if __name__ == "__main__":
    # On Windows, the default event loop policy might cause issues
    # If you encounter "RuntimeError: Event loop is closed", uncomment the following lines
    # if os.name == 'nt':
    #     asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    asyncio.run(main())