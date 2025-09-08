import asyncio
import time
import csv
import os
import json
import math
from datetime import datetime
import argparse
import threading
import statistics as stats
import pandas as pd
import matplotlib.pyplot as plt
import tiktoken
from openai import AsyncOpenAI
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

# ---------- CLI ----------
parser = argparse.ArgumentParser(description="vLLM client load/metrics")
parser.add_argument("--api-url", default="http://127.0.0.1:8000/v1")
parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
parser.add_argument("--api-key", default="EMPTY")
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--max-concurrent", type=int, default=32)
parser.add_argument("--max-tokens", type=int, default=128)
parser.add_argument("--outdir", default=None, help="Output directory (default: ./runs/<timestamp>)")
parser.add_argument("--gpu-index", type=int, default=0, help="GPU index to monitor with NVML")
parser.add_argument("--poll-interval", type=float, default=0.2, help="GPU VRAM poll interval (s)")
# NEW: vLLM Prometheus scraping
parser.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
parser.add_argument("--metrics-interval", type=float, default=0.5, help="Prometheus scrape interval (s)")
args = parser.parse_args()

# ---------- Output dir ----------
ts = datetime.now().strftime("%Y%m%d-%H%M%S")
OUTDIR = args.outdir or os.path.join("runs", ts)
os.makedirs(OUTDIR, exist_ok=True)

CSV_PATH = os.path.join(OUTDIR, "vllm_performance_metrics.csv")
SUMMARY_JSON = os.path.join(OUTDIR, "summary.json")
SUMMARY_MD = os.path.join(OUTDIR, "summary.md")
SERVER_METRICS_CSV = os.path.join(OUTDIR, "server_metrics_timeseries.csv")

# ---------- Prompts ----------
PROMPTS = [
    "Hello, What's your name?",
    "Tell me a detailed story about a brave knight and a dragon.",
    "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
    "Explain quantum entanglement in simple terms.",
    "The capital of France is",
    "Write a concise but technically sound overview of convolutional neural networks and their historical context.",
    "Summarize the plot of Moby Dick in 3 sentences.",
    "What are the pros and cons of using vLLM’s continuous batching for small prompts?",
]

# ---------- Tokenizer ----------
ENC = tiktoken.get_encoding("cl100k_base")
def count_tokens(text: str) -> int:
    return len(ENC.encode(text))

# ---------- GPU memory monitor (NVML or fallback) ----------
class GPUPeakWatcher:
    def __init__(self, gpu_index=0, interval=0.2):
        self.gpu_index = gpu_index
        self.interval = interval
        self._peak_bytes = 0
        self._stop = threading.Event()
        self._thr = None
        self._ok = False
        try:
            import pynvml
            self.nvml = pynvml
            self.nvml.nvmlInit()
            self.handle = self.nvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._ok = True
        except Exception:
            self._ok = False

    def _poll(self):
        if not self._ok:
            return
        while not self._stop.is_set():
            try:
                mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
                if mem.used > self._peak_bytes:
                    self._peak_bytes = mem.used
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        if self._ok:
            self._thr = threading.Thread(target=self._poll, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=1.0)
        if self._ok:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass

    @property
    def peak_mb(self) -> float:
        return round(self._peak_bytes / (1024**2), 2)

# ---------- vLLM /metrics scraper ----------
# We’ll look for several likely KV-cache metric names. Different vLLM versions vary a bit.
KV_KEYS_CANDIDATES = [
    # usage ratios
    "vllm_kv_cache_usage_ratio",
    "vllm:kvcache_usage_ratio",
    "vllm_kvcache_usage_ratio",
    "vllm:kv_cache_usage_ratio",
    "vllm_gpu_kv_cache_usage_ratio",
    "vllm:gpu_kv_cache_usage_ratio",
    "vllm_cpu_kv_cache_usage_ratio",
    "vllm:cpu_kv_cache_usage_ratio",
    # blocks
    "vllm_kvcache_num_used_blocks",
    "vllm:kvcache_num_used_blocks",
    "vllm_kvcache_num_total_blocks",
    "vllm:kvcache_num_total_blocks",
    # prefix cache hit
    "vllm_prefix_cache_hit_rate",
    "vllm:prefix_cache_hit_rate",
]

def parse_prometheus_text(text: str) -> dict:
    """Parse very simply: metric lines are 'name{...} value' or 'name value'."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            # Strip labels if any
            if "}" in line and "{" in line:
                name = line.split("{", 1)[0].strip()
                value = line.split("}", 1)[1].strip()
            else:
                # name value
                parts = line.split()
                if len(parts) < 2:
                    continue
                name, value = parts[0], parts[-1]
            # only keep the metrics we care about (by suffix match)
            if name in KV_KEYS_CANDIDATES:
                out[name] = float(value)
        except Exception:
            # ignore parse errors
            pass
    return out

class MetricsPoller:
    def __init__(self, url: str, interval: float, out_csv: str):
        self.url = url
        self.interval = interval
        self.out_csv = out_csv
        self.rows = []  # dicts with timestamp + metrics
        self._stop = threading.Event()
        self._thr = None

    def _poll(self):
        start = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter() - start
            try:
                req = Request(self.url, headers={"Accept": "text/plain"})
                with urlopen(req, timeout=2.0) as r:
                    txt = r.read().decode("utf-8", errors="ignore")
                metrics = parse_prometheus_text(txt)
                row = {"t": now}
                row.update(metrics)
                self.rows.append(row)
            except Exception:
                # still append a timestamp to maintain cadence
                self.rows.append({"t": now})
            time.sleep(self.interval)

    def start(self):
        self._thr = threading.Thread(target=self._poll, daemon=True)
        self._thr.start()

    def stop_and_write(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2.0)
        if not self.rows:
            return None
        # normalize columns
        all_keys = set()
        for r in self.rows:
            all_keys.update(r.keys())
        cols = ["t"] + sorted(k for k in all_keys if k != "t")
        with open(self.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in self.rows:
                w.writerow({k: r.get(k, "") for k in cols})
        return pd.DataFrame(self.rows)

# ---------- Concurrency limiter ----------
semaphore = asyncio.Semaphore(args.max_concurrent)

# ---------- Single request ----------
async def send_request(client, prompt: str, max_tokens: int):
    async with semaphore:
        metrics = {
            "prompt": prompt,
            "prompt_tokens": count_tokens(prompt),
            "ttft_s": None,
            "tpot_ms": None,
            "total_latency_s": None,
            "completion_tokens": 0,
            "output": "",
            "error": None,
        }
        start_time = time.perf_counter()
        first_token_time = None
        last_token_time = None
        try:
            response = await client.completions.create(
                model=args.model,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=True,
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
                metrics["total_latency_s"] = last_token_time - start_time
                if metrics["completion_tokens"] > 1:
                    metrics["tpot_ms"] = (
                        (last_token_time - first_token_time)
                        / (metrics["completion_tokens"] - 1)
                    ) * 1000.0
        except Exception as e:
            metrics["error"] = f"{type(e).__name__}: {e}"
        return metrics

# ---------- Run load ----------
async def run_load_test():
    client = AsyncOpenAI(base_url=args.api_url, api_key=args.api_key)

    tasks = []
    for p in PROMPTS:
        for _ in range(args.iterations):
            tasks.append(send_request(client, p, args.max_tokens))

    # Start GPU & server-metrics watchers
    gpu_watch = GPUPeakWatcher(args.gpu_index, args.poll_interval)
    gpu_watch.start()
    poller = MetricsPoller(args.metrics_url, args.metrics_interval, SERVER_METRICS_CSV)
    poller.start()

    wall_start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall_end = time.perf_counter()

    # Stop watchers
    gpu_watch.stop()
    server_df = poller.stop_and_write()  # None if scrape failed entirely

    # Persist per-request CSV
    keys = list(results[0].keys())
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    # Build DataFrame (only successes)
    df = pd.DataFrame([r for r in results if not r["error"]])
    err_df = pd.DataFrame([r for r in results if r["error"]])

    # Throughput metrics
    total_req = len(results)
    ok_req = len(df)
    total_completion_tokens = int(df["completion_tokens"].sum()) if ok_req else 0
    wall_seconds = wall_end - wall_start
    req_per_s = ok_req / wall_seconds if wall_seconds > 0 else float("nan")
    tok_per_s = total_completion_tokens / wall_seconds if wall_seconds > 0 else float("nan")

    # Aggregates
    def agg(series):
        if len(series) == 0:
            return {"p50": None, "p95": None, "mean": None}
        s = sorted(x for x in series if x is not None)
        if not s:
            return {"p50": None, "p95": None, "mean": None}
        p50 = s[int(0.5*(len(s)-1))]
        p95 = s[int(0.95*(len(s)-1))]
        mean = sum(s) / len(s)
        return {"p50": p50, "p95": p95, "mean": mean}

    ttft = agg(df["ttft_s"].dropna().tolist() if ok_req else [])
    tpot = agg(df["tpot_ms"].dropna().tolist() if ok_req else [])
    lat  = agg(df["total_latency_s"].dropna().tolist() if ok_req else [])

    # Bins by prompt length
    bins = [0, 8, 16, 32, 64, 128, 256, 512, 99999]
    labels = ["(0,8]", "(8,16]", "(16,32]", "(32,64]", "(64,128]", "(128,256]", "(256,512]", "512+"]
    if ok_req:
        df["prompt_len_bin"] = pd.cut(df["prompt_tokens"], bins=bins, labels=labels, include_lowest=True)
        per_bin = (
            df.groupby("prompt_len_bin")
              .agg(
                  n=("prompt_len_bin", "count"),
                  prompt_tokens_mean=("prompt_tokens", "mean"),
                  ttft_s_mean=("ttft_s", "mean"),
                  tpot_ms_mean=("tpot_ms", "mean"),
                  latency_s_mean=("total_latency_s", "mean"),
                  completion_tokens_sum=("completion_tokens", "sum"),
              )
              .reset_index()
        )
        per_bin.to_csv(os.path.join(OUTDIR, "per_bin_summary.csv"), index=False)
    else:
        per_bin = pd.DataFrame()

    # ---------- Plots (request-level vs prompt length) ----------
    if ok_req:
        plt.figure(figsize=(10,6))
        plt.scatter(df["prompt_tokens"], df["ttft_s"], s=12)
        plt.xlabel("Prompt length (tokens)")
        plt.ylabel("TTFT (s)")
        plt.title("TTFT vs Prompt Length")
        for _, row in per_bin.iterrows():
            if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["ttft_s_mean"]):
                plt.plot([row["prompt_tokens_mean"]], [row["ttft_s_mean"]], marker="x", markersize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, "ttft_vs_prompt_len.png"))
        plt.close()

        plt.figure(figsize=(10,6))
        plt.scatter(df["prompt_tokens"], df["tpot_ms"], s=12)
        plt.xlabel("Prompt length (tokens)")
        plt.ylabel("TPOT (ms/token)")
        plt.title("TPOT vs Prompt Length")
        for _, row in per_bin.iterrows():
            if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["tpot_ms_mean"]):
                plt.plot([row["prompt_tokens_mean"]], [row["tpot_ms_mean"]], marker="x", markersize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, "tpot_vs_prompt_len.png"))
        plt.close()

        plt.figure(figsize=(10,6))
        plt.scatter(df["prompt_tokens"], df["total_latency_s"], s=12)
        plt.xlabel("Prompt length (tokens)")
        plt.ylabel("Total latency (s)")
        plt.title("Total Latency vs Prompt Length")
        for _, row in per_bin.iterrows():
            if not math.isnan(row["prompt_tokens_mean"]) and not math.isnan(row["latency_s_mean"]):
                plt.plot([row["prompt_tokens_mean"]], [row["latency_s_mean"]], marker="x", markersize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, "latency_vs_prompt_len.png"))
        plt.close()

        per_bin["throughput_tokens_per_s"] = per_bin["completion_tokens_sum"] / wall_seconds if wall_seconds > 0 else float("nan")
        plt.figure(figsize=(10,6))
        plt.bar(per_bin["prompt_len_bin"].astype(str), per_bin["throughput_tokens_per_s"])
        plt.xlabel("Prompt length bin (tokens)")
        plt.ylabel("Throughput (tokens/s, per-bin contribution)")
        plt.title("Completion Throughput by Prompt Length Bin")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, "throughput_by_prompt_len_bin.png"))
        plt.close()

    # ---------- KV-cache plots & aggregates (from /metrics) ----------
    kv_agg = {}
    if isinstance(server_df, pd.DataFrame) and not server_df.empty:
        # Compute aggregates for any KV keys present
        present_keys = [k for k in server_df.columns if k != "t"]
        for k in present_keys:
            series = server_df[k].dropna()
            if len(series) == 0: 
                continue
            kv_agg[k] = {
                "mean": float(series.mean()),
                "max": float(series.max()),
            }
        # Save a simple usage-ratio plot if available
        # Prefer GPU usage ratio if present, else generic
        ratio_key = None
        for cand in ["vllm_gpu_kv_cache_usage_ratio", "vllm_kv_cache_usage_ratio", "vllm_kvcache_usage_ratio", "vllm:gpu_kv_cache_usage_ratio", "vllm:kv_cache_usage_ratio"]:
            if cand in server_df.columns:
                ratio_key = cand
                break
        if ratio_key:
            plt.figure(figsize=(10,6))
            plt.plot(server_df["t"], server_df[ratio_key])
            plt.xlabel("Time (s)")
            plt.ylabel("KV cache usage ratio")
            plt.title("KV Cache Usage Ratio Over Time")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTDIR, "kv_usage_ratio_over_time.png"))
            plt.close()
        # Used vs total blocks if both present
        used_key = None
        total_key = None
        for cand in ["vllm_kvcache_num_used_blocks", "vllm:kvcache_num_used_blocks"]:
            if cand in server_df.columns: used_key = cand; break
        for cand in ["vllm_kvcache_num_total_blocks", "vllm:kvcache_num_total_blocks"]:
            if cand in server_df.columns: total_key = cand; break
        if used_key and total_key:
            plt.figure(figsize=(10,6))
            plt.plot(server_df["t"], server_df[used_key], label="used_blocks")
            plt.plot(server_df["t"], server_df[total_key], label="total_blocks")
            plt.xlabel("Time (s)")
            plt.ylabel("Blocks")
            plt.title("KV Cache Blocks Over Time")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTDIR, "kv_blocks_over_time.png"))
            plt.close()

    # ---------- Summary artifacts ----------
    summary = {
        "outdir": OUTDIR,
        "api_url": args.api_url,
        "model": args.model,
        "iterations_per_prompt": args.iterations,
        "max_concurrent": args.max_concurrent,
        "max_tokens": args.max_tokens,
        "wall_seconds": wall_seconds,
        "requests_total": total_req,
        "requests_ok": ok_req,
        "requests_failed": len(err_df),
        "completion_tokens_total": total_completion_tokens,
        "throughput_req_per_s": req_per_s,
        "throughput_tok_per_s": tok_per_s,
        "ttft_s": ttft,
        "tpot_ms": tpot,
        "total_latency_s": lat,
        "gpu_peak_memory_mb": getattr(GPUPeakWatcher(args.gpu_index, args.poll_interval), "peak_mb", 0.0),
        "kv_metrics_present": sorted(list(kv_agg.keys())),
        "kv_metrics_aggregates": kv_agg,
        "server_metrics_csv": SERVER_METRICS_CSV if server_df is not None else None,
    }
    # correct GPU peak from our running watcher
    summary["gpu_peak_memory_mb"] = getattr(locals().get("gpu_watch", None), "peak_mb", 0.0)

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Markdown summary
    md = []
    md.append(f"# vLLM Load Test Summary\n")
    md.append(f"- Output dir: `{OUTDIR}`")
    md.append(f"- Model: `{args.model}`")
    md.append(f"- API URL: `{args.api_url}`")
    md.append(f"- Iterations/prompt: {args.iterations}")
    md.append(f"- Max concurrent: {args.max_concurrent}")
    md.append(f"- Max tokens: {args.max_tokens}")
    md.append(f"- Wall time: {wall_seconds:.3f} s")
    md.append(f"- Requests: {ok_req}/{total_req} ok ({len(err_df)} failed)")
    md.append(f"- Completion tokens total: {total_completion_tokens}")
    md.append(f"- Throughput: {req_per_s:.3f} req/s, {tok_per_s:.3f} tok/s")
    md.append(f"- GPU peak memory (NVML): {summary['gpu_peak_memory_mb']} MB\n")

    def fmt(m):
        if m["mean"] is None: return "n/a"
        return f"mean={m['mean']:.4f}, p50={m['p50']:.4f}, p95={m['p95']:.4f}"

    md.append(f"**TTFT (s):** {fmt(ttft)}")
    md.append(f"**TPOT (ms):** {fmt(tpot)}")
    md.append(f"**Total latency (s):** {fmt(lat)}\n")

    if kv_agg:
        md.append("## KV-cache (from `/metrics`) — mean / peak")
        for k, v in sorted(kv_agg.items()):
            mean_s = f"{v['mean']:.6f}"
            max_s  = f"{v['max']:.6f}"
            md.append(f"- **{k}**: mean={mean_s}, peak={max_s}")
        md.append(f"\nServer metrics time-series: `{SERVER_METRICS_CSV}`")
        if os.path.exists(os.path.join(OUTDIR, "kv_usage_ratio_over_time.png")):
            md.append("- `kv_usage_ratio_over_time.png`")
        if os.path.exists(os.path.join(OUTDIR, "kv_blocks_over_time.png")):
            md.append("- `kv_blocks_over_time.png`")
        md.append("")

    if ok_req:
        md.append("## Per-bin (by prompt length tokens)")
        md.append(per_bin.to_markdown(index=False))
        md.append("\n## Plots\n")
        md.append("- `ttft_vs_prompt_len.png`")
        md.append("- `tpot_vs_prompt_len.png`")
        md.append("- `latency_vs_prompt_len.png`")
        md.append("- `throughput_by_prompt_len_bin.png`")

    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"[OK] Raw per-request: {CSV_PATH}")
    if server_df is not None:
        print(f"[OK] Server metrics time-series: {SERVER_METRICS_CSV}")
    print(f"[OK] Summary JSON: {SUMMARY_JSON}")
    print(f"[OK] Report MD: {SUMMARY_MD}")
    print(f"[OK] Artifacts in: {OUTDIR}")

if __name__ == "__main__":
    asyncio.run(run_load_test())
