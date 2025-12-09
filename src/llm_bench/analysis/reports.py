import json, csv, os
from typing import List, Dict
import pandas as pd

import pandas as pd
from llm_bench.analysis.metrics import percentiles


def write_json(path: str, obj: Dict):
    """
    Writes a dictionary to a JSON file with pretty-printing.

    path (str): The file path where the JSON object will be written.
    obj (Dict): The dictionary to write to the file.

    No explicit return value.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def write_jsonl(path: str, rows: List[Dict]):
    """
    Writes a list of dictionaries to a JSON Lines (JSONL) file. Each dictionary is written as a separate JSON object on a new line.

    path (str): The file path where the JSONL data will be written.
    rows (List[Dict]): A list of dictionaries, where each dictionary represents a record.

    No explicit return value.
    """
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def write_requests_csv(path: str, rows: List[Dict], columns: List[str]):
    """
    Writes a list of dictionaries to a CSV file.
    It uses a predefined list of columns and ignores any extra fields in the dictionaries.

    path (str): The file path where the CSV data will be written.
    rows (List[Dict]): A list of dictionaries, where each dictionary represents a row of data.
    columns (List[str]): A list of column names to include in the CSV.

    No explicit return value.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def write_markdown_summary(path: str, summary: Dict, per_bin: pd.DataFrame, have_plots: bool):
    """
    Generates and writes a comprehensive summary report in Markdown format.
    The report includes overall benchmark statistics, latency percentiles, KV-cache metrics,
    per-bin summaries, and references to generated plots.

    path (str): The file path where the Markdown summary will be written.
    summary (Dict): A dictionary containing overall aggregated benchmark results.
    per_bin (pd.DataFrame): A DataFrame with metrics aggregated by prompt length bins.
    have_plots (bool): A flag indicating whether plots were generated, to include plot references.

    No explicit return value. The Markdown report is saved to disk.
    """
    def fmt4(m):
        if not m or m.get("mean") is None: return "n/a"
        return f"mean={m['mean']:.4f}, p50={m['p50']:.4f}, p95={m['p95']:.4f}, p99={m['p99']:.4f}"
    lines = []
    lines.append(f"# LLM Benchmark Summary")
    lines.append(f"- Output dir: `{summary['outdir']}`")
    lines.append(f"- Run ID: `{summary['run_id']}`")
    lines.append(f"- Model: `{summary['model']}`")
    lines.append(f"- API URL: `{summary['api_url']}`")
    lines.append(f"- Iterations/prompt: {summary['iterations_per_prompt']}")
    lines.append(f"- Max concurrent: {summary['max_concurrent']}")
    lines.append(f"- Max tokens: {summary['max_tokens']}")
    lines.append(f"- Wall time: {summary['wall_seconds']:.3f} s")
    lines.append(f"- Requests: {summary['requests_ok']}/{summary['requests_total']} ok ({summary['requests_failed']} failed)")
    lines.append(f"- Completion tokens total: {summary['completion_tokens_total']}")
    lines.append(f"- Throughput: {summary['throughput_req_per_s']:.3f} req/s, {summary['throughput_tok_per_s']:.3f} tok/s")
    if summary.get("gpu_peak_memory_mb") is not None:
        lines.append(f"- GPU peak memory (NVML): {summary['gpu_peak_memory_mb']} MB")
    if summary.get("gpu_util_mean_pct") is not None:
        lines.append(f"- GPU util: mean={summary['gpu_util_mean_pct']:.1f}% max={summary['gpu_util_max_pct']:.1f}%")
    lines.append("")
    lines.append("## Client Request Metrics (from RequestRecord)")
    lines.append(f"**TTFT (s):** {fmt4(summary['client_request_metrics']['ttft_s'])}")
    lines.append(f"**TPOT (s):** {fmt4(summary['client_request_metrics']['tpot_s'])}")
    lines.append(f"**Total latency (s):** {fmt4(summary['client_request_metrics']['total_latency_s'])}")
    lines.append("")
    lines.append("## Server Metrics (from Prometheus scraping)")
    lines.append("Note: queue_s and service_s are server-side metrics available via server metrics CSV.")
    if summary.get("kv_metrics_present"):
        lines.append("\n## KV-cache (from `/metrics`) — mean / peak")
        for k, v in sorted(summary["kv_metrics_aggregates"].items()):
            lines.append(f"- **{k}**: mean={v['mean']:.6f}, peak={v['max']:.6f}")
        if summary.get("server_metrics_csv"):
            lines.append(f"\nServer metrics time-series: `{summary['server_metrics_csv']}`")
    if not per_bin.empty:
        lines.append("\n## Per-bin (by prompt length tokens)")
        lines.append(per_bin.to_markdown(index=False))
    if have_plots:
        lines.append("\n## Plots")
        lines.append("- `ttft_vs_prompt_len.png`")
        lines.append("- `tpot_vs_prompt_len.png`")
        lines.append("- `latency_vs_prompt_len.png`")
        lines.append("- `throughput_by_prompt_len_bin.png`")
        lines.append("- `cdf_ttft.png`")
        lines.append("- `cdf_total_latency.png`")
        lines.append("- `kv_usage_ratio_over_time.png`")
        lines.append("- `throughput_vs_latency_scatter.png`")
        lines.append("- `throughput_latency_over_time.png`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
