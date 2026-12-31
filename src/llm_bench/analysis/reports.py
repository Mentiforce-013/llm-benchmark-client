import csv
import json
from pathlib import Path
from typing import List, Dict
import pandas as pd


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
    def fmt(value):
        return f"{value:.4f}" if value is not None else "n/a"

    lines = [
        "# LLM Benchmark Summary", "",
        "| Run | Value |", "|---|---|",
        f"| Run ID | `{summary['run_id']}` |",
        f"| Output dir | `{summary['outdir']}` |",
        f"| Model | `{summary['model']}` |",
        f"| API URL | `{summary['api_url']}` |",
        f"| Max concurrent | {summary['max_concurrent']} |",
        f"| Max tokens | {summary['max_tokens']} |",
        f"| Successful requests | {summary['requests_ok']} / {summary['requests_total']} |",
        f"| Failed requests | {summary['requests_failed']} |",
        f"| Wall time | {fmt(summary['wall_seconds'])} s |",
        f"| Throughput including drain | {fmt(summary['throughput_req_per_s'])} req/s |",
        f"| Output token rate | {fmt(summary['throughput_tok_per_s'])} tok/s |",
    ]
    if "steady_req_per_s" in summary:
        lines.extend([
            f"| Workload | {summary['workload']} ({summary['actual_num_prompts']} prompts) |",
            f"| Arrival pattern | {summary['arrival']} |",
            f"| Seed | {summary['seed']} |",
            f"| Steady completions | {summary['steady_requests_ok']} in {fmt(summary['steady_duration_s'])} s |",
            f"| Steady throughput | {fmt(summary['steady_req_per_s'])} req/s |",
            f"| Outstanding at cutoff | {summary['outstanding_at_cutoff']} |",
            f"| Drain time | {fmt(summary['drain_s'])} s |",
        ])
    lines.extend(["", "## Successful requests across the full run", "",
                  "| Client measurement (s) | Mean | p50 | p95 | p99 |",
                  "|---|---:|---:|---:|---:|"])
    for key, label in [
        ("client_wait_s", "Waiting for a client slot"),
        ("ttft_s", "Dispatch to first visible text (TTFT)"),
        ("tpot_s", "Time per output token (TPOT)"),
        ("total_latency_s", "Dispatch to completion"),
        ("arrival_latency_s", "Arrival to completion"),
    ]:
        values = summary["client_request_metrics"].get(key, {})
        stats = " | ".join(fmt(values.get(stat)) for stat in ("mean", "p50", "p95", "p99"))
        lines.append(f"| {label} | {stats} |")
    if summary.get("token_sources", {}).get("completion_tokens", {}).get("missing"):
        lines.extend(["", "Some responses omitted token usage. Output token rate is unavailable."])

    lines.extend(["", "## Server telemetry", ""])
    if summary.get("server_metrics_csv"):
        count = len(summary.get("server_metrics", {}))
        lines.append(f"[Inspect {count} captured series](server_metrics_timeseries.csv).")
        if summary.get("gpu_util_mean_pct") is not None:
            lines.append(f"Mean GPU utilization was {fmt(summary['gpu_util_mean_pct'])}%.")
    else:
        lines.append("No recognized server telemetry was collected.")
    if not per_bin.empty:
        lines.extend(["", "## Per-bin metrics by prompt length", "", per_bin.to_markdown(index=False)])
    if have_plots:
        lines.extend(["", "## Plots", ""])
        plot_dir = Path(path).parent / "plots"
        for plot in sorted(plot_dir.glob("*.png")):
            if "plots" in summary and plot.name not in summary["plots"]:
                continue
            lines.append(f"- [{plot.stem.replace('_', ' ')}](plots/{plot.name})")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
