"""
RQ-oriented analysis for ML systems report artifacts.

This module consumes canonical sweep artifacts and produces:
- artifact validation results,
- RQ1 comparison table (batching strategy effects),
- RQ2 saturation table (per-mode knee points),
- RQ3 custom-vs-vLLM delta table,
- report-ready markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llm_bench.analysis.schema import ARTIFACTS


REQUIRED_SWEEP_FILES = (
    "sweep_raw.csv",
    "sweep_summary.csv",
    "capacity_curve.png",
)

REQUIRED_RUN_FILES = (
    ARTIFACTS.requests_jsonl, ARTIFACTS.requests_csv, ARTIFACTS.summary_json,
    ARTIFACTS.summary_md, ARTIFACTS.thr_lat_timeseries_csv, ARTIFACTS.per_bin_summary_csv,
)

RQ3_OUTPUT_COLUMNS = (
    "lambda_rps",
    "custom_throughput_req_per_s_mean",
    "custom_lat_p95_mean",
    "custom_ttft_p95_mean",
    "custom_tpot_p95_mean",
    "vllm_throughput_req_per_s_mean",
    "vllm_lat_p95_mean",
    "vllm_ttft_p95_mean",
    "vllm_tpot_p95_mean",
    "delta_throughput_req_per_s",
    "delta_lat_p95_s",
    "delta_ttft_p95_s",
    "delta_tpot_p95_s",
)


@dataclass(frozen=True)
class ModeSweep:
    mode_id: str
    outdir: Path
    raw: pd.DataFrame
    summary: pd.DataFrame


def parse_mode_arg(values: Iterable[str]) -> Dict[str, Path]:
    modes: Dict[str, Path] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Invalid --mode value '{raw}'. Expected 'mode_id=/path/to/sweep'.")
        mode_id, path = raw.split("=", 1)
        mode_id = mode_id.strip()
        if not mode_id:
            raise ValueError(f"Invalid --mode value '{raw}'. Mode id is empty.")
        if mode_id in modes:
            raise ValueError(f"Duplicate mode id '{mode_id}' provided.")
        if not path.strip() or Path(path).resolve() in modes.values():
            raise ValueError("Each mode needs a distinct sweep directory")
        modes[mode_id] = Path(path).resolve()
    return modes


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    flat = []
    for col in df.columns:
        left = str(col[0]).strip()
        right = str(col[1]).strip()
        if not right or right.startswith("Unnamed"):
            flat.append(left)
        else:
            flat.append(f"{left}_{right}")
    out = df.copy()
    out.columns = flat
    return out


def _read_sweep_summary(path: Path) -> pd.DataFrame:
    # First try normal single-row header files.
    df_single = pd.read_csv(path)
    expected_single_cols = {
        "lambda_rps",
        "throughput_req_per_s_mean",
        "lat_p95_mean",
        "ttft_p95_mean",
        "tpot_p95_mean",
    }
    if expected_single_cols.issubset(set(df_single.columns)):
        return df_single

    # Fallback: sweep_summary.csv may be emitted with multi-row header from groupby agg.
    df_multi = pd.read_csv(path, header=[0, 1])
    return _flatten_columns(df_multi)


def _normalize_summary_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Make sure lambda column is stable.
    if "lambda_rps" not in out.columns:
        lambda_candidates = [c for c in out.columns if c.startswith("lambda_rps")]
        if lambda_candidates:
            out = out.rename(columns={lambda_candidates[0]: "lambda_rps"})
    return out


def _required_columns_present(df: pd.DataFrame, required: Iterable[str]) -> List[str]:
    missing = [c for c in required if c not in df.columns]
    return missing


def _run_dir(outdir, rate, repeat):
    return outdir / f"lambda{float(rate)}_rep{int(repeat)}"


_BATCH_COUNTERS = {
    "release_count": "batch_size_count",
    "released_requests": "batch_size_sum",
    "generate_calls": "tensor_batch_size_count",
    "tensor_rows": "tensor_batch_size_sum",
    "prompt_truncations": "prompt_truncations_total",
    # Independent histogram of the number of model calls in each release.
    "observed_releases": "generate_calls_per_release_count",
    "observed_calls": "generate_calls_per_release_sum",
}


def _batch_deltas(path: Path, total: int, failed: int) -> dict:
    """Scrapes contain cumulative counters which can span many consecutive runs."""
    try:
        samples = pd.read_csv(path).rename(columns=lambda col: col.removeprefix("batching_scheduler_"))
    except (OSError, ValueError):
        return {"coverage": "unavailable"}
    if not set(_BATCH_COUNTERS.values()).intersection(samples.columns):
        return {"coverage": "unavailable"}

    deltas = {}
    for field, key in _BATCH_COUNTERS.items():
        if key not in samples or len(samples) < 2:
            continue
        series = pd.to_numeric(samples[key], errors="coerce")
        created = key.rsplit("_", 1)[0] + "_created"
        if created in samples and samples[created].nunique(dropna=False) != 1:
            continue  # Server restarted even if the counter has already caught up.
        if (not np.isfinite(series).all() or (series < 0).any()
                or (series % 1 != 0).any() or not series.is_monotonic_increasing):
            continue
        deltas[field] = int(series.iloc[-1]) - int(series.iloc[0])

    releases = deltas.pop("observed_releases", None)
    calls = deltas.pop("observed_calls", None)
    complete = (
        failed == 0 and total > 0
        and deltas.get("released_requests") == deltas.get("tensor_rows") == total
        and releases == deltas.get("release_count") and calls == deltas.get("generate_calls")
        and 0 < (releases or 0) <= (calls or 0) <= total
        and deltas.get("prompt_truncations", total + 1) <= total
    )
    return {**deltas, "coverage": "complete" if complete else "partial"}


def batch_execution(modes: List[ModeSweep], vllm_mode_id: str = "vllm") -> pd.DataFrame:
    columns = ["mode_id", "lambda_rps", "repeat", "requests_total", "requests_failed",
               "release_count", "released_requests", "generate_calls", "tensor_rows",
               "prompt_truncations", "coverage"]
    rows = []
    for mode in modes:
        if mode.mode_id in {"vllm", vllm_mode_id}:
            continue
        for rate, repeat in mode.raw[["lambda_rps", "repeat"]].itertuples(index=False, name=None):
            directory = _run_dir(mode.outdir, rate, repeat)
            summary = json.loads((directory / ARTIFACTS.summary_json).read_text(encoding="utf-8"))
            total, failed = summary["requests_total"], summary["requests_failed"]
            rows.append({
                "mode_id": mode.mode_id, "lambda_rps": rate, "repeat": repeat,
                "requests_total": total, "requests_failed": failed,
                **_batch_deltas(directory / ARTIFACTS.server_metrics_csv, total, failed),
            })
    return pd.DataFrame(rows, columns=columns).convert_dtypes()


def _check_records(run_dir: Path, summary: dict):
    """Catch empty placeholders and dropped records before comparing measurements."""
    total = summary["requests_total"]
    if total <= 0 or summary["requests_ok"] <= 0:
        raise ValueError("No successful requests")
    if total != summary["requests_ok"] + summary["requests_failed"]:
        raise ValueError("Request counts disagree")
    with (run_dir / ARTIFACTS.requests_jsonl).open(encoding="utf-8") as lines:
        ids = [json.loads(line)["request_id"] for line in lines]
    with (run_dir / ARTIFACTS.requests_csv).open(encoding="utf-8", newline="") as file:
        csv_ids = [row["request_id"] for row in csv.DictReader(file)]
    if len(ids) != total or not all(ids) or len(set(ids)) != total or csv_ids != ids:
        raise ValueError("Request rows disagree with summary.json")


def _check_preflight(directory, summary):
    report = json.loads((directory / "preflight.json").read_text(encoding="utf-8"))
    inputs = report["inputs"]
    if (report["failed"] or not inputs or report["checked"] != len(inputs)
            or len({row["prompt_sha256"] for row in inputs}) != summary["distinct_inputs"]
            or len(inputs) != summary["distinct_inputs"]
            or any(row["error_type"] for row in inputs)
            or (summary.get("verify_token_ids") and not all(row["ids_verified"] for row in inputs))):
        raise ValueError("Incomplete or failed prompt preflight")
    for key in ("temperature", "prompt_format", "input_ids_sha256", "chat_template_sha256",
                "add_special_tokens", "tokenizer_revision", "prompt_pool_sha256"):
        if report.get(key) != summary.get(key):
            raise ValueError(f"Prompt preflight disagrees on {key}")


def validate_mode_artifacts(mode_id: str, outdir: Path) -> Tuple[pd.DataFrame, bool]:
    """Preserve exists for old ledgers and report content checks separately."""
    rows = []

    def check(path: Path, scope: str):
        exists = path.is_file()
        row = {"mode_id": mode_id, "scope": scope, "artifact": path.name,
               "path": path.relative_to(outdir).as_posix(), "exists": exists,
               "valid": exists and path.stat().st_size > 0, "error": ""}
        rows.append(row)
        return row

    sweep = {name: check(outdir / name, "sweep") for name in REQUIRED_SWEEP_FILES}
    if sweep["sweep_raw.csv"]["valid"]:
        try:
            raw = pd.read_csv(outdir / "sweep_raw.csv")
            grid = raw[["lambda_rps", "repeat"]]
            if (grid.empty or grid.duplicated().any() or not np.isfinite(grid.to_numpy()).all()
                    or (grid.lambda_rps <= 0).any() or (grid.repeat < 0).any()
                    or (grid.repeat % 1 != 0).any()):
                raise ValueError("Invalid or duplicate sweep grid")
        except (KeyError, TypeError, ValueError) as error:
            sweep["sweep_raw.csv"].update(valid=False, error=str(error))
        else:
            for rate, repeat in grid.itertuples(index=False, name=None):
                directory = _run_dir(outdir, rate, repeat)
                run = {name: check(directory / name, "run") for name in REQUIRED_RUN_FILES}
                if not all(row["valid"] for row in run.values()):
                    continue
                try:
                    summary = json.loads((directory / ARTIFACTS.summary_json).read_text(encoding="utf-8"))
                    _check_records(directory, summary)
                    if summary.get("preflight"):
                        evidence = check(directory / "preflight.json", "run")
                        if evidence["valid"]:
                            _check_preflight(directory, summary)
                except (KeyError, TypeError, ValueError, AttributeError, csv.Error) as error:
                    run[ARTIFACTS.summary_json].update(valid=False, error=str(error))
    return pd.DataFrame(rows), all(row["valid"] for row in rows)


def _validate_comparison(modes, spec):
    """Enforce observed parity, even if no external matrix spec was provided."""
    matrix = spec.get("poisson_matrix", {})
    expected = None
    if matrix:
        expected = set(map(float, matrix["sweep_lambdas"])), matrix["sweep_repeats"]
    baseline = {}
    smoke = False
    failures = 0
    keys = ("prompt_format", "temperature", "add_special_tokens", "chat_template_sha256",
            "tokenizer", "tokenizer_revision", "tokenizer_commit", "input_ids_sha256",
            "preflight", "verify_token_ids", "schema_version", "model", "workload", "num_prompts", "actual_num_prompts",
            "prompt_pool_sha256", "seed", "arrival", "horizon_s", "request_budget",
            "max_tokens", "max_concurrent", "warmup_s", "cooldown_s", "window_s",
            "metrics_interval_s", "dataset_split", "prompt_token_window", "retry_attempts")
    controls = spec.get("fairness_controls", {})
    for mode in modes:
        manifest = mode.outdir / "experiment.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["mode_id"] != mode.mode_id:
            raise ValueError(f"{mode.mode_id} disagrees with experiment.json")
        grid = set(zip(mode.raw.lambda_rps, mode.raw.repeat))
        rates = set(mode.raw.lambda_rps)
        if expected is None:
            expected = rates, int(mode.raw.repeat.max()) + 1
        target_rates, repeats = expected
        # Repeat indices were already checked for uniqueness and non-negativity.
        if (rates != target_rates or len(grid) != repeats * len(rates) or
                mode.raw.repeat.max() >= repeats or set(mode.summary.lambda_rps) != rates or
                mode.summary.lambda_rps.duplicated().any()):
            raise ValueError(f"Unmatched or incomplete load/repeat grid for {mode.mode_id}")
        for rate, repeat in sorted(grid):
            path = _run_dir(mode.outdir, rate, repeat) / ARTIFACTS.summary_json
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("arrival", "poisson") != "poisson" or data.get("lambda_rps", rate) != rate:
                raise ValueError(f"Incorrect load for {path}")
            if matrix and data.get("horizon_s") != matrix["horizon_s"]:
                raise ValueError(f"Unexpected measurement horizon in {path}")
            for key in keys:
                value = data.get(key)
                if key in controls:
                    target = controls[key] + repeat if key == "seed" else controls[key]
                    if value != target:
                        raise ValueError(f"{key} disagrees with the spec in {path}")
                # Prompt order and seed may vary across repeats, never between modes.
                group = repeat if key in ("seed", "prompt_pool_sha256", "input_ids_sha256") else None
                if baseline.setdefault((group, key), value) != value:
                    raise ValueError(f"Unmatched {key} in {path}")
            smoke |= bool(data.get("request_budget", 0))
            failures += data["requests_failed"]
        means = mode.raw.groupby("lambda_rps").mean(numeric_only=True)
        summary = mode.summary.set_index("lambda_rps").sort_index()
        for key in ("throughput_req_per_s", "lat_p95", "ttft_p95", "tpot_p95",
                    "steady_req_per_s", "steady_lat_p95", "steady_ttft_p95"):
            if key in means and not np.allclose(means[key], summary[key + "_mean"], equal_nan=True):
                raise ValueError(f"{mode.mode_id} summary disagrees with raw {key}")
    return smoke, failures


def load_mode_sweep(mode_id: str, outdir: Path) -> ModeSweep:
    raw = pd.read_csv(outdir / "sweep_raw.csv")
    summary = _normalize_summary_columns(_read_sweep_summary(outdir / "sweep_summary.csv"))
    return ModeSweep(mode_id=mode_id, outdir=outdir, raw=raw, summary=summary)


def rq1_table(modes: List[ModeSweep]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    required = ("lambda_rps", "throughput_req_per_s_mean", "lat_p95_mean", "ttft_p95_mean", "tpot_p95_mean")

    for mode in modes:
        missing = _required_columns_present(mode.summary, required)
        if missing:
            raise ValueError(f"Mode '{mode.mode_id}' summary missing columns: {missing}")
        metrics = ("throughput_req_per_s", "lat_p95", "ttft_p95", "tpot_p95",
                   "steady_req_per_s", "steady_lat_p95", "steady_ttft_p95",
                   "client_wait_p95", "arrival_latency_p95", "requests_failed", "drain_s")
        for _, r in mode.summary.iterrows():
            row = {"mode_id": mode.mode_id, "lambda_rps": float(r["lambda_rps"])}
            for metric in metrics:
                for stat in ("mean", "std"):
                    col = f"{metric}_{stat}"
                    if col in r:
                        row[col] = float(r[col])
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["lambda_rps", "mode_id"]).reset_index(drop=True)


def detect_saturation_points(
    modes: List[ModeSweep],
    min_throughput_ratio: float = 0.8,
    min_latency_growth_ratio: float = 1.2,
    skip_reason: str | None = None,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    required = ("lambda_rps", "throughput_req_per_s_mean", "lat_p95_mean")

    for mode in modes:
        missing = _required_columns_present(mode.summary, required)
        if missing:
            raise ValueError(f"Mode '{mode.mode_id}' summary missing columns: {missing}")
        d = mode.summary.sort_values("lambda_rps").copy()
        steady = "steady_req_per_s_mean" in d
        throughput = "steady_req_per_s_mean" if steady else "throughput_req_per_s_mean"
        latency = "steady_lat_p95_mean" if steady else "lat_p95_mean"
        d["throughput_ratio"] = d[throughput] / d["lambda_rps"]
        d["latency_growth_ratio"] = d[latency] / d[latency].shift(1).replace(0, np.nan)
        missing = d[[throughput, latency]].isna().any().any()
        if steady:
            missing |= mode.raw[["steady_req_per_s", "steady_lat_p95"]].isna().any().any()
        condition = (d["throughput_ratio"] <= min_throughput_ratio) & (
            d["latency_growth_ratio"] >= min_latency_growth_ratio
        )
        sat = d[condition].head(1)
        if sat.empty or skip_reason or missing:
            rows.append(
                {
                    "mode_id": mode.mode_id,
                    "saturation_lambda_rps": np.nan,
                    "throughput_ratio_at_saturation": np.nan,
                    "latency_growth_ratio_at_saturation": np.nan,
                    "status": skip_reason or ("insufficient_data" if missing else "not_detected_in_grid"),
                }
            )
            continue
        first = sat.iloc[0]
        rows.append(
            {
                "mode_id": mode.mode_id,
                "saturation_lambda_rps": float(first["lambda_rps"]),
                "throughput_ratio_at_saturation": float(first["throughput_ratio"]),
                "latency_growth_ratio_at_saturation": float(first["latency_growth_ratio"]),
                "status": "detected",
            }
        )
    return pd.DataFrame(rows).sort_values("mode_id").reset_index(drop=True)


def rq3_custom_vs_vllm_deltas(
    modes: List[ModeSweep],
    custom_mode_id: str = "custom_dynamic",
    vllm_mode_id: str = "vllm",
) -> pd.DataFrame:
    mode_map = {m.mode_id: m for m in modes}
    if custom_mode_id not in mode_map:
        raise ValueError(f"Custom mode '{custom_mode_id}' not found.")
    if vllm_mode_id not in mode_map:
        raise ValueError(f"vLLM mode '{vllm_mode_id}' not found.")

    custom = mode_map[custom_mode_id].summary.copy()
    vllm = mode_map[vllm_mode_id].summary.copy()
    join_cols = [
        "lambda_rps",
        "throughput_req_per_s_mean",
        "lat_p95_mean",
        "ttft_p95_mean",
        "tpot_p95_mean",
    ]
    c = custom[join_cols].rename(
        columns={
            "throughput_req_per_s_mean": "custom_throughput_req_per_s_mean",
            "lat_p95_mean": "custom_lat_p95_mean",
            "ttft_p95_mean": "custom_ttft_p95_mean",
            "tpot_p95_mean": "custom_tpot_p95_mean",
        }
    )
    v = vllm[join_cols].rename(
        columns={
            "throughput_req_per_s_mean": "vllm_throughput_req_per_s_mean",
            "lat_p95_mean": "vllm_lat_p95_mean",
            "ttft_p95_mean": "vllm_ttft_p95_mean",
            "tpot_p95_mean": "vllm_tpot_p95_mean",
        }
    )
    out = c.merge(v, on="lambda_rps", how="inner")
    out["delta_throughput_req_per_s"] = out["custom_throughput_req_per_s_mean"] - out["vllm_throughput_req_per_s_mean"]
    out["delta_lat_p95_s"] = out["custom_lat_p95_mean"] - out["vllm_lat_p95_mean"]
    out["delta_ttft_p95_s"] = out["custom_ttft_p95_mean"] - out["vllm_ttft_p95_mean"]
    out["delta_tpot_p95_s"] = out["custom_tpot_p95_mean"] - out["vllm_tpot_p95_mean"]
    return out.sort_values("lambda_rps").reset_index(drop=True)


def _plot_rq1(rq1: pd.DataFrame, outdir: Path, smoke: bool) -> None:
    """Shared offered-load axis. Bars are sample SD across repeat-level estimates."""
    steady = not smoke and "steady_req_per_s_mean" in rq1
    metrics = ("steady_req_per_s", "steady_ttft_p95") if steady else ("throughput_req_per_s", "ttft_p95")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    heading = "Pipeline check only" if smoke else "Matched offered loads"
    basis = "steady window" if steady else "full run including drain"
    fig.suptitle(f"{heading}  /  {basis}", fontsize=15, fontweight="bold")
    for ax, metric, unit in zip(axes, metrics, ("Completed requests per second", "p95 time to first text (s)")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        ax.set_xlabel("Offered requests per second")
        ax.set_ylabel(unit)
        for mode_id, d in rq1.groupby("mode_id"):
            spread = d.get(metric + "_std")
            ax.errorbar(d["lambda_rps"], d[metric + "_mean"], fmt="o-", label=mode_id,
                        yerr=spread.fillna(0) if spread is not None else None, capsize=3)
        ax.set_ylim(bottom=0)
    end = rq1.lambda_rps.max()
    start = rq1.lambda_rps.min() if rq1.lambda_rps.nunique() > 1 else 0
    axes[0].plot([start, end], [start, end], "--", color="gray", label="Matches demand", lw=1)
    if rq1.lambda_rps.nunique() <= 12:
        for ax in axes:
            ax.set_xticks(sorted(rq1.lambda_rps.unique()))
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(outdir / "rq1_throughput_by_mode.png", dpi=150)
    plt.close(fig)


def _plot_rq2(modes: List[ModeSweep], sat: pd.DataFrame, outdir: Path) -> None:
    plt.figure(figsize=(8, 5))
    # Match the mode order (and hence colors) used by the RQ1 panels.
    for mode in sorted(modes, key=lambda m: m.mode_id):
        d = mode.summary.sort_values("lambda_rps")
        metric = "steady_lat_p95_mean" if "steady_lat_p95_mean" in d else "lat_p95_mean"
        line, = plt.plot(d["lambda_rps"], d[metric], marker="o", label=mode.mode_id)
        sat_row = sat[sat["mode_id"] == mode.mode_id]
        if not sat_row.empty and sat_row.iloc[0]["status"] == "detected":
            x = float(sat_row.iloc[0]["saturation_lambda_rps"])
            y = float(d[d["lambda_rps"] == x][metric].iloc[0])
            plt.scatter([x], [y], s=120, facecolors="none", edgecolors=line.get_color())
    plt.xlabel("Offered requests per second")
    plt.ylabel("p95 request latency (s)")
    plt.title("Latency at each load • rings mark detected saturation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "rq2_saturation_latency_p95.png", dpi=150)
    plt.close()


def _plot_rq3(delta: pd.DataFrame, outdir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.axhline(y=0.0, color="black", linewidth=1)
    plt.plot(delta["lambda_rps"], delta["delta_throughput_req_per_s"], marker="o")
    plt.xlabel("Offered load lambda (rps)")
    plt.ylabel("Whole-run throughput delta (req/s)")
    plt.title("Custom runtime minus vLLM")
    plt.tight_layout()
    plt.savefig(outdir / "rq3_delta_throughput.png", dpi=150)
    plt.close()


def write_markdown_summary(
    outdir: Path,
    validation: pd.DataFrame,
    rq1: pd.DataFrame,
    sat: pd.DataFrame,
    rq3: pd.DataFrame,
    rq3_note: str | None = None,
    *,
    basis: str = "Full run including drain",
    smoke: bool = False,
    failures: int = 0,
    thresholds=(0.8, 1.2),
    figures=(),
) -> None:
    invalid = int((~validation.get("valid", validation["exists"])).sum())
    steady = not smoke and "steady_req_per_s_mean" in rq1
    throughput, latency, ttft = (
        ("steady_req_per_s_mean", "steady_lat_p95_mean", "steady_ttft_p95_mean") if steady else
        ("throughput_req_per_s_mean", "lat_p95_mean", "ttft_p95_mean")
    )
    overview = {"mode_id": "Mode", "lambda_rps": "Offered/s", throughput: "Completed/s",
                latency: "p95 latency (s)", ttft: "p95 TTFT (s)"}
    saturation = {"mode_id": "Mode", "saturation_lambda_rps": "Offered/s",
                  "throughput_ratio_at_saturation": "Throughput ratio",
                  "latency_growth_ratio_at_saturation": "Latency ratio", "status": "Status"}
    delta = {"lambda_rps": "Offered/s", "delta_throughput_req_per_s": "Δ req/s",
             "delta_lat_p95_s": "Δ latency (s)", "delta_ttft_p95_s": "Δ TTFT (s)",
             "delta_tpot_p95_s": "Δ TPOT (s)"}

    def table(frame, labels):
        view = frame[list(labels)].rename(columns=labels)
        return view.fillna("—").to_markdown(index=False, floatfmt=".4g")

    lines = [
        "# Streaming inference comparison", "",
        *(["**Budget-limited smoke test. Use this run to verify the pipeline only.**", ""] if smoke else []),
        f"Checked {len(validation)} artifacts with {invalid} failed checks and {failures} failed requests.",
        "See [artifact validation](artifact_validation.csv) for individual checks. "
        "Review hardware, model revisions and traffic controls before drawing conclusions.", "",
        "## RQ1 · Throughput and client latency", "",
        f"The table uses the {basis} and averages per-repeat "
        "statistics. The [comparison CSV](rq1_mode_comparison.csv) includes sample standard "
        "deviations where available. TTFT measures time to first text.", "",
        table(rq1, overview) if not rq1.empty else "No RQ1 data.", "",
        "## RQ2 · Saturation", "",
        ("The runner skips saturation detection for budget-limited runs or failed requests."
         if smoke or failures else
         f"The first load with throughput divided by offered rate ≤ {thresholds[0]:g} and "
         f"p95 latency ≥ {thresholds[1]:g} times the preceding load qualifies. "
         "An undetected threshold leaves saturation outside this grid unresolved."), "",
        table(sat, saturation) if not sat.empty else "No RQ2 data.", "",
        "## RQ3 · Custom runtime minus vLLM", "",
        ("Deltas compare entire runs at matched loads, including drain time.\n\n" + table(rq3, delta)
         if not rq3.empty else rq3_note or "No RQ3 data."), "",
        "All reported timings come from client records. Server telemetry remains separate.",
    ]
    if (outdir / "batch_execution.csv").is_file():
        lines.extend([
            "", "## Custom server batch execution", "",
            "[Per-run counter deltas](batch_execution.csv) span the first through last scrape "
            "of the whole run, including warmup and drain. Only use rows marked `complete` "
            "for comparisons. Partial or unavailable telemetry can miss requests. "
            "Matching totals assume no other traffic used the server.",
        ])
    if figures:
        lines.extend(["", "## Figures", "", "Error bars show one sample standard deviation across repeats.", ""])
        lines.extend(f"![{label}]({file})\n" for label, file in figures)
    (outdir / "mlsys_report_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    modes = parse_mode_arg(args.mode)
    outdir = Path(args.outdir).resolve()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if getattr(args, "spec", None) else {}
    rule = spec.get("saturation_rule", {})
    thresholds = (
        args.min_throughput_ratio if args.min_throughput_ratio is not None else rule.get("min_throughput_ratio", 0.8),
        args.min_latency_growth_ratio if args.min_latency_growth_ratio is not None else rule.get("min_latency_growth_ratio", 1.2),
    )
    if not all(np.isfinite(x) and x > 0 for x in thresholds):
        raise ValueError("Saturation thresholds must be positive and finite")
    if outdir.exists() and any(outdir.iterdir()):
        raise ValueError("Use an empty report directory to avoid stale results")
    outdir.mkdir(parents=True, exist_ok=True)

    validation_frames = []
    validation_ok = True
    loaded_modes: List[ModeSweep] = []

    for mode_id, sweep_dir in modes.items():
        vdf, ok = validate_mode_artifacts(mode_id, sweep_dir)
        validation_frames.append(vdf)
        validation_ok = validation_ok and ok
        if ok:
            loaded_modes.append(load_mode_sweep(mode_id, sweep_dir))

    validation = pd.concat(validation_frames, ignore_index=True) if validation_frames else pd.DataFrame()
    validation.to_csv(outdir / "artifact_validation.csv", index=False)

    if not validation_ok and args.require_clean_validation:
        raise RuntimeError("Artifact validation failed and --require-clean-validation is set.")

    if not loaded_modes:
        raise RuntimeError("No valid mode artifacts loaded. Cannot run RQ analysis.")

    smoke, failures = _validate_comparison(loaded_modes, spec)
    if failures and args.require_clean_validation:
        raise RuntimeError(f"Comparison blocked by {failures} failed requests")
    rq1 = rq1_table(loaded_modes)
    steady = "steady_req_per_s_mean" in rq1
    basis = "steady window" if steady and not smoke else "full run including drain"
    skip = "smoke_test" if smoke else "failed_requests" if failures else None
    if not validation_ok:
        skip = "invalid_artifacts"
    sat = detect_saturation_points(loaded_modes, *thresholds, skip_reason=skip)
    loaded_mode_ids = {m.mode_id for m in loaded_modes}
    rq3_note: str | None = None
    if args.vllm_mode_id in loaded_mode_ids:
        rq3 = rq3_custom_vs_vllm_deltas(
            loaded_modes,
            custom_mode_id=args.custom_mode_id,
            vllm_mode_id=args.vllm_mode_id,
        )
    else:
        if args.allow_missing_vllm and args.vllm_mode_id not in modes:
            rq3 = pd.DataFrame(columns=RQ3_OUTPUT_COLUMNS)
            rq3_note = (
                f"RQ3 skipped because vLLM mode '{args.vllm_mode_id}' was omitted. "
                "Re-run with vLLM artifacts to compute custom-vs-vLLM deltas."
            )
        else:
            raise ValueError(
                f"vLLM mode '{args.vllm_mode_id}' not found. "
                "Provide --mode for vLLM artifacts or pass --allow-missing-vllm to skip RQ3."
            )

    rq1.to_csv(outdir / "rq1_mode_comparison.csv", index=False)
    sat.to_csv(outdir / "rq2_saturation_points.csv", index=False)
    rq3.to_csv(outdir / "rq3_custom_vs_vllm_deltas.csv", index=False)
    batch_execution(loaded_modes, args.vllm_mode_id).to_csv(outdir / "batch_execution.csv", index=False)

    figures = []
    if not args.no_plots:
        _plot_rq1(rq1, outdir, smoke)
        figures.append(("Matched loads", "rq1_throughput_by_mode.png"))
        if not skip:
            _plot_rq2(loaded_modes, sat, outdir)
            figures.append(("Latency and saturation", "rq2_saturation_latency_p95.png"))
        if not rq3.empty:
            _plot_rq3(rq3, outdir)
            figures.append(("Throughput deltas", "rq3_delta_throughput.png"))

    write_markdown_summary(outdir, validation, rq1, sat, rq3, rq3_note=rq3_note,
                           basis=basis, smoke=smoke, failures=failures,
                           thresholds=thresholds, figures=figures)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate RQ tables for ML systems report artifacts.")
    p.add_argument(
        "--mode",
        action="append",
        required=True,
        help="Mode mapping in the form mode_id=/path/to/sweep_dir. Repeat for each mode.",
    )
    p.add_argument("--outdir", required=True, help="Output directory for RQ tables and summary.")
    p.add_argument("--custom-mode-id", default="custom_dynamic", help="Mode id used as custom scheduler baseline.")
    p.add_argument("--vllm-mode-id", default="vllm", help="Mode id used as vLLM baseline.")
    p.add_argument("--spec", type=Path, help="Check observed controls and grid against the JSON protocol")
    p.add_argument("--min-throughput-ratio", type=float, help="Overrides the spec (default 0.8)")
    p.add_argument("--min-latency-growth-ratio", type=float, help="Overrides the spec (default 1.2)")
    p.add_argument("--require-clean-validation", action="store_true")
    p.add_argument(
        "--allow-missing-vllm",
        action="store_true",
        help="Allow running RQ1/RQ2 without vLLM artifacts; RQ3 will be skipped.",
    )
    p.add_argument("--no-plots", action="store_true")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
