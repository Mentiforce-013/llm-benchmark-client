"""Tests for ML systems RQ analysis helpers."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from llm_bench.analysis.mlsys_report import (
    RQ3_OUTPUT_COLUMNS,
    batch_execution,
    load_mode_sweep,
    run,
    detect_saturation_points,
    parse_mode_arg,
    rq3_custom_vs_vllm_deltas,
    validate_mode_artifacts,
    write_markdown_summary,
    ModeSweep,
)


def _make_mode(mode_id: str, rows):
    summary = pd.DataFrame(rows)
    raw = pd.DataFrame(
        [
            {"lambda_rps": float(r["lambda_rps"]), "repeat": 0}
            for r in rows
        ]
    )
    return ModeSweep(mode_id=mode_id, outdir=Path("."), raw=raw, summary=summary)


def test_parse_mode_arg_success():
    modes = parse_mode_arg(["custom_naive=/tmp/a", "vllm=/tmp/b"])
    assert "custom_naive" in modes
    assert "vllm" in modes


def test_parse_mode_arg_duplicate_rejected():
    try:
        parse_mode_arg(["x=/tmp/a", "x=/tmp/b"])
        assert False, "Expected ValueError for duplicate mode id"
    except ValueError:
        pass


def test_detect_saturation_points_detects_knee():
    mode = _make_mode(
        "custom_dynamic",
        [
            {"lambda_rps": 1.0, "throughput_req_per_s_mean": 1.0, "lat_p95_mean": 0.20},
            {"lambda_rps": 2.0, "throughput_req_per_s_mean": 1.9, "lat_p95_mean": 0.24},
            {"lambda_rps": 4.0, "throughput_req_per_s_mean": 3.2, "lat_p95_mean": 0.36},
            {"lambda_rps": 8.0, "throughput_req_per_s_mean": 4.8, "lat_p95_mean": 0.70},
        ],
    )
    sat = detect_saturation_points([mode], min_throughput_ratio=0.8, min_latency_growth_ratio=1.2)
    assert len(sat) == 1
    assert sat.iloc[0]["status"] == "detected"
    assert sat.iloc[0]["saturation_lambda_rps"] == 4.0


def test_rq3_custom_vs_vllm_deltas():
    custom = _make_mode(
        "custom_dynamic",
        [
            {
                "lambda_rps": 2.0,
                "throughput_req_per_s_mean": 1.9,
                "lat_p95_mean": 0.25,
                "ttft_p95_mean": 0.10,
                "tpot_p95_mean": 0.02,
            },
            {
                "lambda_rps": 4.0,
                "throughput_req_per_s_mean": 3.6,
                "lat_p95_mean": 0.30,
                "ttft_p95_mean": 0.11,
                "tpot_p95_mean": 0.02,
            },
        ],
    )
    vllm = _make_mode(
        "vllm",
        [
            {
                "lambda_rps": 2.0,
                "throughput_req_per_s_mean": 1.8,
                "lat_p95_mean": 0.23,
                "ttft_p95_mean": 0.09,
                "tpot_p95_mean": 0.02,
            },
            {
                "lambda_rps": 4.0,
                "throughput_req_per_s_mean": 3.3,
                "lat_p95_mean": 0.28,
                "ttft_p95_mean": 0.10,
                "tpot_p95_mean": 0.02,
            },
        ],
    )

    out = rq3_custom_vs_vllm_deltas([custom, vllm])
    assert len(out) == 2
    row = out[out["lambda_rps"] == 4.0].iloc[0]
    assert row["delta_throughput_req_per_s"] == pytest.approx(0.3)


def test_validate_mode_artifacts_missing_files(tmp_path):
    sweep_dir = tmp_path / "custom_naive"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    # only create one required file to trigger missing detection
    (sweep_dir / "sweep_raw.csv").write_text("lambda_rps,repeat\n1,0\n", encoding="utf-8")
    validation, ok = validate_mode_artifacts("custom_naive", sweep_dir)
    assert not ok
    assert not validation.empty
    assert (~validation["exists"]).any()


def test_write_markdown_summary(tmp_path):
    validation = pd.DataFrame([{"exists": True}])
    rq1 = pd.DataFrame([{"mode_id": "a", "lambda_rps": 1.0, "throughput_req_per_s_mean": 1.0, "lat_p95_mean": 0.1, "ttft_p95_mean": 0.1, "tpot_p95_mean": 0.02}])
    sat = pd.DataFrame([{"mode_id": "a", "saturation_lambda_rps": 4.0, "throughput_ratio_at_saturation": 0.7, "latency_growth_ratio_at_saturation": 1.4, "status": "detected"}])
    rq3 = pd.DataFrame([{"lambda_rps": 1.0, "delta_throughput_req_per_s": 0.1, "delta_lat_p95_s": 0.01, "delta_ttft_p95_s": 0.0, "delta_tpot_p95_s": 0.0}])
    write_markdown_summary(tmp_path, validation, rq1, sat, rq3)
    assert (tmp_path / "mlsys_report_summary.md").exists()


def _create_mode_artifacts(base: Path, mode_id: str):
    mode_dir = base / mode_id
    mode_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(
        [
            {"lambda_rps": 1.0, "repeat": 0, "throughput_req_per_s": 0.9},
            {"lambda_rps": 2.0, "repeat": 0, "throughput_req_per_s": 1.7},
        ]
    )
    summary = pd.DataFrame(
        [
            {
                "lambda_rps": 1.0,
                "throughput_req_per_s_mean": 0.9,
                "throughput_req_per_s_std": 0.01,
                "lat_p95_mean": 0.20,
                "lat_p95_std": 0.01,
                "ttft_p95_mean": 0.10,
                "ttft_p95_std": 0.01,
                "tpot_p95_mean": 0.02,
                "tpot_p95_std": 0.001,
            },
            {
                "lambda_rps": 2.0,
                "throughput_req_per_s_mean": 1.7,
                "throughput_req_per_s_std": 0.01,
                "lat_p95_mean": 0.28,
                "lat_p95_std": 0.01,
                "ttft_p95_mean": 0.12,
                "ttft_p95_std": 0.01,
                "tpot_p95_mean": 0.02,
                "tpot_p95_std": 0.001,
            },
        ]
    )
    raw.to_csv(mode_dir / "sweep_raw.csv", index=False)
    summary.to_csv(mode_dir / "sweep_summary.csv", index=False)
    (mode_dir / "capacity_curve.png").write_bytes(b"png")

    for _, row in raw.iterrows():
        run_dir = mode_dir / f"lambda{row['lambda_rps']}_rep{int(row['repeat'])}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "requests.jsonl").write_text('{"request_id":"one"}\n', encoding="utf-8")
        (run_dir / "requests.csv").write_text("request_id\none\n", encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps({
            "requests_total": 1, "requests_ok": 1, "requests_failed": 0,
            "seed": 42, "model": "tiny", "lambda_rps": row["lambda_rps"], "horizon_s": 30,
        }), encoding="utf-8")
        for f in [
            "summary.md",
            "throughput_latency_timeseries.csv",
            "per_bin_summary.csv",
        ]:
            (run_dir / f).write_text("x", encoding="utf-8")

    return mode_dir


def test_run_allows_missing_vllm(tmp_path):
    custom_dir = _create_mode_artifacts(tmp_path, "custom_dynamic")
    outdir = tmp_path / "report"
    args = argparse.Namespace(
        mode=[f"custom_dynamic={custom_dir}"],
        outdir=str(outdir),
        custom_mode_id="custom_dynamic",
        vllm_mode_id="vllm",
        min_throughput_ratio=0.8,
        min_latency_growth_ratio=1.2,
        require_clean_validation=True,
        allow_missing_vllm=True,
        no_plots=True,
    )
    run(args)

    rq3_path = outdir / "rq3_custom_vs_vllm_deltas.csv"
    assert rq3_path.exists()
    rq3 = pd.read_csv(rq3_path)
    assert list(rq3.columns) == list(RQ3_OUTPUT_COLUMNS)
    assert rq3.empty

    summary_text = (outdir / "mlsys_report_summary.md").read_text(encoding="utf-8")
    assert "RQ3 skipped" in summary_text
    assert "[Per-run counter deltas](batch_execution.csv)" in summary_text
    batch = pd.read_csv(outdir / "batch_execution.csv")
    assert batch.coverage.tolist() == ["unavailable", "unavailable"]
    assert batch.generate_calls.isna().all()


def test_batch_execution_uses_deltas_and_skips_vllm(tmp_path):
    path = _create_mode_artifacts(tmp_path, "custom_naive")
    mode = load_mode_sweep("custom_naive", path)
    vllm = load_mode_sweep("vllm", path)
    run_dir = path / "lambda1.0_rep0"
    summary = dict(requests_total=5, requests_failed=0)
    counters = pd.DataFrame({
        "batch_size_count": [8, 9, 10], "batch_size_sum": [16, 19, 21],
        "tensor_batch_size_count": [8, 10, 11], "tensor_batch_size_sum": [16, 19, 21],
        "generate_calls_per_release_count": [8, 9, 10], "generate_calls_per_release_sum": [8, 10, 11],
        "prompt_truncations_total": [2, 2, 3],
    })

    def measure(frame):
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        frame.add_prefix("batching_scheduler_").to_csv(run_dir / "server_metrics_timeseries.csv", index=False)
        batch = batch_execution([mode, vllm])
        assert batch.mode_id.tolist() == ["custom_naive", "custom_naive"]
        return batch.iloc[0]

    row = measure(counters)
    assert row.coverage == "complete"
    assert (row.release_count, row.released_requests, row.generate_calls,
            row.tensor_rows, row.prompt_truncations) == (2, 5, 3, 5, 1)
    reset = measure(counters.assign(batch_size_count=[8, 0, 10]))
    assert reset.coverage == "partial" and pd.isna(reset.release_count)
    assert measure(counters.assign(batch_size_created=[11, 11, 12])).coverage == "partial"
    assert measure(counters.drop(columns="prompt_truncations_total")).coverage == "partial"
    assert measure(counters.assign(batch_size_sum=[16, None, 21])).coverage == "partial"
    assert measure(counters.assign(tensor_batch_size_sum=[16, 19, 20])).coverage == "partial"
    assert measure(counters.assign(generate_calls_per_release_sum=[8, 9, 10])).coverage == "partial"
    summary["requests_failed"] = 1
    assert measure(counters).coverage == "partial"


def test_unmatched_traffic_controls_block_deltas(tmp_path):
    from llm_bench.analysis.mlsys_report import build_parser
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    vllm = _create_mode_artifacts(tmp_path, "vllm")
    summary = vllm / "lambda1.0_rep0" / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["seed"] += 1
    summary.write_text(json.dumps(data), encoding="utf-8")
    args = build_parser().parse_args([
        "--mode", f"custom_dynamic={custom}", "--mode", f"vllm={vllm}",
        "--outdir", str(tmp_path / "report"), "--no-plots",
    ])
    with pytest.raises(ValueError, match="Unmatched seed"):
        run(args)
    assert not (tmp_path / "report" / "rq3_custom_vs_vllm_deltas.csv").exists()


@pytest.mark.parametrize("key,value", [("input_ids_sha256", "other"), ("temperature", 1),
                                       ("prompt_format", "chat"), ("chat_template_sha256", "different")])
def test_report_rejects_mismatched_model_inputs(tmp_path, key, value):
    from llm_bench.analysis.mlsys_report import build_parser
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    vllm = _create_mode_artifacts(tmp_path, "vllm")
    summary = vllm / "lambda1.0_rep0" / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    data[key] = value
    summary.write_text(json.dumps(data), encoding="utf-8")
    args = build_parser().parse_args([
        "--mode", f"custom_dynamic={custom}", "--mode", f"vllm={vllm}",
        "--outdir", str(tmp_path / "report"), "--no-plots",
    ])
    with pytest.raises(ValueError, match=f"Unmatched {key}"):
        run(args)


def test_clean_report_refuses_measured_failures(tmp_path):
    from llm_bench.analysis.mlsys_report import build_parser
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    directory = custom / "lambda1.0_rep0"
    path = directory / "summary.json"
    data = json.loads(path.read_text())
    data.update(requests_total=2, requests_failed=1)
    path.write_text(json.dumps(data))
    (directory / "requests.csv").write_text("request_id\none\ntwo\n")
    (directory / "requests.jsonl").write_text('{"request_id":"one"}\n{"request_id":"two"}\n')
    args = build_parser().parse_args([
        "--mode", f"custom_dynamic={custom}", "--allow-missing-vllm", "--require-clean-validation",
        "--outdir", str(tmp_path / "report"), "--no-plots",
    ])
    with pytest.raises(RuntimeError, match="1 failed requests"):
        run(args)
    assert not (tmp_path / "report" / "rq1_mode_comparison.csv").exists()


def test_missing_or_failed_prompt_probe_blocks_validation(tmp_path):
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    directory = custom / "lambda1.0_rep0"
    path = directory / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(preflight=True, distinct_inputs=1, verify_token_ids=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not validate_mode_artifacts("custom_dynamic", custom)[1]
    item = dict(prompt_sha256="one", ids_verified=True, error_type="EmptyCompletion")
    for error, expected in [("EmptyCompletion", False), (None, True)]:
        item["error_type"] = error
        (directory / "preflight.json").write_text(json.dumps(
            dict(inputs=[item], checked=1, failed=0)), encoding="utf-8")
        assert validate_mode_artifacts("custom_dynamic", custom)[1] == expected


def test_empty_or_truncated_records_fail_validation(tmp_path):
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    (custom / "lambda1.0_rep0" / "requests.csv").write_text("request_id\n", encoding="utf-8")
    rows, ok = validate_mode_artifacts("custom_dynamic", custom)
    assert not ok
    assert rows.exists.all() and not rows.valid.all()
    assert rows.error.str.contains("disagree").any()


def test_steady_saturation_uses_window_not_drain_and_skips_budget_runs():
    mode = _make_mode("custom_dynamic", [
        dict(lambda_rps=1, throughput_req_per_s_mean=1, lat_p95_mean=.05,
             steady_req_per_s_mean=1, steady_lat_p95_mean=.1),
        dict(lambda_rps=2, throughput_req_per_s_mean=2, lat_p95_mean=.05,
             steady_req_per_s_mean=1.2, steady_lat_p95_mean=.2),
    ])
    mode.raw["steady_req_per_s"] = [1, 1.2]
    mode.raw["steady_lat_p95"] = [.1, .2]
    assert detect_saturation_points([mode]).iloc[0].status == "detected"
    smoke = detect_saturation_points([mode], skip_reason="smoke_test")
    assert smoke.iloc[0].status == "smoke_test"
    assert pd.isna(smoke.iloc[0].saturation_lambda_rps)


def test_reject_aliasing_one_sweep_as_two_modes(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        parse_mode_arg([f"a={tmp_path}", f"b={tmp_path}"])


def test_report_checks_spec_grid_and_preserves_full_run_deltas(tmp_path):
    from llm_bench.analysis.mlsys_report import build_parser
    custom = _create_mode_artifacts(tmp_path, "custom_dynamic")
    vllm = _create_mode_artifacts(tmp_path, "vllm")
    spec_path = tmp_path / "controls.json"
    spec = {"poisson_matrix": {"sweep_lambdas": [1, 2], "sweep_repeats": 2, "horizon_s": 30},
            "fairness_controls": {"model": "tiny", "seed": 42}}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    args = build_parser().parse_args([
        "--mode", f"custom_dynamic={custom}", "--mode", f"vllm={vllm}",
        "--spec", str(spec_path), "--outdir", str(tmp_path / "unmatched"), "--no-plots",
    ])
    with pytest.raises(ValueError, match="grid"):
        run(args)
    spec["poisson_matrix"]["sweep_repeats"] = 1
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    args.outdir = tmp_path / "paired"
    run(args)
    deltas = pd.read_csv(args.outdir / "rq3_custom_vs_vllm_deltas.csv")
    assert deltas["delta_throughput_req_per_s"].tolist() == [0.0, 0.0]
    assert not list(args.outdir.glob("*.png"))
