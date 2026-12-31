"""Tier 4 tests: CLI & run orchestration invariants (mocked dependencies).

These tests lock in that:
- CLI defaults/choices are wired correctly and reject invalid inputs.
- prepare_run produces unique run_ids and output directories consistently.
- Result processing preserves schema split between successes/errors and
  summary aggregates compute throughput/percentiles/GPU metrics deterministically.
- Persistence writes JSONL/CSV with canonical columns and uses artifact paths.
- run_sweep fans out runs per λ×repeat, aggregates results, and writes sweep CSVs
  while invoking plotting hooks.
All heavy dependencies are mocked to keep tests hermetic.
"""
import pytest
import argparse
import os
import json
import pandas as pd
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from llm_bench.cli.parser import build_parser, prepare_run, RunContext
from llm_bench.cli.runner import (
    _process_results_to_dataframes,
    _compute_summary_aggregates,
    _persist_request_data,
)
from llm_bench.cli.sweep import run_sweep
from llm_bench.loadgen.records import RequestRecord
from llm_bench.analysis.schema import artifact_paths


class TestBuildParser:
    """Tests for build_parser() function."""

    def test_all_expected_arguments_present(self):
        """All expected arguments should be present in parser."""
        parser = build_parser()
        
        # Check key arguments exist
        assert parser.get_default("api_url") == "http://127.0.0.1:8000/v1"
        assert parser.get_default("model") == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        assert parser.get_default("iterations") == 10
        assert parser.get_default("max_concurrent") == 32
        assert parser.get_default("max_tokens") == 128
        assert parser.get_default("workload") == "demo"
        assert parser.get_default("seed") == 42
        assert parser.get_default("arrival") == "poisson"
        assert parser.get_default("lambda_rps") == 5.0

    def test_default_values_correct(self):
        """Default values should be correct."""
        parser = build_parser()
        args = parser.parse_args([])
        
        assert args.api_url == "http://127.0.0.1:8000/v1"
        assert args.metrics_url == "http://127.0.0.1:8000/metrics"
        assert args.api_key == "EMPTY"
        assert args.model == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        assert args.iterations == 10
        assert args.max_concurrent == 32
        assert args.max_tokens == 128
        assert args.workload == "demo"
        assert args.seed == 42

    def test_sweep_flag_sets_sweep(self):
        """--sweep should set sweep flag."""
        parser = build_parser()
        args = parser.parse_args(["--sweep"])
        
        assert args.sweep is True

    def test_sweep_flag_default_false(self):
        """sweep flag should default to False."""
        parser = build_parser()
        args = parser.parse_args([])
        
        assert args.sweep is False

    def test_invalid_workload_choice_rejected(self):
        """Invalid workload choice should be rejected."""
        parser = build_parser()
        
        with pytest.raises(SystemExit):  # argparse raises SystemExit on invalid choice
            parser.parse_args(["--workload", "invalid"])

    def test_invalid_arrival_choice_rejected(self):
        """Invalid arrival choice should be rejected."""
        parser = build_parser()
        
        with pytest.raises(SystemExit):
            parser.parse_args(["--arrival", "invalid"])

    def test_sweep_lambdas_parsed(self):
        """--sweep-lambdas should parse multiple values."""
        parser = build_parser()
        args = parser.parse_args(["--sweep-lambdas", "1.0", "2.0", "3.0"])
        
        assert args.sweep_lambdas == [1.0, 2.0, 3.0]

    def test_sweep_repeats_parsed(self):
        """--sweep-repeats should parse integer."""
        parser = build_parser()
        args = parser.parse_args(["--sweep-repeats", "5"])
        
        assert args.sweep_repeats == 5


class TestPrepareRun:
    """Tests for prepare_run() function."""

    def test_generates_unique_run_id(self, tmp_path):
        """prepare_run() should generate unique run_id."""
        args = argparse.Namespace(outdir=str(tmp_path / "test_run"))
        
        ctx1 = prepare_run(args)
        ctx2 = prepare_run(args)
        
        assert ctx1.run_id != ctx2.run_id
        assert isinstance(ctx1.run_id, str)
        assert isinstance(ctx2.run_id, str)

    def test_run_id_format(self, tmp_path):
        """run_id should have timestamp-UUID format."""
        args = argparse.Namespace(outdir=str(tmp_path / "test_run"))
        ctx = prepare_run(args)
        
        # Format: YYYYMMDD-HHMMSS-hex6
        parts = ctx.run_id.split("-")
        assert len(parts) >= 3
        assert len(parts[-1]) == 6  # UUID hex part

    def test_creates_output_directory(self, tmp_path):
        """prepare_run() should create output directory."""
        outdir = tmp_path / "test_run"
        args = argparse.Namespace(outdir=str(outdir))
        
        ctx = prepare_run(args)
        
        assert os.path.exists(ctx.outdir)
        assert ctx.outdir == str(outdir)

    def test_returns_run_context(self, tmp_path):
        """prepare_run() should return RunContext."""
        args = argparse.Namespace(outdir=str(tmp_path / "test_run"))
        ctx = prepare_run(args)
        
        assert isinstance(ctx, RunContext)
        assert ctx.run_id is not None
        assert ctx.outdir is not None
        assert ctx.args == args

    def test_outdir_defaults_to_runs_runid(self, tmp_path):
        """outdir should default to runs/{run_id} if not provided."""
        with patch("llm_bench.cli.parser.os.path.join", return_value=str(tmp_path / "runs" / "test-id")):
            args = argparse.Namespace(outdir=None)
            ctx = prepare_run(args)
            
            # Should use default pattern
            assert "runs" in ctx.outdir or ctx.outdir.startswith(str(tmp_path))


class TestProcessResultsToDataFrames:
    """Tests for _process_results_to_dataframes() function."""

    def test_successful_requests_in_df(self):
        """Successful requests should be in df."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
            RequestRecord(
                request_id="req2", model="test", run_id="run1", prompt_id=1,
                prompt="test", prompt_tokens=1, error_type="Error"
            ),
        ]
        
        df, err_df = _process_results_to_dataframes(results)
        
        assert len(df) == 1
        assert df.iloc[0]["request_id"] == "req1"

    def test_failed_requests_in_err_df(self):
        """Failed requests should be in err_df."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
            RequestRecord(
                request_id="req2", model="test", run_id="run1", prompt_id=1,
                prompt="test", prompt_tokens=1, error_type="Error"
            ),
        ]
        
        df, err_df = _process_results_to_dataframes(results)
        
        assert len(err_df) == 1
        assert err_df.iloc[0]["request_id"] == "req2"
        assert err_df.iloc[0]["error_type"] == "Error"

    def test_empty_results_both_empty(self):
        """Empty results should produce empty DataFrames."""
        df, err_df = _process_results_to_dataframes([])
        
        assert df.empty
        assert err_df.empty

    def test_dataframe_columns_match_request_record(self):
        """DataFrame columns should match RequestRecord fields."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
        ]
        
        df, err_df = _process_results_to_dataframes(results)
        
        expected_cols = set(RequestRecord.csv_columns())
        actual_cols = set(df.columns)
        assert expected_cols == actual_cols


class TestComputeSummaryAggregates:
    """Tests for _compute_summary_aggregates() function."""

    def test_empty_results_throughput_zero(self, tmp_path):
        """Empty results should produce zero throughput (0 requests / time = 0.0)."""
        results = []
        df = pd.DataFrame()
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 10.0, None, ctx)
        
        # 0 requests / 10 seconds = 0.0 req/s (not NaN)
        assert summary["req_per_s"] == 0.0
        assert summary["tok_per_s"] == 0.0

    def test_empty_results_percentiles_none(self, tmp_path):
        """Empty results should produce None percentiles."""
        results = []
        df = pd.DataFrame()
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 10.0, None, ctx)
        
        assert summary["ttft"]["mean"] is None
        assert summary["tpot"]["mean"] is None
        assert summary["lat"]["mean"] is None

    def test_known_results_throughput_correct(self, tmp_path):
        """Known results should produce correct throughput."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1, completion_tokens=10
            ),
            RequestRecord(
                request_id="req2", model="test", run_id="run1", prompt_id=1,
                prompt="test", prompt_tokens=1, completion_tokens=20
            ),
        ]
        df = pd.DataFrame([r.__dict__ for r in results])
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 2.0, None, ctx)
        
        assert summary["req_per_s"] == pytest.approx(2.0 / 2.0, abs=0.01)  # 2 requests / 2 seconds
        assert summary["tok_per_s"] == pytest.approx(30.0 / 2.0, abs=0.01)  # 30 tokens / 2 seconds

    def test_token_throughput_calculation(self, tmp_path):
        """Token throughput should be sum(completion_tokens) / wall_seconds."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1, completion_tokens=50
            ),
            RequestRecord(
                request_id="req2", model="test", run_id="run1", prompt_id=1,
                prompt="test", prompt_tokens=1, completion_tokens=100
            ),
        ]
        df = pd.DataFrame([r.__dict__ for r in results])
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 5.0, None, ctx)
        
        assert summary["tok_per_s"] == pytest.approx(150.0 / 5.0, abs=0.01)

    def test_percentiles_match_manual_calculation(self, tmp_path):
        """Percentiles should match manual calculation."""
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1, total_latency_s=0.1
            ),
            RequestRecord(
                request_id="req2", model="test", run_id="run1", prompt_id=1,
                prompt="test", prompt_tokens=1, total_latency_s=0.2
            ),
            RequestRecord(
                request_id="req3", model="test", run_id="run1", prompt_id=2,
                prompt="test", prompt_tokens=1, total_latency_s=0.3
            ),
        ]
        df = pd.DataFrame([r.__dict__ for r in results])
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 1.0, None, ctx)
        
        assert summary["lat"]["p50"] == pytest.approx(0.2, abs=0.01)
        assert summary["lat"]["mean"] == pytest.approx(0.2, abs=0.01)

    def test_server_df_none_no_gpu_metrics(self, tmp_path):
        """server_df=None should produce no GPU metrics."""
        results = []
        df = pd.DataFrame()
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 1.0, None, ctx)
        
        assert summary["gpu_util_mean"] is None
        assert summary["gpu_util_max"] is None
        assert summary["gpu_peak_mb"] is None
        assert summary["server_csv_path"] is None

    def test_server_df_with_metrics_extracted(self, tmp_path):
        """server_df with metrics should extract GPU metrics correctly."""
        results = []
        df = pd.DataFrame()
        server_df = pd.DataFrame({
            "t": [1.0, 2.0, 3.0],
            "gpu_utilization_percent": [50.0, 60.0, 70.0],
            "gpu_memory_allocated_mb": [1000.0, 1200.0, 1500.0],
            "some_metric": [1.0, 2.0, 3.0],
        })
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 1.0, server_df, ctx)
        
        assert summary["gpu_util_mean"] == pytest.approx(60.0, abs=0.1)
        assert summary["gpu_util_max"] == pytest.approx(70.0, abs=0.1)
        assert summary["gpu_peak_mb"] == pytest.approx(1500.0, abs=0.1)
        assert summary["server_csv_path"] is not None

    def test_server_agg_structure_correct(self, tmp_path):
        """server_agg should have correct structure."""
        results = []
        df = pd.DataFrame()
        server_df = pd.DataFrame({
            "t": [1.0, 2.0],
            "metric1": [10.0, 20.0],
            "metric2": [5.0, 15.0],
        })
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        
        summary = _compute_summary_aggregates(results, df, 1.0, server_df, ctx)
        
        assert "metric1" in summary["server_agg"]
        assert summary["server_agg"]["metric1"]["mean"] == pytest.approx(15.0, abs=0.1)
        assert summary["server_agg"]["metric1"]["max"] == pytest.approx(20.0, abs=0.1)
        assert isinstance(summary["server_agg"]["metric1"], dict)
        assert "mean" in summary["server_agg"]["metric1"]
        assert "max" in summary["server_agg"]["metric1"]


class TestPersistRequestData:
    """Tests for _persist_request_data() function."""

    def test_calls_write_jsonl_with_correct_path(self, tmp_path):
        """Should call write_jsonl() with correct path."""
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
        ]
        
        with patch("llm_bench.cli.runner.write_jsonl") as mock_jsonl:
            _persist_request_data(ctx, results)
            
            mock_jsonl.assert_called_once()
            call_args = mock_jsonl.call_args
            assert "requests.jsonl" in str(call_args[0][0])

    def test_calls_write_requests_csv_with_csv_columns(self, tmp_path):
        """Should call write_requests_csv() with RequestRecord.csv_columns()."""
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
        ]
        
        with patch("llm_bench.cli.runner.write_requests_csv") as mock_csv:
            _persist_request_data(ctx, results)
            
            mock_csv.assert_called_once()
            call_args = mock_csv.call_args
            csv_cols = call_args[0][2]  # Third argument is columns
            assert csv_cols == RequestRecord.csv_columns()

    def test_uses_artifact_paths_for_path_resolution(self, tmp_path):
        """Should use artifact_paths() for path resolution."""
        ctx = RunContext(run_id="test", outdir=str(tmp_path), args=argparse.Namespace())
        results = [
            RequestRecord(
                request_id="req1", model="test", run_id="run1", prompt_id=0,
                prompt="test", prompt_tokens=1
            ),
        ]
        
        with patch("llm_bench.cli.runner.artifact_paths") as mock_paths:
            mock_paths.return_value = {
                "requests_jsonl": Path(tmp_path / "requests.jsonl"),
                "requests_csv": Path(tmp_path / "requests.csv"),
            }
            
            _persist_request_data(ctx, results)
            
            mock_paths.assert_called_once_with(Path(ctx.outdir))


class TestRunSweep:
    """Tests for run_sweep() function."""

    def test_multiple_lambdas_repeats_correct_runs(self, tmp_path):
        """Multiple lambdas × repeats should produce correct number of runs."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0, 2.0]
        repeats = 2
        args.seed = 42
        
        # Mock the async function - patch runner._run since it's imported inside run_all()
        async def mock_run_async(ctx):
            # Create summary.json file
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": 1.0,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async):
            df, agg = run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            # Should have 2 lambdas × 2 repeats = 4 runs
            assert len(df) == 4
            assert df.seed.tolist() == [42, 43, 42, 43]
            assert args.seed == 42

    def test_each_run_gets_unique_directory(self, tmp_path):
        """Each run should get unique directory: lambda{lam}_rep{r}."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0, 2.0]
        repeats = 2
        
        created_dirs = []
        
        async def mock_run_async(ctx):
            created_dirs.append(ctx.outdir)
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": 1.0,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async):
            run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            # Check directory names
            dir_names = [os.path.basename(d) for d in created_dirs]
            assert "lambda1.0_rep0" in dir_names
            assert "lambda1.0_rep1" in dir_names
            assert "lambda2.0_rep0" in dir_names
            assert "lambda2.0_rep1" in dir_names

    def test_aggregates_summaries_correctly(self, tmp_path):
        """Should aggregate summaries correctly (mean, std per lambda)."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0]
        repeats = 3
        
        call_count = [0]
        async def mock_run_async(ctx):
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            # Vary throughput slightly for std calculation
            throughput = 1.0 + call_count[0] * 0.1
            call_count[0] += 1
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": throughput,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async):
            df, agg = run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            # Should have aggregated columns (MultiIndex or regular)
            assert len(agg) > 0
            # Check that aggregation happened (should have mean/std columns)
            assert len(agg.columns) > 1

    def test_writes_sweep_raw_csv(self, tmp_path):
        """Should write sweep_raw.csv."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0]
        repeats = 1
        
        async def mock_run_async(ctx):
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": 1.0,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async):
            run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            assert (tmp_path / "sweep" / "sweep_raw.csv").exists()

    def test_writes_sweep_summary_csv(self, tmp_path):
        """Should write sweep_summary.csv."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0]
        repeats = 1
        
        async def mock_run_async(ctx):
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": 1.0,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async):
            run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            assert (tmp_path / "sweep" / "sweep_summary.csv").exists()

    def test_calls_plot_capacity_curve(self, tmp_path):
        """Should call plot_capacity_curve() with aggregated data."""
        args = argparse.Namespace(
            lambda_rps=1.0,
            outdir=str(tmp_path / "sweep"),
            api_url="http://localhost:8000",
            model="test-model",
        )
        lambdas = [1.0]
        repeats = 1
        
        async def mock_run_async(ctx):
            summary_path = Path(ctx.outdir) / "summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as f:
                json.dump({
                    "throughput_req_per_s": 1.0,
                    "throughput_tok_per_s": 10.0,
                    "client_request_metrics": {
                        "ttft_s": {"mean": 0.02, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                        "total_latency_s": {"p50": 0.1, "p95": 0.2, "p99": 0.3}
                    }
                }, f)
        
        with patch("llm_bench.cli.runner._run", side_effect=mock_run_async), \
             patch("llm_bench.cli.sweep.plot_capacity_curve") as mock_plot:
            run_sweep(args, lambdas, repeats, outdir=str(tmp_path / "sweep"))
            
            mock_plot.assert_called_once()
            # Check that aggregated DataFrame is passed
            call_args = mock_plot.call_args
            assert isinstance(call_args[0][0], pd.DataFrame)  # First arg should be DataFrame

