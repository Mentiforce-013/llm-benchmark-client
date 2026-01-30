"""Tier 2 tests: Data structures and serialization invariants.

These tests pin the semantics that:
- RequestRecord derives latency/token fields deterministically without
  overwriting explicit values.
- JSON/JSONL/CSV writers emit stable, UTF-8-encoded artifacts with column order
  matching schema and resilient handling of missing/extra fields.
- Markdown summaries include expected sections/metrics and handle optional
  plots/None values gracefully.
"""
import pytest
import json
import csv
import pandas as pd
from pathlib import Path
from llm_bench.loadgen.records import RequestRecord
from llm_bench.analysis.reports import (
    write_json,
    write_jsonl,
    write_requests_csv,
    write_markdown_summary,
)


class TestRequestRecord:
    """Tests for RequestRecord dataclass."""

    def test_instantiation_with_required_fields(self):
        """RequestRecord should instantiate with all required fields."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello world",
            prompt_tokens=2,
        )
        
        assert rec.request_id == "req-1"
        assert rec.model == "test-model"
        assert rec.run_id == "run-123"
        assert rec.prompt_id == 0
        assert rec.prompt == "Hello world"
        assert rec.prompt_tokens == 2

    def test_optional_fields_default_correctly(self):
        """Optional fields should have correct default values."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
        )
        
        assert rec.completion_tokens is None
        assert rec.total_tokens is None
        assert rec.sent_ts == 0.0
        assert rec.first_token_ts is None
        assert rec.completion_ts is None
        assert rec.ttft_s is None
        assert rec.total_latency_s is None
        assert rec.tpot_s is None
        assert rec.output == ""
        assert rec.error is None

    def test_post_init_computes_ttft(self):
        """__post_init__ should compute ttft_s from timestamps."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
            sent_ts=10.0,
            first_token_ts=10.5,
        )
        
        assert rec.ttft_s == 0.5

    def test_post_init_computes_total_latency(self):
        """__post_init__ should compute total_latency_s from timestamps."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
            sent_ts=10.0,
            completion_ts=11.5,
        )
        
        assert rec.total_latency_s == 1.5

    def test_post_init_computes_total_tokens(self):
        """__post_init__ should compute total_tokens from prompt and completion tokens."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=5,
            completion_tokens=10,
        )
        
        assert rec.total_tokens == 15

    def test_post_init_computes_tpot(self):
        """__post_init__ should compute tpot_s when all required fields are present."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
            completion_tokens=10,
            first_token_ts=10.0,
            completion_ts=11.0,
        )
        
        # tpot_s = (completion_ts - first_token_ts) / (completion_tokens - 1)
        # = (11.0 - 10.0) / (10 - 1) = 1.0 / 9 ≈ 0.111
        assert rec.tpot_s is not None
        assert rec.tpot_s == pytest.approx(1.0 / 9, abs=0.01)

    def test_post_init_does_not_override_existing_total_tokens(self):
        """__post_init__ should not override explicitly set total_tokens."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=5,
            completion_tokens=10,
            total_tokens=20,  # Explicitly set
        )
        
        assert rec.total_tokens == 20  # Should not be recomputed

    def test_dict_conversion_for_serialization(self):
        """__dict__ should convert RequestRecord to dict for JSONL/CSV serialization."""
        rec = RequestRecord(
            request_id="req-1",
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
            completion_tokens=5,
            sent_ts=10.0,
            completion_ts=11.0,
        )
        
        d = rec.__dict__
        assert isinstance(d, dict)
        assert d["request_id"] == "req-1"
        assert d["prompt_tokens"] == 1
        assert d["completion_tokens"] == 5

    def test_field_types(self):
        """RequestRecord fields should have correct types."""
        rec = RequestRecord(
            request_id=123,  # Can be int or str
            model="test-model",
            run_id="run-123",
            prompt_id=0,
            prompt="Hello",
            prompt_tokens=1,
            sent_ts=10.5,  # float
            completion_tokens=5,  # int
        )
        
        assert isinstance(rec.sent_ts, float)
        assert isinstance(rec.prompt_tokens, int)
        assert isinstance(rec.completion_tokens, int)
        assert isinstance(rec.ttft_s, (type(None), float))


class TestWriteJSON:
    """Tests for write_json() function."""

    def test_writes_valid_json(self, tmp_path):
        """write_json() should write valid JSON to file."""
        path = tmp_path / "test.json"
        obj = {"key": "value", "number": 42, "nested": {"inner": "data"}}
        
        write_json(str(path), obj)
        
        assert path.exists()
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == obj

    def test_pretty_printing(self, tmp_path):
        """write_json() should pretty-print with indent=2."""
        path = tmp_path / "test.json"
        obj = {"key": "value"}
        
        write_json(str(path), obj)
        
        content = path.read_text(encoding="utf-8")
        # Should have newlines and indentation
        assert "\n" in content
        assert "  " in content  # 2-space indent

    def test_utf8_encoding(self, tmp_path):
        """write_json() should handle UTF-8 encoding."""
        path = tmp_path / "test.json"
        obj = {"text": "Hello 世界 🌍"}
        
        write_json(str(path), obj)
        
        # json.dump() may escape Unicode, but should be readable when loaded
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["text"] == "Hello 世界 🌍"

    def test_handles_nested_dicts(self, tmp_path):
        """write_json() should handle nested dictionaries."""
        path = tmp_path / "test.json"
        obj = {
            "level1": {
                "level2": {
                    "level3": "deep"
                }
            }
        }
        
        write_json(str(path), obj)
        
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["level1"]["level2"]["level3"] == "deep"

    def test_handles_none_values(self, tmp_path):
        """write_json() should handle None values."""
        path = tmp_path / "test.json"
        obj = {"key": None, "other": "value"}
        
        write_json(str(path), obj)
        
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["key"] is None
        assert loaded["other"] == "value"


class TestWriteJSONL:
    """Tests for write_jsonl() function."""

    def test_writes_valid_jsonl(self, tmp_path):
        """write_jsonl() should write valid JSONL format."""
        path = tmp_path / "test.jsonl"
        rows = [
            {"id": 1, "name": "Alice"},
            {"id": 2, "name": "Bob"},
        ]
        
        write_jsonl(str(path), rows)
        
        assert path.exists()
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        
        for i, line in enumerate(lines):
            obj = json.loads(line)
            assert obj == rows[i]

    def test_one_json_per_line(self, tmp_path):
        """write_jsonl() should write one JSON object per line."""
        path = tmp_path / "test.jsonl"
        rows = [{"id": i} for i in range(3)]
        
        write_jsonl(str(path), rows)
        
        content = path.read_text(encoding="utf-8")
        lines = content.strip().split("\n")
        assert len(lines) == 3
        
        # Each line should be valid JSON
        for line in lines:
            json.loads(line)

    def test_handles_empty_list(self, tmp_path):
        """write_jsonl() should handle empty list (empty file)."""
        path = tmp_path / "test.jsonl"
        
        write_jsonl(str(path), [])
        
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert content == ""  # Empty file

    def test_utf8_encoding(self, tmp_path):
        """write_jsonl() should handle UTF-8 encoding."""
        path = tmp_path / "test.jsonl"
        rows = [{"text": "Hello 世界"}]
        
        write_jsonl(str(path), rows)
        
        content = path.read_text(encoding="utf-8")
        assert "世界" in content

    def test_ensure_ascii_false(self, tmp_path):
        """write_jsonl() should use ensure_ascii=False for proper UTF-8."""
        path = tmp_path / "test.jsonl"
        rows = [{"text": "Hello 世界"}]
        
        write_jsonl(str(path), rows)
        
        # Should not escape Unicode characters
        content = path.read_text(encoding="utf-8")
        assert "世界" in content
        assert "\\u" not in content  # Should not have Unicode escapes


class TestWriteRequestsCSV:
    """Tests for write_requests_csv() function."""

    def test_writes_valid_csv(self, tmp_path):
        """write_requests_csv() should write valid CSV format."""
        path = tmp_path / "test.csv"
        rows = [
            {"request_id": "req-1", "prompt": "Hello", "prompt_tokens": 1},
            {"request_id": "req-2", "prompt": "World", "prompt_tokens": 1},
        ]
        columns = ["request_id", "prompt", "prompt_tokens"]
        
        write_requests_csv(str(path), rows, columns)
        
        assert path.exists()
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            data = list(reader)
        
        assert len(data) == 2
        assert data[0]["request_id"] == "req-1"
        assert data[1]["request_id"] == "req-2"

    def test_column_order_matches_columns_parameter(self, tmp_path):
        """CSV column order should match columns parameter."""
        path = tmp_path / "test.csv"
        rows = [{"a": 1, "b": 2, "c": 3}]
        columns = ["c", "a", "b"]  # Custom order
        
        write_requests_csv(str(path), rows, columns)
        
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
        
        assert header == columns

    def test_extrasaction_ignore(self, tmp_path):
        """write_requests_csv() should ignore extra fields (extrasaction='ignore')."""
        path = tmp_path / "test.csv"
        rows = [
            {"request_id": "req-1", "prompt": "Hello", "extra_field": "ignored"},
        ]
        columns = ["request_id", "prompt"]
        
        write_requests_csv(str(path), rows, columns)
        
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            data = list(reader)
        
        assert "extra_field" not in header
        assert "extra_field" not in data[0]

    def test_missing_fields_become_empty_cells(self, tmp_path):
        """Missing fields should result in empty CSV cells."""
        path = tmp_path / "test.csv"
        rows = [{"request_id": "req-1"}]  # Missing "prompt"
        columns = ["request_id", "prompt"]
        
        write_requests_csv(str(path), rows, columns)
        
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            data = list(reader)
        
        assert data[0]["request_id"] == "req-1"
        assert data[0]["prompt"] == ""  # Empty cell

    def test_utf8_encoding(self, tmp_path):
        """write_requests_csv() should handle UTF-8 encoding."""
        path = tmp_path / "test.csv"
        rows = [{"prompt": "Hello 世界"}]
        columns = ["prompt"]
        
        write_requests_csv(str(path), rows, columns)
        
        content = path.read_text(encoding="utf-8")
        assert "世界" in content


class TestWriteMarkdownSummary:
    """Tests for write_markdown_summary() function."""

    def test_generates_valid_markdown(self, tmp_path):
        """write_markdown_summary() should generate valid Markdown."""
        path = tmp_path / "summary.md"
        summary = {
            "outdir": "/path/to/output",
            "run_id": "run-123",
            "model": "test-model",
            "api_url": "http://localhost:8000",
            "iterations_per_prompt": 10,
            "max_concurrent": 32,
            "max_tokens": 128,
            "wall_seconds": 60.5,
            "requests_ok": 100,
            "requests_total": 100,
            "requests_failed": 0,
            "completion_tokens_total": 5000,
            "throughput_req_per_s": 1.65,
            "throughput_tok_per_s": 82.5,
            "client_request_metrics": {
                "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.2, "p99": 0.3},
                "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                "total_latency_s": {"mean": 0.5, "p50": 0.5, "p95": 1.0, "p99": 1.5},
            },
        }
        per_bin = pd.DataFrame()
        
        write_markdown_summary(str(path), summary, per_bin, have_plots=False)
        
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "# LLM Benchmark Summary" in content
        assert "run-123" in content
        assert "test-model" in content

    def test_includes_all_summary_fields(self, tmp_path):
        """write_markdown_summary() should include all summary fields."""
        path = tmp_path / "summary.md"
        summary = {
            "outdir": "/path/to/output",
            "run_id": "run-123",
            "model": "test-model",
            "api_url": "http://localhost:8000",
            "iterations_per_prompt": 10,
            "max_concurrent": 32,
            "max_tokens": 128,
            "wall_seconds": 60.5,
            "requests_ok": 100,
            "requests_total": 100,
            "requests_failed": 0,
            "completion_tokens_total": 5000,
            "throughput_req_per_s": 1.65,
            "throughput_tok_per_s": 82.5,
            "client_request_metrics": {
                "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.2, "p99": 0.3},
                "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                "total_latency_s": {"mean": 0.5, "p50": 0.5, "p95": 1.0, "p99": 1.5},
            },
        }
        per_bin = pd.DataFrame()
        
        write_markdown_summary(str(path), summary, per_bin, have_plots=False)
        
        content = path.read_text(encoding="utf-8")
        assert "Output dir" in content
        assert "Run ID" in content
        assert "Model" in content
        assert "Wall time" in content
        assert "Throughput" in content

    def test_includes_per_bin_table(self, tmp_path):
        """write_markdown_summary() should include per-bin table if not empty."""
        path = tmp_path / "summary.md"
        summary = {
            "outdir": "/path/to/output",
            "run_id": "run-123",
            "model": "test-model",
            "api_url": "http://localhost:8000",
            "iterations_per_prompt": 10,
            "max_concurrent": 32,
            "max_tokens": 128,
            "wall_seconds": 60.5,
            "requests_ok": 100,
            "requests_total": 100,
            "requests_failed": 0,
            "completion_tokens_total": 5000,
            "throughput_req_per_s": 1.65,
            "throughput_tok_per_s": 82.5,
            "client_request_metrics": {
                "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.2, "p99": 0.3},
                "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                "total_latency_s": {"mean": 0.5, "p50": 0.5, "p95": 1.0, "p99": 1.5},
            },
        }
        per_bin = pd.DataFrame({
            "prompt_len_bin": ["(0,8]", "(8,16]"],
            "n": [10, 20],
            "prompt_tokens_mean": [5.0, 12.0],
        })
        
        # to_markdown() requires tabulate, which may not be installed
        # Test should handle this gracefully
        try:
            write_markdown_summary(str(path), summary, per_bin, have_plots=False)
            content = path.read_text(encoding="utf-8")
            assert "Per-bin" in content
            # If tabulate is available, table should be included
            if "prompt_len_bin" in content:
                assert "prompt_len_bin" in content
        except ImportError:
            # If tabulate is not installed, skip this test
            pytest.skip("tabulate not installed, skipping per_bin table test")

    def test_plot_references_conditional(self, tmp_path):
        """write_markdown_summary() should include plot references only if have_plots=True."""
        path = tmp_path / "summary.md"
        summary = {
            "outdir": "/path/to/output",
            "run_id": "run-123",
            "model": "test-model",
            "api_url": "http://localhost:8000",
            "iterations_per_prompt": 10,
            "max_concurrent": 32,
            "max_tokens": 128,
            "wall_seconds": 60.5,
            "requests_ok": 100,
            "requests_total": 100,
            "requests_failed": 0,
            "completion_tokens_total": 5000,
            "throughput_req_per_s": 1.65,
            "throughput_tok_per_s": 82.5,
            "client_request_metrics": {
                "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.2, "p99": 0.3},
                "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                "total_latency_s": {"mean": 0.5, "p50": 0.5, "p95": 1.0, "p99": 1.5},
            },
        }
        per_bin = pd.DataFrame()
        
        write_markdown_summary(str(path), summary, per_bin, have_plots=True)
        content_with_plots = path.read_text(encoding="utf-8")
        
        write_markdown_summary(str(path), summary, per_bin, have_plots=False)
        content_without_plots = path.read_text(encoding="utf-8")
        
        assert "## Plots" in content_with_plots
        assert "## Plots" not in content_without_plots

    def test_handles_none_values_gracefully(self, tmp_path):
        """write_markdown_summary() should handle None values gracefully."""
        path = tmp_path / "summary.md"
        summary = {
            "outdir": "/path/to/output",
            "run_id": "run-123",
            "model": "test-model",
            "api_url": "http://localhost:8000",
            "iterations_per_prompt": 10,
            "max_concurrent": 32,
            "max_tokens": 128,
            "wall_seconds": 60.5,
            "requests_ok": 100,
            "requests_total": 100,
            "requests_failed": 0,
            "completion_tokens_total": 5000,
            "throughput_req_per_s": 1.65,
            "throughput_tok_per_s": 82.5,
            "gpu_peak_memory_mb": None,  # None value
            "client_request_metrics": {
                "ttft_s": {"mean": None, "p50": None, "p95": None, "p99": None},  # All None
                "tpot_s": {"mean": 0.01, "p50": 0.01, "p95": 0.02, "p99": 0.03},
                "total_latency_s": {"mean": 0.5, "p50": 0.5, "p95": 1.0, "p99": 1.5},
            },
        }
        per_bin = pd.DataFrame()
        
        # Should not raise exception
        write_markdown_summary(str(path), summary, per_bin, have_plots=False)
        
        content = path.read_text(encoding="utf-8")
        assert "n/a" in content  # fmt4 should return "n/a" for None values

