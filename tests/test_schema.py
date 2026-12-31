"""Tier 0 tests: Schema validation and artifact path invariants.

These tests pin that:
- artifact_paths produces consistent relative/absolute locations for all
  expected artifacts and plot outputs.
- REQUESTS_COLUMNS remains immutable and contains required request fields.
- RequestRecord.csv_columns mirrors dataclass order and supersets REQUESTS_COLUMNS.
"""
import pytest
from pathlib import Path
from llm_bench.analysis.schema import (
    artifact_paths,
    REQUESTS_COLUMNS,
    ARTIFACTS,
    ensure_request_columns,
    fill_missing_optional,
)
from llm_bench.loadgen.records import RequestRecord


class TestArtifactPaths:
    """Tests for artifact_paths() function."""

    def test_all_artifact_paths_resolve(self):
        """All artifact paths should resolve correctly."""
        outdir = Path("runs/test")
        paths = artifact_paths(outdir)
        
        # Check that all expected keys exist
        expected_keys = [
            "requests_jsonl",
            "requests_csv",
            "per_bin_summary_csv",
            "thr_lat_timeseries",
            "server_metrics",
            "summary_json",
            "summary_md",
            "plots_dir",
            "plot_ttft_vs_prompt",
            "plot_cdf_total",
            "plot_thr_vs_lat",
            "plot_server_metrics",
        ]
        
        for key in expected_keys:
            assert key in paths
            assert isinstance(paths[key], Path)

    def test_paths_use_artifact_names(self):
        """Paths should use ArtifactNames constants."""
        outdir = Path("runs/test")
        paths = artifact_paths(outdir)
        
        assert paths["requests_jsonl"].name == ARTIFACTS.requests_jsonl
        assert paths["requests_csv"].name == ARTIFACTS.requests_csv
        assert paths["summary_json"].name == ARTIFACTS.summary_json
        assert paths["summary_md"].name == ARTIFACTS.summary_md

    def test_plots_dir_is_subdirectory(self):
        """plots_dir should be a subdirectory."""
        outdir = Path("runs/test")
        paths = artifact_paths(outdir)
        
        assert paths["plots_dir"].is_relative_to(outdir) or str(paths["plots_dir"]).startswith(str(outdir))
        assert paths["plot_ttft_vs_prompt"].is_relative_to(paths["plots_dir"])

    def test_absolute_paths(self, tmp_path):
        """Absolute outdir should produce absolute paths."""
        outdir = tmp_path / "runs" / "test"
        paths = artifact_paths(outdir)
        
        assert paths["requests_jsonl"].is_absolute()
        assert paths["summary_json"].is_absolute()

    def test_relative_paths(self):
        """Relative outdir should produce relative paths."""
        outdir = Path("runs/test")
        paths = artifact_paths(outdir)
        
        # Paths should be relative to outdir
        assert paths["requests_jsonl"].parts[0] == "runs"

    def test_plot_paths_in_plots_dir(self):
        """All plot paths should be in plots_dir."""
        outdir = Path("runs/test")
        paths = artifact_paths(outdir)
        
        plot_keys = [
            "plot_ttft_vs_prompt",
            "plot_cdf_total",
            "plot_thr_vs_lat",
            "plot_server_metrics",
        ]
        
        for key in plot_keys:
            plot_path = paths[key]
            plots_dir = paths["plots_dir"]
            assert plot_path.is_relative_to(plots_dir) or str(plot_path).startswith(str(plots_dir))


class TestRequestsColumns:
    """Tests for REQUESTS_COLUMNS constant."""

    def test_requests_columns_is_immutable(self):
        """REQUESTS_COLUMNS should be immutable (tuple)."""
        assert isinstance(REQUESTS_COLUMNS, tuple)
        
        # Should not be able to modify
        with pytest.raises((AttributeError, TypeError)):
            REQUESTS_COLUMNS.append("new_column")

    def test_column_names_are_valid_identifiers(self):
        """Column names should be valid CSV identifiers."""
        for col in REQUESTS_COLUMNS:
            # Should not contain spaces or special characters that break CSV
            assert " " not in col
            assert col.replace("_", "").replace("-", "").isalnum() or col == ""

    def test_required_columns_present(self):
        """Required columns should be present."""
        required = [
            "request_id",
            "model",
            "run_id",
            "prompt_id",
            "prompt",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "sent_ts",
            "first_token_ts",
            "completion_ts",
            "ttft_s",
            "total_latency_s",
            "tpot_s",
            "output",
            "error",
        ]
        
        for col in required:
            assert col in REQUESTS_COLUMNS

    def test_ensure_request_columns_validates(self):
        """ensure_request_columns should validate column presence."""
        # Valid columns
        valid_cols = list(REQUESTS_COLUMNS)
        ensure_request_columns(valid_cols)  # Should not raise
        
        # Missing columns
        invalid_cols = valid_cols[:-1]  # Remove last column
        with pytest.raises(ValueError, match="Missing required request columns"):
            ensure_request_columns(invalid_cols)

    def test_fill_missing_optional(self):
        """fill_missing_optional should add missing optional columns."""
        import pandas as pd
        
        df = pd.DataFrame({
            "request_id": ["1", "2"],
            "prompt": ["a", "b"],
        })
        
        fill_missing_optional(df)
        
        # Should have optional columns added
        assert "queue_s" in df.columns
        assert "service_s" in df.columns
        assert "concurrency" in df.columns
        assert "server_node" in df.columns
        
        # Values should be None
        assert df["queue_s"].isna().all()
        assert df["service_s"].isna().all()


class TestRequestRecordCSVColumns:
    """Tests for RequestRecord.csv_columns() method."""

    def test_csv_columns_returns_list(self):
        """csv_columns() should return a list."""
        cols = RequestRecord.csv_columns()
        assert isinstance(cols, list)

    def test_csv_columns_matches_dataclass_fields(self):
        """csv_columns() should return all dataclass field names."""
        from dataclasses import fields
        
        csv_cols = RequestRecord.csv_columns()
        dataclass_fields = [f.name for f in fields(RequestRecord)]
        
        assert set(csv_cols) == set(dataclass_fields)
        assert len(csv_cols) == len(dataclass_fields)

    def test_csv_columns_order_matches_dataclass(self):
        """csv_columns() order should match dataclass field order."""
        from dataclasses import fields
        
        csv_cols = RequestRecord.csv_columns()
        dataclass_fields = [f.name for f in fields(RequestRecord)]
        
        assert csv_cols == dataclass_fields

    def test_csv_columns_includes_all_fields(self):
        """csv_columns() should include all RequestRecord fields."""
        csv_cols = RequestRecord.csv_columns()
        
        # Check key fields are present
        assert "request_id" in csv_cols
        assert "model" in csv_cols
        assert "run_id" in csv_cols
        assert "prompt_id" in csv_cols
        assert "prompt" in csv_cols
        assert "prompt_tokens" in csv_cols
        assert "completion_tokens" in csv_cols
        assert "sent_ts" in csv_cols
        assert "first_token_ts" in csv_cols
        assert "completion_ts" in csv_cols
        assert "ttft_s" in csv_cols
        assert "total_latency_s" in csv_cols
        assert "tpot_s" in csv_cols
        assert "output" in csv_cols
        assert "error" in csv_cols

    def test_csv_columns_alignment_with_requests_columns(self):
        """csv_columns() should align with REQUESTS_COLUMNS (may have extra fields)."""
        csv_cols = RequestRecord.csv_columns()
        
        # All REQUESTS_COLUMNS should be in csv_columns
        # (csv_columns may have additional fields from RequestRecord)
        for col in REQUESTS_COLUMNS:
            assert col in csv_cols, f"{col} from REQUESTS_COLUMNS not in csv_columns()"




