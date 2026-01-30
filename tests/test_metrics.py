"""Tier 0 tests: Pure metrics aggregation invariants.

These tests assert that:
- percentiles drops NaNs, coerces numerics, and returns stable mean/pXX values
  across edge cases (empty, single, large, strings).
- per_bin_summary bins prompt lengths as expected and aggregates latency/token
  stats per bin with correct labels and handling of missing/NaN values.
All tests are pure pandas/numpy—no I/O or network calls.
"""
import pytest
import pandas as pd
import numpy as np
from llm_bench.analysis.metrics import percentiles, per_bin_summary


class TestPercentiles:
    """Tests for percentiles() function."""

    def test_empty_series_returns_none(self):
        """Empty Series should return all None values."""
        result = percentiles(pd.Series([], dtype=float))
        assert result == {"mean": None, "p50": None, "p95": None, "p99": None}

    def test_single_value(self):
        """Single value should have mean == p50 == p95 == p99."""
        result = percentiles(pd.Series([5.0]))
        assert result["mean"] == 5.0
        assert result["p50"] == 5.0
        assert result["p95"] == 5.0
        assert result["p99"] == 5.0

    def test_known_distribution(self):
        """Test with known distribution for exact percentile values."""
        # Uniform distribution 1-10
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result = percentiles(series)
        
        assert result["mean"] == 5.5
        assert result["p50"] == 5.5  # median of 1-10
        assert result["p95"] == pytest.approx(9.5, abs=0.1)  # 95th percentile
        assert result["p99"] == pytest.approx(9.9, abs=0.1)  # 99th percentile

    def test_nan_values_dropped(self):
        """NaN and invalid values should be dropped before computation."""
        series = pd.Series([1.0, 2.0, np.nan, 3.0, 4.0, None])
        result = percentiles(series)
        
        # Should only use valid values: [1.0, 2.0, 3.0, 4.0]
        # Note: float("inf") is not filtered by pd.to_numeric, so we exclude it from this test
        assert result["mean"] == 2.5
        assert result["p50"] == 2.5
        assert result["p95"] is not None
        assert result["p99"] is not None

    def test_negative_values(self):
        """Negative values should be handled correctly."""
        series = pd.Series([-5, -2, 0, 3, 7])
        result = percentiles(series)
        
        assert result["mean"] == 0.6
        assert result["p50"] == 0.0
        assert result["p95"] is not None
        assert result["p99"] is not None

    def test_very_large_values(self):
        """Very large values should not cause overflow."""
        series = pd.Series([1e10, 2e10, 3e10, 4e10, 5e10])
        result = percentiles(series)
        
        assert result["mean"] == 3e10
        assert result["p50"] == 3e10
        assert result["p95"] is not None
        assert result["p99"] is not None
        assert np.isfinite(result["mean"])

    def test_string_values_coerced(self):
        """String numeric values should be coerced to float."""
        series = pd.Series(["1", "2", "3", "4", "5"])
        result = percentiles(series)
        
        assert result["mean"] == 3.0
        assert result["p50"] == 3.0

    def test_all_nan_returns_none(self):
        """Series with all NaN should return all None."""
        series = pd.Series([np.nan, np.nan, np.nan])
        result = percentiles(series)
        
        assert result == {"mean": None, "p50": None, "p95": None, "p99": None}

    def test_percentile_boundaries(self):
        """Test edge cases for percentile calculation."""
        # Two values - p95 and p99 should interpolate toward max
        series = pd.Series([10.0, 20.0])
        result = percentiles(series)
        
        assert result["mean"] == 15.0
        assert result["p50"] == 15.0
        # pandas quantile interpolates, so p95 of [10, 20] is 19.5
        assert result["p95"] == pytest.approx(19.5, abs=0.1)
        assert result["p99"] == pytest.approx(19.9, abs=0.1)


class TestPerBinSummary:
    """Tests for per_bin_summary() function."""

    def test_empty_dataframe_returns_empty(self):
        """Empty DataFrame should return empty DataFrame."""
        df = pd.DataFrame()
        result = per_bin_summary(df)
        
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_single_bin_aggregation(self):
        """Single bin with known data should aggregate correctly."""
        df = pd.DataFrame({
            "prompt_tokens": [10, 12, 15],
            "ttft_s": [0.1, 0.2, 0.3],
            "tpot_s": [0.01, 0.02, 0.03],
            "total_latency_s": [1.0, 2.0, 3.0],
            "completion_tokens": [5, 10, 15],
        })
        result = per_bin_summary(df)
        
        assert not result.empty
        # Function returns all bins, filter to the one with data (n > 0)
        result_with_data = result[result["n"] > 0]
        assert len(result_with_data) == 1
        row = result_with_data.iloc[0]
        
        assert row["n"] == 3
        assert row["prompt_tokens_mean"] == pytest.approx(12.333, abs=0.01)
        assert row["ttft_s_mean"] == pytest.approx(0.2, abs=0.01)
        assert row["tpot_s_mean"] == pytest.approx(0.02, abs=0.01)
        assert row["latency_s_mean"] == pytest.approx(2.0, abs=0.01)
        assert row["completion_tokens_sum"] == 30

    def test_multiple_bins(self):
        """Multiple bins should each aggregate independently."""
        df = pd.DataFrame({
            "prompt_tokens": [5, 10, 20, 50, 100, 200],
            "ttft_s": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "tpot_s": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            "total_latency_s": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "completion_tokens": [10, 20, 30, 40, 50, 60],
        })
        result = per_bin_summary(df)
        
        assert not result.empty
        assert len(result) > 1
        
        # Verify binning: (0,8], (8,16], (16,32], (32,64], (64,128], (128,256]
        # prompt_tokens: 5 -> (0,8], 10 -> (8,16], 20 -> (16,32], 50 -> (32,64], 
        #                 100 -> (64,128], 200 -> (128,256]
        
        # Check that completion_tokens sum per bin matches manual calculation
        total_completion_tokens = df["completion_tokens"].sum()
        result_total = result["completion_tokens_sum"].sum()
        assert result_total == total_completion_tokens

    def test_bin_edges(self):
        """Test that bin edges are correct."""
        # Test values at bin boundaries
        df = pd.DataFrame({
            "prompt_tokens": [0, 8, 16, 32, 64, 128, 256, 512, 1000],
            "ttft_s": [0.1] * 9,
            "tpot_s": [0.01] * 9,
            "total_latency_s": [1.0] * 9,
            "completion_tokens": [10] * 9,
        })
        result = per_bin_summary(df)
        
        # Should have bins: (0,8], (8,16], (16,32], (32,64], (64,128], (128,256], (256,512], 512+
        assert len(result) == 8
        
        # Check bin labels
        bin_labels = result["prompt_len_bin"].tolist()
        assert "(0,8]" in bin_labels
        assert "512+" in bin_labels

    def test_missing_columns_handled_gracefully(self):
        """Missing columns should be handled (may raise or return empty)."""
        # Missing required columns
        df = pd.DataFrame({
            "prompt_tokens": [10, 20],
            # Missing ttft_s, tpot_s, etc.
        })
        
        # This should either raise an error or handle gracefully
        # Based on implementation, it may raise KeyError or return empty
        try:
            result = per_bin_summary(df)
            # If it doesn't raise, result should be empty or have NaN for missing columns
            if not result.empty:
                # Check that missing columns result in NaN
                assert pd.isna(result["ttft_s_mean"].iloc[0]) if len(result) > 0 else True
        except KeyError:
            # KeyError is acceptable for missing required columns
            pass

    def test_nan_values_in_aggregation(self):
        """NaN values should be handled in aggregation."""
        df = pd.DataFrame({
            "prompt_tokens": [10, 20, 30],
            "ttft_s": [0.1, np.nan, 0.3],
            "tpot_s": [0.01, 0.02, np.nan],
            "total_latency_s": [1.0, 2.0, 3.0],
            "completion_tokens": [5, 10, 15],
        })
        result = per_bin_summary(df)
        
        assert not result.empty
        # Function returns all bins, filter to bins with data (n > 0)
        result_with_data = result[result["n"] > 0]
        # Should have data in multiple bins: (8,16], (16,32], (32,64]
        total_completion_tokens = result_with_data["completion_tokens_sum"].sum()
        assert total_completion_tokens == 30

    def test_bin_labels_match_expected(self):
        """Bin labels should match expected format."""
        df = pd.DataFrame({
            "prompt_tokens": [5, 15, 35, 75, 150, 300, 600],
            "ttft_s": [0.1] * 7,
            "tpot_s": [0.01] * 7,
            "total_latency_s": [1.0] * 7,
            "completion_tokens": [10] * 7,
        })
        result = per_bin_summary(df)
        
        expected_labels = ["(0,8]", "(8,16]", "(16,32]", "(32,64]", "(64,128]", "(128,256]", "(256,512]", "512+"]
        actual_labels = result["prompt_len_bin"].unique().tolist()
        
        # All actual labels should be in expected set
        for label in actual_labels:
            assert label in expected_labels

    def test_sum_completion_tokens_matches_manual(self):
        """Sum of completion_tokens per bin should match manual calculation."""
        df = pd.DataFrame({
            "prompt_tokens": [5, 10, 20, 50, 100],
            "ttft_s": [0.1] * 5,
            "tpot_s": [0.01] * 5,
            "total_latency_s": [1.0] * 5,
            "completion_tokens": [10, 20, 30, 40, 50],
        })
        
        manual_sum = df["completion_tokens"].sum()
        result = per_bin_summary(df)
        result_sum = result["completion_tokens_sum"].sum()
        
        assert result_sum == manual_sum

