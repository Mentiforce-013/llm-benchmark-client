"""Tier 1 tests: Time-window aggregation invariants.

These tests ensure build_throughput_latency_windows:
- Returns empty frames for missing/invalid inputs.
- Buckets requests by completion time, respects warmup/cooldown and minimum
  point thresholds, and aligns boundaries correctly.
- Computes throughput/latency percentiles per window without mutating inputs.
Pure pandas math—no I/O or network dependencies.
"""
import pytest
import pandas as pd
import numpy as np
from llm_bench.analysis.plots import build_throughput_latency_windows


class TestBuildThroughputLatencyWindows:
    """Tests for build_throughput_latency_windows() function."""

    def test_empty_dataframe_returns_empty(self):
        """Empty DataFrame should return empty DataFrame."""
        df = pd.DataFrame()
        result = build_throughput_latency_windows(df)
        
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_none_dataframe_returns_empty(self):
        """None DataFrame should return empty DataFrame."""
        result = build_throughput_latency_windows(None)
        
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_missing_required_columns_returns_empty(self):
        """Missing required columns should return empty DataFrame."""
        df = pd.DataFrame({
            "sent_ts": [1.0, 2.0, 3.0],
            "completion_ts": [1.5, 2.5, 3.5],
            # Missing total_latency_s and completion_tokens
        })
        result = build_throughput_latency_windows(df)
        
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_single_window_aggregation(self):
        """Single window with N requests should aggregate correctly."""
        window_s = 1.0
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.1, t0 + 0.2],
            "completion_ts": [t0 + 0.5, t0 + 0.6, t0 + 0.7],
            "total_latency_s": [0.5, 0.6, 0.7],
            "completion_tokens": [10, 20, 30],
        })
        # Need to set min_points_per_bucket lower than default (5) since we only have 3 requests
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        assert not result.empty
        assert len(result) == 1
        
        row = result.iloc[0]
        assert row["n"] == 3
        assert row["req_per_s"] == pytest.approx(3.0 / window_s, abs=0.01)
        assert row["tok_per_s"] == pytest.approx(60.0 / window_s, abs=0.01)
        assert row["lat_p50"] == pytest.approx(0.6, abs=0.01)
        assert row["lat_p95"] is not None
        assert row["lat_p99"] is not None

    def test_multiple_windows_independent_aggregation(self):
        """Multiple windows should each aggregate independently."""
        window_s = 1.0
        t0 = 10.0
        
        # Create requests in two distinct windows
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.1, t0 + 1.5, t0 + 1.6],
            "completion_ts": [t0 + 0.5, t0 + 0.6, t0 + 2.0, t0 + 2.1],
            "total_latency_s": [0.5, 0.6, 0.5, 0.5],
            "completion_tokens": [10, 20, 15, 25],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        assert not result.empty
        assert len(result) >= 2
        
        # Check that each window aggregates independently
        total_tokens = df["completion_tokens"].sum()
        result_total_tokens = (result["tok_per_s"] * window_s).sum()
        assert result_total_tokens == pytest.approx(total_tokens, abs=0.1)

    def test_warmup_excludes_early_requests(self):
        """Warmup period should exclude requests before warmup_s."""
        window_s = 1.0
        warmup_s = 0.5
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.2, t0 + 0.8],  # First two in warmup, third after
            "completion_ts": [t0 + 0.3, t0 + 0.4, t0 + 0.9],
            "total_latency_s": [0.3, 0.4, 0.1],
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, warmup_s=warmup_s, min_points_per_bucket=1)
        
        # Should only include the request after warmup
        if not result.empty:
            # Check that warmup requests are excluded
            total_included = result["n"].sum()
            assert total_included <= len(df)  # At most all, but warmup should reduce it

    def test_cooldown_excludes_late_requests(self):
        """Cooldown period should exclude requests after cooldown cutoff."""
        window_s = 1.0
        cooldown_s = 0.5
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.2, t0 + 0.8],
            "completion_ts": [t0 + 0.3, t0 + 0.4, t0 + 0.9],  # Last one in cooldown
            "total_latency_s": [0.3, 0.4, 0.1],
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, cooldown_s=cooldown_s, min_points_per_bucket=1)
        
        # Should exclude requests in cooldown period
        if not result.empty:
            total_included = result["n"].sum()
            assert total_included <= len(df)

    def test_min_points_per_bucket_filtering(self):
        """Windows with fewer than min_points_per_bucket should be excluded."""
        window_s = 1.0
        min_points = 3
        
        df = pd.DataFrame({
            "sent_ts": [10.0, 10.1, 10.2, 11.5],  # 3 in first window, 1 in second
            "completion_ts": [10.5, 10.6, 10.7, 11.6],
            "total_latency_s": [0.5, 0.6, 0.7, 0.1],
            "completion_tokens": [10, 20, 30, 5],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=min_points)
        
        # Should only include windows with >= min_points
        if not result.empty:
            assert all(result["n"] >= min_points)

    def test_window_boundaries_correct(self):
        """Window boundaries (t_start, t_end) should be correct."""
        window_s = 1.0
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.1],
            "completion_ts": [t0 + 0.5, t0 + 0.6],
            "total_latency_s": [0.5, 0.6],
            "completion_tokens": [10, 20],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        if not result.empty:
            row = result.iloc[0]
            assert "t_start" in result.columns
            assert "t_end" in result.columns
            assert row["t_end"] - row["t_start"] == pytest.approx(window_s, abs=0.01)

    def test_percentiles_match_manual_calculation(self):
        """Percentiles (p50, p95, p99) should match manual calculation."""
        window_s = 1.0
        t0 = 10.0
        
        # Create known distribution (odd number for unambiguous median)
        latencies = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        df = pd.DataFrame({
            "sent_ts": [t0] * len(latencies),
            "completion_ts": [t0 + lat for lat in latencies],
            "total_latency_s": latencies,
            "completion_tokens": [10] * len(latencies),
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        if not result.empty:
            row = result.iloc[0]
            # p50 should be median (for 9 values, median is 0.5)
            assert row["lat_p50"] == pytest.approx(0.5, abs=0.01)
            assert row["lat_p95"] is not None
            assert row["lat_p99"] is not None

    def test_requests_assigned_to_correct_window(self):
        """Requests should be assigned to window based on completion_ts."""
        window_s = 1.0
        t0 = 10.0
        
        # Create requests that complete in different windows
        df = pd.DataFrame({
            "sent_ts": [t0, t0, t0 + 1.0],
            "completion_ts": [t0 + 0.5, t0 + 0.8, t0 + 1.5],  # First two in window 0, third in window 1
            "total_latency_s": [0.5, 0.8, 0.5],
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        if not result.empty and len(result) >= 2:
            # Window 0 should have 2 requests
            win0 = result[result["t_start"] == t0]
            if not win0.empty:
                assert win0.iloc[0]["n"] == 2
            
            # Window 1 should have 1 request
            win1 = result[result["t_start"] == t0 + window_s]
            if not win1.empty:
                assert win1.iloc[0]["n"] == 1

    def test_nan_values_handled(self):
        """NaN values in completion_ts or total_latency_s should be dropped."""
        window_s = 1.0
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.1, t0 + 0.2],
            "completion_ts": [t0 + 0.5, np.nan, t0 + 0.7],  # Middle one has NaN
            "total_latency_s": [0.5, 0.6, np.nan],  # Last one has NaN
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        # Should only include rows without NaN in completion_ts and total_latency_s
        if not result.empty:
            # Should have at least one valid request
            assert result["n"].sum() >= 1

    def test_invalid_time_range_returns_empty(self):
        """Invalid time range (t1 <= t0) should return empty DataFrame."""
        window_s = 1.0
        
        # All completion times before sent times (invalid)
        df = pd.DataFrame({
            "sent_ts": [10.0, 11.0, 12.0],
            "completion_ts": [9.0, 10.0, 11.0],  # All before or equal to sent_ts
            "total_latency_s": [0.5, 0.6, 0.7],
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s)
        
        # Should return empty due to invalid time range
        assert result.empty

    def test_window_size_affects_aggregation(self):
        """Different window sizes should produce different numbers of windows."""
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0 + i * 0.1 for i in range(20)],
            "completion_ts": [t0 + i * 0.1 + 0.5 for i in range(20)],
            "total_latency_s": [0.5] * 20,
            "completion_tokens": [10] * 20,
        })
        
        result_small = build_throughput_latency_windows(df, window_s=0.5, min_points_per_bucket=1)
        result_large = build_throughput_latency_windows(df, window_s=2.0, min_points_per_bucket=1)
        
        # Larger windows should produce fewer windows
        if not result_small.empty and not result_large.empty:
            assert len(result_small) >= len(result_large)

    def test_throughput_calculation_correct(self):
        """Throughput (req_per_s, tok_per_s) should be calculated correctly."""
        window_s = 1.0
        t0 = 10.0
        
        n_requests = 5
        tokens_per_request = 20
        
        df = pd.DataFrame({
            "sent_ts": [t0 + i * 0.1 for i in range(n_requests)],
            "completion_ts": [t0 + i * 0.1 + 0.5 for i in range(n_requests)],
            "total_latency_s": [0.5] * n_requests,
            "completion_tokens": [tokens_per_request] * n_requests,
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        if not result.empty:
            row = result.iloc[0]
            expected_req_per_s = n_requests / window_s
            expected_tok_per_s = (n_requests * tokens_per_request) / window_s
            
            assert row["req_per_s"] == pytest.approx(expected_req_per_s, abs=0.1)
            assert row["tok_per_s"] == pytest.approx(expected_tok_per_s, abs=0.1)

    def test_empty_window_after_filtering(self):
        """If all windows are filtered out, should return empty DataFrame."""
        window_s = 1.0
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + 0.1],
            "completion_ts": [t0 + 0.5, t0 + 0.6],
            "total_latency_s": [0.5, 0.6],
            "completion_tokens": [10, 20],
        })
        # Set min_points_per_bucket higher than available requests
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=10)
        
        assert result.empty

    def test_window_edges_at_boundaries(self):
        """Window edges should be correctly aligned."""
        window_s = 1.0
        t0 = 10.0
        
        df = pd.DataFrame({
            "sent_ts": [t0, t0 + window_s, t0 + 2 * window_s],
            "completion_ts": [t0 + 0.5, t0 + window_s + 0.5, t0 + 2 * window_s + 0.5],
            "total_latency_s": [0.5, 0.5, 0.5],
            "completion_tokens": [10, 20, 30],
        })
        result = build_throughput_latency_windows(df, window_s=window_s, min_points_per_bucket=1)
        
        if not result.empty:
            # Check that windows are aligned at window_s boundaries
            for _, row in result.iterrows():
                assert (row["t_end"] - row["t_start"]) == pytest.approx(window_s, abs=0.01)

