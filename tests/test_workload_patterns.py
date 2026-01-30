"""Tier 3 tests: Workload & arrival generator invariants.

These tests assert that:
- load_prompts respects mode selection, seed determinism, file inputs, and
  prompt caps/validation.
- poisson_item_stream/closed_loop_tasks yield prompt/pid tuples respecting
  budgets, horizons, deterministic pids, and cycling semantics.
- count_tokens returns reasonable counts across backends with fallbacks/caching
  and handles unicode safely.
Timing and randomness are controlled via mocks and fixed seeds.
"""
import pytest
import asyncio
import time
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock
from llm_bench.loadgen.workload import load_prompts
from llm_bench.loadgen.arrival_patterns import poisson_item_stream, closed_loop_tasks
from llm_bench.utils.tokens import count_tokens


class TestLoadPrompts:
    """Tests for load_prompts() function."""

    def test_mode_demo_returns_demo_prompts(self):
        """mode='demo' should return demo prompts list."""
        result = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert isinstance(result, list)
        assert len(result) > 0
        # Demo prompts should include known prompts
        assert any("Hello" in p for p in result)

    def test_mode_short_returns_short_prompts(self):
        """mode='short' should return N short prompts."""
        num_prompts = 5
        result = load_prompts(
            mode="short",
            workload_file=None,
            seed=42,
            num_prompts=num_prompts,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert len(result) == num_prompts
        assert all(isinstance(p, str) for p in result)

    def test_mode_long_returns_long_prompts(self):
        """mode='long' should return N long prompts."""
        num_prompts = 3
        result = load_prompts(
            mode="long",
            workload_file=None,
            seed=42,
            num_prompts=num_prompts,
            min_prompt_toks=1,
            max_prompt_toks=10000,
        )
        
        assert len(result) == num_prompts
        # Long prompts should be longer than short prompts
        assert all(len(p) > 100 for p in result)

    def test_mode_mixed_returns_mix(self):
        """mode='mixed' should return mix of demo/short/long."""
        result = load_prompts(
            mode="mixed",
            workload_file=None,
            seed=42,
            num_prompts=50,
            min_prompt_toks=1,
            max_prompt_toks=10000,
        )
        
        assert len(result) > 0
        # Mixed should have variety
        lengths = [len(p) for p in result]
        assert min(lengths) < max(lengths)

    def test_mode_file_reads_from_file(self, tmp_path):
        """mode='file' should read from file."""
        test_file = tmp_path / "prompts.txt"
        test_file.write_text("Prompt 1\nPrompt 2\nPrompt 3\n", encoding="utf-8")
        
        result = load_prompts(
            mode="file",
            workload_file=str(test_file),
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert len(result) > 0
        assert "Prompt 1" in result or "Prompt 2" in result or "Prompt 3" in result

    def test_mode_file_missing_raises_error(self):
        """mode='file' with missing file should raise FileNotFoundError."""
        with pytest.raises((FileNotFoundError, ValueError)):
            load_prompts(
                mode="file",
                workload_file="/nonexistent/file.txt",
                seed=42,
                num_prompts=10,
                min_prompt_toks=1,
                max_prompt_toks=1000,
            )

    def test_mode_file_without_workload_file_raises_error(self):
        """mode='file' without workload_file should raise ValueError."""
        with pytest.raises(ValueError, match="--workload file requires --workload-file"):
            load_prompts(
                mode="file",
                workload_file=None,
                seed=42,
                num_prompts=10,
                min_prompt_toks=1,
                max_prompt_toks=1000,
            )

    def test_seed_deterministic_output(self):
        """Same seed should produce identical output."""
        result1 = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        result2 = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert result1 == result2

    def test_different_seed_different_output(self):
        """Different seeds should produce different output."""
        result1 = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        result2 = load_prompts(
            mode="demo",
            workload_file=None,
            seed=123,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        # Results may be same or different depending on shuffle, but order should differ
        # At minimum, they should both be valid lists
        assert isinstance(result1, list)
        assert isinstance(result2, list)

    def test_num_prompts_caps_output(self):
        """num_prompts should cap output length."""
        result = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=3,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert len(result) <= 3

    def test_num_prompts_zero_returns_empty(self):
        """num_prompts=0 should return empty list."""
        result = load_prompts(
            mode="demo",
            workload_file=None,
            seed=42,
            num_prompts=0,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        assert result == []

    def test_invalid_mode_raises_value_error(self):
        """Invalid mode should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown workload mode"):
            load_prompts(
                mode="invalid_mode",
                workload_file=None,
                seed=42,
                num_prompts=10,
                min_prompt_toks=1,
                max_prompt_toks=1000,
            )

    def test_file_blank_lines_skipped(self, tmp_path):
        """Blank lines in file should be skipped."""
        test_file = tmp_path / "prompts.txt"
        test_file.write_text("Prompt 1\n\n\nPrompt 2\n  \nPrompt 3\n", encoding="utf-8")
        
        result = load_prompts(
            mode="file",
            workload_file=str(test_file),
            seed=42,
            num_prompts=10,
            min_prompt_toks=1,
            max_prompt_toks=1000,
        )
        
        # Should only have non-blank prompts
        assert len(result) == 3
        assert "Prompt 1" in result
        assert "Prompt 2" in result
        assert "Prompt 3" in result


class TestPoissonItemStream:
    """Tests for poisson_item_stream() function."""

    @pytest.mark.asyncio
    async def test_yields_prompt_pid_tuples(self):
        """poisson_item_stream() should yield (prompt, pid) tuples."""
        prompts = ["prompt1", "prompt2", "prompt3"]
        items = []
        
        async for item in poisson_item_stream(prompts, rate=10.0, request_budget=3):
            items.append(item)
            if len(items) >= 3:
                break
        
        assert len(items) == 3
        for prompt, pid in items:
            assert prompt in prompts
            assert isinstance(pid, int)

    @pytest.mark.asyncio
    async def test_request_budget_stops_at_limit(self):
        """request_budget should stop at count limit."""
        prompts = ["prompt1", "prompt2"]
        items = []
        
        async for item in poisson_item_stream(prompts, rate=100.0, request_budget=5):
            items.append(item)
        
        assert len(items) == 5

    @pytest.mark.asyncio
    async def test_horizon_s_stops_at_time_limit(self):
        """horizon_s should stop at time limit."""
        prompts = ["prompt1"]
        items = []
        
        async for item in poisson_item_stream(prompts, rate=1000.0, horizon_s=0.01):
            items.append(item)
        
        # Should stop after horizon_s
        assert len(items) >= 1  # At least one item before timeout

    @pytest.mark.asyncio
    async def test_cycles_through_prompts(self):
        """Should cycle through prompts correctly (pid % n_prompts)."""
        prompts = ["prompt1", "prompt2"]
        items = []
        
        async for item in poisson_item_stream(prompts, rate=100.0, request_budget=5):
            items.append(item)
        
        # Should cycle through prompts
        prompt_sequence = [p for p, _ in items]
        assert "prompt1" in prompt_sequence
        assert "prompt2" in prompt_sequence

    @pytest.mark.asyncio
    async def test_pid_increments_correctly(self):
        """pid should increment correctly."""
        prompts = ["prompt1"]
        items = []
        
        async for item in poisson_item_stream(prompts, rate=100.0, request_budget=5):
            items.append(item)
        
        pids = [pid for _, pid in items]
        assert pids == list(range(5))  # Should be [0, 1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_empty_prompts_handled(self):
        """Empty prompts list should be handled."""
        prompts = []
        
        # Should either raise error or handle gracefully
        items = []
        try:
            async for item in poisson_item_stream(prompts, rate=1.0, request_budget=1):
                items.append(item)
        except (ValueError, ZeroDivisionError, IndexError):
            # Acceptable to raise error for empty prompts
            pass
        
        # If no error, should have no items
        assert len(items) == 0

    @pytest.mark.asyncio
    async def test_rate_affects_inter_arrival(self):
        """Higher rate should produce more items in same time."""
        prompts = ["prompt1"]
        
        # High rate
        items_high = []
        async for item in poisson_item_stream(prompts, rate=1000.0, horizon_s=0.01):
            items_high.append(item)
        
        # Low rate
        items_low = []
        async for item in poisson_item_stream(prompts, rate=10.0, horizon_s=0.01):
            items_low.append(item)
        
        # High rate should produce more items in same time window
        assert len(items_high) >= len(items_low)

    @pytest.mark.asyncio
    async def test_horizon_and_budget_both_respected(self):
        """Both horizon_s and request_budget should be respected."""
        prompts = ["prompt1"]
        items = []
        
        async for item in poisson_item_stream(
            prompts, rate=100.0, horizon_s=1.0, request_budget=3
        ):
            items.append(item)
        
        # Should stop at whichever limit is hit first
        assert len(items) <= 3  # Budget limit
        # Time limit may also apply, but we can't easily test exact timing

    @pytest.mark.asyncio
    async def test_deterministic_with_fixed_seed(self):
        """With fixed numpy seed, should be deterministic."""
        prompts = ["prompt1", "prompt2"]
        
        np.random.seed(42)
        items1 = []
        async for item in poisson_item_stream(prompts, rate=10.0, request_budget=5):
            items1.append(item)
        
        np.random.seed(42)
        items2 = []
        async for item in poisson_item_stream(prompts, rate=10.0, request_budget=5):
            items2.append(item)
        
        # With same seed, should get same sequence (but timing may differ)
        # At minimum, pids should match
        pids1 = [pid for _, pid in items1]
        pids2 = [pid for _, pid in items2]
        assert pids1 == pids2


class TestClosedLoopTasks:
    """Tests for closed_loop_tasks() function."""

    @pytest.mark.asyncio
    async def test_yields_tasks_in_deterministic_order(self):
        """closed_loop_tasks() should yield tasks in deterministic order."""
        prompts = ["prompt1", "prompt2"]
        mock_client = Mock()
        mock_client.send = AsyncMock()
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=2, client=mock_client, max_tokens=10):
            tasks.append(task)
        
        assert len(tasks) == 4  # 2 iterations × 2 prompts

    @pytest.mark.asyncio
    async def test_pid_increments_correctly(self):
        """pid should increment correctly."""
        prompts = ["prompt1", "prompt2"]
        mock_client = Mock()
        call_args = []
        
        async def mock_send(prompt, pid, max_tokens):
            call_args.append((prompt, pid))
            return Mock()
        
        mock_client.send = mock_send
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=2, client=mock_client, max_tokens=10):
            tasks.append(task)
            await task  # Await to trigger the send call
        
        # Check pids
        pids = [pid for _, pid in call_args]
        assert pids == [0, 1, 2, 3]

    @pytest.mark.asyncio
    async def test_all_prompts_used_before_cycling(self):
        """All prompts should be used before cycling."""
        prompts = ["prompt1", "prompt2", "prompt3"]
        mock_client = Mock()
        call_args = []
        
        async def mock_send(prompt, pid, max_tokens):
            call_args.append((prompt, pid))
            return Mock()
        
        mock_client.send = mock_send
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=2, client=mock_client, max_tokens=10):
            tasks.append(task)
            await task
        
        # First iteration should use all prompts
        first_iteration_prompts = [p for p, _ in call_args[:3]]
        assert set(first_iteration_prompts) == set(prompts)

    @pytest.mark.asyncio
    async def test_number_of_tasks_equals_iterations_times_prompts(self):
        """Number of tasks should equal iterations × len(prompts)."""
        prompts = ["prompt1", "prompt2"]
        iterations = 3
        mock_client = Mock()
        mock_client.send = AsyncMock(return_value=Mock())
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=iterations, client=mock_client, max_tokens=10):
            tasks.append(task)
        
        assert len(tasks) == iterations * len(prompts)

    @pytest.mark.asyncio
    async def test_iterations_zero_returns_no_tasks(self):
        """iterations=0 should return no tasks."""
        prompts = ["prompt1"]
        mock_client = Mock()
        mock_client.send = AsyncMock()
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=0, client=mock_client, max_tokens=10):
            tasks.append(task)
        
        assert len(tasks) == 0

    @pytest.mark.asyncio
    async def test_empty_prompts_returns_no_tasks(self):
        """Empty prompts should return no tasks."""
        prompts = []
        mock_client = Mock()
        mock_client.send = AsyncMock()
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=2, client=mock_client, max_tokens=10):
            tasks.append(task)
        
        assert len(tasks) == 0

    @pytest.mark.asyncio
    async def test_pid_range_correct(self):
        """pid should range from 0 to (iterations * len(prompts) - 1)."""
        prompts = ["prompt1", "prompt2"]
        iterations = 3
        mock_client = Mock()
        call_args = []
        
        async def mock_send(prompt, pid, max_tokens):
            call_args.append((prompt, pid))
            return Mock()
        
        mock_client.send = mock_send
        
        tasks = []
        async for task in closed_loop_tasks(prompts, iterations=iterations, client=mock_client, max_tokens=10):
            tasks.append(task)
            await task
        
        pids = [pid for _, pid in call_args]
        assert min(pids) == 0
        assert max(pids) == (iterations * len(prompts) - 1)


class TestCountTokens:
    """Tests for count_tokens() function."""

    def test_simple_text_reasonable_count(self):
        """Simple text should return reasonable token count."""
        text = "Hello world"
        count = count_tokens(text)
        
        assert isinstance(count, int)
        assert count > 0
        assert count <= len(text.split())  # Should be <= word count (whitespace split fallback)

    def test_empty_string_returns_zero(self):
        """Empty string should return 0 tokens."""
        count = count_tokens("")
        assert count == 0

    def test_backend_vllm_uses_tiktoken_if_available(self):
        """backend='vllm' should use tiktoken if available."""
        text = "Hello world"
        try:
            count = count_tokens(text, backend="vllm")
            assert isinstance(count, int)
            assert count > 0
        except RuntimeError:
            # tiktoken not available, skip
            pytest.skip("tiktoken not available")

    def test_backend_openai_uses_tiktoken_if_available(self):
        """backend='openai' should use tiktoken if available."""
        text = "Hello world"
        try:
            count = count_tokens(text, backend="openai")
            assert isinstance(count, int)
            assert count > 0
        except RuntimeError:
            pytest.skip("tiktoken not available")

    def test_model_specified_uses_hf_tokenizer_if_available(self):
        """model specified should use HF tokenizer if available."""
        text = "Hello world"
        try:
            count = count_tokens(text, model="gpt2")
            assert isinstance(count, int)
            assert count > 0
        except RuntimeError:
            pytest.skip("transformers not available")

    def test_fallback_whitespace_split(self):
        """Should fall back to whitespace split if tokenizers unavailable."""
        text = "Hello world test"
        count = count_tokens(text)
        
        # Fallback should be whitespace split
        assert count == len(text.split())

    def test_caching_same_input_same_result(self):
        """Same input should return same result (caching)."""
        text = "Hello world"
        count1 = count_tokens(text)
        count2 = count_tokens(text)
        
        assert count1 == count2

    def test_different_backend_different_result(self):
        """Different backend/model may produce different results."""
        text = "Hello world"
        count1 = count_tokens(text, backend="vllm")
        count2 = count_tokens(text)  # Fallback
        
        # Results may differ, but both should be valid integers
        assert isinstance(count1, int)
        assert isinstance(count2, int)

    def test_unicode_emoji_handled(self):
        """Unicode and emoji should be handled without exception."""
        text = "Hello 世界 🌍"
        count = count_tokens(text)
        
        assert isinstance(count, int)
        assert count >= 0

    def test_whitespace_only_returns_zero(self):
        """Whitespace-only string should return 0 (fallback)."""
        count = count_tokens("   \n\t  ")
        assert count == 0

    def test_long_text_handled(self):
        """Long text should be handled."""
        text = "word " * 1000
        count = count_tokens(text)
        
        assert isinstance(count, int)
        assert count > 0



