"""Tests for portfolio workflow orchestration script."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_bench.cli.portfolio_run import PortfolioConfig, run_portfolio_workflow


class _FakeProc:
    def __init__(self):
        self._poll = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self):
        return self._poll

    def terminate(self):
        self.terminated = True
        self._poll = 0

    def kill(self):
        self.killed = True
        self._poll = -9

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self._poll is None:
            self._poll = 0
        return self._poll


def _cfg(tmp_path: Path) -> PortfolioConfig:
    return PortfolioConfig(
        api_url="http://127.0.0.1:8000/v1",
        metrics_url="http://127.0.0.1:8000/metrics",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        lambdas=[1.0, 2.0, 4.0],
        sweep_repeats=2,
        horizon_s=30,
        max_concurrent=64,
        max_tokens=128,
        seed=42,
        warmup_s=10,
        cooldown_s=10,
        window_s=1.0,
        outdir_root=tmp_path / "portfolio",
        health_timeout_s=5,
    )


def test_workflow_runs_naive_dynamic_then_reports(tmp_path):
    cfg = _cfg(tmp_path)
    proc_naive = _FakeProc()
    proc_dynamic = _FakeProc()

    run_calls = []
    popen_calls = []

    def _fake_popen(cmd, cwd=None):
        popen_calls.append((cmd, cwd))
        if "--scheduler" in cmd and cmd[cmd.index("--scheduler") + 1] == "naive":
            return proc_naive
        return proc_dynamic

    def _fake_run(cmd, cwd=None, check=None):
        run_calls.append((cmd, cwd, check))
        return None

    with patch("llm_bench.cli.portfolio_run.subprocess.Popen", side_effect=_fake_popen), patch(
        "llm_bench.cli.portfolio_run.subprocess.run", side_effect=_fake_run
    ), patch("llm_bench.cli.portfolio_run._wait_for_health", return_value=None):
        run_portfolio_workflow(cfg)

    assert len(popen_calls) == 2
    naive_cmd = popen_calls[0][0]
    dynamic_cmd = popen_calls[1][0]
    assert "--scheduler" in naive_cmd and naive_cmd[naive_cmd.index("--scheduler") + 1] == "naive"
    assert "--scheduler" in dynamic_cmd and dynamic_cmd[dynamic_cmd.index("--scheduler") + 1] == "dynamic"
    assert "--dynamic-bs-mid" in dynamic_cmd

    # Two client sweeps + one report invocation.
    assert len(run_calls) == 3

    first_client_cmd = run_calls[0][0]
    second_client_cmd = run_calls[1][0]
    report_cmd = run_calls[2][0]

    assert first_client_cmd[0:3] == [sys.executable, "-m", "llm_bench"]
    assert "--sweep-lambdas" in first_client_cmd
    lambdas_idx = first_client_cmd.index("--sweep-lambdas")
    assert first_client_cmd[lambdas_idx + 1 : lambdas_idx + 4] == ["1.0", "2.0", "4.0"]
    assert "--sweep-repeats" in first_client_cmd
    assert first_client_cmd[first_client_cmd.index("--sweep-repeats") + 1] == "2"

    assert "--outdir" in second_client_cmd
    assert "custom_dynamic" in second_client_cmd[second_client_cmd.index("--outdir") + 1]

    assert report_cmd[0:3] == [sys.executable, "-m", "llm_bench.analysis.mlsys_report"]
    assert "--allow-missing-vllm" in report_cmd
    assert "--mode" in report_cmd

    assert proc_naive.terminated is True
    assert proc_dynamic.terminated is True


def test_workflow_stops_server_if_client_fails(tmp_path):
    cfg = _cfg(tmp_path)
    proc_naive = _FakeProc()

    def _fake_popen(cmd, cwd=None):
        return proc_naive

    def _fake_run(cmd, cwd=None, check=None):
        # Fail on first client run.
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    with patch("llm_bench.cli.portfolio_run.subprocess.Popen", side_effect=_fake_popen), patch(
        "llm_bench.cli.portfolio_run.subprocess.run", side_effect=_fake_run
    ), patch("llm_bench.cli.portfolio_run._wait_for_health", return_value=None):
        with pytest.raises(subprocess.CalledProcessError):
            run_portfolio_workflow(cfg)

    assert proc_naive.terminated is True
