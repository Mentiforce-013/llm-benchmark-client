"""Single-command portfolio workflow for naive/dynamic benchmark runs."""

from __future__ import annotations

import argparse
import os
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List
from urllib.parse import urlsplit

from .report_matrix import preflight, require_empty, validate_sweep, write_manifest


@dataclass(frozen=True)
class PortfolioConfig:
    api_url: str
    metrics_url: str
    model: str
    lambdas: List[float]
    sweep_repeats: int
    horizon_s: int
    max_concurrent: int
    max_tokens: int
    seed: int
    warmup_s: int
    cooldown_s: int
    window_s: float
    outdir_root: Path
    health_timeout_s: int
    request_budget: int = 0
    device: str = "cuda"
    server_dir: Path = Path("../llm-scheduler-server")
    server_python: Path | None = None
    dry_run: bool = False
    prompt_format: str = "auto"
    revision: str | None = None


def _wait_for_health(proc, cfg: PortfolioConfig, policy: str) -> None:
    deadline = time.monotonic() + cfg.health_timeout_s
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited during startup with code {proc.returncode}")
        try:
            preflight(cfg.api_url, cfg.model, "custom", policy)
            return
        except OSError as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{policy} server startup timed out") from error
            time.sleep(0.5)


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _client_sweep(cfg: PortfolioConfig, outdir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "llm_bench",
        "--api-url",
        cfg.api_url,
        "--metrics-url",
        cfg.metrics_url,
        "--model",
        cfg.model,
        "--prompt-format", cfg.prompt_format,
        "--verify-token-ids",
        *(["--tokenizer-revision", cfg.revision] if cfg.revision else []),
        "--workload",
        "demo",
        "--num-prompts", "8",
        "--request-budget", str(cfg.request_budget),
        "--arrival",
        "poisson",
        "--horizon-s",
        str(cfg.horizon_s),
        "--max-concurrent",
        str(cfg.max_concurrent),
        "--max-tokens",
        str(cfg.max_tokens),
        "--seed",
        str(cfg.seed),
        "--warmup-s",
        str(cfg.warmup_s),
        "--cooldown-s",
        str(cfg.cooldown_s),
        "--window-s",
        str(cfg.window_s),
        "--sweep",
        "--sweep-lambdas",
        *[str(x) for x in cfg.lambdas],
        "--sweep-repeats",
        str(cfg.sweep_repeats),
        "--outdir",
        str(outdir),
    ]


def _report_without_vllm(naive_outdir: Path, dynamic_outdir: Path, report_outdir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "llm_bench.analysis.mlsys_report",
        "--mode",
        f"custom_naive={naive_outdir}",
        "--mode",
        f"custom_dynamic={dynamic_outdir}",
        "--outdir",
        str(report_outdir),
        "--require-clean-validation",
        "--allow-missing-vllm",
    ]


def _server_command(cfg: PortfolioConfig, policy: str, port: int) -> list[str]:
    python = cfg.server_python or cfg.server_dir / ".venv" / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Preserve the virtual environment's python symlink.
    cmd = [
        str(python.absolute()), "-m", "batching_scheduler",
        "--host", "127.0.0.1", "--port", str(port), "--device", cfg.device,
        "--runtime", "custom", "--scheduler", policy, "--model-name", cfg.model,
        "--max-batch-size", "32", "--batch-timeout", "0.1",
    ]
    if cfg.revision:
        cmd.extend(["--model-revision", cfg.revision, "--tokenizer-revision", cfg.revision])
    if policy == "dynamic":
        cmd.extend([
            "--dynamic-bs-min", "2", "--dynamic-bs-mid", "16", "--dynamic-bs-max", "32",
            "--dynamic-q1", "2", "--dynamic-q2", "16",
            "--dynamic-timeout-min-ms", "2", "--dynamic-timeout-mid-ms", "12",
            "--dynamic-timeout-max-ms", "30", "--dynamic-max-wait-ms", "150",
        ])
    return cmd


def run_portfolio_workflow(cfg: PortfolioConfig) -> None:
    validate_sweep(cfg.lambdas, cfg.sweep_repeats, cfg.horizon_s, cfg.warmup_s, cfg.cooldown_s)
    if (min(cfg.health_timeout_s, cfg.max_tokens, cfg.max_concurrent, cfg.window_s) <= 0
            or cfg.request_budget < 0):
        raise ValueError("Invalid timeout, token limit, concurrency, window or request budget")
    port = urlsplit(cfg.api_url).port
    for url, path in ((cfg.api_url, "v1"), (cfg.metrics_url, "metrics")):
        if not port or url.rstrip("/") not in {
            f"http://127.0.0.1:{port}/{path}", f"http://localhost:{port}/{path}"
        }:
            raise ValueError("Local portfolio requires matching localhost API and metrics ports")
    if not cfg.dry_run:
        require_empty(cfg.outdir_root)
    for policy in ("naive", "dynamic"):
        mode = f"custom_{policy}"
        outdir = cfg.outdir_root / mode
        # Windows can retain the first server's address in TIME_WAIT. Let the
        # OS assign a fresh loopback port instead of enabling unsafe port reuse.
        if os.name == "nt" and policy == "dynamic" and not cfg.dry_run:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cfg = replace(cfg, api_url=f"http://127.0.0.1:{port}/v1",
                          metrics_url=f"http://127.0.0.1:{port}/metrics")
        server = _server_command(cfg, policy, port)
        client = _client_sweep(cfg, outdir)
        print(shlex.join(server), shlex.join(client), sep="\n", flush=True)
        if cfg.dry_run:
            continue
        # Never attach to, or terminate, a server the runner did not start.
        with socket.socket() as sock:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
        proc = subprocess.Popen(server, cwd=cfg.server_dir)
        try:
            _wait_for_health(proc, cfg, policy)
            write_manifest(outdir, mode, [client], server)
            subprocess.run(client, check=True)
            if proc.poll() is not None:
                raise RuntimeError(f"{mode} terminated during the sweep")
        finally:
            _stop_server(proc)

    naive = cfg.outdir_root / "custom_naive"
    dynamic = cfg.outdir_root / "custom_dynamic"
    report = cfg.outdir_root / "report_outputs"
    command = _report_without_vllm(naive, dynamic, report)
    print(shlex.join(command), flush=True)
    if not cfg.dry_run:
        subprocess.run(command, check=True)
        print("Portfolio workflow complete", naive, dynamic, report, sep="\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run reproducible portfolio workflow (naive + dynamic).")
    p.add_argument("--api-url", help="Managed local /v1 endpoint, defaults to 127.0.0.1 on --port")
    p.add_argument("--metrics-url", help="Local /metrics endpoint on the same port")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--server-dir", type=Path, default=Path("../llm-scheduler-server"))
    p.add_argument("--server-python", type=Path, help="Defaults to the server's .venv interpreter")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--prompt-format", choices=["auto", "raw", "chat"], default="auto")
    p.add_argument("--revision", help="Pin the model and tokenizer to the same revision")
    p.add_argument("--lambdas", "--sweep-lambdas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    p.add_argument("--sweep-repeats", type=int, default=2)
    p.add_argument("--horizon-s", type=int, default=30)
    p.add_argument("--max-concurrent", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup-s", type=int, help="Default 10, or zero for a budget-limited smoke test")
    p.add_argument("--cooldown-s", type=int, help="Default 10, or zero for a budget-limited smoke test")
    p.add_argument("--window-s", type=float, default=1.0)
    p.add_argument("--request-budget", type=int, default=0, help="Per-run cap for smoke tests")
    p.add_argument("--outdir-root", "--outdir", type=Path, default=Path("../report_runs/portfolio_repro"))
    p.add_argument("--health-timeout-s", "--startup-timeout", type=int, default=120)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if Path(args.model).is_dir():
            args.model = str(Path(args.model).resolve())
        args.outdir_root = args.outdir_root.resolve()
        args.api_url = args.api_url or f"http://127.0.0.1:{args.port}/v1"
        args.metrics_url = args.metrics_url or f"http://127.0.0.1:{urlsplit(args.api_url).port}/metrics"
        del args.port
        if args.warmup_s is None:
            args.warmup_s = 0 if args.request_budget else 10
        if args.cooldown_s is None:
            args.cooldown_s = 0 if args.request_budget else 10
        run_portfolio_workflow(PortfolioConfig(**vars(args)))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
