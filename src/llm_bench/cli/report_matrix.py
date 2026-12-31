"""Matrix runner for the ML systems report experiment specification."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlsplit
from urllib.request import urlopen


def _as_cli_flags(flag_map: Dict[str, object]) -> List[str]:
    args: List[str] = []
    for key, value in flag_map.items():
        flag = f"--{key.replace('_', '-')}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, list):
            args.append(flag)
            args.extend([str(v) for v in value])
            continue
        args.extend([flag, str(value)])
    return args


def _build_base_client_flags(spec: Dict[str, object]) -> Dict[str, object]:
    c = spec["fairness_controls"]
    return {
        "api-url": c["api_url"],
        "metrics-url": c["metrics_url"],
        "model": c["model"],
        "prompt-format": c.get("prompt_format", "auto"),
        "tokenizer": c.get("tokenizer"),
        "tokenizer-revision": c.get("tokenizer_revision"),
        "verify-token-ids": True,
        "workload": c["workload"],
        "workload-file": c.get("workload_file"),
        "dataset-split": c.get("dataset_split"),
        "num-prompts": c["num_prompts"],
        "min-prompt-toks": c["min_prompt_toks"],
        "max-prompt-toks": c["max_prompt_toks"],
        "seed": c["seed"],
        "max-tokens": c["max_tokens"],
        "max-concurrent": c["max_concurrent"],
        "warmup-s": c["warmup_s"],
        "cooldown-s": c["cooldown_s"],
        "window-s": c["window_s"],
        "metrics-interval": c["metrics_interval_s"],
    }


def _build_poisson_cmd(spec: Dict[str, object], mode: Dict[str, object]) -> List[str]:
    matrix = spec["poisson_matrix"]
    base = _build_base_client_flags(spec)
    flags: Dict[str, object] = {
        **base,
        "arrival": matrix["arrival"],
        "horizon-s": matrix["horizon_s"],
        "request-budget": spec["fairness_controls"].get("request_budget"),
        "sweep": True,
        "sweep-lambdas": matrix["sweep_lambdas"],
        "sweep-repeats": matrix["sweep_repeats"],
        "outdir": mode["outdir"],
    }
    return [sys.executable, "-m", "llm_bench", *_as_cli_flags(flags)]


def _build_closed_loop_cmd(spec: Dict[str, object], mode: Dict[str, object], rep: int) -> List[str]:
    controls = spec["closed_loop_controls"]
    base = _build_base_client_flags(spec)
    flags: Dict[str, object] = {
        **base,
        "arrival": controls["arrival"],
        "iterations": controls["iterations"],
        "outdir": str(Path(mode["outdir"]) / f"rep{rep}"),
    }
    return [sys.executable, "-m", "llm_bench", *_as_cli_flags(flags)]


def _print_server_note(mode: Dict[str, object]) -> None:
    runtime = mode.get("server_runtime")
    scheduler = mode.get("server_scheduler")
    if runtime == "custom":
        print(
            f"[SERVER] Start llm-scheduler-server with --runtime custom --scheduler {scheduler} before this client run."
        )
        profile = mode.get("server_dynamic_profile")
        if scheduler == "dynamic" and isinstance(profile, dict):
            rendered = " ".join(_as_cli_flags(profile))
            if rendered:
                print(f"[SERVER-ARGS] {rendered}")
    elif runtime == "vllm":
        print("[SERVER] Start llm-scheduler-server with --runtime vllm before this client run.")


def preflight(api_url: str, model: str, runtime: str, scheduler: str | None) -> None:
    """Reject a mislabeled run before dispatching any benchmark requests."""
    api = api_url.rstrip("/")
    url = urlsplit(api)
    if url.scheme not in ("http", "https") or not url.hostname or not api.endswith("/v1"):
        raise ValueError("Expected an HTTP(S) API endpoint ending in /v1")
    with urlopen(api[:-3] + "/health", timeout=5) as response:
        health = json.load(response)
    if health.get("status") != "ok":
        raise ConnectionError("Scheduler server is not ready")
    reported = health.get("runtime"), health.get("scheduler")
    if reported != (runtime, scheduler):
        raise ValueError(f"Expected {(runtime, scheduler)}, /health reported {reported}")
    with urlopen(api + "/models", timeout=5) as response:
        models = [item["id"] for item in json.load(response)["data"]]
    if model not in models:
        raise ValueError(f"Expected model {model!r}, server reported {models}")


def require_empty(path: Path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Choose an empty output directory to avoid mixing runs: {path}")


def write_manifest(path: Path, mode_id: str, commands: list, server_command=None):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "experiment.json").open("x", encoding="utf-8") as file:
        json.dump({"mode_id": mode_id, "client_commands": commands,
                   "server_command": server_command}, file, indent=2)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run report matrix commands from a spec JSON file.")
    p.add_argument("--root", type=Path, default=Path.cwd().parent,
                   help="Workspace root for relative output paths (default: parent of cwd)")
    p.add_argument("--spec", required=True, help="Path to ml-sys-report spec JSON.")
    p.add_argument(
        "--phase",
        choices=["poisson", "closed", "all"],
        default="all",
        help="Which phase to run from the spec.",
    )
    p.add_argument(
        "--mode-id",
        action="append",
        default=[],
        help="Required for live execution. Repeatable for dry runs.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing.",
    )
    return p


def validate_sweep(rates, repeats, horizon, warmup, cooldown):
    if (not rates or len(set(rates)) != len(rates) or
            any(not math.isfinite(rate) or rate <= 0 for rate in rates)):
        raise ValueError("Sweep rates must be distinct positive finite numbers")
    if repeats < 1 or min(warmup, cooldown) < 0 or horizon <= warmup + cooldown:
        raise ValueError("Need positive repeats and a nonempty measurement window")


def run(args):
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    controls = spec["fairness_controls"]
    if controls.get("temperature", 0) != 0:
        raise ValueError("Comparisons require greedy decoding with temperature 0")
    # The public plan and experiment manifest contain these URLs verbatim.
    for key in ("api_url", "metrics_url"):
        url = urlsplit(controls[key])
        if (url.scheme not in ("http", "https") or not url.hostname or
                url.username is not None or url.query or url.fragment):
            raise ValueError(f"Use plain HTTP(S) endpoints without embedded credentials for {key}")
    selected = set(args.mode_id)
    plans = {}
    root = args.root.resolve()
    for phase, section in (("poisson", "poisson_matrix"), ("closed", "closed_loop_controls")):
        if args.phase not in (phase, "all"):
            continue
        matrix = spec[section]
        if matrix["arrival"] != phase:
            raise ValueError(f"Unexpected arrival for {section}")
        for mode in matrix["modes"]:
            name = mode["mode_id"]
            if selected and name not in selected:
                continue
            runtime, scheduler = mode["server_runtime"], mode["server_scheduler"]
            expected = "vllm" if runtime == "vllm" else f"custom_{scheduler}"
            if (runtime, scheduler) not in {("custom", "naive"), ("custom", "dynamic"), ("vllm", None)}:
                raise ValueError(f"Unknown backend for {name}")
            if name != expected + ("_closed" if phase == "closed" else "") or name in plans:
                raise ValueError(f"Repeated or inconsistent mode name {name}")
            outdir = (root / mode["outdir"]).resolve()
            if not outdir.is_relative_to(root) or outdir == root:
                raise ValueError(f"{name} output must be under --root")
            mode = dict(mode, outdir=str(outdir))
            if phase == "poisson":
                validate_sweep(matrix["sweep_lambdas"], matrix["sweep_repeats"], matrix["horizon_s"],
                               controls["warmup_s"], controls["cooldown_s"])
                commands = [_build_poisson_cmd(spec, mode)]
            else:
                if min(matrix["repeats"], matrix["iterations"]) < 1:
                    raise ValueError("Closed-loop iterations and repeats must be positive")
                commands = [_build_closed_loop_cmd(spec, mode, r) for r in range(matrix["repeats"])]
            plans[name] = mode, outdir, commands

    if not plans or selected - plans.keys():
        raise ValueError(f"No matching mode in selected phase for {selected - plans.keys()}")
    if not args.dry_run and len(plans) != 1:
        raise ValueError("Choose one --mode-id per running server")
    for name, (mode, outdir, commands) in plans.items():
        print(f"\n[MODE] {name}")
        _print_server_note(mode)
        for command in commands:
            print("[CMD]", shlex.join(command), flush=True)
        if args.dry_run:
            continue
        require_empty(outdir)
        preflight(controls["api_url"], controls["model"], mode["server_runtime"], mode["server_scheduler"])
        write_manifest(outdir, name, commands)
        for command in commands:
            subprocess.run(command, check=True)


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and len(args.mode_id) != 1:
        parser.error("Use one --mode-id for a running backend or --dry-run to plan all modes")
    try:
        run(args)
    except (KeyError, TypeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
