"""Guard execution against mislabelled, mixed and accidental multi-mode runs."""

import io
import json
import socket
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_bench.cli import report_matrix, portfolio_run


@pytest.fixture()
def spec(tmp_path):
    path = tmp_path / "matrix.json"
    controls = dict(model="tiny", workload="demo", num_prompts=8, seed=43, max_tokens=4,
                    min_prompt_toks=0, max_prompt_toks=512, max_concurrent=4,
                    warmup_s=0, cooldown_s=0, window_s=1.0, metrics_interval_s=0.5,
                    api_url="http://localhost:8000/v1", metrics_url="http://localhost:8000/metrics")
    mode = dict(mode_id="custom_dynamic", server_runtime="custom", server_scheduler="dynamic",
                outdir="sample run")
    closed = dict(mode, mode_id="custom_dynamic_closed", outdir="closed")
    path.write_text(json.dumps({
        "fairness_controls": controls,
        "poisson_matrix": dict(arrival="poisson", sweep_lambdas=[1, 2], sweep_repeats=2,
                               horizon_s=30, modes=[mode]),
        "closed_loop_controls": dict(arrival="closed", repeats=2, iterations=5, modes=[closed]),
    }), encoding="utf-8")
    return ["--spec", str(path), "--root", str(tmp_path)]


def test_plan_has_no_side_effects(spec, capsys, tmp_path):
    with patch.object(subprocess, "run") as launch, patch.object(report_matrix, "urlopen") as get:
        report_matrix.main([*spec, "--dry-run"])
        launch.assert_not_called()
        get.assert_not_called()
    output = capsys.readouterr().out
    assert "--sweep-lambdas 1 2 --sweep-repeats 2" in output
    assert output.count("--verify-token-ids") == 3
    assert output.count("--arrival closed --iterations 5") == 2
    assert not (tmp_path / "sample run").exists()


def test_matrix_propagates_format_and_pins_and_rejects_sampling(spec, capsys):
    path = Path(spec[1])
    data = json.loads(path.read_text())
    controls = data["fairness_controls"]
    controls.update(prompt_format="chat", tokenizer_revision="pinned", temperature=0)
    path.write_text(json.dumps(data))
    report_matrix.main([*spec, "--dry-run"])
    output = capsys.readouterr().out
    assert output.count("--prompt-format chat") == 3
    assert output.count("--tokenizer-revision pinned") == 3
    controls["temperature"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        report_matrix.main([*spec, "--dry-run"])


def test_live_matrix_rejects_ambiguous_or_mismatched_backends(spec, tmp_path):
    with patch.object(subprocess, "run") as launch, patch.object(report_matrix, "urlopen") as get:
        with pytest.raises(SystemExit):
            report_matrix.main(spec)
        get.assert_not_called()
        get.return_value = io.BytesIO(b'{"status":"ok","runtime":"custom","scheduler":"naive"}')
        with pytest.raises(SystemExit):
            report_matrix.main([*spec, "--mode-id", "custom_dynamic"])
        launch.assert_not_called()
    assert not (tmp_path / "sample run").exists()


def test_verified_mode_and_repeat_protection(spec, tmp_path):
    args = [*spec, "--mode-id", "custom_dynamic"]
    with patch.object(subprocess, "run") as launch, patch.object(report_matrix, "urlopen") as get:
        get.side_effect = [
            io.BytesIO(b'{"status":"ok","runtime":"custom","scheduler":"dynamic"}'),
            io.BytesIO(b'{"data":[{"id":"tiny"}]}'),
        ]
        report_matrix.main(args)
        with pytest.raises(SystemExit):
            report_matrix.main(args)
        launch.assert_called_once()
        assert launch.call_args.kwargs["check"]
    manifest = json.loads((tmp_path / "sample run" / "experiment.json").read_text(encoding="utf-8"))
    assert manifest["mode_id"] == "custom_dynamic"
    assert launch.call_args.args[0] == manifest["client_commands"][0]


def test_portfolio_dry_run_propagates_model_budget_and_port(tmp_path, capsys):
    out = tmp_path / "runs"
    with patch.object(subprocess, "Popen") as launch:
        portfolio_run.main(["--dry-run", "--outdir", str(out), "--port", "9123",
                            "--model", "tiny", "--request-budget", "3", "--device", "cpu"])
        launch.assert_not_called()
    output = capsys.readouterr().out
    assert output.count("--model-name tiny") == 2
    assert output.count("--model tiny") == 2
    assert output.count("--request-budget 3") == 2
    assert output.count("--warmup-s 0 --cooldown-s 0") == 2
    assert output.count("--port 9123") == 2
    assert not out.exists()


def test_portfolio_refuses_existing_listener(tmp_path):
    with socket.socket() as listener, patch.object(subprocess, "Popen") as launch:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = str(listener.getsockname()[1])
        with pytest.raises(SystemExit):
            portfolio_run.main(["--port", port, "--outdir", str(tmp_path / "run")])
        launch.assert_not_called()
        assert listener.getsockname()[1] == int(port)
