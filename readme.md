# Benchmark streaming LLM inference

Measure how long a request waits on the client, how soon the server returns visible text and how many requests finish under load. Generate Poisson traffic or run a fixed number of iterations against an OpenAI-compatible completions endpoint. Compare schedulers using the same seeds and prompt pool.

[Workspace and results](https://github.com/infinitedive/LLMQueueBenchmark) · [Inference server](https://github.com/Mentiforce-013/llm-scheduler-server) · [Timing code](src/llm_bench/loadgen/client.py) · [Report validation](src/llm_bench/analysis/mlsys_report.py)

## Read a request

Suppose a request waits 150 ms for a client slot, receives its first visible text 40 ms after dispatch and finishes 110 ms after dispatch. The same request has four useful measurements.

| Field | Example | What it tells you |
|---|---:|---|
| `client_wait_s` | 0.150 | How long the client held the request before SDK dispatch |
| `ttft_s` | 0.040 | Time from dispatch until the first non-whitespace text |
| `total_latency_s` | 0.110 | Time from dispatch until the stream ends |
| `arrival_latency_s` | 0.260 | Total time including local wait |

These illustrative values show why the concurrency cap matters. A client backlog can grow even if dispatch latency stays flat. Server queue and service durations come from separate Prometheus series.

## Try one run

Use Python 3.10+ and a streaming server that exposes `POST /v1/completions`. Set the model to the ID returned by `GET /v1/models`. The demo uses eight built-in prompts and needs no dataset download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
llm-bench --api-url http://127.0.0.1:8000/v1 \
  --metrics-url http://127.0.0.1:8000/metrics \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --workload demo --arrival poisson --lambda-rps 2 \
  --horizon-s 30 --max-concurrent 16 --max-tokens 32 --outdir runs/demo
```

On PowerShell activate with `. .\.venv\Scripts\Activate.ps1`. After installation, `python -m llm_bench` and `llm-bench` use the same CLI. For an offline toy model and a two-scheduler demonstration, follow the [workspace guide](https://github.com/infinitedive/LLMQueueBenchmark).

Open `runs/demo/summary.md` first. Check success counts and token coverage, then inspect `requests.jsonl` for slow or failed requests. A response with no visible text is recorded as a failure. Token counts come from server usage. Missing counts stay unknown. The optional server metrics CSV preserves label sets. Inspect changes in cumulative counters over the run.

## Check the eight demo prompts

The TinyLlama Chat demo renders each prompt as one user turn with an assistant generation cue. Other models and workloads default to raw text. For a local chat checkpoint pass `--prompt-format chat`. To investigate early stops use `--prompt-format raw`. The client sends `temperature=0` in both modes.

```bash
python -m llm_bench --preflight-only --verify-token-ids --workload demo \
  --prompt-format chat --tokenizer-revision fe8a4ea1ffedaf415f4da2f062534de366a451e6 \
  --max-tokens 128 --outdir runs/check
```

This command requires the matching [scheduler server](https://github.com/Mentiforce-013/llm-scheduler-server/pull/1) and a locally available or downloadable tokenizer. Check `runs/check/preflight.json`. Each distinct input must produce visible text. The ID check compares the server tokenizer with the client and checks the actual prompt usage. It is mandatory in the managed portfolio and matrix workflows. For a standalone endpoint without `/v1/tokenize` omit `--verify-token-ids`.

Every sweep probes each new input before measurement. Probes warm the runtime and do not enter measured request counts or metrics. Use `--preflight` for a single timed run. The summary records format, temperature and input fingerprints. Strict reports reject failed requests, missing probe evidence and mismatched controls.

## Compare offered loads

```bash
python -m llm_bench --arrival poisson --workload demo --seed 42 \
  --sweep --sweep-lambdas 1 2 4 --sweep-repeats 3 \
  --horizon-s 60 --warmup-s 5 --cooldown-s 5 --outdir sweep_runs/demo
```

Each rate uses seeds 42, 43 and 44 here. Keep those seeds and the other controls fixed across modes. For closed-loop runs use `--arrival closed --iterations 5`. For filtered prompts use `--workload file --workload-file prompts.txt` with a tokenizer accessible to the client. The demo ignores token-length filters.

- `sweep_raw.csv` has one row per rate and repeat. Compare `steady_req_per_s` with offered load, `outstanding_at_cutoff` and `drain_s`.
- `sweep_summary.csv` reports mean and sample standard deviation across repeats. The mean of per-run p95s differs from a pooled p95.
- `capacity_curve.png` shows achieved whole-run throughput against dispatch latency, with labels for the offered rate. Use the comparison report for steady-window results.

With the [sibling server](https://github.com/Mentiforce-013/llm-scheduler-server) and its own installed `.venv`, preview the managed naive and dynamic workflow. Remove `--dry-run` to launch both in sequence. Use a fresh output path for each comparison.

```bash
python -m llm_bench.cli.portfolio_run --dry-run
python -m llm_bench.cli.report_matrix --spec ../docs/operations/ml-sys-report-spec.dev.json --dry-run
python -m llm_bench.analysis.mlsys_report --help
```

**Schema 2.0** moves the start of TTFT and total latency to dispatch and requires visible text for success. Older timing series include local wait. Keep them in separate comparisons. Full-run throughput includes drain. Steady throughput counts successful completions in the observation window after removing warmup and cooldown.

## Development

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Start in [load generation](src/llm_bench/loadgen), [telemetry](src/llm_bench/telemetry), [CLI orchestration](src/llm_bench/cli) or [analysis](src/llm_bench/analysis). Generated request files contain prompts and outputs. Review them locally before sharing.
