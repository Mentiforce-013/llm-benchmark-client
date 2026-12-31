"""Offline regressions for prompt rendering, immediate EOS and preflight."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from llm_bench.cli import runner
from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.loadgen.client import VLLMClient
from llm_bench.loadgen.preflight import render, probe
from llm_bench.loadgen.workload import _load_demo_prompts


def tokenizer():
    backend = Tokenizer(models.WordLevel({"?": 0, "User": 1, "Assistant": 2}, unk_token="?"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="?")
    tok.chat_template = "{{ 'User ' + messages[0]['content'] }}{% if add_generation_prompt %} Assistant{% endif %}"
    return tok


def test_default_demo_formats_all_original_prompts_once(monkeypatch):
    tok = tokenizer()
    monkeypatch.setattr("llm_bench.loadgen.preflight._tokenizer", lambda *_: tok)
    originals = _load_demo_prompts()
    prompts, ids, meta = render(build_parser().parse_args([]), originals)
    assert len(prompts) == len(set(prompts)) == 8
    assert not meta["add_special_tokens"] and meta["prompt_format"] == "chat"
    for text, original in zip(prompts, originals):
        assert text == "User " + original + " Assistant"
        assert ids[text] == tok.apply_chat_template(
            [{"role": "user", "content": original}], tokenize=True, add_generation_prompt=True
        )
    assert meta["rendered_prompt_tokens"] == [len(ids[p]) for p in prompts]
    assert len(meta["chat_template_sha256"]) == len(meta["input_ids_sha256"]) == 64


def test_explicit_raw_stays_raw_and_missing_template_fails(monkeypatch):
    tok = tokenizer()
    tok.chat_template = None
    monkeypatch.setattr("llm_bench.loadgen.preflight._tokenizer", lambda *_: tok)
    prompts = _load_demo_prompts()
    parser = build_parser()
    for cmd in (["--prompt-format", "raw"], ["--workload", "file"], ["--model", "plain"]):
        texts, _, meta = render(parser.parse_args(cmd), prompts)
        assert texts == prompts and meta["add_special_tokens"]
    with pytest.raises(ValueError, match="chat template"):
        render(parser.parse_args(["--prompt-format", "chat"]), prompts)


@pytest.mark.asyncio
async def test_immediate_eos_is_failed_even_with_one_generated_id(httpx_mock):
    client = VLLMClient("http://test/v1", "EMPTY", "tiny", asyncio.Semaphore(1), "run",
                        add_special_tokens=False)
    chunk = {"choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
             "usage": {"completion_tokens": 1, "prompt_tokens": 10, "total_tokens": 11}}
    httpx_mock.add_response(method="POST", url="http://test/v1/completions",
                            headers={"content-type": "text/event-stream"},
                            text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")
    try:
        record = await client.send("rendered", 1, 128)
    finally:
        await client.aclose()
    payload = json.loads(httpx_mock.get_request().content)
    assert payload["temperature"] == 0
    assert payload["add_special_tokens"] is False
    assert payload["stream_options"]["include_usage"] is True
    assert record.finish_reason == "stop" and record.completion_tokens == 1
    assert record.ttft_s is None and record.error_type == "EmptyCompletion"


@pytest.mark.asyncio
async def test_tokenize_uses_same_prompt_and_special_token_setting(httpx_mock):
    client = VLLMClient("http://test/v1", "EMPTY", "tiny", asyncio.Semaphore(1), "run",
                        add_special_tokens=False)
    httpx_mock.add_response(method="POST", url="http://test/v1/tokenize", json={"tokens": [4, 5]})
    try:
        assert await client.tokenize("rendered") == [4, 5]
    finally:
        await client.aclose()
    assert json.loads(httpx_mock.get_request().content) == {
        "prompt": "rendered", "model": "tiny", "add_special_tokens": False,
    }


def result(text="word", count=3):
    return SimpleNamespace(output=text, error_type=None if text else "EmptyCompletion",
                           prompt_tokens=count, completion_tokens=1, finish_reason="stop")


@pytest.mark.asyncio
async def test_failed_probe_checks_every_demo_and_never_starts_measurement(tmp_path):
    args = build_parser().parse_args(["--prompt-format", "raw", "--sweep", "--outdir", str(tmp_path)])
    mock = AsyncMock()
    mock.send.side_effect = [result("")] * 5 + [result()] * 3
    with patch.object(runner, "VLLMClient", return_value=mock), \
         patch.object(runner, "_start_telemetry_watchers") as start, \
         patch.object(runner, "_execute_load_test") as measure:
        with pytest.raises(ValueError, match="5/8"):
            await runner._run(prepare_run(args))
        start.assert_not_called()
        measure.assert_not_called()
        mock.aclose.assert_awaited_once()
    report = json.loads((tmp_path / "preflight.json").read_text())
    assert report["checked"] == 8 and report["failed"] == 5
    assert not (tmp_path / "requests.jsonl").exists()
    assert all(p not in json.dumps(report) for p in _load_demo_prompts())


@pytest.mark.asyncio
async def test_probe_only_checks_each_distinct_input_once_per_sweep(tmp_path):
    client = AsyncMock()
    client.send.return_value = result()
    client.tokenize.return_value = [1, 2, 3]
    args = SimpleNamespace(max_concurrent=2, max_tokens=8, verify_token_ids=True, input_controls={})
    cache = {}
    for pool in (["a", "a", "b"], ["b", "a"], ["b", "c"]):
        await probe(client, pool, {p: [1, 2, 3] for p in pool}, args, tmp_path, cache)
    assert client.send.await_count == client.tokenize.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("actual,error", [([3, 2, 1], "TokenMismatch"), ([1, 2, 3], "PromptUsageMismatch")])
async def test_preflight_catches_token_drift_before_timing(tmp_path, actual, error):
    client = AsyncMock()
    client.send.return_value = result(count=4)
    client.tokenize.return_value = actual
    args = SimpleNamespace(max_concurrent=2, max_tokens=8, verify_token_ids=True, input_controls={})
    with pytest.raises(ValueError, match="1/1"):
        await probe(client, ["a"], {"a": [1, 2, 3]}, args, tmp_path, {})
    report = json.loads((tmp_path / "preflight.json").read_text())
    assert report["inputs"][0]["error_type"] == error
    if error == "TokenMismatch":
        client.send.assert_not_called()
