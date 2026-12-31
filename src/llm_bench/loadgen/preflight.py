"""Prepare model inputs once and probe them outside the measured interval."""
import asyncio
import hashlib
import json
from functools import lru_cache
from pathlib import Path

TINY_CHAT = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=2)
def _tokenizer(name, revision):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)


def render(args, prompts):
    mode = args.prompt_format
    name = args.tokenizer or args.model
    if mode == "auto":
        mode = "chat" if args.workload == "demo" and TINY_CHAT in (name, args.model) else "raw"
    meta = {"prompt_format": mode, "temperature": 0, "add_special_tokens": mode == "raw"}
    if mode == "raw" and not args.verify_token_ids:
        return prompts, {}, meta

    tok = _tokenizer(name, args.tokenizer_revision)
    if mode == "chat":
        if not tok.chat_template:
            raise ValueError("Chat mode needs a tokenizer chat template. Select --prompt-format raw for plain text.")
        meta["chat_template_sha256"] = digest(tok.get_chat_template())
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        ) for p in prompts]
    # The template owns special tokens. Never add a second BOS to its output.
    ids = {p: tok.encode(p, add_special_tokens=meta["add_special_tokens"]) for p in dict.fromkeys(prompts)}
    if any(not row for row in ids.values()):
        raise ValueError("Prompt encoded to no tokens")
    meta.update(tokenizer=name, tokenizer_revision=args.tokenizer_revision,
                tokenizer_commit=tok.init_kwargs.get("_commit_hash"),
                input_ids_sha256=digest([ids[p] for p in prompts]),
                rendered_prompt_tokens=[len(ids[p]) for p in prompts])
    return prompts, ids, meta


async def probe(client, prompts, ids, args, outdir, cache):
    """Check each distinct input once per sweep. Keep probe results out of timing and counters."""
    async def check(index, text):
        key = digest(text)
        if key not in cache:
            item = {"prompt_sha256": key, "error_type": None, "ids_verified": False}
            if args.verify_token_ids:
                try:
                    served = await client.tokenize(text)
                    if served != ids[text]:
                        item["error_type"] = "TokenMismatch"
                    elif len(served) > 512:
                        item["error_type"] = "PromptTooLong"
                    else:
                        item["ids_verified"] = True
                except Exception as err:
                    item["error_type"] = "TokenizeError:" + type(err).__name__
            if not item["error_type"]:
                record = await client.send(text, index, args.max_tokens)
                item.update(error_type=record.error_type, finish_reason=record.finish_reason,
                            prompt_tokens=record.prompt_tokens, completion_tokens=record.completion_tokens)
                if not item["error_type"] and not record.output.strip():
                    item["error_type"] = "EmptyCompletion"
                if (args.verify_token_ids and not item["error_type"]
                        and record.prompt_tokens != len(ids[text])):
                    item["error_type"] = "PromptUsageMismatch"
            cache[key] = item
        return cache[key]

    rows = []
    unique = list(dict.fromkeys(prompts))
    for start in range(0, len(unique), args.max_concurrent):
        group = unique[start:start + args.max_concurrent]
        rows.extend(await asyncio.gather(*(check(start + i, text) for i, text in enumerate(group))))
    failed = sum(bool(r["error_type"]) for r in rows)
    path = Path(outdir) / "preflight.json"
    args.input_controls["distinct_inputs"] = len(rows)
    args.input_controls["prompt_pool_sha256"] = digest(prompts)
    report = {"checked": len(rows), "failed": failed, "inputs": rows, **args.input_controls}
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failed:
        raise ValueError(f"Prompt preflight failed for {failed}/{len(rows)} inputs. See {path}")
    print(f"[PREFLIGHT] {len(rows)} distinct inputs passed. See {path}", flush=True)
