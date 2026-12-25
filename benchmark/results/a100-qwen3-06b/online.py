"""Measure Mini-SGLang streaming throughput and latency on fixed synthetic requests."""

import argparse
import asyncio
import hashlib
import json
import random
import statistics
from time import perf_counter

import httpx
from minisgl.benchmark.client import generate_prompt
from transformers import AutoTokenizer


def percentile(values, percent):
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def summarize(values):
    return {f"p{percent}": round(percentile(values, percent), 3) for percent in (50, 95, 99)}


async def request(client, model, prompt, output_length):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_length,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
    }
    tokens = []
    content = []
    finished = done = False
    started = perf_counter()
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            arrived = perf_counter()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            choice = json.loads(data)["choices"][0]
            if choice["finish_reason"] is None:
                tokens.append(arrived)
                content.append(choice["delta"].get("content", ""))
            else:
                finished = True
    ended = perf_counter()
    # This revision can close the stream on the penultimate token with overlap enabled.
    if len(tokens) not in (output_length - 1, output_length) or not finished or not done:
        raise RuntimeError(
            f"Incomplete stream: {len(tokens)}/{output_length} tokens, {finished=}, {done=}"
        )
    return started, tokens, ended, "".join(content)


async def main(args):
    random.seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # Prepare every prompt before benchmarking. A distinct prefix per round prevents
    # cache from changing a later round into a full prompt hit.
    warmup = [generate_prompt(tokenizer, 128) for _ in range(32)]
    cases = []
    for concurrency in args.concurrency:
        for repeat in range(args.repeats):
            if args.workload == "shared":
                prefix = generate_prompt(tokenizer, 1536)
                prompts = [
                    prefix + "\n\n" + generate_prompt(tokenizer, 128) for _ in range(concurrency)
                ]
            else:
                prefix = None
                prompts = [
                    generate_prompt(tokenizer, args.input_length) for _ in range(concurrency)
                ]
            lengths = [len(tokenizer.encode(prompt)) for prompt in prompts]
            cases.append((concurrency, repeat, prefix, prompts, lengths))

    limits = httpx.Limits(
        max_connections=max(32, *args.concurrency),
        max_keepalive_connections=max(32, *args.concurrency),
    )
    async with httpx.AsyncClient(
        base_url=args.url, timeout=300.0, limits=limits, trust_env=False
    ) as client:
        await asyncio.gather(*(request(client, args.model, prompt, 16) for prompt in warmup))
        rounds = []
        digests = {}
        for concurrency, repeat, prefix, prompts, lengths in cases:
            if prefix is not None:
                # Use a suffix so that prefill can cache the entire shared prefix.
                await request(client, args.model, prefix + "\n\nWarmup", 4)
            started = perf_counter()
            results = await asyncio.gather(
                *(request(client, args.model, prompt, args.output_length) for prompt in prompts)
            )
            elapsed = perf_counter() - started
            ttft = [(tokens[0] - sent) * 1000 for sent, tokens, _, _ in results]
            tpot = [
                (tokens[-1] - tokens[0]) * 1000 / (len(tokens) - 1) for _, tokens, _, _ in results
            ]
            e2e = [(ended - sent) * 1000 for sent, _, ended, _ in results]
            itl = [
                (right - left) * 1000
                for _, tokens, _, _ in results
                for left, right in zip(tokens, tokens[1:])
            ]
            output_tokens = sum(len(tokens) for _, tokens, _, _ in results)
            row = {
                "workload": args.workload,
                "concurrency": concurrency,
                "repeat": repeat + 1,
                "input_tokens_min": min(lengths),
                "input_tokens_max": max(lengths),
                "output_tokens": output_tokens,
                "short_streams": sum(
                    len(tokens) < args.output_length for _, tokens, _, _ in results
                ),
                "seconds": round(elapsed, 4),
                "output_tok_s": round(output_tokens / elapsed, 2),
                "requests_s": round(concurrency / elapsed, 2),
                "ttft_ms": summarize(ttft),
                "tpot_ms": summarize(tpot),
                "itl_ms": summarize(itl),
                "e2e_ms": summarize(e2e),
            }
            rounds.append(row)
            digests[(concurrency, repeat)] = hashlib.sha256(
                json.dumps([item[-1] for item in results], ensure_ascii=False).encode()
            ).hexdigest()
            print(json.dumps(row), flush=True)
        for concurrency in args.concurrency:
            selected = [row for row in rounds if row["concurrency"] == concurrency]
            summary = {
                "concurrency": concurrency,
                "median_output_tok_s": statistics.median(row["output_tok_s"] for row in selected),
                "median_requests_s": statistics.median(row["requests_s"] for row in selected),
                **{
                    metric: {
                        key: round(statistics.median(row[metric][key] for row in selected), 3)
                        for key in ("p50", "p95", "p99")
                    }
                    for metric in ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms")
                },
                "text_sha256": [digests[(concurrency, i)] for i in range(args.repeats)],
            }
            print(json.dumps({"summary": summary}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:29979")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--workload", choices=("random", "shared"), default="random")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-length", type=int, default=512)
    parser.add_argument("--output-length", type=int, default=128)
    args = parser.parse_args()
    if args.output_length < 3 or args.repeats < 1 or min(args.concurrency) < 1:
        parser.error(
            "output length must be at least 3, and repeats and concurrency must be positive"
        )
    asyncio.run(main(args))
