"""Measure streaming SLO attainment under scheduled long-prompt bursts."""

import argparse
import asyncio
import json
import random
import statistics
from time import perf_counter

import httpx
from minisgl.benchmark.client import generate_prompt
from online import percentile, request
from transformers import AutoTokenizer

INTERACTIVE_TTFT_MS = 250
INTERACTIVE_MAX_ITL_MS = 60


async def timed_request(
    client, model, start, time_offset, cohort, prompt, output_length, *, allow_short_streams
):
    await asyncio.sleep(max(0, start + time_offset - perf_counter()))
    sent, tokens, _, _ = await request(client, model, prompt, output_length)
    short_stream = len(tokens) != output_length
    if short_stream and not allow_short_streams:
        raise RuntimeError(f"Expected {output_length} token events, received {len(tokens)}")
    gaps_ms = [(right - left) * 1000 for left, right in zip(tokens, tokens[1:])]
    ttft_ms = (tokens[0] - sent) * 1000
    max_itl_ms = max(gaps_ms)
    return {
        "cohort": cohort,
        "output_tokens": len(tokens),
        "short_stream": short_stream,
        "ttft_ms": ttft_ms,
        "max_itl_ms": max_itl_ms,
        "slo_met": ttft_ms <= INTERACTIVE_TTFT_MS and max_itl_ms <= INTERACTIVE_MAX_ITL_MS,
    }


def make_workload(tokenizer, seed):
    random.seed(seed)
    schedule = [(0.0, 8), (0.28, 4)]
    interactive = [
        (offset, "interactive", generate_prompt(tokenizer, 128), 256)
        for offset, count in schedule
        for _ in range(count)
    ]
    background = [
        (offset, "background", generate_prompt(tokenizer, 3072), 32)
        for offset in (0.08, 0.20, 0.36, 0.52)
        for _ in range(8)
    ]
    return interactive + background


async def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    workloads = [make_workload(tokenizer, 100 + run) for run in range(args.repeats + 1)]
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    rounds = []
    async with httpx.AsyncClient(
        base_url=args.url, timeout=300, limits=limits, trust_env=False
    ) as client:
        for run, workload in enumerate(workloads):
            start = perf_counter()
            requests = await asyncio.gather(
                *(
                    timed_request(
                        client,
                        args.model,
                        start,
                        *item,
                        allow_short_streams=args.allow_short_streams,
                    )
                    for item in workload
                )
            )
            elapsed = perf_counter() - start
            if run == 0:
                continue
            foreground = [result for result in requests if result["cohort"] == "interactive"]
            background = [result for result in requests if result["cohort"] == "background"]
            slo_met = sum(result["slo_met"] for result in foreground)
            row = {
                "round": run,
                "interactive_requests": len(foreground),
                "background_requests": len(background),
                "interactive_slo_met": slo_met,
                "short_streams": sum(r["short_stream"] for r in requests),
                "interactive_slo_goodput_req_s": slo_met / elapsed,
                "interactive_ttft_p95_ms": percentile([r["ttft_ms"] for r in foreground], 95),
                "interactive_max_itl_p95_ms": percentile([r["max_itl_ms"] for r in foreground], 95),
                "background_ttft_p95_ms": percentile([r["ttft_ms"] for r in background], 95),
                "output_tok_s": sum(r["output_tokens"] for r in requests) / elapsed,
                "seconds": elapsed,
            }
            rounds.append(row)
            print(json.dumps(row), flush=True)
    summary = {
        key: statistics.median(row[key] for row in rounds)
        for key in (
            "interactive_slo_goodput_req_s",
            "interactive_ttft_p95_ms",
            "interactive_max_itl_p95_ms",
            "background_ttft_p95_ms",
            "output_tok_s",
        )
    }
    summary["interactive_slo_met"] = sum(row["interactive_slo_met"] for row in rounds)
    summary["interactive_requests"] = sum(row["interactive_requests"] for row in rounds)
    print(json.dumps({"summary": summary}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:29989")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--allow-short-streams",
        action="store_true",
        help="Accept and count streams that end one token early on the overlap path.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    asyncio.run(main(args))
