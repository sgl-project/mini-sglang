"""Exercise the single-token decoding path with deterministic greedy generation."""

import argparse
import cProfile
import hashlib
import json
import random
import statistics
from time import perf_counter

from minisgl.core import SamplingParams
from minisgl.llm import LLM


def workload(seed, count, min_input, max_input):
    rng = random.Random(seed)
    return [
        [rng.randrange(10000) for _ in range(rng.randint(min_input, max_input))]
        for _ in range(count)
    ]


def main(args):
    graph_options = {"cuda_graph_greedy_sampling": True} if args.cuda_graph_greedy_sampling else {}
    llm = LLM(
        args.model,
        max_seq_len_override=4096,
        max_extend_tokens=8192,
        max_running_req=args.requests,
        cuda_graph_max_bs=args.requests,
        page_size=1,
        **graph_options,
    )
    warmup = workload(0, args.requests, 128, 256)
    llm.generate(warmup, SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=32))
    params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=args.output_length)
    results = []
    try:
        for repeat in range(args.repeats):
            prompts = workload(42 + repeat, args.requests, 128, 512)
            started = perf_counter()
            generated = llm.generate(prompts, params)
            elapsed = perf_counter() - started
            token_ids = [item["token_ids"] for item in generated]
            tokens = sum(map(len, token_ids))
            row = {
                "repeat": repeat + 1,
                "input_tokens": sum(map(len, prompts)),
                "output_tokens_returned": tokens,
                "seconds": round(elapsed, 4),
                "output_tok_s": round(tokens / elapsed, 2),
                "token_ids_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
            }
            results.append(row)
            print(json.dumps(row), flush=True)
        print(
            json.dumps(
                {"median_output_tok_s": statistics.median(row["output_tok_s"] for row in results)}
            )
        )
        if args.profile:
            prompts = workload(420, args.requests, 128, 512)
            with cProfile.Profile() as profile:
                llm.generate(prompts, params)
            profile.dump_stats(args.profile)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cuda-graph-greedy-sampling", action="store_true")
    parser.add_argument(
        "--profile", help="Run an extra batch under cProfile and save its statistics."
    )
    main(parser.parse_args())
