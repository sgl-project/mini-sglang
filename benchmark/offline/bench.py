# Adapted from: https://github.com/GeeeekExplorer/nano-vllm/blob/main/bench.py

import argparse
import json
import time
from pathlib import Path
from random import Random


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark offline inference with synthetic tokens."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-seqs", type=positive_int, default=256)
    parser.add_argument("--min-input-len", type=positive_int, default=100)
    parser.add_argument("--max-input-len", type=positive_int, default=1024)
    parser.add_argument("--min-output-len", type=positive_int, default=100)
    parser.add_argument("--max-output-len", type=positive_int, default=1024)
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for synthetic workload generation."
    )
    parser.add_argument("--max-seq-len", type=positive_int, default=4096)
    parser.add_argument(
        "--output-json", type=Path, help="Write results to this file (overwrites it)."
    )
    args = parser.parse_args(argv)
    if args.min_input_len > args.max_input_len:
        parser.error("--min-input-len must not exceed --max-input-len")
    if args.min_output_len > args.max_output_len:
        parser.error("--min-output-len must not exceed --max-output-len")
    if args.max_input_len + args.max_output_len > args.max_seq_len:
        parser.error("--max-input-len + --max-output-len must not exceed --max-seq-len")
    if args.output_json is not None:
        if not args.output_json.parent.is_dir() or args.output_json.is_dir():
            parser.error("--output-json must name a file in an existing directory")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Allow --help and argument validation without importing the GPU runtime.
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    engine_config = {
        "max_seq_len_override": args.max_seq_len,
        "max_extend_tokens": 16384,
        "cuda_graph_max_bs": 256,
        "page_size": 256,
    }
    llm = LLM(args.model, **engine_config)

    rng = Random(args.seed)
    prompt_token_ids = [
        [rng.randint(0, 10000) for _ in range(rng.randint(args.min_input_len, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    output_lengths = [
        rng.randint(args.min_output_len, args.max_output_len) for _ in range(args.num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=length)
        for length in output_lengths
    ]
    llm.generate(["Benchmark: "], SamplingParams(temperature=0.1))  # to warm up flashinfer
    t = time.perf_counter()
    results = llm.generate(prompt_token_ids, sampling_params)
    t = time.perf_counter() - t
    total_tokens = sum(len(result["token_ids"]) for result in results)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

    if args.output_json is not None:
        report = {
            "schema_version": 1,
            "config": {
                **{key: value for key, value in vars(args).items() if key != "output_json"},
                "engine": engine_config,
                "temperature": 0.6,
                "ignore_eos": True,
            },
            "metrics": {
                "input_tokens": sum(map(len, prompt_token_ids)),
                "requested_output_tokens": sum(output_lengths),
                "output_tokens": total_tokens,
                "elapsed_seconds": t,
                "output_tokens_per_second": throughput,
            },
        }
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
