"""CPU-only regressions for benchmark configuration and result accounting."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from random import Random
from types import ModuleType, SimpleNamespace

import pytest

BENCH_PATH = Path(__file__).resolve().parents[2] / "benchmark" / "offline" / "bench.py"


@pytest.fixture
def bench():
    spec = importlib.util.spec_from_file_location("offline_bench", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_without_gpu_runtime():
    result = subprocess.run(
        [sys.executable, str(BENCH_PATH), "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "--output-json" in result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["--num-seqs", "0"],
        ["--num-seqs", "not-an-integer"],
        ["--min-input-len", "-1"],
        ["--min-output-len", "0"],
        ["--min-input-len", "1025"],
        ["--min-output-len", "1025"],
        ["--max-seq-len", "2047"],
    ],
)
def test_invalid_arguments_fail_before_loading_runtime(bench, argv):
    with pytest.raises(SystemExit) as exc:
        bench.main(argv)
    assert exc.value.code == 2


def test_invalid_output_path(bench, tmp_path):
    for path in (tmp_path, tmp_path / "missing" / "result.json"):
        with pytest.raises(SystemExit) as exc:
            bench.main(["--output-json", str(path)])
        assert exc.value.code == 2


@pytest.fixture
def runtime(monkeypatch):
    """Replace only the GPU boundary; exercise the real CLI and JSON writer."""
    calls = []
    engines = []

    class FakeLLM:
        def __init__(self, model, **config):
            engines.append((model, config))

        def generate(self, prompts, params):
            calls.append((prompts, params))
            if isinstance(params, list):
                # The engine may mutate sampling parameters; retain the original budget.
                for param in params:
                    param.max_tokens = 1
                return [{"token_ids": [1, 2], "text": "test"} for _ in prompts]
            return [{"token_ids": [0] * 13, "text": "warmup"}]

    core = ModuleType("minisgl.core")
    core.SamplingParams = SimpleNamespace
    llm = ModuleType("minisgl.llm")
    llm.LLM = FakeLLM
    monkeypatch.setitem(sys.modules, "minisgl.core", core)
    monkeypatch.setitem(sys.modules, "minisgl.llm", llm)
    return calls, engines


def test_json_records_actual_tokens_and_excludes_warmup(
    bench, runtime, monkeypatch, tmp_path, capsys
):
    calls, engines = runtime
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    output = tmp_path / "result.json"
    bench.main(
        [
            "--model",
            "custom-model",
            "--num-seqs",
            "2",
            "--min-input-len",
            "2",
            "--max-input-len",
            "2",
            "--min-output-len",
            "3",
            "--max-output-len",
            "3",
            "--max-seq-len",
            "5",
            "--seed",
            "42",
            "--output-json",
            str(output),
        ]
    )
    report = json.loads(output.read_text())
    assert report["schema_version"] == 1
    assert report["metrics"] == {
        "input_tokens": 4,
        "requested_output_tokens": 6,
        "output_tokens": 4,
        "elapsed_seconds": 2.0,
        "output_tokens_per_second": 2.0,
    }
    assert report["config"]["model"] == "custom-model"
    assert report["config"]["seed"] == 42
    assert report["config"]["engine"] == engines[0][1]
    assert engines[0][1]["max_seq_len_override"] == 5
    assert report["config"]["temperature"] == 0.6
    assert report["config"]["ignore_eos"] is True
    assert calls[0][0] == ["Benchmark: "]
    assert len(calls) == 2
    assert "Total: 4tok, Time: 2.00s, Throughput: 2.00tok/s" in capsys.readouterr().out


def test_default_workload_matches_original(bench, runtime, monkeypatch, tmp_path):
    calls, engines = runtime
    monkeypatch.chdir(tmp_path)
    bench.main([])
    prompts, params = calls[1]
    # Compatibility with the original seed(0), randint workload.
    rng = Random(0)
    expected = [[rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))] for _ in range(256)]
    assert prompts == expected
    assert len(params) == 256
    assert all(param.temperature == 0.6 and param.ignore_eos for param in params)
    assert engines == [
        (
            "Qwen/Qwen3-0.6B",
            {
                "max_seq_len_override": 4096,
                "max_extend_tokens": 16384,
                "cuda_graph_max_bs": 256,
                "page_size": 256,
            },
        )
    ]
    assert list(tmp_path.iterdir()) == []
